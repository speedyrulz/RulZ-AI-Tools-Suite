"""`rental-end` for the machines of a `caption` step (docs/job-contract.md, "Rentals"). The machines are pretend ones."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).with_name("caption_vast")))
import caption_kit as ck  # noqa: E402
import test_jobs as tj  # noqa: E402

pytestmark = tj.win_only


def let_go(tmp, n=4, at=2, **kw):
    """A `caption` step whose runner went away while its machine captions: the job is open, and the machine runs."""
    r = ck.Rented(tmp, n, **kw)
    r.go(("kill", "first_caption", at, "after"))
    return r


def end(r, then, name, *at):
    e = ck.End(r, then, name)
    e.go(*at)
    return e


def state(e):
    return e.result()["summary"]["rentals"][0]["state"]


def s_delete(tmp):
    r = let_go(tmp)
    r.before = r.job()
    for _ in range(12):  # the machine goes on by itself
        r.w.wait(20)
    r.end = end(r, "delete", "end-1")
    r.untouched = r.job() == r.before
    r.again = end(r, "delete", "end-2")
    r.go()
    return r


def test_delete_fetches_the_captions_first(ran):
    r = ran["delete"].result()
    assert r.end.codes == [0] and state(r.end) == "deleted", r.end.why()
    assert r.end.result()["summary"]["rentals"][0]["missing"] == [] and r.end.result()["items"] == []
    assert r.untouched, "nobody writes into the folder of the step"
    assert r.end.job()["state"] == "ended" and [e["state"] for e in r.end.events("rental")] == ["running", "deleted"]
    assert r.again.codes == [0] and state(r.again) == "deleted", "safe to repeat"
    # the Resume finds every caption in the rental's folder, and rents nothing
    assert r.codes == [9, 0] and r.w.rents == 1 and set(r.w.asked.values()) == {1}, r.why()
    assert r.folders() == []


def s_stop(tmp):
    r = let_go(tmp)
    r.end = end(r, "stop", "end-1")
    r.then = r.w.one().actual
    r.end2 = end(r, "delete", "end-2")
    r.anyway = end(r, "delete-anyway", "end-3")
    return r


def test_stop_then_delete(ran):
    r = ran["stop"].result()
    assert r.end.codes == [0] and state(r.end) == "stopped" and r.then == "stopped", r.end.why()
    # everything was proven to be here when it was stopped, so it may be deleted without being started again
    assert r.end2.codes == [0] and state(r.end2) == "deleted" and not r.w.machines, r.end2.why()
    assert r.anyway.codes == [0] and state(r.anyway) == "deleted" and r.w.deletes == 1


def s_unproven(tmp):
    r = let_go(tmp)
    r.w.one().halt()  # its own timer, or the user, stopped it
    r.end = end(r, "delete", "end-1")
    r.left = len(r.w.machines)
    r.anyway = end(r, "delete-anyway", "end-2")
    return r


def test_a_stopped_machine_stays_until_the_user_decides(ran):
    r = ran["unproven"].result()
    assert r.end.codes == [0] and state(r.end) == "stopped" and r.left == 1, r.end.why()
    assert r.end.result()["summary"]["rentals"][0]["missing"] == ["results-1.jsonl"] and "stopped, not deleted" in r.end.notes()
    assert r.anyway.codes == [0] and state(r.anyway) == "deleted" and not r.w.machines, r.anyway.why()


def s_started_again(tmp):
    r = let_go(tmp)
    r.w.one().halt()
    r.first = end(r, "delete", "end-1")
    r.w.one().restart()
    r.end = end(r, "delete", "end-2")
    r.timer = r.end.events("rental")[-1]["timerEndsAt"] / 1000 - r.w.t
    return r


def test_the_user_starts_it_again(ran):
    r = ran["started-again"].result()
    assert state(r.first) == "stopped"
    assert r.end.codes == [0] and state(r.end) == "deleted" and not r.w.machines, r.end.why()
    assert "running" in [e["state"] for e in r.end.events("rental")] and r.timer <= 1800


def s_lost_folder(tmp):
    r = let_go(tmp)
    shutil.rmtree(r.data / "workflow_rentals")
    r.end = end(r, "delete", "end-1")
    return r


def test_the_folder_of_the_rental_is_lost(ran):
    """Without this PC's own record nothing says that every caption is here, so the machine is not deleted."""
    r = ran["lost-folder"].result()
    assert r.end.codes == [0] and state(r.end) == "stopped" and r.w.one().actual == "stopped" and r.w.deletes == 0, r.end.why()


def s_nothing_sent(tmp):
    r = ck.Rented(tmp)
    r.go(("kill", "note starting", 1, "after"))
    r.w.one().deaf = True
    r.end = end(r, "delete", "end-1")
    return r


def test_nothing_was_sent(ran):
    r = ran["nothing-sent"].result()
    assert r.end.codes == [0] and state(r.end) == "deleted" and not r.w.machines, r.end.why()
    assert not r.w.names, "nothing on it can be the user's: it is not even asked"


def s_unknown(tmp):
    r = let_go(tmp)
    r.asked = len(r.w.sent)
    r.end = ck.End(r, "delete", "end-1", keys=["rulz-flow-0123456789abcdef"])
    r.end.go()
    r.quiet = len(r.w.sent) == r.asked
    r.running = len(r.w.running())
    return r


def test_a_rental_nobody_knows(ran):
    r = ran["unknown"].result()
    assert r.end.codes == [2] and r.end.error() == "rental-unclear" and "1 of the rentals" in r.end.message(), r.end.why()
    assert r.quiet and r.running == 1 and not (r.end.out / "job.json").exists()
    assert "rulz-flow-0123456789abcdef" not in r.folders()


def s_busy(tmp):
    """The caption command still works with the machine: rental-end touches nothing, and can be tried again."""
    r = ck.Rented(tmp, 4)
    r.cfg["at"] = [("hold", "first_caption", 2, "after")]
    p = r.start()
    assert r.until(lambda: len(r.events("item")) == 2 or p.poll() is not None)
    sent = len(r.w.sent)
    r.end = end(r, "delete", "end-1")
    r.touched = len(r.w.sent) - sent
    Path(r.cfg["go"]).touch()
    r.codes.append(r.wait(p))
    r.again = end(r, "delete", "end-1")
    return r


def test_the_step_still_works_with_it(ran):
    r = ran["busy"].result()
    assert r.end.codes == [2] and r.end.error() == "busy" and r.end.events("error")[0]["retry"] is True, r.end.why()
    assert r.touched == 0 and r.codes == [0], r.why()
    assert r.again.codes == [0] and state(r.again) == "deleted" and r.w.deletes == 1, r.again.why()


def s_dismiss_found(tmp):
    r = ck.Rented(tmp)
    r.w.lose = "rented"
    r.go(("kill", "rent", 1, "after"))
    r.end = end(r, "dismiss", "end-1")
    r.left = len(r.w.machines)
    r.end2 = end(r, "delete", "end-2")
    return r


def test_dismiss_finds_the_machine(ran):
    r = ran["dismiss-found"].result()
    assert r.end.codes == [2] and r.end.error() == "rental-left" and "End it instead" in r.end.message() and r.left == 1, r.end.why()
    assert r.end2.codes == [0] and state(r.end2) == "deleted" and not r.w.machines, r.end2.why()


def s_no_delete(tmp):
    r = let_go(tmp)
    r.w.no_delete = True
    r.end = end(r, "delete", "end-1")
    r.first = r.w.one().actual
    r.w.no_delete = False
    r.end2 = end(r, "delete", "end-2")
    return r


def test_the_delete_is_not_confirmed(ran):
    r = ran["no-delete"].result()
    assert r.end.codes == [0] and state(r.end) == "stopped" and r.first == "stopped", r.end.why()
    assert "did not confirm" in r.end.notes() and state(r.end2) == "deleted"


def s_nothing_works(tmp):
    r = let_go(tmp)
    r.w.no_delete = r.w.no_stop = r.w.one().immortal = True
    r.end = end(r, "delete", "end-1")
    return r


def test_nothing_is_confirmed(ran):
    r = ran["nothing-works"].result()
    assert r.end.codes == [2] and r.end.error() == "rental-left" and "may still be running" in r.end.message(), r.end.why()
    assert r.end.job()["state"] == "started" and r.end.rental()["state"] == "running"


def s_vast_is_down(tmp):
    r = let_go(tmp)
    r.w.down = True
    r.end = end(r, "delete", "end-1")
    return r


def test_vast_ai_does_not_answer(ran):
    r = ran["vast-is-down"].result()
    assert r.end.codes == [2] and r.end.error() == "rental-left" and len(r.w.running()) == 1, r.end.why()


def s_other_account(tmp):
    """The key on this PC is another account's now: its list does not have the machine, and that proves nothing."""
    r = let_go(tmp)
    path = next((r.data / "workflow_rentals").iterdir()) / "rental.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "account": "0" * 16, "user": 2}), encoding="utf-8")
    r.w.hidden = True
    r.end = end(r, "delete", "end-1")
    return r


def test_the_key_of_another_account(ran):
    r = ran["other-account"].result()
    assert r.end.codes == [2] and r.end.error() == "rental-left" and r.end.rental()["state"] == "running", r.end.why()


def s_anyway_with_another_key(tmp):
    r = let_go(tmp)
    path = next((r.data / "workflow_rentals").iterdir()) / "rental.json"
    r.mark = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**r.mark, "account": "0" * 16, "user": 2}), encoding="utf-8")
    r.w.hidden = True
    r.end = end(r, "delete-anyway", "end-1")
    r.w.hidden = False  # another key of the same account: its list has the machine
    r.end2 = end(r, "delete-anyway", "end-2")
    return r


def test_delete_anyway_with_another_key(ran):
    """`deleted` is final, and a list of another account says nothing about the machine."""
    r = ran["anyway-another-key"].result()
    assert r.end.codes == [2] and r.end.error() == "rental-left" and r.end.rental()["state"] == "running", r.end.why()
    assert "another vast.ai key" in r.end.message() and "delete machine 556 on vast.ai" in r.end.message()
    assert r.end2.codes == [0] and state(r.end2) == "deleted" and r.w.told == [("delete", 556)] and not r.w.machines, r.end2.why()


def s_anyway_and_gone(tmp):
    r = let_go(tmp)
    r.w.gone.update(r.w.machines)
    r.w.machines.clear()  # the user has deleted it on vast.ai's page
    r.end = end(r, "delete-anyway", "end-1")
    return r


def test_delete_anyway_of_one_that_is_gone(ran):
    r = ran["anyway-and-gone"].result()
    assert r.end.codes == [0] and state(r.end) == "deleted", r.end.why()


def s_new_key_and_gone(tmp):
    """The user made a new key for the same account, and deleted the machine on vast.ai's page."""
    r = let_go(tmp)
    path = next((r.data / "workflow_rentals").iterdir()) / "rental.json"
    r.mark = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**r.mark, "account": "0" * 16}), encoding="utf-8")
    r.w.gone.update(r.w.machines)
    r.w.machines.clear()
    r.end = end(r, "delete-anyway", "end-1")
    return r


def test_a_new_key_of_the_same_account_is_as_good_as_the_old_one(ran):
    r = ran["new-key-and-gone"].result()
    assert r.mark["user"] == 1
    assert r.end.codes == [0] and state(r.end) == "deleted", r.end.why()


def s_not_booted(tmp):
    """vast.ai shows a new machine at rest until it boots."""
    r = ck.Rented(tmp, approval={"then": "stop"})
    r.w.setup_machine = lambda m: setattr(m, "sleepy", True)
    r.go(("stop", "rent", 1, "after"))
    for _ in range(20):
        r.w.wait(10)
    return r


def s_not_booted_end(tmp):
    r = ck.Rented(tmp)
    r.w.setup_machine = lambda m: setattr(m, "sleepy", True)
    r.go(("kill", "note starting", 1, "after"))
    r.end = end(r, "stop", "end-1")
    for _ in range(20):
        r.w.wait(10)
    return r


@pytest.mark.parametrize("name", ["not-booted", "not-booted-end"])
def test_a_machine_that_has_not_booted_is_told_to_stop(ran, name):
    r = ran[name].result()
    m = r.w.one()
    assert r.w.told == [("stop", m.id)] and m.actual == "stopped" and not r.w.running(), r.why()
    if name == "not-booted":
        assert r.codes == [3] and r.rental()["state"] == "stopped" and r.job()["state"] == "ended", r.why()
    else:
        assert r.end.codes == [0] and state(r.end) == "stopped", r.end.why()


def s_stopped_while_ending(tmp):
    r = let_go(tmp)
    r.end = ck.End(r, "delete", "end-1")
    r.end.go(("stop", "list", 1, "after"))
    return r


def test_stop_while_it_ends_a_machine(ran):
    r = ran["stopped-while-ending"].result()
    assert r.end.codes == [3] and r.end.job()["state"] == "ended" and r.end.rental()["state"] == "stopped", r.end.why()
    assert r.w.one().actual == "stopped"


KILLS = {"asked": ("ask", 1), "written-down": ("started", 1), "halted": ("halt", 1), "fetched": ("add results-1.jsonl", 1),
         "proven": ("write proven", 1), "deleted": ("delete", 1), "said": ("note deleted", 1)}


def s_killed(at):
    def scenario(tmp):
        r = let_go(tmp)
        for _ in range(12):
            r.w.wait(20)
        r.end = end(r, "delete", "end-1", ("kill", *at, "after"))
        r.end2 = end(r, "delete", "end-2")  # as the runner does: a new folder
        r.go()
        return r
    return scenario


@pytest.mark.parametrize("name", KILLS)
def test_killed_and_started_again(ran, name):
    r = ran["killed-" + name].result()
    assert r.end.codes == [9], r.end.why()
    assert r.end2.codes == [0] and state(r.end2) == "deleted" and not r.w.machines, r.end2.why()
    assert r.codes == [9, 0] and r.w.rents == 1 and set(r.w.asked.values()) == {1}, r.why()


SCENARIOS = {
    "delete": s_delete, "stop": s_stop, "unproven": s_unproven, "started-again": s_started_again, "lost-folder": s_lost_folder,
    "nothing-sent": s_nothing_sent, "unknown": s_unknown, "busy": s_busy, "dismiss-found": s_dismiss_found, "no-delete": s_no_delete,
    "nothing-works": s_nothing_works, "vast-is-down": s_vast_is_down, "other-account": s_other_account,
    "anyway-another-key": s_anyway_with_another_key, "anyway-and-gone": s_anyway_and_gone,
    "new-key-and-gone": s_new_key_and_gone, "not-booted": s_not_booted,
    "not-booted-end": s_not_booted_end, "stopped-while-ending": s_stopped_while_ending, **{f"killed-{k}": s_killed(v) for k, v in KILLS.items()},
}


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return ck.side_by_side(SCENARIOS, tmp_path_factory)
