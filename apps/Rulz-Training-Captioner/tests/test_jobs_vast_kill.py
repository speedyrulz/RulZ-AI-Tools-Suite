"""`caption` on a rented machine: the command is ended by force at every point, or stopped, and then resumed
(docs/workflow-steps.md in the suite repository, "On a rented machine"). The machines are pretend ones."""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).with_name("caption_vast")))
import caption_kit as ck  # noqa: E402
import caption_world as cw  # noqa: E402
import test_jobs as tj  # noqa: E402

pytestmark = tj.win_only
PICTURES = ["0001", "0002", "0003", "0004"]

# (where, how often it was there before, before or after it). The machine captions four pictures; 0002 is written again.
KILLS = {
    "ask": ("ask", 1, "after"),
    "list-of-offers": ("offers", 2, "after"),
    "rent-answered": ("rent", 1, "after"),
    "rented": ("note starting", 1, "after"),
    "running": ("note running", 1, "after"),
    "round-1-written": ("write round-1.json", 1, "after"),
    "setup-put": ("put setup.new", 1, "after"),
    "setup-started": ("setup", 1, "after"),
    "sent-marked": ("write sent", 1, "after"),
    "upload-before": ("put upload.tar", 1, "before"),
    "upload-after": ("put upload.tar", 1, "after"),
    "unpacked": ("unpack ", 1, "after"),
    "captions-come": ("add results-1.jsonl", 2, "before"),
    "captions-here": ("add results-1.jsonl", 2, "after"),
    "caption-kept": ("first_caption", 3, "after"),
    "round-1-over": ("write over-1", 1, "before"),
    "round-2-written": ("write round-2.json", 1, "after"),
    "round-2-sent": ("put upload.tar", 2, "after"),
    "round-2-unpacked": ("unpack r2", 1, "after"),
    "again-comes": ("add results-2.jsonl", 1, "before"),
    "again-here": ("add results-2.jsonl", 1, "after"),
    "again-kept": ("second_caption", 1, "after"),
    "ending": ("write ending", 1, "after"),
    "work-ended": ("halt", 1, "after"),
    "compared": ("proof", 1, "after"),
    "proven": ("write proven", 1, "after"),
    "delete-sent": ("delete", 1, "after"),
    "deleted": ("note deleted", 1, "after"),
}


def make(tmp, **kw):
    r = ck.Rented(tmp, 4, **kw)
    r.w.bad = {"0002"}
    return r


def killed(at):
    def scenario(tmp):
        r = make(tmp)
        assert r.go(("kill", *at)) == 9, r.why()
        r.go()
        return r
    return scenario


def stopped(at, **kw):
    def scenario(tmp):
        r = make(tmp, **kw)
        r.go(("stop", *at))
        r.stopped = {"machines": len(r.w.machines), "running": len(r.w.running()), "job": (r.out / "job.json").exists() and r.job(),
                     "folders": r.folders()}
        (r.out / "STOP").unlink()
        r.go()
        return r
    return scenario


STOPS = {
    "stop-before-the-rent": ("offers", 1, "after"),
    "stop-at-the-rent": ("rent", 1, "after"),
    "stop-while-it-starts": ("list", 2, "after"),
    "stop-at-the-upload": ("put upload.tar", 1, "after"),
    "stop-in-round-1": ("first_caption", 2, "after"),
    "stop-in-round-2": ("unpack r2", 1, "after"),
    "stop-at-the-delete": ("delete", 1, "after"),
}


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    found = {f"kill-{k}": killed(v) for k, v in KILLS.items()}
    found.update({k: stopped(v) for k, v in STOPS.items()})
    found["stop-and-keep"] = stopped(STOPS["stop-in-round-1"], approval={"then": "stop"})
    found["killed-in-the-stop"] = s_killed_in_the_stop
    found["stop-not-confirmed"] = s_stop_not_confirmed
    found["late-shell"] = s_late_shell
    found["runner-gone"] = s_runner_gone
    found["runner-gone-stopped"] = s_runner_gone_and_not_started_again
    return ck.side_by_side(found, tmp_path_factory)


def whole(r, asked=None):
    """The step is done, as if nothing had happened: no caption is lost, and none was paid for twice."""
    assert r.codes[-1] == 0, r.why()
    assert [i["id"] for i in r.result()["items"] if i["state"] == "done"] == PICTURES
    for pid in PICTURES:
        n = 2 if pid == "0002" else 1
        assert r.caption(pid) == f"mira_v1, A picture, number {pid}, in answer {n}."
    assert r.w.asked == (asked or {"0001": 1, "0002": 2, "0003": 1, "0004": 1})
    assert not r.w.machines and r.folders() == [] and not (r.out / ".work").exists()
    assert r.job()["state"] == "ended" and {x["state"] for x in r.job()["rentals"]} == {"deleted"}


@pytest.mark.parametrize("name", KILLS)
def test_killed_and_resumed(ran, name):
    r = ran["kill-" + name].result()
    whole(r)
    assert r.w.rents == 1 and len(r.job()["rentals"]) == 1


@pytest.mark.parametrize("name", STOPS)
def test_stopped_and_resumed(ran, name):
    r = ran[name].result()
    assert r.codes[0] == 3, r.why()
    assert r.stopped["machines"] == 0, "a Stop with `delete` leaves no machine once every caption is here"
    if r.stopped["job"]:
        assert r.stopped["job"]["state"] == "ended"
    # a second machine captions only what is left; a caption that was finished there when the Stop came is not lost
    assert r.codes[1] == 0, r.why()
    assert all(r.w.asked[p] == 1 for p in ("0001", "0003", "0004")) and r.w.asked["0002"] in (1, 2)
    assert r.w.rents == (2 if name in ("stop-at-the-rent", "stop-while-it-starts", "stop-at-the-upload", "stop-in-round-1") else 1)
    assert not r.w.machines and r.folders() == []
    if name == "stop-in-round-1":
        assert r.stopped["folders"], "a Resume needs the captions of the first machine"


def test_stop_that_keeps_the_machine(ran):
    """`then: stop`: the machine stays, stopped. The captions are here all the same, so the Resume rents another one only for
    the rest, and the first stays the user's to delete."""
    r = ran["stop-and-keep"].result()
    assert r.codes == [3, 0], r.why()
    assert r.stopped["machines"] == 1 and r.stopped["running"] == 0
    assert [x["state"] for x in r.job()["rentals"]] == ["stopped", "stopped"]
    assert all(r.w.asked[p] == 1 for p in ("0001", "0003", "0004"))
    assert len(r.folders()) == 2  # (for rental-end, which may still delete them)


def s_late_shell(tmp):
    """The Stop comes right after the second round was unpacked, and the shell for it begins only after the proof."""
    r = make(tmp)
    r.w.setup_machine = lambda m: setattr(m, "slow_shell", True)
    r.go(("stop", "unpack r2", 1, "after"))
    return r


def test_a_shell_that_begins_late(ran):
    r = ran["late-shell"].result()
    m = r.w.one()
    assert r.codes == [3] and not r.w.machines and m.commands[-1] == "proof", r.why()
    assert m.after_halt == 0 and m.late is None and r.w.asked["0002"] == 1, "no caption is made after the proof"
    assert m.files["setup.sh"].startswith(cw.jr.UNLESS_CLOSED.encode() + b"W=")


def s_killed_in_the_stop(tmp):
    r = make(tmp)
    r.go(("stop", "first_caption", 2, "after"), ("kill", "halt", 1, "after"))
    r.go()  # STOP is still there: the command only ends what runs
    r.left = len(r.w.machines)
    return r


def test_killed_in_the_stop(ran):
    r = ran["killed-in-the-stop"].result()
    assert r.codes == [9, 3], r.why()
    assert r.left == 0 and r.rental()["state"] == "deleted" and len(r.folders()) == 1


def s_stop_not_confirmed(tmp):
    r = make(tmp)
    r.w.no_delete = r.w.no_stop = True
    r.go(("stop", "first_caption", 2, "after"))
    r.took = r.w.t - json.loads((r.out / ".work" / "stop.json").read_text(encoding="utf-8"))["at"]
    r.first = r.error(), r.message(), r.rental()["state"], r.job()["state"]
    r.w.no_stop = False
    r.go()  # STOP again: the delete had its time, so now it is stopped
    return r


def test_stop_that_is_not_confirmed(ran):
    r = ran["stop-not-confirmed"].result()
    assert r.codes == [2, 3], r.why()
    code, message, state, job = r.first
    assert code == "rental-left" and "may still be running" in message and state == "running" and job == "started"
    assert r.took < 1750, "the runner waits 30 minutes for a Stop"
    assert r.rental()["state"] == "stopped" and r.w.one().actual == "stopped"


def s_runner_gone(tmp, restart=True):
    r = make(tmp)
    r.cfg["at"] = [("hold", "first_caption", 2, "after")]
    p = r.start()
    assert r.until(lambda: len(r.events("item")) == 2 or p.poll() is not None)
    p.stdin.close()  # the runner is gone
    p.stdin = None
    time.sleep(0.4)
    Path(r.cfg["go"]).touch()
    r.codes.append(r.wait(p))
    r.then = r.job()["state"], r.rental()["state"], len(r.w.running())
    m = r.w.one()
    for _ in range(400):  # nobody asks it any more: it finishes, then stops itself
        r.w.wait(10)
        if m.actual == "stopped":
            break
    r.idle = r.w.t - m.contact
    if restart:
        m.restart()  # the user starts it again, and resumes the workflow
    r.go()
    return r


def s_runner_gone_and_not_started_again(tmp):
    return s_runner_gone(tmp, restart=False)


def test_the_runner_is_gone_and_the_machine_stays_stopped(ran):
    """What it made alone is only there. The Resume leaves it stopped, says so, and rents one other machine for the rest."""
    r = ran["runner-gone-stopped"].result()
    assert r.codes == [3, 0], r.why()
    assert r.w.rents == 2 and [x["state"] for x in r.job()["rentals"]] == ["stopped", "deleted"]
    assert len(r.w.machines) == 1 and next(iter(r.w.machines.values())).actual == "stopped"
    assert "stopped, not deleted" in r.notes() and "per day" in r.notes()
    # the two that were here are not asked again
    assert r.w.asked["0001"] == 1 and r.w.asked["0003"] == r.w.asked["0004"] == 2
    assert len(r.folders()) == 1, "for the machine that is still there"


def test_the_runner_is_gone(ran):
    r = ran["runner-gone"].result()
    assert r.codes[0] == 3 and r.then == ("started", "running", 1), "the job is let go, not ended"
    assert cw.vast.IDLE_MINUTES * 60 <= r.idle < cw.vast.IDLE_MINUTES * 60 + 120
    assert r.codes[1] == 0, r.why()
    assert r.w.rents == 1 and all(r.w.asked[p] == 1 for p in ("0001", "0003", "0004"))
