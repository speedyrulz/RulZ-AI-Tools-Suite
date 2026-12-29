"""This PC's drive is full while a machine is rented (docs/workflow-steps.md in the suite repository, "On a rented machine"):
whatever cannot be written, the machine is told to stop, and it is deleted only when every caption was proven to be here.
The machines are pretend ones; `full` names the files that get no room (caption_vast/sitecustomize.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).with_name("caption_vast")))
import caption_kit as ck  # noqa: E402
import test_jobs as tj  # noqa: E402

pytestmark = tj.win_only
# what gets no room: the small files of the rental's folder, the captions as they come, job.json
FULL = {"folder": ["folder"], "journal": ["journal"], "job": ["job"], "all": ["folder", "journal", "job", "step"]}


def make(tmp, **kw):
    r = ck.Rented(tmp, 4, **kw)
    r.w.when = [("halt", 1, lambda m: m.queue and m.work())]  # one more caption right before its work is ended
    return r


def after(r):
    """What is true when the command has ended."""
    m = r.w.one()
    return {"told": [what for what, _ in r.w.told], "actual": m.actual, "there": m.id in r.w.machines, "error": r.events("error")[-1:],
            "job": r.job() if (r.out / "job.json").exists() else None, "lines": [e["state"] for e in r.events("rental")],
            "notes": r.notes()}


def s_error(full):
    def scenario(tmp):
        r = make(tmp)
        r.cfg["full"] = FULL[full]
        r.w.setup_machine = lambda m: setattr(m, "dead_after", None if r.w.told else 2)
        r.go(("full", "first_caption", 1, "after"))
        r.first = after(r)
        r.w.when = []
        r.go()  # there is room again
        return r
    return scenario


def s_stop(full):
    def scenario(tmp):
        r = make(tmp)
        r.cfg["full"] = FULL[full]
        r.go(("full", "first_caption", 1, "after"), ("stop", "first_caption", 1, "after"))
        r.first = after(r)
        r.w.when = []
        (r.out / "STOP").unlink()
        r.go()
        return r
    return scenario


def s_resumed(tmp):
    """The drive is full already when the step is resumed and its machine still works."""
    r = make(tmp)
    r.go(("kill", "first_caption", 1, "after"))
    r.cfg.update(full=FULL["all"], full_at_once=True)
    r.go()
    r.first = after(r)
    return r


def s_end(full, *at):
    def scenario(tmp):
        r = make(tmp)
        r.go(("kill", "first_caption", 1, "after"))
        r.end = ck.End(r, "delete", "end-1")
        # (without "step": the shared part writes the head of items.jsonl before this step's own code runs. When even that has
        # no room, the command ends there with "The drive is full." and has asked vast.ai nothing.)
        r.end.cfg.update(full=[k for k in FULL[full] if k != "step"], full_at_once=True)
        r.end.go(*at)
        r.first = after(r.end)
        r.w.when = []
        r.end2 = ck.End(r, "delete", "end-2")
        r.end2.go()
        return r
    return scenario


def s_rent(full, lose=None):
    """The drive is full when vast.ai's answer to the rent comes."""
    def scenario(tmp):
        r = make(tmp)
        r.w.lose = lose
        r.cfg["full"] = FULL[full]
        r.go(("full", "rent", 1, "after"))
        r.first = after(r)
        r.go()
        return r
    return scenario


SCENARIOS = {**{f"error-{k}": s_error(k) for k in FULL}, **{f"stop-{k}": s_stop(k) for k in FULL},
             **{f"end-{k}": s_end(k) for k in FULL}, "resumed": s_resumed, "end-stopped": s_end("all", ("stop", "list", 1, "after")),
             "rent-job": s_rent("job"), "rent-all": s_rent("all"), "rent-found": s_rent("job", "rented")}


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return ck.side_by_side(SCENARIOS, tmp_path_factory)


def ended_well_enough(first, full):
    """The machine costs no card any more, and what the command said of it is what job.json has."""
    if full == "job":  # everything else could be written, so every caption was proven to be here
        assert first["told"] == ["delete"] and not first["there"], first
    else:
        assert first["told"] == ["stop"] and first["there"] and first["actual"] == "stopped", first
        assert "results-1.jsonl" in first["notes"] and "stopped, not deleted" in first["notes"], first
    if full in ("job", "all"):
        [e] = first["error"]
        assert e["code"] == "rental-left" and e["retry"] is True and "could not write that down" in e["message"], first
        assert ("was deleted" if full == "job" else "is stopped") in e["message"]
        assert not {"stopped", "deleted"} & set(first["lines"]), "never a word about the machine that job.json does not have"


@pytest.mark.parametrize("full", FULL)
def test_the_step_fails(ran, full):
    r = ran["error-" + full].result()
    assert r.codes[0] == 2, r.why()
    ended_well_enough(r.first, full)
    if full in ("folder", "journal"):
        assert r.first["error"][0]["code"] == "failed" and r.first["job"]["state"] == "ended", r.first
        assert r.first["job"]["rentals"][0]["state"] == "stopped" == r.first["lines"][-1]
    else:
        assert r.first["job"]["rentals"][0]["state"] == "running" and r.first["job"]["state"] == "started"
    assert r.codes[1] == 0 and r.w.rents == 2 and r.w.asked["0001"] == 1, r.why()


@pytest.mark.parametrize("full", FULL)
def test_the_step_is_stopped(ran, full):
    r = ran["stop-" + full].result()
    ended_well_enough(r.first, full)
    # exit 3 only when job.json says so too
    assert r.codes[0] == (3 if full in ("folder", "journal") else 2), r.why()
    assert r.codes[1] == 0 and r.w.rents == 2 and r.w.asked["0001"] == 1, r.why()


@pytest.mark.parametrize("full", FULL)
def test_rental_end(ran, full):
    r = ran["end-" + full].result()
    ended_well_enough(r.first, full)
    assert r.end.codes == [0 if full in ("folder", "journal") else 2], r.end.why()
    if full in ("job", "all"):
        assert r.first["job"] is None and r.first["lines"] == []
    assert r.end2.codes == [0], r.end2.why()
    assert r.end2.result()["summary"]["rentals"][0]["state"] == ("deleted" if full == "job" else "stopped")


def test_rental_end_is_stopped(ran):
    r = ran["end-stopped"].result()
    assert r.end.codes == [2] and r.first["error"][0]["code"] == "rental-left" and r.first["told"] == ["stop"], r.end.why()
    assert r.first["actual"] == "stopped" and r.first["lines"] == []


def test_the_step_is_resumed(ran):
    r = ran["resumed"].result()
    assert r.codes == [9, 2] and r.first["error"][0]["code"] == "rental-left" and r.first["told"] == ["stop"], r.why()
    assert r.first["actual"] == "stopped"


@pytest.mark.parametrize("name", ["rent-job", "rent-all", "rent-found"])
def test_the_number_of_a_new_machine_cannot_be_written(ran, name):
    """It is known only then and there, and nothing was sent to it: it is deleted."""
    r = ran[name].result()
    first = r.first
    assert r.codes[0] == 2 and set(first["told"]) == {"delete"} and not first["there"], r.why()
    assert {n for _, n in r.w.told[:1]} == {556} and not any(n.startswith("put") for n in r.w.names if r.w.rents == 1)
    [e] = first["error"]
    assert e["code"] == "rental-left" and e["retry"] is True and "556 was deleted" in e["message"]
    assert first["lines"] == ["asked"] and first["job"]["rentals"][0]["instance"] is None
    if name == "rent-all":  # (nothing here says that it is gone: only the user can close that rent)
        assert r.codes[1] == 2 and r.error() == "rental-unclear" and r.w.rents == 1, r.why()
    else:  # the folder of the rental has it
        assert r.codes[1] == 0 and r.w.rents == 2, r.why()
