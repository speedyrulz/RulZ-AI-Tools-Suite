"""`train`, `lora-test` and `rental-end` on a rented vast.ai machine (rulztrainer/jobs_rent, jobs_vast, jobs_vast_test,
jobs_end; docs/workflow-steps.md in the suite repository, "On a rented machine"). The command runs as a real program with
its real Market, SendManager and Fleet over a pretend vast.ai (tests/trainer_jobs/vast_world.py). It is ended by force at
every point that matters and started again. What must never happen: a second rent for one key, a machine that runs with
nobody knowing, a result or a file that is lost. The scenarios run side by side when the module's tests start."""
import base64
import contextlib
import io
import json
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "trainer_jobs"))
import kit  # noqa: E402
import vast_world  # noqa: E402
from kit import rj  # noqa: E402

from rulztrainer import jobs_vast as jv  # noqa: E402

pytestmark = pytest.mark.skipif(not kit.WIN, reason="the job command runs on Windows only")
SCENARIOS = {}
SAVES = ["step-000002", "step-000004", "step-000006", "final"]
KILLED = 9


def scenario(fn):
    def with_world(h):
        h.w = vast_world.World(h.root)
        try:
            fn(h)
            h.w.checks()
        finally:
            h.w.close()
    SCENARIOS[fn.__name__] = with_world
    return fn


def rent(then="delete", **kw):
    return {"place": "vast", "rental": {"gpus": ["RTX 5090"], "pricePerHour": 1.0, "hours": 8, "diskGb": 200, "mostTraffic": 5,
                                        "lookHours": 0, "mostCost": 20, "then": then, **kw}}


TIME = 600  # seconds a command may take: only for one that hangs (some need 45 alone, and a full CI machine passed 300)


def train(h, req, test=None, out=None, timeout=TIME, verb="run"):
    return h.run(verb, "train", req, test={"vast": h.w.config, **(test or {})}, timeout=timeout, out=out)


def job_of(folder) -> dict:
    return json.loads((folder / "job.json").read_text(encoding="utf-8"))


def error(got, code, retry=None):
    assert got[0] == 2, got
    last = got[1][-1]
    assert last["event"] == "error" and last["code"] == code, got
    if retry is not None:
        assert last.get("retry", False) is retry, last
    return last["message"]


def done(h, got, state, ids=SAVES, rents=1):
    """The step ended with its whole result, after one rent, and the machine is where the approval wants it."""
    assert got[0] == 0, got
    r = h.result()
    assert [i["id"] for i in r["items"]] == ids, r
    job = h.job()
    assert job["state"] == "ended"
    assert h.w.puts == h.w.rents == rents, (h.w.puts, h.w.rents)
    rental = job["rentals"][-1]
    assert rental["state"] == state, job
    rentals = [e for e in got[1] if e["event"] == "rental"]
    assert not rentals or rentals[-1]["state"] == state
    if state == "running":
        assert rental["held"] is True and h.w.running() == [rental["instance"]]
    else:
        assert not rental.get("held") and h.w.running() == []
        assert (rental["instance"] in h.w.vast.instances) == (state == "stopped")
    return r


def notes(got) -> str:
    return "\n".join(e["message"] for e in got[1] if e["event"] == "note")


# ---- train: the check


@scenario
def check_says_what_leaves(h):
    source = h.check_step()
    got = train(h, h.train_request(where=rent(), source=source), verb="check")
    assert got[0] == 0 and got[1][-2]["problems"] == [], got
    assert "4 pictures and 4 captions" in notes(got) and "come back to this PC" in notes(got)
    assert got[1][-2]["needs"]["vramMb"] == 0 and got[1][-2]["needs"]["diskMb"] > 0
    got = train(h, h.train_request(where=rent("hold"), source="later"), verb="check")
    assert got[0] == 0 and got[1][-2]["problems"] == [] and "is known once the step before is done" in notes(got), got
    model = h.root / "my-model.safetensors"
    model.write_bytes(b"x" * 1000)
    value = {"steps": 6, "save_every": 2, "transformer_file": str(model)}
    got = train(h, h.train_request(value=value, where=rent(), source=source), verb="check")
    assert got[1][-2]["problems"] == [] and "my-model.safetensors" in notes(got), got
    assert str(h.root) not in notes(got)
    assert not h.w.puts and not h.w.vast.of("PUT", ".")
    assert list(h.w.home.iterdir()) == [], "a check writes nothing into the app's folder"


@scenario
def check_refuses(h):
    source = h.check_step()

    def codes(value=None, test=None, **kw):
        got = train(h, h.train_request(value=value, where=rent(**kw), source=source), test, verb="check")
        assert got[0] == 0, got
        return [p["code"] for p in got[1][-2]["problems"]]
    gone = {"steps": 6, "save_every": 2, "transformer_file": str(h.root / "gone.safetensors")}
    assert codes(gone) == ["missing"]
    assert codes(diskGb=20) == ["over-limit"]
    assert codes(test={"vast_key": ""}) == ["missing"] and "no vast.ai key" in (h.root / f"stdout{h.n - 1}.txt").read_text("utf-8")
    assert codes(test={"vast_key": "wrong"}) == ["missing"]
    assert codes({"steps": 6, "race": True}) == ["bad-request"]


# ---- train: to the end


@scenario
def train_then_delete(h):
    got = train(h, h.train_request(where=rent("delete")))
    done(h, got, "deleted")
    states = [e["state"] for e in got[1] if e["event"] == "rental"]
    assert states == ["asked", "starting", "running", "deleted"]
    assert any(e.get("total") == 6 for e in got[1] if e["event"] == "progress")
    cfg = (h.out / "config.yaml").read_text(encoding="utf-8")
    assert str(h.out / "dataset") in cfg and "mira_v1" in cfg  # (this PC's folders, for a test on this PC)
    sent = [p for m in h.w.machines.values() for p in m.uploads]
    assert sum(p.endswith(".png") for p in sent) == 4 and sum(p.endswith(".txt") for p in sent) == 4, sent


@scenario
def train_then_stop(h):
    done(h, train(h, h.train_request(where=rent("stop"))), "stopped")
    assert h.w.deletes() == 0


@scenario
def train_then_hold(h):
    req = h.train_request(where=rent("hold"))
    got = train(h, req)
    done(h, got, "running")
    assert got[1][-1]["event"] == "done"
    done(h, train(h, req), "running")  # (a finished step: the same answer)


# ---- train: ended by force, then started again


def killed(point, then, state, code=0):
    def fn(h):
        req = h.train_request(where=rent(then))
        got = train(h, req, {"kill_at": point})
        assert got[0] == KILLED, got
        got = train(h, req)
        if code:
            error(got, code)
            assert h.w.puts == 0 and h.job()["state"] != "ended"
            error(train(h, req), code)  # and again: still no rent
            assert h.w.puts == 0
        else:
            done(h, got, state)
    fn.__name__ = f"killed_{point.replace('-', '_')}_{then}"
    scenario(fn)


killed("rental-asked", "delete", "deleted", "rental-unclear")  # (nobody knows that the rent was not sent)
killed("before-rent", "delete", "deleted", "rental-unclear")
for _point in ("after-rent", "rental-starting", "send", "rental-running", "train", "fetch", "before-delete", "after-delete",
               "rental-deleted", "ended"):
    killed(_point, "delete", "deleted")
for _point in ("after-rent", "train", "fetch", "held", "ended"):
    killed(_point, "hold", "running")
for _point in ("fetch", "rental-stopped"):
    killed(_point, "stop", "stopped")


@scenario
def killed_before_the_rental_was_written(h):
    """The key is there and no rental: the rent goes out only after job.json, so it was not sent, and a new key rents."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "ask"})[0] == KILLED
    old = h.job()["key"]
    done(h, train(h, req), "deleted")
    assert h.job()["key"] != old


@scenario
def killed_again_and_again(h):
    req = h.train_request(where=rent())
    for n in (3, 5, 4, 6, 3, 5):
        got = train(h, req, {"kill_after": n})
        if got[0] == 0:
            break
        assert got[0] == KILLED, got
    done(h, train(h, req) if got[0] else got, "deleted")


@scenario
def stdin_closed_then_followed(h):
    req = h.train_request(where=rent())
    p, n = h.start("run", "train", req, test={"vast": h.w.config, "hold_at": "train"})
    kit.until(lambda: h.seen(n, "rental", state="asked"), 90)
    p.stdin.close()
    got = h.end(p, n, timeout=TIME)
    assert got[0] == 3, got
    assert h.job()["state"] != "ended" and len(h.w.running()) == 1
    done(h, train(h, req), "deleted")


# ---- train: Stop


def stopped(h, got):
    assert got[0] == 3, got
    assert h.w.running() == [] and h.job()["state"] == "ended", h.job()
    assert h.job()["rentals"][-1]["state"] in ("stopped", "deleted", "none")


@scenario
def stop_then_go_on(h):
    """Stop: the run saves and ends, its files come here, the machine is deleted as approved. Resume is a new job with a
    new key that goes on from the saved state, and the first machine's saves belong to the result."""
    req = h.train_request(where=rent())
    got = train(h, req, {"stop_at": "train"})
    stopped(h, got)
    assert h.job()["rentals"][-1]["state"] == "deleted" and h.w.deletes() == 1
    first = h.job()["key"]
    (h.out / "STOP").unlink()
    got = train(h, req)
    r = done(h, got, "deleted", rents=2, ids=[i["id"] for i in h.result()["items"]] if (h.out / "result.json").exists() else SAVES)
    assert h.job()["key"] != first and "goes on from step" in notes(got)
    ids = [i["id"] for i in r["items"]]
    assert ids[0] == "step-000002" and ids[-2:] == ["step-000006", "final"], ids
    assert (h.out / r["items"][0]["file"]).read_bytes() == b"lora 2 of 555"
    assert (h.out / r["items"][-1]["file"]).read_bytes() == b"lora end of 556"


@scenario
def stop_before_the_machine_runs(h):
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "after-rent"})[0] == KILLED
    (h.out / "STOP").touch()
    stopped(h, train(h, req))
    assert h.w.puts == 1


@scenario
def stop_and_vast_does_not_answer(h):
    """A Stop that vast.ai does not confirm is no exit 3: the machine may still run."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    h.w.no_stop = h.w.no_delete = True
    (h.out / "STOP").touch()
    error(train(h, req), "rental-left")
    assert h.job()["state"] != "ended"
    h.w.no_stop = h.w.no_delete = False
    stopped(h, train(h, req))


# ---- train: the approval


@scenario
def no_machine_fits(h):
    req = h.train_request(where=rent())
    h.w.vast.offers = [h.w.offer(100, dph_total=3.0, dph_base=2.9)]
    error(train(h, req), "no-offer", True)
    h.w.vast.offers = []
    error(train(h, req), "no-offer", True)
    h.w.vast.offers = [h.w.offer(100)]
    error(train(h, h.train_request(where=rent(mostCost=1), source=h.root / "check"), out=h.root / "out2"), "no-offer", True)
    assert h.w.puts == 0


@scenario
def looks_until_a_machine_is_there(h):
    h.w.vast.offers = []
    h.w.offers_at = (h.w.clock.t + 1800, [h.w.offer(100)])
    got = train(h, h.train_request(where=rent(lookHours=1)))
    done(h, got, "deleted")
    waiting = [e for e in got[1] if e["event"] == "note" and e["level"] == "waiting"]
    assert len(waiting) == 1, waiting


@scenario
def refused_rents_take_a_new_key(h):
    h.w.refuse_rents = 2
    got = train(h, h.train_request(where=rent(lookHours=1)))
    assert got[0] == 0, got
    assert h.w.puts == 3 and h.w.rents == 1
    keys = {e["key"]: e["state"] for e in got[1] if e["event"] == "rental"}
    assert sorted(keys.values()) == ["deleted", "none", "none"]


@scenario
def refused_rents_until_the_time_is_over(h):
    h.w.refuse_rents = 99
    error(train(h, h.train_request(where=rent())), "no-offer", True)
    assert h.w.puts == 1 and h.w.rents == 0 and h.job()["state"] == "ended" and h.job()["rentals"][-1]["state"] == "none"


@scenario
def lost_answer_and_rented(h):
    h.w.lose_answer = "rented"
    done(h, train(h, h.train_request(where=rent())), "deleted")


@scenario
def lost_answer_and_not_rented(h):
    h.w.lose_answer = "not"
    req = h.train_request(where=rent())
    error(train(h, req), "rental-unclear")
    assert h.job()["state"] != "ended" and h.job()["rentals"][-1]["state"] == "unclear"
    error(train(h, req), "rental-unclear")
    assert h.w.puts == 1


@scenario
def hours_over(h):
    """The approved hours end the training; what it saved is the result."""
    h.w.slow_from, h.w.cap, h.w.pace = 4, 150, 90
    got = train(h, h.train_request(where=rent("delete", hours=2)))
    done(h, got, "deleted", ids=["step-000002", "step-000004", "final"])
    assert "approved hours" in notes(got)
    rental = h.job()["rentals"][-1]
    assert h.w.clock.t * 1000 < rental["timerEndsAt"], "before the machine's own timer"


# ---- train: what goes wrong


@scenario
def the_run_fails(h):
    h.w.break_run = "CUDA out of memory"
    got = train(h, h.train_request(where=rent("hold")))
    assert got[0] == 2 and got[1][-1]["code"] == "failed", got
    assert h.w.running() == [] and h.job()["state"] == "ended" and h.job()["rentals"][-1]["state"] == "stopped"


@scenario
def a_file_that_cannot_be_fetched(h):
    """A file that is only on the machine: it is stopped and not deleted, the saves are kept, files-missing says which."""
    h.w.odd_file = "never"
    req = h.train_request(where=rent("delete"))
    message = error(train(h, req), "files-missing")
    assert "extra.bin" in message and "stopped, not deleted" in message
    assert h.w.deletes() == 0 and h.w.running() == [] and h.job()["rentals"][-1]["state"] == "stopped"
    got = train(h, req)  # Resume: nothing is rented again
    assert h.w.puts == 1
    done(h, got, "stopped")


@scenario
def an_older_trainer_runs_the_sends(h):
    held = h.w.old_holder()
    req = h.train_request(where=rent())
    error(train(h, req), "busy", True)
    assert h.w.puts == 0
    held.close()
    done(h, train(h, req), "deleted")


@scenario
def stop_under_an_older_trainer(h):
    """Then the command stops its own machine through vast.ai itself, and deletes nothing."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    with contextlib.closing(h.w.old_holder()):
        (h.out / "STOP").touch()
        stopped(h, train(h, req))
    assert h.w.deletes() == 0


@scenario
def stop_under_a_trainer_that_hangs(h):
    """A program of this version holds the sends and does nothing: the command stops its own machine after a while."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    with contextlib.closing(h.w.idle_holder()):
        (h.out / "STOP").touch()
        stopped(h, train(h, req))
    assert h.w.deletes() == 0


@scenario
def two_trainings_at_once(h):
    """The first command runs the sends for both; the second only watches, and goes on alone when the first has ended."""
    source = h.check_step()
    first = h.train_request(where=rent("stop"), source=source).rename(h.root / "first.json")
    second = h.train_request(value={"steps": 14, "save_every": 2}, name="other", where=rent("delete"), source=source)
    h.w.vast.offers = [h.w.offer(100), h.w.offer(101, machine_id=8)]
    a, n = h.start("run", "train", first, test={"vast": h.w.config})
    kit.until(lambda: h.seen(n, "rental", state="starting"), 90)
    h.w.vast.offers = [h.w.offer(101, machine_id=8)]
    got = train(h, second, out=h.root / "out2")
    assert got[0] == 0, got[1][-5:].__repr__() + got[2][-1500:]  # (a string: pytest cuts a tuple short, and CI once hid the error)
    assert h.end(a, n, timeout=TIME)[0] == 0
    assert h.w.puts == h.w.rents == 2 and h.w.running() == [] and h.w.deletes() == 1
    ids = [i["id"] for i in json.loads((h.root / "out2" / "result.json").read_text(encoding="utf-8"))["items"]]
    assert ids[-2:] == ["step-000014", "final"] and [i["id"] for i in h.result()["items"]] == SAVES


@scenario
def the_pc_was_off(h):
    """The command was killed and nothing followed: the run ended, and the machine's own timer stopped it. Resume says what
    is only there, rents nothing under the old key and forgets no machine."""
    req = h.train_request(where=rent("delete"))
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    h.w.tick(9 * 3600)
    assert h.w.running() == []
    got = train(h, req)
    assert "only on the stopped machine" in error(got, "files-missing", False)
    assert h.w.puts == 1 and h.w.deletes() == 0
    assert h.job()["state"] == "ended" and h.job()["rentals"][-1]["state"] == "stopped", (got, h.job())


# ---- lora-test on the held machine


def held(h, trigger="mira_v1"):
    got = train(h, h.train_request(where=rent("hold")))
    done(h, got, "running")
    return h.job()["key"]


def lora_request(h, use, then="delete", refs=True, where=None):
    folder = h.root / "refs"
    if not folder.exists():
        folder.mkdir()
        (folder / "Müller am See.png").write_bytes(kit.picture(32))
    value = {"prompts": [{"text": "a photo of {trigger}", "kind": "face"}], "seeds": [1, 2]}
    return h.request("lora-test", "later" if use == "later" else h.out,
                     {"prompts": {"name": "Character", "value": value}, "strengths": [0.5, 1],
                      "references": [str(folder)] if refs else [], "trigger": "mira_v1"},
                     where=where or {"place": "vast", "rental": {"use": use, "then": then}})


def lora(h, req, test=None, verb="run", timeout=TIME):
    return h.run(verb, "lora-test", req, test={"vast": h.w.config, **(test or {})}, timeout=timeout, out=h.root / "test")


def lora_done(h, got, state, starts=1):
    assert got[0] == 0, got
    r = json.loads((h.root / "test" / "result.json").read_text(encoding="utf-8"))
    assert rj.result_ok(r), r
    assert len(r["items"]) == 2 * (4 * 2 + 1), r
    assert all((h.root / "test" / i["file"]).read_bytes() == vast_world.PNG for i in r["items"])
    job = job_of(h.root / "test")
    assert job["state"] == "ended" and len(job["rentals"]) == 1
    rental = job["rentals"][0]
    assert rental["state"] == state and "held" not in rental and rental["key"] == h.job()["key"], job
    assert h.w.running() == [] and h.w.puts == 1 and h.w.painted == 18, (h.w.painted, h.w.puts)
    return r


@scenario
def lora_check(h):
    req = lora_request(h, "later")
    got = lora(h, req, verb="check")
    assert got[0] == 0 and got[1][-2]["problems"] == [], got
    assert "1 reference photo" in notes(got) and str(h.root) not in notes(got)
    got = lora(h, lora_request(h, "later", where=rent("delete")), verb="check")
    assert got[1][-1]["event"] == "error" or got[1][-2]["problems"], got  # (none is rented for a test)


@scenario
def lora_test_then_delete(h):
    use = held(h)
    got = lora(h, lora_request(h, use))
    r = lora_done(h, got, "deleted")
    lora_done(h, lora(h, lora_request(h, use)), "deleted")  # (killed after result.json, before the last line)
    assert r["summary"]["best"]["strength"] == 1.0
    m = h.w.machines[555]
    photos = [p for p in m.uploads if "_workflow_" in p]
    assert len(photos) == 1 and photos[0].endswith("/ref_001.png") and photos[0].isascii(), photos
    assert m.alive_calls >= 1
    spec = next(iter(m.there.values()))["spec"]
    assert str(h.root) not in json.dumps(spec) and "datasets/_workflow_" in spec["scoring"]["face_refs"][0]


@scenario
def lora_test_then_stop_without_photos(h):
    use = held(h)
    r = lora_done(h, lora(h, lora_request(h, use, "stop", refs=False)), "stopped")
    assert r["summary"]["best"] is None and h.w.deletes() == 0


def lora_killed(point):
    def fn(h):
        req = lora_request(h, held(h))
        got = lora(h, req, {"kill_at": point})
        assert got[0] == KILLED, got
        lora_done(h, lora(h, req), "deleted")
        assert all(t["starts"] == 1 for t in h.w.machines[555].there.values()) and len(h.w.machines[555].there) == 1
    fn.__name__ = f"lora_killed_{point.replace('-', '_')}"
    scenario(fn)


for _point in ("rental-running", "send", "before-test", "after-test", "test", "fetch", "before-delete", "after-delete",
               "rental-deleted", "ended"):
    lora_killed(_point)


@scenario
def lora_start_unanswered(h):
    """The start of the test is refused once, and then its answer is lost: it runs once."""
    use = held(h)
    h.w.busy_start = h.w.lose_start = 1
    lora_done(h, lora(h, lora_request(h, use)), "deleted")
    assert [t["starts"] for t in h.w.machines[555].there.values()] == [1]


def lora_stopped(h, got, state):
    assert got[0] == 3, got
    job = job_of(h.root / "test")
    assert job["state"] == "ended" and job["rentals"][0]["state"] == state and h.w.running() == [], job
    assert (555 in h.w.vast.instances) == (state == "stopped")


@scenario
def lora_stop(h):
    req = lora_request(h, held(h))
    lora_stopped(h, lora(h, req, {"stop_at": "test"}), "deleted")
    assert h.w.deletes() == 1 and not h.w.vast.of("PUT", "instances")
    assert list((h.root / "vast").rglob("*_seed1.png")), "the finished pictures came here"
    (h.root / "test" / "STOP").unlink()
    error(lora(h, req), "job-lost")
    assert h.w.puts == 1


@scenario
def lora_stdin_closed(h):
    req = lora_request(h, held(h))
    p, n = h.start("run", "lora-test", req, test={"vast": h.w.config, "hold_at": "test"}, out=h.root / "test")
    kit.until(lambda: h.seen(n, "rental"), 90)
    p.stdin.close()
    got = h.end(p, n, timeout=TIME)
    assert got[0] == 3 and len(h.w.running()) == 1, got
    lora_done(h, lora(h, req), "deleted")


@scenario
def lora_does_not_fit(h):
    use = held(h)
    left = h.job()["rentals"][-1]["timerEndsAt"] / 1000 - 1800 - h.w.clock.t
    h.w.tick(left - 200)
    assert h.w.running() == [555]
    error(lora(h, lora_request(h, use)), "over-limit")
    assert not h.w.machines[555].there and not (h.root / "test" / "job.json").exists()


@scenario
def lora_hours_over(h):
    use = held(h)
    h.w.slow_test, h.w.pace = True, 300
    error(lora(h, lora_request(h, use, "stop"), timeout=TIME), "over-limit")
    job = job_of(h.root / "test")
    assert job["state"] == "ended" and job["rentals"][0]["state"] == "stopped" and h.w.running() == []
    assert h.w.clock.t * 1000 < job["rentals"][0]["timerEndsAt"]


@scenario
def lora_fails(h):
    use = held(h)
    h.w.break_test = True
    error(lora(h, lora_request(h, use)), "failed", True)
    assert h.w.running() == [] and job_of(h.root / "test")["state"] == "ended"


@scenario
def lora_machine_gone(h):
    use = held(h)
    h.w.vast.instances.clear()
    error(lora(h, lora_request(h, use)), "job-lost")
    assert not h.w.running()


# ---- rental-end


def end(h, keys, then, n=1, test=None, steps=None, timeout=TIME):
    folder = h.root / "ends" / str(n)
    folder.parent.mkdir(exist_ok=True)
    settings = {"rentals": [{"key": k, "steps": [str(h.out)] if steps is None else steps} for k in keys], "then": then}
    req = h.request("rental-end", None, settings, name=f"ends/{n}.json")
    return h.run("run", "rental-end", req, test={"vast": h.w.config, **(test or {})}, timeout=timeout, out=folder)


def settled(h, got, state, n=1, missing=()):
    assert got[0] == 0, got
    r = json.loads((h.root / "ends" / str(n) / "result.json").read_text(encoding="utf-8"))
    assert rj.result_ok(r) and r["items"] == [], r
    assert [x["state"] for x in r["summary"]["rentals"]] == [state], r
    names = r["summary"]["rentals"][0]["missing"]
    assert len(names) == len(missing) and all(any(m in x for x in names) for m in missing), names
    job = job_of(h.root / "ends" / str(n))
    assert job["state"] == "ended" and [x["state"] for x in job["rentals"]] == [state]
    assert h.w.running() == [] and h.w.puts <= 1
    return r


@scenario
def end_check(h):
    folder = h.root / "ends"
    folder.mkdir()
    req = h.request("rental-end", None, {"rentals": [{"key": "rulz-flow-0123456789abcdef", "steps": [str(h.out)]}], "then": "stop"},
                    name="ends/1.json")
    got = h.run("check", "rental-end", req, test={"vast": h.w.config})
    assert got[0] == 0 and got[1][-2]["problems"] == [], got


@scenario
def end_several(h):
    source = h.check_step()
    keys = []
    for n in (1, 2):
        out = h.root / f"out{n}"
        got = train(h, h.train_request(name=f"run{n}", where=rent("hold"), source=source), out=out)
        assert got[0] == 0, got
        keys.append(job_of(out)["key"])
    assert len(h.w.running()) == 2
    got = end(h, keys, "delete", steps=[str(h.root / "out1"), str(h.root / "out2")])
    assert got[0] == 0 and h.w.running() == [] and not h.w.vast.instances, got
    first = [e for e in got[1] if e["event"] == "rental"][:2]
    assert {e["key"] for e in first} == set(keys) and {e["state"] for e in first} == {"running"}


@scenario
def end_held(h):
    use = held(h)
    got = end(h, [use], "delete")
    settled(h, got, "deleted")
    assert [e["state"] for e in got[1] if e["event"] == "rental"] == ["running", "deleted"]
    settled(h, end(h, [use], "delete", 2), "deleted", 2)  # again, in a new folder
    settled(h, end(h, [use], "stop", 3, steps=[str(h.root / "nothing")]), "deleted", 3)
    assert h.w.deletes() == 1


@scenario
def end_stop_then_delete(h):
    use = held(h)
    settled(h, end(h, [use], "stop"), "stopped")
    assert h.w.deletes() == 0
    settled(h, end(h, [use], "stop", 2), "stopped", 2)
    got = end(h, [use], "delete", 3)  # (a machine at rest cannot be asked for its files: it stays)
    settled(h, got, "stopped", 3)
    assert "cannot be compared" in notes(got) and h.w.deletes() == 0
    settled(h, end(h, [use], "delete-anyway", 4), "deleted", 4)


@scenario
def end_a_training_left_alone(h):
    """The step's command was ended by force and never came back: the machine is stopped, and its files came here."""
    req = h.train_request(where=rent("hold"))
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    settled(h, end(h, [h.job()["key"]], "stop"), "stopped")


@scenario
def end_with_a_missing_file(h):
    h.w.odd_file = "never"
    use = held(h)
    got = end(h, [use], "delete")
    settled(h, got, "stopped", missing=["extra.bin"])
    assert "extra.bin" in notes(got) and h.w.deletes() == 0


def end_killed(point):
    def fn(h):
        use = held(h)
        assert end(h, [use], "delete", 1, {"kill_at": point})[0] == KILLED
        settled(h, end(h, [use], "delete", 2), "deleted", 2)
    fn.__name__ = f"end_killed_{point.replace('-', '_')}"
    scenario(fn)


for _point in ("ask", "rental-running", "before-delete", "after-delete", "rental-deleted", "ended"):
    end_killed(_point)


def end_stopped(test):
    def fn(h):
        """STOP while it ends: the machine is stopped, not deleted, before exit 3."""
        use = held(h)
        got = end(h, [use], "delete", 1, test)
        assert got[0] == 3, got
        job = job_of(h.root / "ends" / "1")
        assert job["state"] == "ended" and job["rentals"][0]["state"] == "stopped" and h.w.running() == [], job
        assert h.w.deletes() == 0
        settled(h, end(h, [use], "stop", 2), "stopped", 2)
    fn.__name__ = f"end_stopped_{next(iter(test))}"
    scenario(fn)


end_stopped({"stop_at": "rental-running"})
end_stopped({"stop_after_waits": 1})


@scenario
def end_stdin_closed(h):
    """The runner is gone: exit 3 at once, and the next command ends the machine."""
    use = held(h)
    folder = h.root / "ends"
    folder.mkdir()
    req = h.request("rental-end", None, {"rentals": [{"key": use, "steps": [str(h.out)]}], "then": "delete"}, name="ends/1.json")
    p, n = h.start("run", "rental-end", req, test={"vast": h.w.config, "hold_at": "rental-running"}, out=folder / "1")
    p.stdin.close()
    got = h.end(p, n, timeout=TIME)
    assert got[0] == 3, got
    settled(h, end(h, [use], "delete", 2), "deleted", 2)


@scenario
def end_with_stop_there_already(h):
    """Nothing was begun, so nothing is touched: the runner asks again."""
    use = held(h)
    (h.root / "ends" / "1").mkdir(parents=True)
    (h.root / "ends" / "1" / "STOP").touch()
    got = end(h, [use], "delete")
    assert got[0] == 3 and h.w.running() == [555], got
    settled(h, end(h, [use], "stop", 2), "stopped", 2)


@scenario
def end_not_confirmed(h):
    use = held(h)
    h.w.no_stop = True
    error(end(h, [use], "stop"), "rental-left")
    assert job_of(h.root / "ends" / "1")["state"] != "ended"
    h.w.no_stop = False
    settled(h, end(h, [use], "stop", 2), "stopped", 2)


@scenario
def end_busy(h):
    use = held(h)
    with contextlib.closing(h.w.old_holder()):
        error(end(h, [use], "stop"), "busy", True)
    settled(h, end(h, [use], "stop", 2), "stopped", 2)


@scenario
def end_unclear_then_dismiss(h):
    h.w.lose_answer = "not"
    req = h.train_request(where=rent())
    error(train(h, req), "rental-unclear")
    key = h.job()["key"]
    error(end(h, [key], "stop"), "rental-unclear")
    settled(h, end(h, [key], "dismiss", 2), "none", 2)
    settled(h, end(h, [key], "dismiss", 3), "none", 3)


@scenario
def dismiss_a_machine_that_is_there(h):
    """It costs money: not dismissed, rental-left, and an ending then stops it."""
    h.w.lose_answer = "hidden"
    error(train(h, h.train_request(where=rent())), "rental-unclear")
    key = h.job()["key"]
    h.w.hidden = False
    error(end(h, [key], "dismiss"), "rental-left")
    assert h.w.running() == [555]
    got = end(h, [key], "stop", 2)
    assert got[0] == 0 and h.w.running() == [], got


@scenario
def end_a_machine_the_app_forgot(h):
    """The app's records are gone: the machine is found by its label, stopped and never deleted."""
    use = held(h)
    h.w.forget("sends", "rentals")
    got = end(h, [use], "delete")
    settled(h, got, "stopped")
    assert h.w.deletes() == 0 and "no record of what is on this machine" in notes(got)


@scenario
def end_a_machine_with_no_record_of_its_rent(h):
    use = held(h)
    h.w.forget("rentals")
    settled(h, end(h, [use], "delete"), "stopped")
    assert h.w.deletes() == 0


@scenario
def end_a_key_nobody_knows(h):
    error(end(h, ["rulz-flow-0123456789abcdef"], "stop", steps=[str(h.root / "nothing")]), "rental-unclear")
    assert h.w.puts == 0


@scenario
def end_someone_elses_machine_is_left_alone(h):
    use = held(h)
    h.w.stranger(900)
    settled_ok = end(h, [use], "delete")
    assert settled_ok[0] == 0 and h.w.running() == [900]
    del h.w.vast.instances[900]


# ---- what the reviews found


def answer(value) -> dict:
    """An answer of the machine's agent."""
    return {"code": 0, "out": base64.b64encode(json.dumps(value).encode()).decode(), "err": ""}


@scenario
def sends_cannot_be_read_after_the_rent(h):
    """The rent was sent, then the app's record cannot be read for a while: the machine is followed, not called `none`."""
    rented, ticks = h.w.rented, []

    def damaged(body):
        rented(body)
        good = h.w.damage_sends()

        def later(what, q):
            ticks.append(what == "tick")
            if sum(ticks) == 5:
                (h.w.home / "sends.json").write_bytes(good)
                h.w.before = None
        h.w.before = later
    h.w.vast.rent_effect = damaged
    got = train(h, h.train_request(where=rent()))
    assert "none" not in [e["state"] for e in got[1] if e["event"] == "rental"], got
    done(h, got, "deleted")


@scenario
def sends_never_readable_after_the_rent(h):
    """And when it stays so: the machine is stopped and named, and a Resume rents no second one."""
    rented = h.w.rented

    def damaged(body):
        rented(body)
        h.w.damage_sends()
    h.w.vast.rent_effect = damaged
    req = h.train_request(where=rent())
    got = train(h, req)
    error(got, "job-lost")
    assert "none" not in [e["state"] for e in got[1] if e["event"] == "rental"], got
    job = h.job()
    assert h.w.running() == [] and job["state"] == "ended" and job["rentals"][0]["state"] == "stopped", job
    assert job["rentals"][0]["instance"] == 555 and h.w.deletes() == 0
    error(train(h, req), "failed")
    assert h.w.puts == 1


@scenario
def stop_and_one_list_without_the_machine(h):
    """vast.ai's answer leaves the machine out for a moment: not `deleted`, which would be final."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    until = []

    def shown_again(what, q):
        if what == "web" and "/instances" in q["url"] and h.w.hidden:
            until.append(h.w.clock.t)
            h.w.hidden = h.w.clock.t < until[0] + 20
    h.w.hidden, h.w.before = True, shown_again
    with contextlib.closing(h.w.old_holder()):
        (h.out / "STOP").touch()
        got = train(h, req)
    stopped(h, got)
    assert "deleted" not in [e["state"] for e in got[1] if e["event"] == "rental"], got
    assert h.job()["rentals"][-1]["state"] == "stopped"


@scenario
def stop_and_the_machine_is_gone(h):
    """Not on two whole lists a while apart: gone."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    h.w.vast.instances.clear()
    with contextlib.closing(h.w.old_holder()):
        (h.out / "STOP").touch()
        stopped(h, train(h, req))
    assert h.job()["rentals"][-1]["state"] == "deleted"


def save_that_never_arrives(then, how):
    def fn(h):
        def before(what, q):
            if what == "fetch" and any(n.endswith("mira_v1.safetensors") for n in q["files"]):
                if how == "refused":
                    return {"down": True}
                q["files"] = [n for n in q["files"] if not n.endswith("mira_v1.safetensors")]
        h.w.before = before
        req = h.train_request(where=rent(then))
        for _ in range(2):  # (a Resume says the same and rents nothing)
            message = error(train(h, req), "files-missing", False)
            assert "mira_v1.safetensors" in message and "stopped" in message and "per day" in message, message
            job = h.job()
            assert h.w.running() == [] and job["state"] == "ended" and job["rentals"][-1]["state"] == "stopped", job
        assert h.w.puts == 1 and h.w.deletes() == 0
    fn.__name__ = f"last_save_{how}_{then}"
    scenario(fn)


for _then in ("stop", "hold", "delete"):
    for _how in ("left_out", "refused"):
        save_that_never_arrives(_then, _how)


@scenario
def stop_and_another_file_did_not_arrive(h):
    """Every save is here: done, and what is only on the machine is named with what its disk costs."""
    h.w.odd_file = "never"
    got = train(h, h.train_request(where=rent("stop")))
    done(h, got, "stopped")
    said = [e["message"] for e in got[1] if e["event"] == "note" and e["level"] == "warning"]
    assert any("extra.bin" in m and "per day" in m for m in said), said


@scenario
def hold_and_the_saves_cannot_be_written(h):
    """The training is over and its machine would wait for a test nobody starts: it is stopped."""
    h.out.mkdir(exist_ok=True)
    (h.out / "mira_v1_000002.safetensors.part").mkdir()
    req = h.train_request(where=rent("hold"))
    got = train(h, req)
    assert got[0] == 2, got
    assert h.w.running() == [] and h.job()["state"] == "ended" and h.job()["rentals"][-1]["state"] == "stopped", h.job()
    (h.out / "mira_v1_000002.safetensors.part").rmdir()
    done(h, train(h, req), "stopped")


def offer_look_fails(hours):
    def fn(h):
        """The second look at the offer fails: nothing was sent, so the key is closed and the search goes on."""
        failed = []

        def before(what, q):
            if what == "web" and "/bundles/" in q["url"] and "ask_contract_id" in (q.get("data") or "") and len(failed) < 9:
                failed.append(q["url"])
                return {"code": 500, "text": ""}
        h.w.before = before
        req = h.train_request(where=rent(lookHours=hours))
        got = train(h, req)
        assert failed
        if hours:
            done(h, got, "deleted")
        else:
            error(got, "no-offer", True)
            assert h.w.puts == 0 and h.job()["state"] == "ended" and h.job()["rentals"] == []
            h.w.before = None
            done(h, train(h, req), "deleted")
    fn.__name__ = f"offer_look_fails_{hours}"
    scenario(fn)


offer_look_fails(0)
offer_look_fails(1)


@scenario
def killed_while_the_rental_is_written(h):
    """The app has the rent as being sent, job.json does not know it: it was not sent. Called off, then a new key."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "writing-asked"})[0] == KILLED
    old = h.job()["key"]
    assert h.job()["rentals"] == []
    done(h, train(h, req), "deleted")
    assert h.job()["key"] != old


@scenario
def calling_off_under_a_trainer_that_hangs(h):
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "writing-asked"})[0] == KILLED
    with contextlib.closing(h.w.idle_holder()):
        error(train(h, req), "busy", True)
    assert h.w.puts == 0
    done(h, train(h, req), "deleted")


@scenario
def unanswered_rent_under_a_trainer_that_hangs(h):
    """Nobody else looks for the machine: this command says after a while that it is not known."""
    h.w.lose_answer = "not"
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "after-rent"})[0] == KILLED
    with contextlib.closing(h.w.idle_holder()):
        error(train(h, req), "rental-unclear")
        (h.out / "STOP").touch()
        error(train(h, req), "rental-unclear")
    assert h.w.puts == 1 and h.job()["state"] != "ended"


@scenario
def machine_at_rest_under_a_trainer_that_hangs(h):
    """The machine's own timer stopped it and the program that runs the sends does nothing: busy, not for ever."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    h.w.pace = 600
    with contextlib.closing(h.w.idle_holder()):
        error(train(h, req), "busy", True)
    assert h.w.running() == [] and h.job()["state"] != "ended" and h.job()["rentals"][-1]["state"] == "stopped"
    done(h, train(h, req), "stopped")  # (the training had finished, and its files are here)


@scenario
def stop_lets_the_run_save_under_an_older_trainer(h):
    """The run is stopped first, over ssh, and only then the machine."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    with contextlib.closing(h.w.old_holder()):
        (h.out / "STOP").touch()
        stopped(h, train(h, req))
    out = h.w.machines[555].out
    assert b"Stop requested" in out["mira_v1/train.log"] and "mira_v1/mira_v1.safetensors" in out


@scenario
def stop_does_not_wait_for_a_machine_at_rest(h):
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    h.w.vast.instances[555].update(actual_status="exited", intended_status="stopped")
    h.w.look()
    began = h.w.clock.t
    with contextlib.closing(h.w.idle_holder()):
        (h.out / "STOP").touch()
        stopped(h, train(h, req))
    assert h.w.clock.t - began < 400, h.w.clock.t - began


@scenario
def stop_reaches_this_machine_only(h):
    """Another machine of the user trains a run of the same name: it is left alone, and this one saves."""
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    fleet = h.w.home / "fleet"
    path = next((fleet / "runs").glob("*.json"))
    rec = json.loads(path.read_text(encoding="utf-8"))
    other = {**rec, "key": "900-mira_v1-1", "instance": 900, "started": rec["started"] + 50, "first_seen": rec["first_seen"] + 50,
             "entry": "other", "send": None}
    (fleet / "runs" / "900-mira_v1-1.json").write_text(json.dumps(other), encoding="utf-8")
    state = json.loads((fleet / "state.json").read_text(encoding="utf-8"))
    state["instances"]["900"] = {**state["instances"]["555"], "id": 900}
    (fleet / "state.json").write_text(json.dumps(state), encoding="utf-8")
    h.w.stranger(900)
    asked = []

    def before(what, q):
        if what == "agent" and q["args"][0] == "stop":
            asked.append((int(q["iid"]), q["args"][1:]))
    h.w.before = before
    (h.out / "STOP").touch()
    got = train(h, req)
    assert got[0] == 3 and h.w.running() == [900], (got, asked)
    assert {a[0] for a in asked} == {555} and all(a[1] == ["--job", "mira_v1"] for a in asked), asked
    assert b"Stop requested" in h.w.machines[555].out["mira_v1/train.log"]


# ---- a Stop of a training whose machine was to be held


def handed_over(h, got):
    """The training was cut short and everything of it is here: the machine runs on, held, for the runner's rental-end."""
    assert got[0] == 3, got
    job = h.job()
    assert job["state"] == "ended" and job["rentals"][-1]["state"] == "running" and job["rentals"][-1]["held"] is True, job
    assert h.w.running() == [job["rentals"][-1]["instance"]] and not h.w.vast.of("PUT", "instances")
    return job["key"]


@scenario
def stop_with_hold(h):
    req = h.train_request(where=rent("hold"))
    key = handed_over(h, train(h, req, {"stop_at": "train"}))
    m = h.w.app()
    view = next(v for v in m.sends() if v["flow"]["key"] == key)
    assert view["state"] == "done" and m.rental(key)["held"] is True and m.ending(key) is None, view
    handed_over(h, train(h, req))  # (STOP is there at the start: left as it is)
    got = end(h, [key], "delete")
    settled(h, got, "deleted")
    (h.out / "STOP").unlink()
    got = train(h, req)  # Resume: from the state that came here, on a new machine
    assert got[0] == 0 and "goes on from step" in notes(got), got
    assert h.w.puts == h.w.rents == 2 and h.job()["key"] != key and len(h.w.running()) == 1
    assert [r["state"] for r in h.job()["rentals"]] == ["deleted", "running"]


@scenario
def stop_with_hold_killed_between_the_two_writes(h):
    req = h.train_request(where=rent("hold"))
    assert train(h, req, {"stop_at": "train", "kill_at": "held"})[0] == KILLED
    assert h.job()["state"] == "started" and h.job()["rentals"][-1]["held"] is True
    handed_over(h, train(h, req))


@scenario
def stop_with_hold_killed_and_then_resumed(h):
    """The same, and the next command is a Resume: what was cut short is no result."""
    req = h.train_request(where=rent("hold"))
    assert train(h, req, {"stop_at": "train", "kill_at": "held"})[0] == KILLED
    (h.out / "STOP").unlink()
    got = train(h, req)
    assert got[0] == 0 and "goes on from step" in notes(got), got
    assert h.w.rents == 2 and h.w.running() == [556]
    assert [r["state"] for r in h.job()["rentals"]] == ["stopped", "running"]


@scenario
def stop_with_hold_and_a_missing_file(h):
    """rental-end cannot prove a file that is not here: the machine is stopped, with its name."""
    h.w.odd_file = "never"
    key = handed_over(h, train(h, h.train_request(where=rent("hold")), {"stop_at": "train"}))
    settled(h, end(h, [key], "delete"), "stopped", missing=["extra.bin"])
    assert h.w.deletes() == 0


@scenario
def stop_with_hold_then_resumed_at_once(h):
    """Nobody ended the machine: a cut-short training is no result, and there are never two machines at a time."""
    req = h.train_request(where=rent("hold"))
    handed_over(h, train(h, req, {"stop_at": "train"}))
    (h.out / "STOP").unlink()
    rented, running = h.w.rented, []

    def look_first(body):
        running.append(h.w.running())
        rented(body)
    h.w.vast.rent_effect = look_first
    got = train(h, req)
    assert got[0] == 0 and "goes on from step" in notes(got), got
    assert running == [[]] and h.w.running() == [556] and h.w.rents == 2
    assert [r["state"] for r in h.job()["rentals"]] == ["stopped", "running"]


@scenario
def stop_with_hold_and_the_run_never_ends(h):
    req = h.train_request(where=rent("hold"))
    h.w.before = lambda what, q: answer({"job": "mira_v1", "state": "stopping"}) if what == "agent" and q["args"][0] == "stop" \
        else None
    h.w.slow_from = 4
    stopped(h, train(h, req, {"stop_at": "train"}))
    assert h.job()["rentals"][-1]["state"] == "stopped"


@scenario
def stop_with_hold_and_the_files_do_not_come(h):
    h.w.before = lambda what, q: {"down": True} if what == "fetch" and any(
        n.endswith("mira_v1.safetensors") for n in q["files"]) else None
    stopped(h, train(h, h.train_request(where=rent("hold")), {"stop_at": "train"}))
    assert h.job()["rentals"][-1]["state"] == "stopped"


@scenario
def stop_with_hold_while_the_machine_ends(h):
    """Its training failed, so it is being stopped already: that goes on."""
    h.w.break_run = "CUDA out of memory"
    stopped(h, train(h, h.train_request(where=rent("hold")), {"stop_at": "rental-running"}))
    assert h.job()["rentals"][-1]["state"] == "stopped"


@scenario
def stop_with_hold_and_the_hours_are_over(h):
    req = h.train_request(where=rent("hold"))
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    end_at = h.job()["rentals"][-1]["timerEndsAt"] / 1000 - 1800

    def before(what, q):
        if what == "agent" and q["args"][0] == "stop":
            h.w.clock.t, h.w.before = max(h.w.clock.t, end_at + 5), None
    h.w.before = before
    (h.out / "STOP").touch()
    stopped(h, train(h, req))
    assert h.job()["rentals"][-1]["state"] == "stopped"


@scenario
def stop_with_hold_and_the_runner_is_gone(h):
    """STOP is there and nobody listens: no rental-end will follow, so the machine is stopped."""
    req = h.train_request(where=rent("hold"))
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    (h.out / "STOP").touch()
    p, n = h.start("run", "train", req, test={"vast": h.w.config})
    p.stdin.close()
    stopped(h, h.end(p, n, timeout=TIME))
    assert h.job()["rentals"][-1]["state"] == "stopped"


@scenario
def stop_with_hold_then_ended_then_resumed(h):
    """The runner's rental-end only stopped it: Resume writes that down first, and only then asks for a new key."""
    req = h.train_request(where=rent("hold"))
    key = handed_over(h, train(h, req, {"stop_at": "train"}))
    settled(h, end(h, [key], "stop"), "stopped")
    (h.out / "STOP").unlink()
    got = train(h, req)
    assert got[0] == 0 and "goes on from step" in notes(got), got
    assert [(r["state"], r.get("held", False)) for r in h.job()["rentals"]] == [("stopped", False), ("running", True)]
    assert h.w.rents == 2 and h.w.running() == [556]


@scenario
def stop_with_hold_then_resumed_while_it_is_deleted(h):
    """rental-end was cut short in the middle of its delete: Resume lets that go on, and only then rents again."""
    req = h.train_request(where=rent("hold"))
    key = handed_over(h, train(h, req, {"stop_at": "train"}))
    assert end(h, [key], "delete", 1, {"kill_at": "before-delete"})[0] == KILLED
    (h.out / "STOP").unlink()
    got = train(h, req)
    assert got[0] == 0 and [r["state"] for r in h.job()["rentals"]] == ["deleted", "running"], (got, h.job())
    assert h.w.deletes() == 1 and h.w.running() == [556] and not h.w.vast.of("PUT", "instances")


# ---- a Stop of a step whose machine was to be deleted: it does that itself


def slow_proof(h, seconds):
    """Comparing the files takes so long. Answers what the world saw: when the Stop reached the machine."""
    seen = {}

    def before(what, q):
        if what == "agent" and q["args"][0] in ("stop", "test-stop"):
            seen.setdefault("stop", h.w.clock.t)
        if what == "agent" and q["args"][0] == "proof" and "--list" not in q["args"]:
            h.w.clock.t += seconds
    h.w.before = before
    return seen


@scenario
def stop_with_delete(h):
    req = h.train_request(where=rent("delete"))
    seen = slow_proof(h, 60)
    got = train(h, req, {"stop_at": "train"})
    stopped(h, got)
    assert h.job()["rentals"][-1]["state"] == "deleted" and "held" not in h.job()["rentals"][-1]
    assert h.w.deletes() == 1 and not h.w.vast.of("PUT", "instances") and seen["stop"]
    assert not (h.out / "result.json").exists()
    # what it saved is in the step's folder, but is no result
    assert list((h.out / "saved-so-far").glob("*.safetensors")) and not list(h.out.glob("*.safetensors"))
    assert "is in the folder of this step" in notes(got), got
    assert '"id"' not in (h.out / "items.jsonl").read_text(encoding="utf-8")
    assert train(h, req)[0] == 3 and h.w.deletes() == 1  # (STOP is there at the start: nothing is left to do)


@scenario
def stop_with_delete_and_a_missing_file(h):
    h.w.odd_file = "never"
    got = train(h, h.train_request(where=rent("delete")), {"stop_at": "train"})
    stopped(h, got)
    assert h.job()["rentals"][-1]["state"] == "stopped" and h.w.deletes() == 0
    assert "extra.bin" in notes(got) and "per day" in notes(got), notes(got)


@scenario
def stop_with_delete_and_a_slow_proof(h):
    """No proof 19 minutes after the Stop: the machine is stopped, well within the runner's 30 minutes."""
    seen = slow_proof(h, 1200)
    got = train(h, h.train_request(where=rent("delete")), {"stop_at": "train"})
    stopped(h, got)
    assert h.job()["rentals"][-1]["state"] == "stopped" and h.w.deletes() == 0
    assert h.w.clock.t - seen["stop"] < 1700, h.w.clock.t - seen["stop"]
    assert "not deleted" in notes(got) and "per day" in notes(got), notes(got)


@scenario
def stop_with_delete_and_nobody_deletes(h):
    """vast.ai takes the delete and does nothing: it is told to stop the machine in time."""
    h.w.no_delete = True
    seen = slow_proof(h, 1)
    stopped(h, train(h, h.train_request(where=rent("delete")), {"stop_at": "train"}))
    assert h.job()["rentals"][-1]["state"] == "stopped" and h.w.clock.t - seen["stop"] < 1700


def stop_killed(point):
    def fn(h):
        """Killed during the delete and started again with STOP there: the same delete goes on."""
        req = h.train_request(where=rent("delete"))
        assert train(h, req, {"stop_at": "train", "kill_at": point})[0] == KILLED
        assert h.job()["state"] != "ended"
        stopped(h, train(h, req))
        assert h.job()["rentals"][-1]["state"] == "deleted" and h.w.puts == 1
        assert not h.w.vast.of("PUT", "instances")
    fn.__name__ = f"stop_with_delete_killed_{point.replace('-', '_')}"
    scenario(fn)


for _point in ("before-delete", "after-delete", "writing-deleted", "rental-deleted"):
    stop_killed(_point)


@scenario
def stop_with_delete_killed_for_long(h):
    """The 19 minutes count from the first Stop, whoever was killed in between."""
    req = h.train_request(where=rent("delete"))
    assert train(h, req, {"stop_at": "train", "kill_at": "before-delete"})[0] == KILLED
    h.w.tick(1200)
    stopped(h, train(h, req))
    assert h.job()["rentals"][-1]["state"] == "stopped" and h.w.deletes() == 0


@scenario
def stop_with_delete_after_a_resume(h):
    """A Resume takes the Stop back: the next one has its own 19 minutes."""
    req = h.train_request(where=rent("delete"))
    assert train(h, req, {"stop_at": "train", "kill_at": "before-delete"})[0] == KILLED
    (h.out / "STOP").unlink()
    h.w.tick(1200)
    assert train(h, req, {"kill_at": "before-delete"})[0] == KILLED
    (h.out / "STOP").touch()
    stopped(h, train(h, req))
    assert h.job()["rentals"][-1]["state"] == "deleted" and h.w.puts == 1


@scenario
def stop_while_the_training_is_being_deleted(h):
    """The training had finished and its own delete was under way: that goes on, and a Resume has the result."""
    req = h.train_request(where=rent("delete"))
    assert train(h, req, {"kill_at": "before-delete"})[0] == KILLED
    (h.out / "STOP").touch()
    stopped(h, train(h, req))
    assert h.w.deletes() == 1 and h.job()["rentals"][-1]["state"] == "deleted"
    (h.out / "STOP").unlink()
    done(h, train(h, req), "deleted")


@scenario
def lora_stop_with_stop(h):
    lora_stopped(h, lora(h, lora_request(h, held(h), "stop"), {"stop_at": "test"}), "stopped")
    assert h.w.deletes() == 0


@scenario
def lora_stop_and_a_missing_file(h):
    h.w.odd_file = "never"
    got = lora(h, lora_request(h, held(h)), {"stop_at": "test"})
    lora_stopped(h, got, "stopped")
    assert h.w.deletes() == 0 and "extra.bin" in notes(got) and "per day" in notes(got), notes(got)


@scenario
def lora_stop_and_a_slow_proof(h):
    use = held(h)
    seen = slow_proof(h, 1200)
    got = lora(h, lora_request(h, use), {"stop_at": "test"})
    lora_stopped(h, got, "stopped")
    assert h.w.deletes() == 0 and h.w.clock.t - seen["stop"] < 1700 and "not deleted" in notes(got)


def lora_stop_killed(point, wait, state):
    def fn(h):
        req = lora_request(h, held(h))
        assert lora(h, req, {"stop_at": "test", "kill_at": point})[0] == KILLED
        h.w.tick(wait)
        lora_stopped(h, lora(h, req), state)
        assert len(h.w.machines[555].there) == 1 and h.w.puts == 1
    fn.__name__ = f"lora_stop_killed_{point.replace('-', '_')}_{state}"
    scenario(fn)


lora_stop_killed("before-delete", 0, "deleted")
lora_stop_killed("after-delete", 0, "deleted")
lora_stop_killed("before-delete", 1200, "stopped")


# ---- what the app may say differently later


def came_here(h, name):
    return [p for p in h.w.home.rglob(name) if p.is_file()]


def fetched_and_deleted(h, use):
    """The machine was stopped with a file that is only there, and the user started it again: rental-end gets the file,
    proves it and deletes the machine."""
    assert not came_here(h, "extra.bin")
    h.w.odd_file = True  # (it can be fetched now)
    h.w.press_start(555)
    settled(h, end(h, [use], "delete", 2), "deleted", 2)
    assert h.w.deletes() == 1 and came_here(h, "extra.bin")[0].read_bytes() == b"x" * 7


@scenario
def end_a_machine_the_user_started_again(h):
    h.w.odd_file = "never"
    use = held(h)
    settled(h, end(h, [use], "delete"), "stopped", missing=["extra.bin"])
    fetched_and_deleted(h, use)


def in_its_window(h):
    """A held machine reached its own hour limit and stopped itself; a new start gives it 30 minutes to save files."""
    use = held(h)
    h.w.tick(9 * 3600)
    assert h.w.running() == []
    return use


if hasattr(vast_world.tc.boot, "CAP_WINDOW"):  # (scripts/vast without it stops such a machine at once)
    @scenario
    def end_a_machine_started_again_after_its_hours(h):
        h.w.odd_file = "never"
        use = in_its_window(h)
        settled(h, end(h, [use], "delete"), "stopped")
        fetched_and_deleted(h, use)

    @scenario
    def end_a_machine_started_again_and_a_file_stays_away(h):
        h.w.odd_file = "never"
        use = in_its_window(h)
        settled(h, end(h, [use], "delete"), "stopped")
        h.w.press_start(555)
        settled(h, end(h, [use], "delete", 2), "stopped", 2, missing=["extra.bin"])
        assert h.w.deletes() == 0

    @scenario
    def lora_on_a_machine_past_its_hours(h):
        """It runs, but only for its files: no test begins there, and this command does not take it over."""
        use = in_its_window(h)
        h.w.press_start(555)
        error(lora(h, lora_request(h, use)), "over-limit")
        assert not h.w.machines[555].there and not (h.root / "test" / "job.json").exists()

    @scenario
    def train_again_with_a_machine_past_its_hours(h):
        """The finished step is asked for its result again: such a machine is not called held. The user started it to save its
        files, so it is left alone, and its own limit stops it."""
        in_its_window(h)
        h.w.press_start(555)
        got = train(h, h.train_request(where=rent("hold"), source=h.root / "check"))
        assert got[0] == 0 and [i["id"] for i in h.result()["items"]] == SAVES, got
        assert h.w.puts == h.w.rents == 1 and h.w.running() == [555]
        rental = h.job()["rentals"][-1]
        assert h.job()["state"] == "ended" and rental["state"] == "stopped" and not rental.get("held"), rental
        assert "is not used for the next step" in notes(got)
        h.w.tick(3600)
        assert h.w.running() == []


@scenario
def lora_on_a_machine_that_is_not_held(h):
    """The app has begun to end it, or somebody else uses it: job-lost, and it is left alone."""
    use = held(h)
    path = h.w.home / "sends.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sends"][0]["flow"]["released"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    error(lora(h, lora_request(h, use)), "job-lost")
    assert h.w.running() == [555] and not h.w.machines[555].there
    got = lora(h, lora_request(h, use), verb="check")
    assert [p["code"] for p in got[1][-2]["problems"]] == ["job-lost"], got


@scenario
def end_two_and_the_first_comes_back(h):
    """vast.ai's list left a machine out for so long that it counted as deleted, and shows it again while another one
    is still being compared: it is ended after all."""
    use = held(h)
    h.w.vast.offers = [h.w.offer(101, machine_id=8)]
    got = train(h, h.train_request(name="other", where=rent("hold"), source=h.root / "check"), out=h.root / "out2")
    assert got[0] == 0 and h.w.running() == [555, 556], got
    other = job_of(h.root / "out2")["key"]
    rows, seen, out = h.w.vast.instances, [], h.root / "ends" / "1"
    away = {}

    def before(what, q):
        if what == "web" and q["method"] == "DELETE":
            if not seen:
                away[555] = rows.pop(555)  # (out of the list, not deleted)
                seen.append("away")
            if away and job_of(out)["rentals"][0]["state"] != "deleted":
                return {"code": 200, "text": json.dumps({"success": True})}  # (and the other one is not gone yet)
            if away:  # (now the other one goes, and this one is there again)
                rows[555] = away.pop(555)
                seen.append("back")
                h.w.look()
        if seen[-1:] == ["back"] and what in ("agent", "run") and int(q["iid"]) == 555:
            return {"down": True, "code": 255, "out": "", "err": ""}  # (it does not answer: its end takes a while)
    h.w.before = before
    got = end(h, [use, other], "delete", steps=[str(h.out), str(h.root / "out2")])
    assert got[0] == 0 and seen == ["away", "back"], (got, seen)
    assert h.w.running() == [] and list(rows) == [555], rows
    assert [r["state"] for r in job_of(out)["rentals"]] == ["stopped", "deleted"]


@scenario
def the_start_key_cannot_be_saved(h):
    """Then nothing is rented, and the next command rents under a new key."""
    req = h.train_request(where=rent())
    got = train(h, req, {"no_key_saved": True})
    assert got[0] == 2 and got[1][-1]["code"] in ("failed", "no-offer"), got
    assert h.w.puts == 0 and h.job()["state"] == "ended" and all(r["state"] == "none" for r in h.job()["rentals"])
    first = h.job()["key"]
    done(h, train(h, req), "deleted")
    assert h.job()["key"] != first


# ---- lora-test: every way out ends the machine


def lora_senseless(name, n, value):
    def fn(h):
        """An answer that makes no sense is no answer; the machine is ended when it stays so."""
        use = held(h)
        h.w.before = lambda what, q: answer(value) if what == "agent" and q["args"][0] == name and (
            name != "files" or "--tests" in q["args"]) else None
        h.w.pace = 120
        got = lora(h, lora_request(h, use, "stop"))
        assert got[0] == 2 and got[1][-1]["code"] in ("failed", "job-lost"), got
        assert "unexpectedly" not in got[1][-1]["message"], got
        job = job_of(h.root / "test")
        assert h.w.running() == [] and job["state"] == "ended" and job["rentals"][0]["state"] == "stopped", job
    fn.__name__ = f"lora_senseless_{name.replace('-', '_')}_{n}"
    scenario(fn)


for _n, (_name, _value) in enumerate((("test-status", {}), ("test-status", {"tests": [{"state": 1}, 5]}), ("test-status", []),
                                      ("files", {}), ("files", {"base": "/out", "files": [{}]}))):
    lora_senseless(_name, _n, _value)


@scenario
def lora_status_senseless_while_it_runs(h):
    """The same in the middle of the test."""
    use = held(h)
    h.w.pace = 120
    h.w.before = lambda what, q: answer({"tests": 3}) if what == "agent" and q["args"][0] == "test-status" and \
        h.w.painted >= 2 else None
    error(lora(h, lora_request(h, use, "stop")), "job-lost")
    assert h.w.running() == [] and job_of(h.root / "test")["state"] == "ended"


@scenario
def lora_results_cannot_be_written(h):
    use = held(h)
    (h.root / "test" / "step-000002-s000-p0-1.png.part").mkdir(parents=True)
    got = lora(h, lora_request(h, use, "delete"))
    assert got[0] == 2, got
    assert h.w.running() == [] and job_of(h.root / "test")["state"] == "ended"


@scenario
def lora_end_meets_a_second_error(h):
    """The test failed, and then the app's record cannot be read: the machine is stopped all the same."""
    use = held(h)
    h.w.break_test = True

    def before(what, q):
        if what == "agent" and q["args"][0] == "files" and "--tests" in q["args"]:
            h.w.damage_sends()
            h.w.before = None
    h.w.before = before
    got = lora(h, lora_request(h, use))
    assert got[0] == 2, got
    job = job_of(h.root / "test")
    assert h.w.running() == [] and job["state"] == "ended" and job["rentals"][0]["state"] == "stopped", (got, job)


@scenario
def lora_stop_with_senseless_answers(h):
    req = lora_request(h, held(h))
    h.w.before = lambda what, q: answer({}) if what == "agent" and q["args"][0] == "files" and "--tests" in q["args"] else None
    got = lora(h, req, {"stop_at": "test"})
    assert got[0] == 3 and h.w.running() == [] and job_of(h.root / "test")["state"] == "ended", got


@scenario
def lora_goes_on_without_its_photo(h):
    """Resume, and the reference photo is gone: the test cannot go on, and its machine is ended."""
    req = lora_request(h, held(h), "stop")
    assert lora(h, req, {"kill_at": "send"})[0] == KILLED
    for p in (h.root / "refs").iterdir():
        p.unlink()
    got = lora(h, req)
    assert got[0] == 2 and got[1][-1]["code"] in ("missing", "bad-request"), got
    job = job_of(h.root / "test")
    assert h.w.running() == [] and job["state"] == "ended" and job["rentals"][0]["state"] == "stopped", job


def at_the_end_of_the_hours(h, when):
    """The approved hours are over at the first request that `when` says yes to."""
    end_at = h.job()["rentals"][-1]["timerEndsAt"] / 1000 - 1800

    def before(what, q):
        if when(what, q):
            h.w.clock.t, h.w.before = end_at + 5, None
    h.w.before = before


@scenario
def lora_hours_over_before_it_starts(h):
    use = held(h)
    at_the_end_of_the_hours(h, lambda what, q: what == "send")
    error(lora(h, lora_request(h, use, "stop")), "over-limit")
    job = job_of(h.root / "test")
    assert not h.w.machines[555].there, "no test is started any more"
    assert h.w.running() == [] and job["state"] == "ended" and job["rentals"][0]["state"] == "stopped", job


@scenario
def lora_hours_over_while_it_fetches(h):
    """The half hour after them is there for this."""
    use = held(h)
    at_the_end_of_the_hours(h, lambda what, q: what == "agent" and q["args"][0] == "files" and "--tests" in q["args"])
    lora_done(h, lora(h, lora_request(h, use)), "deleted")


@scenario
def lora_hours_over_and_no_answer(h):
    """The hours are over while the machine does not answer: it is ended all the same."""
    use = held(h)
    h.w.slow_test = True
    end_at = h.job()["rentals"][-1]["timerEndsAt"] / 1000 - 1800

    def before(what, q):
        if what == "agent" and q["args"][0] == "test-status" and h.w.machines[555].there:
            if h.w.clock.t < end_at - 200:
                h.w.clock.t = end_at - 200
            elif h.w.clock.t >= end_at - 150:
                h.w.before, h.w.silent = None, True
                h.w.look()
    h.w.before = before
    error(lora(h, lora_request(h, use, "stop")), "over-limit")
    assert h.w.running() == [] and job_of(h.root / "test")["state"] == "ended"


# ---- rental-end


@scenario
def end_a_machine_with_another_label(h):
    """Its number says that it is this rental, whatever it is called now: stopped, not called deleted."""
    use = held(h)
    h.w.forget("sends", "rentals")
    h.w.vast.instances[555]["label"] = "my name for it"
    settled(h, end(h, [use], "delete"), "stopped")


@scenario
def end_when_the_sends_cannot_be_read(h):
    """The app's record is damaged for good: the machine is stopped and never deleted."""
    use = held(h)
    h.w.damage_sends()
    settled(h, end(h, [use], "delete"), "stopped")
    assert h.w.deletes() == 0


@scenario
def end_when_neither_the_sends_nor_the_list_show_the_machine(h):
    """Its own page still has it: stopped there, and not called deleted while it bills."""
    use = held(h)
    h.w.damage_sends()
    h.w.vast.no_list = 1000
    settled(h, end(h, [use], "delete"), "stopped")
    assert h.w.deletes() == 0 and h.w.running() == []


# ---- a machine the user took back


def used_by_the_user(h, use):
    """Stopped by the workflow, started by the user, and a run of their own goes on there."""
    settled(h, end(h, [use], "stop"), "stopped")
    h.w.press_start(555)
    h.w.own_run(555)
    h.w.vast.calls.clear()
    h.w.keys.clear()


def left_alone(h, got, folder):
    message = error(got, "rental-left")
    assert "in use by a run or a LoRA test that is not this workflow's" in message and "$0.60 per hour" in message, message
    assert h.w.running() == [555] and h.w.machines[555].running == "mine", "the user's run goes on"
    assert not h.w.vast.of("PUT", "instances") and not h.w.deletes()
    job = job_of(folder)
    assert job["state"] != "ended" and job["rentals"][-1]["state"] == "running", job


def end_in_use(then):
    def fn(h):
        use = held(h)
        used_by_the_user(h, use)
        left_alone(h, end(h, [use], then, 2), h.root / "ends" / "2")
        h.w.own_run_ends(555)
        got = end(h, [use], then, 3)  # (their run is over: ended as asked)
        assert got[0] == 0 and h.w.running() == [], got
        assert job_of(h.root / "ends" / "3")["rentals"][0]["state"] == ("deleted" if then == "delete-anyway" else "stopped")
    fn.__name__ = f"end_in_use_{then.replace('-', '_')}"
    scenario(fn)


for _then in ("stop", "delete", "delete-anyway"):
    end_in_use(_then)


@scenario
def end_in_use_and_a_stop_under_an_older_trainer(h):
    """The way that stops a machine through vast.ai itself leaves it alone too."""
    use = held(h)
    used_by_the_user(h, use)
    assert end(h, [use], "delete", 2, {"kill_at": "rental-running"})[0] == KILLED
    (h.root / "ends" / "2" / "STOP").touch()
    with contextlib.closing(h.w.old_holder()):
        left_alone(h, end(h, [use], "delete", 2), h.root / "ends" / "2")


@scenario
def end_in_use_under_a_trainer_that_hangs(h):
    use = held(h)
    used_by_the_user(h, use)
    with contextlib.closing(h.w.idle_holder()):
        left_alone(h, end(h, [use], "stop", 2), h.root / "ends" / "2")


@scenario
def end_in_use_and_the_first_looks_fail(h):
    """One question that got no answer does not cost the user their run."""
    use = held(h)
    used_by_the_user(h, use)
    looks = []

    def before(what, q):
        if what == "agent" and q["args"][0] == "snapshot" and len(looks) < 2:
            looks.append(1)
            return {"code": 255, "out": "", "err": ""}
    h.w.before = before
    left_alone(h, end(h, [use], "stop", 2), h.root / "ends" / "2")
    assert len(looks) == 2


@scenario
def end_in_use_and_no_record(h):
    """Nobody can say what goes on there: a machine that costs money is stopped."""
    use = held(h)
    used_by_the_user(h, use)
    h.w.damage_sends()
    settled(h, end(h, [use], "delete", 2), "stopped", 2)


@scenario
def end_with_an_old_record_of_the_run(h):
    """The app's record still says that the workflow's own run goes on there: that is no run of the user's, so the machine is
    ended as asked once the app has looked."""
    h.w.odd_file = "never"
    use = held(h)
    settled(h, end(h, [use], "delete"), "stopped", missing=["extra.bin"])
    path = next((h.w.home / "fleet" / "runs").glob("*.json"))
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["state"] = "running"
    path.write_text(json.dumps(rec), encoding="utf-8")
    looks = []

    def before(what, q):  # (the machine needs a moment before it answers)
        if what == "agent" and q["args"][0] == "snapshot" and len(looks) < 6:  # (more than the command itself asks)
            looks.append(1)
            return {"code": 255, "out": "", "err": ""}
    h.w.before = before
    fetched_and_deleted(h, use)
    assert len(looks) == 6


# ---- many refusals


@scenario
def refused_rents_for_an_hour(h):
    """Refusals do not use up the places in job.json, and the last reason is told. The step can go on afterwards."""
    h.w.refuse_rents = 99
    req = h.train_request(where=rent(lookHours=0.5))
    message = error(train(h, req), "no-offer", True)
    assert message.endswith("rented in 0.5 hours. vast.ai said no: no such ask."), message
    assert h.w.puts > 20 and h.w.rents == 0
    job = h.job()
    assert job["state"] == "ended" and len(job["rentals"]) == 20 and {r["state"] for r in job["rentals"]} == {"none"}
    h.w.refuse_rents = 0
    got = train(h, req)
    assert got[0] == 0 and h.w.rents == 1 and h.w.running() == [], got
    assert [r["state"] for r in h.job()["rentals"]] == ["none"] * 19 + ["deleted"]


# ---- a finished step, and its machine is not as job.json has it


def save_missing(h, then, left_out=False):
    """The last save did not come here (`left_out`: it alone), and the machine was stopped."""
    def before(what, q):
        if what == "fetch" and any(n.endswith("mira_v1.safetensors") for n in q["files"]):
            if not left_out:
                return {"down": True}
            q["files"] = [n for n in q["files"] if not n.endswith("mira_v1.safetensors")]
    h.w.before = before
    req = h.train_request(where=rent(then))
    message = error(train(h, req), "files-missing", False)
    assert "start it in the Trainer (Rent GPUs), then run this step again" in message, message
    h.w.before = None
    assert h.w.running() == [] and h.job()["state"] == "ended"
    return req


def started_again(then):
    def fn(h):
        """The user started it to get the files: they are fetched, and it is ended as approved."""
        req = save_missing(h, then)
        h.w.press_start(555)
        got = train(h, req)
        done(h, got, "deleted" if then == "delete" else "stopped")
        assert came_here(h, "mira_v1.safetensors") and "running" in [e["state"] for e in got[1] if e["event"] == "rental"]
    fn.__name__ = f"train_again_and_the_machine_runs_{then}"
    scenario(fn)


for _then in ("stop", "hold", "delete"):
    started_again(_then)


def started_again_killed(point):
    def fn(h):
        req = save_missing(h, "stop")
        h.w.press_start(555)
        assert train(h, req, {"kill_at": point})[0] == KILLED
        assert h.job()["state"] == "started"
        done(h, train(h, req), "stopped")
    fn.__name__ = f"train_again_killed_{point.replace('-', '_')}"
    scenario(fn)


started_again_killed("rental-running")
started_again_killed("fetch")


@scenario
def train_again_and_the_user_works_there(h):
    """The files are fetched all the same, and the machine is left alone."""
    req = save_missing(h, "stop")
    h.w.press_start(555)
    h.w.own_run(555)
    h.w.vast.calls.clear()
    h.w.keys.clear()
    left_alone(h, train(h, req), h.out)
    assert came_here(h, "mira_v1.safetensors")
    h.w.own_run_ends(555)
    got = train(h, req)
    assert got[0] == 0 and h.w.running() == [] and [i["id"] for i in h.result()["items"]] == SAVES, got


@scenario
def train_again_stopped_while_the_user_works_there(h):
    """A Stop does not end the user's run either."""
    req = save_missing(h, "stop")
    h.w.press_start(555)
    h.w.own_run(555)
    h.w.vast.calls.clear()
    h.w.keys.clear()
    left_alone(h, train(h, req, {"stop_at": "rental-running"}), h.out)


def step_was_done(own):
    def fn(h):
        """Nothing of a done step is missing, so the user started its machine for something else: it is left alone, and the
        step stays done."""
        req = h.train_request(where=rent("stop"))
        done(h, train(h, req), "stopped")
        h.w.press_start(555)
        if own:
            h.w.own_run(555)
        h.w.vast.calls.clear()
        h.w.keys.clear()
        for _ in range(2):
            got = train(h, req)
            assert got[0] == 0 and [i["id"] for i in h.result()["items"]] == SAVES, got
        assert h.w.running() == [555] and not h.w.vast.of("PUT", "instances") and h.job()["state"] == "ended"
    fn.__name__ = f"train_again_a_done_step_{'and_the_user_works_there' if own else 'and_the_machine_runs'}"
    scenario(fn)


step_was_done(True)
step_was_done(False)


@scenario
def train_again_and_the_machine_is_deleted(h):
    """Deleted on vast.ai's site meanwhile: the message says so, and no price of a disk that is not there."""
    req = save_missing(h, "stop")
    h.w.vast.instances.clear()
    message = error(train(h, req), "files-missing", False)
    assert "does not exist any more" in message and "per day" not in message and "Rent GPUs" not in message, message
    assert h.job()["state"] == "ended" and h.job()["rentals"][-1]["state"] == "deleted"


@scenario
def train_again_and_vast_does_not_answer(h):
    """What nobody says changes nothing."""
    req = save_missing(h, "stop")
    h.w.before = lambda what, q: {"code": 500, "text": ""} if what == "web" else None
    assert "stopped, not deleted" in error(train(h, req), "files-missing", False)
    assert h.job()["state"] == "ended" and h.job()["rentals"][-1]["state"] == "stopped"


@scenario
def train_again_under_an_older_trainer(h):
    """A machine at rest needs nobody: the older program is not in the way."""
    req = save_missing(h, "stop")
    with contextlib.closing(h.w.old_holder()):
        error(train(h, req), "files-missing", False)


@scenario
def train_again_and_the_file_is_here(h):
    """The user fetched it in the Trainer: it is not missing any more."""
    req = save_missing(h, "delete", left_out=True)
    folder = Path(json.loads((h.out / ".work" / "rented.json").read_text(encoding="utf-8"))["runs"][0]["folder"])
    for name, data in h.w.machines[555].out.items():
        if name.endswith(".safetensors") and "/state_" not in name:
            (folder / Path(name).name).write_bytes(data)
    got = train(h, req)
    done(h, got, "stopped")
    assert "mira_v1/mira_v1" not in notes(got), notes(got)


@scenario
def train_again_after_the_pc_was_off(h):
    """The training ended there while this PC was off, and the user starts the machine again: its result comes here."""
    req = h.train_request(where=rent("stop"))
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    h.w.tick(300)
    h.w.vast.instances[555].update(actual_status="exited", intended_status="stopped")
    h.w.look()
    assert "only on the stopped machine" in error(train(h, req), "files-missing", False)
    h.w.press_start(555)
    done(h, train(h, req), "stopped")


def move_downloads(h):
    """The user moved the downloads folder in the Fleet tab."""
    fleet, old = h.w.home / "fleet", came_here(h, "mira_v1_000002.safetensors")[0].parent
    new = h.root / "elsewhere" / "555" / "mira_v1"
    new.parent.mkdir(parents=True)
    old.rename(new)
    path = next((fleet / "runs").glob("*.json"))
    rec = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**rec, "folder": str(new)}), encoding="utf-8")
    state = json.loads((fleet / "state.json").read_text(encoding="utf-8"))
    state["settings"]["pulls_dir"] = str(h.root / "elsewhere")
    (fleet / "state.json").write_text(json.dumps(state), encoding="utf-8")


@scenario
def train_again_and_the_downloads_were_moved(h):
    req = h.train_request(where=rent("stop"))
    assert train(h, req, {"kill_at": "ended"})[0] == KILLED
    move_downloads(h)
    done(h, train(h, req), "stopped")


@scenario
def go_on_and_the_downloads_were_moved(h):
    """The saved state is found where it is now."""
    req = h.train_request(where=rent("stop"))
    stopped(h, train(h, req, {"stop_at": "train"}))
    (h.out / "STOP").unlink()
    move_downloads(h)
    got = train(h, req)
    assert got[0] == 0 and "goes on from step" in notes(got), got


# ---- third round: what the app itself does beside the command, and the newest training state


def something_of_the_user(name, begin):
    """The app's own idle check counts these as work on the machine."""
    def fn(h):
        use = held(h)
        settled(h, end(h, [use], "stop"), "stopped")
        h.w.press_start(555)
        begin(h.w)
        h.w.vast.calls.clear()
        h.w.keys.clear()
        for n, then in enumerate(("stop", "delete"), 2):
            message = error(end(h, [use], then, n), "rental-left")
            assert "a run or a LoRA test that is not this workflow's" in message, message
            assert h.w.running() == [555] and not h.w.vast.of("PUT", "instances") and not h.w.deletes()
    fn.__name__ = f"end_in_use_by_{name}"
    scenario(fn)


something_of_the_user("a_lora_test", lambda w: setattr(w.machines[555], "tests", 1))
something_of_the_user("a_run_in_the_fleets_queue", lambda w: w.own_entry(555))
something_of_the_user("a_run_in_its_own_queue", lambda w: w.machines[555].queue_waiting.append({"job": "mine"}))


def held_step_that_was_done(by, own):
    def fn(h):
        """Its job.json says held. rental-end or the machine's own hour limit stopped the machine, and the user started it since:
        it is theirs."""
        req = h.train_request(where=rent("hold"))
        assert train(h, req)[0] == 0 and h.job()["rentals"][-1]["held"]
        if by == "rental_end":
            settled(h, end(h, [h.job()["key"]], "stop"), "stopped")
        else:
            h.w.tick(9 * 3600)
            assert h.w.running() == []
        h.w.press_start(555)
        if own:
            h.w.own_run(555)
        h.w.vast.calls.clear()
        h.w.keys.clear()
        for n in range(2):
            got = train(h, req)
            assert got[0] == 0 and [i["id"] for i in h.result()["items"]] == SAVES, got
            assert h.w.running() == [555] and not h.w.vast.of("PUT", "instances") and not h.w.deletes()
            rental = h.job()["rentals"][-1]
            assert h.job()["state"] == "ended" and rental["state"] == "stopped" and "held" not in rental, rental
            assert "not running any more" not in notes(got) and (n or "started again by hand" in notes(got)), notes(got)
    fn.__name__ = f"train_again_a_held_step_that_was_done_{by}{'_own_run' if own else ''}"
    scenario(fn)


for _by in ("rental_end", "its_hour_limit"):
    held_step_that_was_done(_by, False)
    held_step_that_was_done(_by, True)


@scenario
def go_on_after_a_forced_end_of_the_stop(h):
    """The Stop was ended by force before the state came here. The machine still runs: the state is fetched before it is stopped."""
    h.w.before = lambda what, q: {"down": True} if what == "fetch" and is_state(q) else None
    req = h.train_request(where=rent("hold"))
    assert train(h, req, {"stop_at": "train", "kill_at": "held"})[0] == KILLED
    assert h.w.running() == [555] and not came_here(h, "train_state.pt")
    h.w.before = None
    (h.out / "STOP").unlink()
    gone_on_from(h, train(h, req))


def long_copies(h, seconds, when=lambda q: True):
    def before(what, q):
        if what == "fetch" and when(q):
            q["takes"] = seconds
    h.w.before = before


@scenario
def train_again_while_the_fleet_downloads(h):
    """The run ended while this PC was off. The Fleet sees it and begins to download by itself: that is waited for, however
    often it would refuse a second download meanwhile."""
    req = h.train_request(where=rent("stop"))
    assert train(h, req, {"kill_at": "train"})[0] == KILLED
    h.w.tick(300)
    h.w.vast.instances[555].update(actual_status="exited", intended_status="stopped")
    h.w.look()
    error(train(h, req), "files-missing", False)
    h.w.press_start(555)
    h.w.pace = 10
    long_copies(h, 400)
    got = train(h, req, {"lanes": True})
    done(h, got, "stopped")
    assert len([e for e in got[1] if e["event"] == "progress" and e["text"] == "Fetching the files of the training again"]) > 1


@scenario
def train_again_after_a_kill_in_the_copy(h):
    """The download of the command that was killed is on the app's record for another minute."""
    req = save_missing(h, "stop")
    h.w.press_start(555)
    h.w.pace = 3
    assert train(h, req, {"kill_at": "fetch"})[0] == KILLED
    for p in came_here(h, "mira_v1.safetensors"):
        p.unlink()
    done(h, train(h, req), "stopped")


@scenario
def train_again_and_no_download_ends(h):
    """It is waited for half an hour, not for ever."""
    req = save_missing(h, "stop")
    h.w.press_start(555)
    began = h.w.clock.t
    h.w.before = hangs("fetch")
    error(train(h, req, {"lanes": True}), "files-missing", False)
    assert h.w.running() == [] and h.w.clock.t - began < 4000, h.w.clock.t - began


def is_state(q):
    return any("state_" in n for n in q["files"])


def state_missing(h, then="stop"):
    """A Stop cut the training short, its saves came here, and its newest state did not. The machine is stopped."""
    h.w.before = lambda what, q: {"down": True} if what == "fetch" and is_state(q) else None
    req = h.train_request(where=rent(then))
    stopped(h, train(h, req, {"stop_at": "train"}))
    assert h.job()["rentals"][-1]["state"] == "stopped" and not came_here(h, "train_state.pt")
    (h.out / "STOP").unlink()
    return req


def newest(h):
    return max(int(n.split("/")[1][6:]) for n in h.w.machines[555].out if "/state_" in n)


def gone_on(h, got):
    """The second machine went on from the first one's newest state."""
    gone_on_from(h, got)
    assert h.w.running() == []


def gone_on_from(h, got):
    assert got[0] == 0 and h.w.rents == 2 and 555 not in h.w.running(), got
    assert f"goes on from step {newest(h)}," in notes(got), notes(got)


@scenario
def go_on_and_the_newest_state_is_only_there(h):
    """No second machine is rented for work that is paid for already. Started again, the machine gives it."""
    req = state_missing(h)
    h.w.before = None
    message = error(train(h, req), "files-missing", False)
    assert f"(step {newest(h)}) is not on this PC, only on the stopped machine" in message and "Rent GPUs" in message, message
    assert "per day" in message and h.w.rents == 1
    h.w.press_start(555)
    tried = []

    def before(what, q):
        if what == "fetch" and is_state(q) and len(tried) < 2:
            tried.append(1)
            return {"down": True}
    h.w.before = before
    gone_on(h, train(h, req))
    assert len(tried) == 2


@scenario
def go_on_and_the_newest_state_does_not_come(h):
    """The machine runs again and its state cannot be copied: it is stopped, not lost, and nothing is rented."""
    req = state_missing(h)
    h.w.press_start(555)
    for _ in range(2):
        error(train(h, req), "files-missing", False)
        assert h.w.rents == 1 and h.w.running() == [] and 555 in h.w.vast.instances and not h.w.deletes()


@scenario
def go_on_and_the_newest_state_is_gone(h):
    """The user deleted the machine: a new training begins, and a note says what is lost."""
    req = state_missing(h)
    h.w.before = None
    n = newest(h)
    h.w.vast.instances.clear()
    got = train(h, req)
    assert got[0] == 0 and h.w.rents == 2, got
    assert f"(step {n}) is not on this PC, and its machine does not exist any more" in notes(got), notes(got)


@scenario
def go_on_and_nobody_knows_the_newest_state(h):
    """The machine did not say which states it has: a new training begins, and a note says that."""
    def before(what, q):
        if what == "fetch" and is_state(q):
            return {"down": True}
        if what == "agent" and q["args"][0] == "files" and "states" in q["args"]:
            return {"code": 1, "out": "", "err": ""}
    h.w.before = before
    req = h.train_request(where=rent("stop"))
    stopped(h, train(h, req, {"stop_at": "train"}))
    (h.out / "STOP").unlink()
    h.w.before = None
    got = train(h, req)
    assert got[0] == 0 and h.w.rents == 2 and "could not say whether it has a newer saved state" in notes(got), got


def go_on_killed_at(point, then):
    def fn(h):
        """Killed while the machine the user started was used: the next command fetches first, then goes on."""
        req = state_missing(h, then)
        h.w.before = None
        h.w.press_start(555)
        assert train(h, req, {"kill_at": point})[0] == KILLED
        assert h.job()["state"] == "started" and h.w.running() == [555] and h.w.rents == 1
        gone_on(h, train(h, req))
        assert h.job()["rentals"][0]["state"] == ("deleted" if then == "delete" else "stopped"), h.job()
    fn.__name__ = f"go_on_after_a_kill_at_{point.replace('-', '_')}_{then}"
    scenario(fn)


go_on_killed_at("rental-running", "stop")
go_on_killed_at("rental-running", "delete")
go_on_killed_at("fetch", "stop")


# ---- a connection that lives and sends nothing


def hangs(what, when=lambda q: True):
    return lambda w, q: {"hang": True} if w == what and when(q) else None


PICTURES = staticmethod(lambda q: any("images/" in n for n in q["files"])).__func__


@scenario
def lora_fetch_hangs(h):
    """The copy is ended after half an hour, and the machine with it. Progress lines go on meanwhile."""
    use = held(h)
    h.w.before, h.w.pace = hangs("fetch", PICTURES), 90
    began = h.w.clock.t
    got = lora(h, lora_request(h, use, "stop"))
    error(got, "failed", True)
    assert "the copy was ended" in got[2] and h.w.clock.t - began < 7200
    assert len([e for e in got[1] if e["event"] == "progress" and e["text"] == "Fetching the test pictures"]) >= 1
    job = job_of(h.root / "test")
    assert h.w.running() == [] and job["state"] == "ended" and job["rentals"][0]["state"] == "stopped", job


@scenario
def lora_stop_and_the_fetch_hangs(h):
    """After a Stop it has what is left of the five minutes."""
    req = lora_request(h, held(h))
    seen = slow_proof(h, 1)
    count = h.w.before

    def before(what, q):
        count(what, q)
        return hangs("fetch", PICTURES)(what, q)
    h.w.before = before
    got = lora(h, req, {"stop_at": "test"})
    lora_stopped(h, got, "stopped")
    assert "the copy was ended" in got[2] and h.w.clock.t - seen["stop"] < 900, h.w.clock.t - seen["stop"]


def slow_pictures(h):
    """The pictures need some of the command's looks to come here."""
    def before(what, q):
        if what == "fetch" and PICTURES(q):
            q["slow"] = 4
    h.w.before = before


@scenario
def lora_fetch_is_slow(h):
    use = held(h)
    slow_pictures(h)
    got = lora(h, lora_request(h, use))
    lora_done(h, got, "deleted")
    assert "the copy was ended" not in got[2]


@scenario
def lora_stop_and_the_fetch_is_slow(h):
    """The Stop does not end the copy it waits for."""
    req = lora_request(h, held(h))
    slow_pictures(h)
    got = lora(h, req, {"stop_at": "test"})
    lora_stopped(h, got, "deleted")
    assert "the copy was ended" not in got[2] and came_here(h, "*_seed1.png")


@scenario
def lora_stop_while_a_copy_hangs(h):
    """The Stop comes while the photos are sent: it ends the copy at once."""
    req = lora_request(h, held(h))
    p, n = None, h.n
    h.w.before = hangs("send")
    p, n = h.start("run", "lora-test", req, test={"vast": h.w.config}, out=h.root / "test")
    kit.until(lambda: h.seen(n, "progress", text="Sending the reference photos"), 90)
    (h.root / "test" / "STOP").touch()
    got = h.end(p, n, timeout=TIME)
    assert got[0] == 3 and h.w.running() == [] and "the copy was ended" in got[2], got
    assert job_of(h.root / "test")["state"] == "ended"


@scenario
def hold_and_the_last_fetch_hangs(h):
    """The app's own downloads of the last save failed; the one this command makes itself hangs."""
    h.w.pace = 90

    def before(what, q):
        if what == "fetch" and any(n.endswith("mira_v1.safetensors") for n in q["files"]):
            sends = json.loads((h.w.home / "sends.json").read_text(encoding="utf-8"))["sends"]
            return {"hang": True} if sends[0]["state"] == "done" else {"down": True}
    h.w.before = before
    got = train(h, h.train_request(where=rent("hold")))
    error(got, "files-missing", False)
    assert "the copy was ended" in got[2]
    assert h.w.running() == [] and h.job()["state"] == "ended" and h.job()["rentals"][-1]["state"] == "stopped"


# ---- a machine that is far too slow is given up, and another one rented


MODEL = "the model"
SLOW = {"gets": [(MODEL, 26, 3)]}
FINE = {"gets": [(MODEL, 26, 60)]}
TOO_SLOW = "Machine 5 on vast.ai downloaded the model at only 3.0 MB/s. It is deleted."


def like(h, *each, offers=4):
    """What the machines are like, in the order in which they are rented."""
    h.w.each = list(each)
    h.w.pace = 60
    h.w.offer_more(offers)


def states(h) -> list[str]:
    return [r["state"] for r in h.job()["rentals"]]


def kept(h, got, then="deleted"):
    """Nothing was given up: the first machine did it all."""
    done(h, got, then)
    assert h.w.kills == [] and "too slow" not in notes(got) and "only" not in notes(got), got


def replaced(h, got, then="deleted", rents=2, **kw):
    """The first machine was given up and deleted, and the last one did it all."""
    done(h, got, then, rents=rents, **kw)
    assert states(h) == ["deleted"] * (rents - 1) + [then], h.job()
    assert h.w.took_offers == [100 + i for i in range(rents)] and 555 not in h.w.vast.instances


@scenario
def slow_then_fine(h):
    like(h, SLOW, FINE)
    began = h.w.clock.t
    got = train(h, h.train_request(where=rent()))
    replaced(h, got)
    assert h.w.kills == [555] and TOO_SLOW in notes(got), got
    says = [e for e in got[1] if e["event"] == "progress" and "Downloading the model: " in e["text"]]
    assert says and not any("done" in e or "total" in e for e in says), got  # (the launcher takes them for steps)
    first, second = json.loads((h.w.home / "rentals.json").read_text(encoding="utf-8"))["rentals"]
    # (its contract costs $0.60 an hour, more than the offer said; its traffic counts in full)
    used = 20 - second["limits"]["most"]
    assert first["limits"]["most"] == 20 and 5 + 0.6 * 10 / 60 < used < 5 + 0.6 * (h.w.clock.t - began) / 3600, used
    assert not h.w.machines_file.exists() or "ignored" not in h.w.machines_file.read_text(encoding="utf-8")


@scenario
def slow_three_times(h):
    like(h, SLOW, SLOW, SLOW)
    req = h.train_request(where=rent(mostCost=40))
    got = train(h, req)
    assert "3 rented machines" in error(got, "failed", True)
    assert states(h) == ["deleted"] * 3 and h.w.running() == [] and h.job()["state"] == "ended"
    replaced(h, train(h, req), rents=4)  # (a Resume leaves the three out)


@scenario
def slow_but_just_fast_enough(h):
    """35 GB may take 2350 seconds; at this rate they need 2260."""
    like(h, {"gets": [("the text encoder", 9, 15.5), (MODEL, 26, 15.5)]})
    kept(h, train(h, h.train_request(where=rent())))


@scenario
def slow_in_a_stall(h):
    """A good machine that stands nearly still for two and a half minutes."""
    like(h, {"gets": [(MODEL, 40, lambda s: 0.5 if 330 <= s < 480 else 41)]})
    h.w.pace = 30
    kept(h, train(h, h.train_request(where=rent())))


@scenario
def slow_and_silent(h):
    """A machine that does not answer is not a slow one: that time does not count."""
    like(h, {"gets": [(MODEL, 26, lambda s: 20 if s < 400 or s > 1300 else 0)]})
    h.w.quiet = (h.w.clock.t + 500, h.w.clock.t + 1700)
    kept(h, train(h, h.train_request(where=rent())))


@scenario
def slow_other_work_between(h):
    like(h, {"gets": [("the text encoder", 9, 30), ("caching text embeddings", 3000), (MODEL, 26, 30)]})
    kept(h, train(h, h.train_request(where=rent())))


@scenario
def slow_small_files(h):
    """They come from other servers: only the time for all of them counts."""
    like(h, {"gets": [("the VAE", 0.3, 0.4), ("the face model", 0.9, lambda s: 0.05 if s < 600 else 9), (MODEL, 26, 60)]})
    kept(h, train(h, h.train_request(where=rent())))


@scenario
def slow_in_mb(h):
    like(h, {"gets": [(MODEL, 26, 3, "MB")]}, FINE)
    got = train(h, h.train_request(where=rent()))
    replaced(h, got)
    assert TOO_SLOW in notes(got)


@scenario
def slow_without_numbers(h):
    """Tries that say no size: only the time for all of it decides."""
    like(h, {"gets": [(MODEL, 26, 0, "tries")]}, FINE)
    got = train(h, h.train_request(where=rent()))
    replaced(h, got)
    assert "was not through with the download of the model after" in notes(got), got


@scenario
def slow_and_it_failed(h):
    """A run that failed in the middle of a download is a failure, however slow it was: its last stage stays."""
    like(h, dict(SLOW, fails=280), FINE)
    got = train(h, h.train_request(where=rent()))
    assert "broke off" in error(got, "failed")
    assert h.w.puts == 1 and h.w.running() == [] and h.w.kills == [] and h.job()["state"] == "ended"


@scenario
def slow_after_it_trained(h):
    """Another model that it gets later: the training is not thrown away."""
    like(h, {})
    h.w.gets_later = [("the upscaler", 9, lambda s: 0.5 if s < 900 else 60)]
    got = train(h, h.train_request(where=rent()))
    kept(h, got)
    said = [e["text"] for e in got[1] if e["event"] == "progress" and "Downloading the upscaler: 0." in e["text"]]
    assert len(set(said)) > 5, got  # (it was seen for long enough to be called too slow)


@scenario
def slow_with_a_carried_state(h):
    """A run that goes on from a state starts above 0. It has trained nothing yet, and the state is here."""
    like(h, {}, SLOW, FINE)
    req = h.train_request(where=rent())
    stopped(h, train(h, req, {"stop_at": "train"}))
    (h.out / "STOP").unlink()
    got = train(h, req)
    assert got[0] == 0 and h.w.kills == [556] and h.w.took_offers == [100, 100, 101], got
    assert states(h) == ["deleted"] * 3 and notes(got).count("goes on from step") == 2, got
    items = h.result()["items"]
    assert (h.out / items[0]["file"]).read_bytes() == b"lora 2 of 555"
    assert (h.out / items[-1]["file"]).read_bytes() == b"lora end of 557"


def late(step, then="delete", state="deleted"):
    def fn(h):
        like(h, {"late": step}, {})
        got = train(h, h.train_request(where=rent(then)))
        replaced(h, got, state)
        assert h.w.kills == [] and jv.LATE[step] in notes(got), got
    fn.__name__ = f"late_{step}_{then}"
    scenario(fn)


late("boot")
late("setup")
late("boot", "hold", "running")
late("setup", "stop", "stopped")


@scenario
def late_twice(h):
    like(h, {"late": "boot"}, {"late": "setup"})
    got = train(h, h.train_request(where=rent()))
    assert "not ready in time" in error(got, "failed", True)
    assert states(h) == ["deleted"] * 2 and h.w.running() == [] and h.job()["state"] == "ended"


@scenario
def late_then_slow_then_fine(h):
    """Only two late ones in a row point at something else."""
    like(h, {"late": "boot"}, SLOW, FINE)
    replaced(h, train(h, h.train_request(where=rent(mostCost=40))), rents=3)


@scenario
def late_and_the_price_is_unknown(h):
    """The contract's price was never read: a failure of that step, not a slow machine. Nothing else is rented."""
    like(h, {"price": 0, "late": "boot"}, {})
    got = train(h, h.train_request(where=rent()))
    assert "price could not be checked" in error(got, "failed", True)
    assert h.w.puts == 1 and h.w.running() == [] and h.job()["state"] == "ended"


@scenario
def late_and_the_price_is_too_high(h):
    like(h, {"price": 2.5, "late": "boot"}, {})
    got = train(h, h.train_request(where=rent()))
    assert "does not fit the approval" in error(got, "failed", True) and h.w.puts == 1 and h.w.running() == []


@scenario
def late_and_not_watched(h):
    """This PC slept in between: nobody knows whether the machine was late."""
    like(h, {"late": "boot"}, {})
    slept = []

    def before(what, q):
        if what == "tick" and h.w.rents and not slept and h.w.clock.t > vast_world.START + 300:
            slept.append(True)
            q["seconds"] = 600
    h.w.before = before
    got = train(h, h.train_request(where=rent()))
    assert slept and "did not start within 25 minutes" in error(got, "failed", True)
    assert h.w.puts == 1 and h.w.running() == [] and h.job()["state"] == "ended"


def late_without_network(step, minutes, seconds=480, state="deleted"):
    def fn(h):
        """This PC has no network when the time is over: that says nothing about the machine."""
        like(h, {"late": step}, {})
        h.w.no_net = (h.w.clock.t + minutes * 60, h.w.clock.t + minutes * 60 + seconds)
        got = train(h, h.train_request(where=rent()))
        assert "within" in error(got, "failed", True) and "slow" not in notes(got), got
        assert h.w.puts == 1 and h.w.running() == [] and h.job()["state"] == "ended" and states(h) == [state], h.job()
        assert not (h.out / ".work" / "slow.json").exists()
    fn.__name__ = f"late_{step}_without_network_{state}"
    scenario(fn)


late_without_network("boot", 22)
late_without_network("setup", 42)
# (longer than an ending waits for a machine that does not answer: the app stops it then, as ever)
late_without_network("boot", 20, 900, "stopped")


@scenario
def late_and_followed_by_a_resume(h):
    """The command that comes later did not see the whole step."""
    like(h, {"late": "setup"}, {})
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_after": 20})[0] == KILLED
    assert "was not ready on the instance" in error(train(h, req), "failed", True)
    assert h.w.puts == 1 and h.w.running() == []


@scenario
def slow_then_hold(h):
    """The slow one is deleted whatever was approved for the end: it made nothing."""
    like(h, SLOW, FINE)
    replaced(h, train(h, h.train_request(where=rent("hold"))), "running")


@scenario
def slow_then_stop(h):
    like(h, SLOW, FINE)
    replaced(h, train(h, h.train_request(where=rent("stop"))), "stopped")


@scenario
def slow_and_not_proven(h):
    """A file there that cannot be fetched: the machine is only stopped, and nothing else is rented until the next start."""
    like(h, SLOW, FINE)
    h.w.odd_file = "never"
    req = h.train_request(where=rent())
    got = train(h, req)
    says = error(got, "rental-left")
    assert "should be deleted" in says and "per day until it is deleted" in says, says
    assert states(h) == ["stopped"] and h.job()["state"] == "ended" and h.w.puts == 1 and h.w.running() == []
    h.w.odd_file = False
    got = train(h, req)
    assert got[0] == 0 and h.w.took_offers == [100, 101] and states(h) == ["stopped", "deleted"], got
    assert "could not say whether" not in notes(got) and [i["id"] for i in h.result()["items"]] == SAVES


@scenario
def slow_and_it_trains_by_the_resume(h):
    """Killed before its run was: the training went on, so the machine is kept."""
    like(h, SLOW, FINE)
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "before-kill"})[0] == KILLED
    assert h.w.kills == [] and h.job()["state"] == "started"
    h.w.machines[555].gets = [(MODEL, 1, 60)]
    h.w.tick(120)
    assert h.w.machines[555].jobs["mira_v1"]["stage"] == "training"
    kept(h, train(h, req))


@scenario
def slow_and_it_finished_by_the_resume(h):
    like(h, SLOW, FINE)
    req = h.train_request(where=rent("hold"))
    assert train(h, req, {"kill_at": "before-kill"})[0] == KILLED
    h.w.machines[555].gets = [(MODEL, 1, 60)]
    h.w.tick(900)
    assert h.w.machines[555].running is None
    kept(h, train(h, req), "running")


@scenario
def slow_and_silent_at_the_resume(h):
    """No answer: it is followed as ever, and asked again as soon as it answers."""
    like(h, SLOW, FINE)
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "before-kill"})[0] == KILLED
    h.w.quiet = (h.w.clock.t, h.w.clock.t + 400)
    h.w.look()
    replaced(h, train(h, req))


def slow_killed(point, then="delete", state="deleted"):
    def fn(h):
        like(h, SLOW, FINE)
        req = h.train_request(where=rent(then))
        assert train(h, req, {"kill_at": point})[0] == KILLED
        assert h.w.rents == 1
        replaced(h, train(h, req), state)
    fn.__name__ = f"slow_killed_{point.replace('-', '_')}_{then}"
    scenario(fn)


for _point in ("before-kill", "after-kill", "asked-delete", "before-delete", "after-delete", "writing-deleted", "rental-deleted",
               "ended"):
    slow_killed(_point)
slow_killed("after-kill", "hold", "running")
slow_killed("after-kill", "stop", "stopped")
slow_killed("asked-delete", "stop", "stopped")


@scenario
def slow_and_an_error_after_the_kill(h):
    """No machine is left running with a dead run."""
    like(h, SLOW, FINE)
    req = h.train_request(where=rent())
    got = train(h, req, {"break_delete": True})
    error(got, "failed")
    assert h.w.kills == [555] and h.w.running() == [] and h.job()["state"] == "ended" and states(h) == ["stopped"], got
    assert train(h, req)[0] == 0 and h.w.took_offers == [100, 101]


@scenario
def slow_and_its_end_is_not_confirmed(h):
    """Neither the delete nor a stop: it may still cost money, so the job stays open and nothing else is rented."""
    like(h, SLOW, FINE)
    h.w.no_stop = h.w.no_delete = True
    req = h.train_request(where=rent())
    for _ in range(2):  # (a Resume goes on with the same machine)
        says = error(train(h, req), "rental-left")
        assert "may still be running" in says and h.w.puts == 1 and h.w.running() == [555], says
        assert h.job()["state"] == "started" and states(h) == ["running"], h.job()
    h.w.no_stop = h.w.no_delete = False
    got = train(h, req)
    if got[0]:  # (it was told to stop by then, and a stopped machine is not deleted)
        error(got, "rental-left")
        assert states(h) == ["stopped"] and h.w.puts == 1 and h.w.running() == []
        got = train(h, req)
    assert got[0] == 0 and h.w.took_offers == [100, 101], got


@scenario
def slow_and_cheaper_than_offered(h):
    """The higher one of the two prices counts: the offer's, here."""
    like(h, dict(SLOW, price=0.2), FINE)
    began = h.w.clock.t
    replaced(h, train(h, h.train_request(where=rent())))
    first, second = json.loads((h.w.home / "rentals.json").read_text(encoding="utf-8"))["rentals"]
    used = 20 - second["limits"]["most"]
    assert 5 + 0.5 * 5 / 60 < used < 5 + 0.5 * (h.w.clock.t - began) / 3600
    minutes = (used - 5) * 60 / 0.5
    assert abs(minutes - round(minutes)) < 0.01, "whole minutes at the offer's price"


@scenario
def slow_and_the_kill_is_lost(h):
    like(h, SLOW, FINE)
    h.w.deaf_kills = 2
    replaced(h, train(h, h.train_request(where=rent())))
    assert h.w.kills == [555]


def never_asked(h):
    """The app was not told to end the machine."""
    for x in json.loads((h.w.home / "sends.json").read_text(encoding="utf-8"))["sends"]:
        assert x["state"] != "cancelled" and not (x.get("flow") or {}).get("end"), x


TRAINS = [(MODEL, 1, 60)]  # what is left of the download is through soon


@scenario
def slow_and_it_trains_before_the_second_kill(h):
    """The first kill was lost. The machine is asked before the next one, and by then its run trains: it is kept."""
    like(h, SLOW, FINE)
    h.w.deaf_kills, h.w.after_deaf = 1, TRAINS
    got = train(h, h.train_request(where=rent()))
    kept(h, got)
    assert h.w.deaf_kills == 0 and h.w.puts == 1 and sum("--kill" in c for c in h.w.machines[555].calls) == 1


@scenario
def slow_and_the_kills_are_lost_until_a_resume(h):
    """No kill arrived before the command was ended by force: no ending may go on that stops the training later."""
    like(h, SLOW, FINE)
    h.w.deaf_kills = 99
    req = h.train_request(where=rent())
    assert train(h, req, {"kill_at": "after-kill-3"})[0] == KILLED
    assert h.w.kills == [] and h.w.deaf_kills == 96 and h.w.running() == [555] and states(h) == ["running"]
    never_asked(h)
    h.w.machines[555].gets = TRAINS
    h.w.tick(120)
    assert h.w.machines[555].jobs["mira_v1"]["stage"] == "training"
    h.w.gets_later = [("the upscaler", 9, 10)]  # (15 minutes: longer than an ending would have waited for the run)
    got = train(h, req, {"kill_at": "asked-delete"})
    kept(h, got)


@scenario
def slow_and_the_answer_of_the_kill_is_lost(h):
    """It did arrive: the machine says so, and then it is deleted."""
    like(h, SLOW, FINE)
    h.w.mute_kills = 1
    got = train(h, h.train_request(where=rent()))
    replaced(h, got)
    assert h.w.kills == [555] and TOO_SLOW in notes(got), "with what was measured"


@scenario
def slow_and_no_kill_ever_arrives(h):
    """Nothing is asked of the app then, and the approved hours end it as ever."""
    like(h, {"gets": [(MODEL, 26, 0.5)]}, FINE)
    h.w.deaf_kills, h.w.cap = 10 ** 6, 150
    got = train(h, h.train_request(where=rent(hours=2)))
    assert "approved hours are over" in notes(got) and h.w.kills == [] and h.w.puts == 1, got
    assert h.w.running() == [] and h.job()["state"] == "ended" and states(h) == ["deleted"], (got, h.job())
    assert h.w.clock.t * 1000 < h.job()["rentals"][0]["timerEndsAt"], "before the machine's own timer"
    assert 30 < 10 ** 6 - h.w.deaf_kills < 90, "a kill a minute at most, in an hour and a half"


@scenario
def slow_and_a_kill_that_did_nothing(h):
    """The machine said that the run is over, and it goes on and trains: it saves, and what it made is not lost."""
    like(h, SLOW, FINE)
    h.w.false_kills = 1
    req = h.train_request(where=rent())
    seen = []

    def before(what, q):
        if what == "agent" and "--kill" in q["args"]:
            seen.append(True)
            h.w.machines[555].gets = TRAINS if len(seen) == 1 else h.w.machines[555].gets
            h.w.slow_from = 4
    h.w.before = before
    got = train(h, req)
    m = h.w.machines[555]
    assert len(seen) == 1 and h.w.kills == [] and h.w.puts == 1, got
    assert any(c[0] == "stop" and "--kill" not in c for c in m.calls), "the saving Stop"
    assert any(p.endswith("mira_v1.safetensors") for p in m.out) and h.w.running() == [], (got, h.job())
    assert got[0] == 0 and states(h) == ["deleted"], (got, h.job())
    assert (h.out / h.result()["items"][-1]["file"]).read_bytes() == b"lora end of 555", "deleted only once its save was here"


def slow_and_stop(then):
    def fn(h):
        """Stop while the machine is given up."""
        like(h, SLOW, FINE)
        h.w.no_delete = True

        def before(what, q):
            if what == "web" and q["method"] == "DELETE":
                (h.out / "STOP").touch()
        h.w.before = before
        req = h.train_request(where=rent(then))
        got = train(h, req)
        stopped(h, got)
        assert h.w.puts == 1 and h.w.kills == [555]
        h.w.no_delete, h.w.before = False, None
        (h.out / "STOP").unlink()
        assert train(h, req)[0] == 0 and h.w.took_offers == [100, 101]
    fn.__name__ = f"slow_and_stop_{then}"
    scenario(fn)


slow_and_stop("delete")
slow_and_stop("stop")


@scenario
def slow_and_no_money_left(h):
    """What is left does not pay for another whole rental: that is said at once, not looked for in lookHours."""
    like(h, SLOW, FINE)
    began = h.w.clock.t
    got = train(h, h.train_request(where=rent(mostCost=12, lookHours=24)))
    says = error(got, "over-limit")
    assert "too slow" in says and "of the approved $12.00" in says, says
    assert h.w.puts == 1 and states(h) == ["deleted"] and h.w.clock.t - began < 7200


@scenario
def slow_and_offered_again(h):
    """Only the same machine and another one of its host are there: neither is taken, now or by a Resume."""
    like(h, SLOW, FINE)
    h.w.vast.offers = [h.w.offer(100), h.w.offer(101, machine_id=77)]
    req = h.train_request(where=rent())
    says = error(train(h, req), "no-offer", True)
    assert "No other machine" in says and "was too slow" in says, says
    error(train(h, req), "no-offer", True)
    assert h.w.puts == 1 and h.w.running() == []
    h.w.offer_more(2)
    replaced(h, train(h, req))


@scenario
def slow_and_looked_for_anew(h):
    """The time to look for another machine starts with the end of the slow one."""
    like(h, {"gets": [(MODEL, 26, 3)]}, FINE)
    h.w.vast.offers = [h.w.offer(100)]
    h.w.offers_at = (h.w.clock.t + 4000, [h.w.offer(101, machine_id=15, host_id=16)])
    got = train(h, h.train_request(where=rent(lookHours=1)))
    replaced(h, got)


# ---- the approved hours, the clock, what vast.ai says


@scenario
def hold_and_the_hours_are_over(h):
    """The hours ended the training: its saves are the result, and no test could begin on the machine, so it is stopped."""
    h.w.slow_from, h.w.cap, h.w.pace = 4, 150, 90
    got = train(h, h.train_request(where=rent("hold", hours=2)))
    done(h, got, "stopped", ids=["step-000002", "step-000004", "final"])
    assert "approved hours" in notes(got) and "cannot be used for the next step" in notes(got)


@scenario
def stop_with_delete_and_the_clock_was_set_back(h):
    """The time of the first Stop is still to come: nobody knows how long ago it was, so no delete is begun anew."""
    req = h.train_request(where=rent("delete"))
    assert train(h, req, {"stop_at": "train", "kill_at": "fetch"})[0] == KILLED
    path = h.out / ".work" / "stop.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "at": h.w.clock.t + 7200}), encoding="utf-8")
    stopped(h, train(h, req))
    assert h.job()["rentals"][-1]["state"] == "stopped" and h.w.deletes() == 0


def not_at_rest(name, **status):
    def fn(h):
        """vast.ai's list alone looks like rest, and the machine may start by itself: it is told to stop."""
        use = held(h)
        h.w.forget("sends", "rentals")
        h.w.vast.instances[555].update(status)
        h.w.look()
        settled(h, end(h, [use], "delete"), "stopped")
        assert h.w.vast.of("PUT", "instances") and h.w.vast.instances[555]["intended_status"] == "stopped"
    fn.__name__ = f"end_forgotten_{name}"
    scenario(fn)


not_at_rest("and_it_waits_for_its_card", actual_status="exited", intended_status="running")
not_at_rest("and_its_state_is_empty", actual_status=None, intended_status="stopped")


@scenario
def delete_anyway_with_a_file_that_is_only_there(h):
    """It is named as gone for good, and not as being on a stopped machine."""
    h.w.odd_file = "never"
    use = held(h)
    got = end(h, [use], "delete")
    settled(h, got, "stopped", missing=["extra.bin"])
    assert "only on the stopped machine: mira_v1/extra.bin" in notes(got) and "per day" in notes(got)
    got = end(h, [use], "delete-anyway", 2)
    settled(h, got, "deleted", 2, missing=["extra.bin"])
    assert "the machine does not exist any more: mira_v1/extra.bin" in notes(got), notes(got)
    assert "stopped machine" not in notes(got) and "per day" not in notes(got)


@scenario
def lora_files_missing_says_how(h):
    h.w.odd_file = "never"
    message = error(lora(h, lora_request(h, held(h))), "files-missing", False)
    assert "start it in the Trainer (Rent GPUs), then fetch them in the workflow" in message, message


def test_the_pretend_world_sees_a_key_that_is_used_twice(tmp_path):
    w = vast_world.World(tmp_path)

    def put(label, key):
        (w.home / "rentals.json").write_text(json.dumps({"rentals": [], "intents": [
            {"label": label, "limits": {"key": key} if key else None}]}), encoding="utf-8")
        w.refuse_rents = 1
        w.do("web", {"method": "PUT", "url": "https://console.vast.ai/api/v0/asks/1/", "data": json.dumps({"label": label}),
                     "headers": {"Authorization": f"Bearer {vast_world.tm.KEY}"}})
    try:
        put("rulz-trainer-1", "a")
        put("rulz-trainer-2", "b")
        w.checks()
        put("rulz-trainer-3", "a")
        with pytest.raises(AssertionError):
            w.checks()
        w.keys.pop()
        w.vast.calls.pop()
        w.checks()
        put("rulz-trainer-4", None)
        with pytest.raises(AssertionError):
            w.checks()
    finally:
        w.close()


# ---- the machine's side of a test: test-start --keep-done


@pytest.fixture
def agent(tmp_path, monkeypatch):
    sys.path.insert(0, str(kit.APP / "scripts" / "vast"))
    import rulz_agent

    d = tmp_path / "output" / "_tests" / "t1"
    d.mkdir(parents=True)
    started, shown = [], []

    class Popen:
        pid = 1234

        def __init__(self, args, **kw):
            started.append(args)
    monkeypatch.setattr(rulz_agent, "job_process", lambda: None)
    monkeypatch.setattr(rulz_agent, "tests_root", lambda: tmp_path / "output" / "_tests")
    monkeypatch.setattr(rulz_agent, "show", shown.append)
    monkeypatch.setattr(rulz_agent.subprocess, "Popen", Popen)
    return rulz_agent, d, started, shown


def test_a_test_goes_on_with_keep_done(agent):
    rulz_agent, d, started, _ = agent
    (d / "status.json").write_text(json.dumps({"test_id": "t1", "state": "stopped", "error": "x", "done": 3}), encoding="utf-8")
    (d / "STOP").touch()
    with pytest.raises(rulz_agent.Refused, match="already ran"):
        rulz_agent.start_test_locked({"test_id": "t1"})
    assert not started and (d / "STOP").exists()
    assert rulz_agent.start_test_locked({"test_id": "t1"}, keep=True) == 0
    assert started[0][-1] == "--keep-done" and not (d / "STOP").exists()
    status = json.loads((d / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "queued" and status["error"] is None and status["pid"] == 1234 and status["done"] == 3


def test_a_test_that_is_done_is_not_started_again(agent):
    rulz_agent, d, started, shown = agent
    (d / "status.json").write_text(json.dumps({"test_id": "t1", "state": "done"}), encoding="utf-8")
    assert rulz_agent.start_test_locked({"test_id": "t1"}, keep=True) == 0
    assert not started and shown == [{"test_id": "t1", "state": "done"}]
    args = rulz_agent.parser().parse_args(["test-start", "--keep-done"])
    assert args.keep_done and not rulz_agent.parser().parse_args(["test-start"]).keep_done


# ---- the parts no scenario reaches: the real ssh program of a copy, and what is written into job.json


@pytest.fixture
def rent_part(tmp_path, monkeypatch):
    """jobs_rent with a job that only counts; its copies run this Python in the place of ssh."""
    monkeypatch.setenv("RULZ_VAST_HOME", str(tmp_path / "vast"))
    from rulztrainer import jobs_rent as jr

    monkeypatch.setattr(jr, "BEAT", 0.05)
    said, wrote = [], []
    job = SimpleNamespace(progress=said.append, wait=lambda s: None, rental=lambda key, **kw: wrote.append(kw))
    r = object.__new__(jr.Rentals)
    r.job, r.v, r._stopped_here = job, SimpleNamespace(remote=jr.modules().remote), {}
    return jr, r, said, wrote


class Target:
    def __init__(self, code, *args):
        self.args, self.procs = [sys.executable, "-c", code, *map(str, args)], []

    def command(self, shell, in_folder=True):
        self.shell = shell
        return self.args


def copy_threads():
    return [t for t in threading.enumerate() if t.name == "rulz-copy" or "watch" in t.name or "feed" in t.name]


SILENT = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(120)"


@pytest.mark.parametrize("how", ["fetch", "send"])
def test_a_silent_copy_is_ended_at_its_deadline(rent_part, tmp_path, how):
    jr, r, said, _ = rent_part
    target, pid = Target(SILENT, tmp_path / "pid"), tmp_path / "pid"
    big = tmp_path / "ref.png"
    big.write_bytes(b"x" * 5_000_000)  # (more than the pipe holds)
    work = {"fetch": lambda: jr.fetcher(r.v)(target, "/out", ["a.png"], tmp_path / "here"),
            "send": lambda: jr.sender(r.v)(target, [(big, "ref.png")], "datasets/x", hidden=False)}[how]
    began = time.monotonic()
    with pytest.raises(jr.Overdue):
        r.within(3, work, "Fetching")
    assert time.monotonic() - began < 30 and said and pid.exists()
    assert rj.program(int(pid.read_text())) is None, "the ssh program is gone"
    assert not copy_threads()


def test_a_stop_ends_a_copy(rent_part, tmp_path):
    jr, r, _, _ = rent_part
    target, pid = Target(SILENT, tmp_path / "pid"), tmp_path / "pid"

    def look():
        if pid.exists() and pid.read_text():
            raise rj.Stopped()
    with pytest.raises(rj.Stopped):
        r.within(60, lambda: jr.fetcher(r.v)(target, "/out", ["a.png"], tmp_path / "here"), "Fetching", look)
    assert rj.program(int(pid.read_text())) is None and not copy_threads()


def test_a_copy_that_was_ended_between_two_files_is_no_whole_one(rent_part, tmp_path):
    """What came is a good archive, so only the cut says that more was to come."""
    jr, r, _, _ = rent_part
    (tmp_path / "a.png").write_bytes(b"a" * 1000)
    pack = ("import sys, tarfile, time; t = tarfile.open(fileobj=sys.stdout.buffer, mode='w|'); t.add(sys.argv[1], 'a.png'); "
            "t.close(); sys.stdout.flush(); sys.stdout.buffer.close(); time.sleep(120)")
    seen, extract = [], r.v.remote.extract

    def slow(*args, **kw):
        got = extract(*args, **kw)
        seen.append(jr.here.cut.wait(60))
        return got
    v = SimpleNamespace(remote=SimpleNamespace(extract=slow))
    with pytest.raises(jr.Overdue):
        r.within(2, lambda: seen.append(jr.fetcher(v)(Target(pack, tmp_path / "a.png"), "/out", ["a.png", "b.png"],
                                                      tmp_path / "here")), "x")
    assert seen == [True], "the copy did not answer as if it were through"


def test_the_copies_of_the_app_stay_its_own(rent_part):
    """Outside within() the Fleet's downloads and uploads are rulz_remote's, word for word."""
    jr, _, _, _ = rent_part
    asked = []
    v = SimpleNamespace(remote=SimpleNamespace(fetch=lambda *a, **kw: asked.append((a, kw)) or ["x"],
                                               send=lambda *a, **kw: asked.append((a, kw))))
    assert jr.fetcher(v)("t", "/out", ["x"], "here", progress=print) == ["x"]
    jr.sender(v)("t", [("a", "b")], "datasets", hidden=False, staged=True, marks={"b": "1"})
    jr.sender(v)("t", [("a", "b")], "datasets", hidden=False)
    assert asked == [(("t", "/out", ["x"], "here"), {"progress": print}),
                     (("t", [("a", "b")], "datasets", False), {"staged": True, "marks": {"b": "1"}, "progress": None}),
                     (("t", [("a", "b")], "datasets", False), {"staged": False, "marks": None, "progress": None})]


def test_a_copy_that_arrives(rent_part, tmp_path):
    jr, r, _, _ = rent_part
    (tmp_path / "there").mkdir()
    (tmp_path / "there" / "a.png").write_bytes(b"a" * 300_000)
    pack = ("import sys, tarfile; names = sys.stdin.read().split(); t = tarfile.open(fileobj=sys.stdout.buffer, mode='w|'); "
            "[t.add(sys.argv[1] + '/' + n, n) for n in names if n != 'gone.png']; t.close()")
    fetch = jr.fetcher(r.v)
    left = r.within(60, lambda: fetch(Target(pack, tmp_path / "there"), "/out", ["a.png", "gone.png"], tmp_path / "here"), "x")
    assert left == ["gone.png"] and (tmp_path / "here" / "a.png").read_bytes() == b"a" * 300_000
    unpack = "import sys, tarfile; tarfile.open(fileobj=sys.stdin.buffer, mode='r|').extractall(sys.argv[1], filter='data')"
    target = Target(unpack, tmp_path / "sent")
    r.within(60, lambda: jr.sender(r.v)(target, [(tmp_path / "there" / "a.png", "ref_001.png")], "datasets/x y", hidden=False), "x")
    assert (tmp_path / "sent" / "ref_001.png").stat().st_size == 300_000 and "'datasets/x y'" in target.shell
    with pytest.raises(SystemExit):
        r.within(60, lambda: jr.sender(r.v)(Target("import sys; sys.exit(3)"), [(tmp_path / "there" / "a.png", "a.png")], "x",
                                            hidden=False), "x")
    assert not copy_threads() and tarfile


def test_the_fleet_of_a_command_uses_the_copies_that_can_be_ended(rent_part, monkeypatch):
    jr, _, _, _ = rent_part
    monkeypatch.setattr(jr, "market", lambda v: v.market.Market(api=v.market.Api(opener=None, key="")))
    fleet = jr.build(jr.modules()).fleet
    assert fleet.fetch.__module__ == fleet.send.__module__ == "rulztrainer.jobs_rent"


def test_a_look_that_failed_says_nothing(rent_part):
    jr, r, _, wrote = rent_part
    r.known = lambda key: {"instance": 5, "state": "stopped", "timerEndsAt": None}
    r._stopped_here["k"] = 1.0
    r.market = SimpleNamespace(stop_state=lambda iid: {"stopped": False, "status": "unknown", "known": False})
    assert r.still("k") is True and not wrote and "k" in r._stopped_here
    r.market = SimpleNamespace(stop_state=lambda iid: {"stopped": False, "status": "running", "known": True})
    assert r.still("k") is False and wrote == [{"state": "starting"}]  # (`running` needs the time of its timer)


def test_only_refused_rents_make_room(rent_part, tmp_path):
    jr, r, _, _ = rent_part
    long = r.job.long = rj.Long(tmp_path)

    def add(n, state):
        long.ask()
        long.rental(f"rulz-flow-{n:016x}", label=f"rulz-trainer-{n}", state=state, instance=n if state == "stopped" else None,
                    gpu="GPU", pricePerHour=0.5, diskPerDay=0.1, mostTraffic=1, startedAt=1_700_000_000_000, timerEndsAt=None)
        long.ended()
    for n in range(1, 20):
        add(n, "stopped" if n % 2 else "none")
    r.make_room()
    assert len(long.rentals) == 19, "there is room"
    add(20, "none")
    r.make_room()
    assert len(long.rentals) == 19 and [x["label"][13:] for x in long.rentals][:3] == ["1", "3", "4"]
    for n in range(30, 60):
        r.make_room()
        try:
            add(n, "stopped")
        except rj.JobError as e:
            assert "has rented 20 machines already" in e.message
            break
    assert [x["state"] for x in long.rentals] == ["stopped"] * 20, "none of these is ever dropped"


# ---- how a download is measured


@pytest.fixture
def load():
    """Looks at a download, one each 20 seconds."""
    def make(planned=26.0, hours=8.0):
        d, at = jv.Download("k", planned, hours), [1000.0]

        def look(have=None, size=26.0, name=MODEL, seconds=20.0, stage=None):
            at[0] += seconds
            return d.look(at[0], stage or f"Downloading {name}: {have:.2f} / {size:.2f} GB")
        return d, look
    return make


def feed(look, rate, seconds, start=0.0, **kw):
    """(seconds until it was too slow or None, GB) of a download at `rate` MB/s."""
    have = start
    for n in range(int(seconds // 20)):
        why = look(have, **kw)
        if why:
            return n * 20, why
        have += rate * 0.02
    return None, have


def test_the_forms_of_a_download():
    assert jv.piece("Downloading x: 1.02 / 9.35 GB") == ("x", 1.02, 9.35)
    assert jv.piece("Downloading x: 512 / 2048 MB") == ("x", 0.512, 2.048)
    assert jv.piece("Downloading x: 512 MB") == ("x", 0.512, None)
    for stage in ("Downloading x...", "Downloading x from Hugging Face (a/b)...", "Downloading x: attempt 2 of 4 (timed out: 5)"):
        assert jv.piece(stage) == ("x", None, None), stage
    assert jv.piece("Downloading x: y: 1.00 / 2.00 GB (50%)") == ("x: y", 1.0, 2.0)


def test_the_forms_are_what_the_downloads_really_say(monkeypatch, tmp_path):
    from rulztrainer import downloads

    said = []
    bar = downloads._reporting_tqdm("the model (26 GB)", lambda text, *a: said.append(text))(total=int(2e9), unit="B")
    bar.update(int(5e8))
    bar.close()
    assert [jv.piece(x) for x in said] == [("the model (26 GB)", 0.5, 2.0)], said

    class Answer(io.BytesIO):
        headers = {"Content-Length": "4000000"}
    for length, forms in (("4000000", ("x", 2.0, 4.0)), ("0", ("x", 2.0, None))):
        said.clear()
        Answer.headers = {"Content-Length": length}
        monkeypatch.setattr(downloads, "BLOCK_SIZE", 10000)
        monkeypatch.setattr(downloads.urllib.request, "urlopen", lambda *a, **kw: Answer(bytes(4000000)))
        downloads._urllib_fetch("https://x.test/a", tmp_path / "a.part", "x", lambda text, *a: said.append(text))
        name, have, size = forms
        assert (name, have / 1000, size and size / 1000) in [jv.piece(x) for x in said], said
        assert {jv.piece(x)[0] for x in said} == {"x"} and all(x.startswith(jv.DOWNLOADING) for x in said)


def test_too_slow_by_the_rate(load):
    _, look = load()
    at, why = feed(look, 3, 3000)
    assert at == 320 and "3.0 MB/s" in why  # (300 seconds, and a second look that says the same)
    assert feed(load()[1], 14, 1800)[0] is None, "26 GB in 1900 seconds"
    assert feed(load(planned=60)[1], 8, 3000)[0] is None, "there is time for more than this file"
    assert feed(load(hours=1)[1], 14, 1800)[0] == 320, "half of the approved time at most"
    assert feed(load(planned=None)[1], 3, 3000)[0] is None, "without the planned size only half of the approved time counts"


def test_a_file_that_is_nearly_through_is_waited_for(load):
    d, look = load()
    d.spent = 5000.0  # (the time for all of it is over)
    assert feed(look, 8, 1000, start=20.0)[0] == 320
    d, look = load()
    d.spent = 5000.0
    assert feed(look, 12, 500, start=20.0)[0] is None, "through after 500 seconds: less than five minutes once it was measured"


def test_what_starts_the_rate_anew(load):
    d, look = load()
    feed(look, 3, 300)
    assert look(0.1) is None and d.began == d.spent, "bytes that went down"
    feed(look, 3, 280)
    assert look(0.1, name="another", size=30.0) is None and d.before == 26.0 and d.whole == 30.0
    before = d.spent
    assert d.look(9e9, "Downloading another: 0.20 / 30.00 GB") is None and d.spent == before, "a long silence does not count"
    assert d.look(9e9 + 20, "caching latents") is None and d.at is None
    assert d.look(9e9 + 40, "Downloading another: 0.20 / 30.00 GB") is None and d.spent == before
    assert d.look(9e9, "Downloading another: 0.20 / 30.00 GB") is None and d.spent == before, "the clock was set back"


def test_small_and_silent_files_count_by_the_time_only(load):
    d, look = load(planned=1.0)
    assert feed(look, 0.1, 640, size=0.9)[0] is None  # (the time: 650 seconds)
    assert "after 11 minutes" in feed(look, 0.1, 100, size=0.9, start=0.07)[1]
    d, look = load(planned=1.0)
    said = [look(stage="Downloading x: attempt 2 of 4 (timed out)") for _ in range(40)]
    assert said.index(next(x for x in said if x)) == 34, "two looks after 650 seconds"


@pytest.mark.parametrize("change, ended", [
    ({}, True), ({"step": 4000}, True), ({"state": "error"}, False), ({"state": "lost"}, False), ({"loss": 0.1}, False),
    ({"avg_loss": 0.1}, False), ({"stage": "training"}, False), ({"send": "download"}, False), ({"ending": "stop"}, False),
    ({"ok": False}, False), ({"news": False}, False)])
def test_only_a_run_that_downloads_is_measured(tmp_path, change, ended):
    """An hour of looks at a download that stands still. (The machine itself is asked by kill_run().)"""
    change, looks = dict(change), [0.0]
    x, view = jv.Rented.__new__(jv.Rented), {"state": "running", "step": change.pop("send", "run"), "steps": []}
    ending = {"then": change.pop("ending"), "state": "going"} if "ending" in change else None
    snap = lambda: {"5": {"ok": change.get("ok", True), "polled": looks[0] if change.get("news", True) else 7.0}}  # noqa: E731
    x.job = SimpleNamespace(out=tmp_path, work=tmp_path, long=SimpleNamespace(app={"machine": 5, "fetch": 30}))
    x.approval, x.download, x.seen = {"hours": 8}, None, None
    x.r = SimpleNamespace(ending=lambda key: ending, fleet=SimpleNamespace(snapshots=snap), sync=lambda key: {"state": "running"},
                          v=SimpleNamespace(send=SimpleNamespace(FINAL=("done", "failed", "cancelled"))))
    x.reasons = {}
    rec = {"job": "a", "instance": 5, "state": "running", "stage": "Downloading x: 1.00 / 9.00 GB",
           **{k: v for k, v in change.items() if k in ("state", "loss", "avg_loss", "stage", "step")}}
    said = []
    for n in range(180):
        looks[0] = 1000.0 + 20 * n
        said.append(x.useless("k", view, dict(rec), {"state": "running"}))
        rec["stage"] = "Downloading x: 1.00 / 9.00 GB"  # (a run that has ever trained is not measured any more)
    assert any(said) is ended, said


def slow_part(**run):
    """A Rented whose machine answers with `run`; only what the gate and the way back need."""
    snap = {"ok": True, "job_running": True, "job": {"job": "a", "stage": "Downloading x: 1.00 / 9.00 GB"}, "jobs": [{"job": "a"}]}
    snap.update(run.pop("snap", {}))
    snap["job"] = {**snap["job"], **run}
    x = jv.Rented.__new__(jv.Rented)
    x.r = SimpleNamespace(look=lambda iid: snap, listing=lambda rec: {"train.log": 5}, newest_state=lambda rec: None)
    return x, {"job": "a", "instance": 5}


def test_the_machine_itself_is_asked_before_it_is_ended():
    def refuses(*a):
        raise SystemExit("no answer")
    x, rec = slow_part()
    assert x.doing(rec) == "fetches"
    x.r.listing = lambda rec: {"a_000002.safetensors": 5}
    assert x.doing(rec) == "works", "a save"
    x.r.listing = refuses
    assert x.doing(rec) is None
    x, rec = slow_part()
    x.r.newest_state = lambda rec: 4
    assert x.doing(rec) == "works", "a state of its own"
    x.r.look = refuses
    assert x.doing(rec) is None
    over = {"job_running": False, "jobs": [{"job": "a", "state": "ended"}]}
    for run, answer in (({"loss": 0.1}, "works"), ({"stage": "training"}, "works"), ({"stage": "caching latents"}, None),
                        ({"job": "b"}, None), ({"snap": {"ok": False}}, None), ({"snap": {"job_running": False}}, None),
                        ({"snap": {"jobs": [{"job": "a", "avg_loss": 0.2}]}}, "works"), ({"step": 4000}, "fetches"),
                        ({"snap": over}, "over"), ({"snap": {**over, "ok": False}}, None),
                        ({"snap": {**over, "jobs": [{"job": "a", "state": "ended", "avg_loss": 0.2}]}}, "works"),
                        ({"snap": {**over, "jobs": [{"job": "a", "state": "error"}]}}, None),
                        ({"snap": {**over, "jobs": [{"job": "b", "state": "ended"}]}}, None)):
        x, rec = slow_part(**dict(run))
        assert x.doing(rec) == answer, run


@pytest.mark.parametrize("says, marked, takes, over, sent, left", [
    ("fetches", False, True, True, 1, True), ("fetches", True, True, True, 1, True), ("fetches", False, False, False, 1, True),
    ("works", True, True, False, 0, False), ("works", False, True, False, 0, False), (None, True, True, False, 0, True),
    (None, False, True, False, 0, False), ("over", True, True, True, 0, True), ("over", False, True, False, 0, False)])
def test_a_run_is_killed_only_when_the_machine_says_that_it_downloads(tmp_path, says, marked, takes, over, sent, left):
    """`over`: its delete may be asked for; `left`: the mark is there afterwards."""
    from rulztrainer import jobs_rent as jr

    kills = []

    def stop_run(rec, kill=False):
        kills.append(kill)
        if not takes:
            raise RuntimeError("no answer")
    x = jv.Rented.__new__(jv.Rented)
    x.job = SimpleNamespace(out=tmp_path, work=tmp_path, long=SimpleNamespace(app={"machine": 5, "host": 6}))
    x.approval, x.download, x._kill_sent = {"hours": 8}, None, -1e18
    x.r, x.doing = SimpleNamespace(stop_run=stop_run), lambda rec: says
    if marked:
        jr.add_slow(x.job, "k", 5, 6)
    assert x.kill_run("k", {"job": "a"}) is over
    assert kills == [True] * sent and jr.is_slow(x.job, "k") is left
    x.kill_run("k", {"job": "a"})
    assert kills == [True] * sent, "not twice within a minute"


def test_nothing_is_rented_when_the_price_was_never_read(tmp_path):
    """The machine is gone, and nobody knows what is left of the money."""
    from rulztrainer import jobs_rent as jr

    said = []
    x = jv.Rented.__new__(jv.Rented)
    long = SimpleNamespace(app={"machine": 5, "host": 6}, ended=lambda: said.append("ended"), key="k")
    x.job = SimpleNamespace(long=long, note=lambda *a: said.append("note"), out=tmp_path, work=tmp_path)
    x.r = SimpleNamespace(known=lambda key: {"state": "deleted", "instance": 555}, price_known=lambda key: False, run=lambda view: None)
    x.kill_run = lambda key, rec: bool(jr.add_slow(x.job, key, 5, 6)) or True
    x.worked, x.reasons = lambda key, rec: False, {}
    x.mine, x.spent, x.lates, x.replaced = {}, 0.0, 0, 0
    x.end_slow = lambda *a: {}
    with pytest.raises(rj.JobError) as e:
        x.give_up("k", {"state": "running"}, {"job": "a"}, "was slow")
    assert e.value.code == "failed" and "price could never be read" in e.value.message and said == ["ended", "note"]


# ---- the scenarios


@pytest.fixture(scope="module")
def ran(request, tmp_path_factory):
    names = {i.callspec.params["name"] for i in request.session.items if i.name.startswith("test_vast[")}
    return kit.run_all({n: fn for n, fn in SCENARIOS.items() if n in names}, tmp_path_factory.mktemp("vast"))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_vast(ran, name):
    if ran[name] is not None:
        raise ran[name]
