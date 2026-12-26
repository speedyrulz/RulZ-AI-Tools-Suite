"""`train`, `lora-test` and `rental-end` on a rented vast.ai machine (rulztrainer/jobs_rent, jobs_vast, jobs_vast_test,
jobs_end; docs/workflow-steps.md in the suite repository, "On a rented machine"). The command runs as a real program with
its real Market, SendManager and Fleet over a pretend vast.ai (tests/trainer_jobs/vast_world.py). It is ended by force at
every point that matters and started again. What must never happen: a second rent for one key, a machine that runs with
nobody knowing, a result or a file that is lost. The scenarios run side by side when the module's tests start."""
import base64
import contextlib
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "trainer_jobs"))
import kit  # noqa: E402
import vast_world  # noqa: E402
from kit import rj  # noqa: E402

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


def train(h, req, test=None, out=None, timeout=110, verb="run"):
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
    got = h.end(p, n, timeout=90)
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
    assert got[0] == 0, got
    assert h.end(a, n, timeout=90)[0] == 0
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


def lora(h, req, test=None, verb="run", timeout=110):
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
    got = h.end(p, n, timeout=90)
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
    error(lora(h, lora_request(h, use, "stop"), timeout=170), "over-limit")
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


def end(h, keys, then, n=1, test=None, steps=None, timeout=110):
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
    got = h.end(p, n, timeout=90)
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
    stopped(h, h.end(p, n, timeout=90))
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
        """The finished step is asked for its result again: such a machine is not called held."""
        in_its_window(h)
        h.w.press_start(555)
        got = train(h, h.train_request(where=rent("hold"), source=h.root / "check"))
        done(h, got, "stopped")
        assert "cannot be used for the next step" in notes(got)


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


# ---- the scenarios


@pytest.fixture(scope="module")
def ran(request, tmp_path_factory):
    names = {i.callspec.params["name"] for i in request.session.items if i.name.startswith("test_vast[")}
    return kit.run_all({n: fn for n, fn in SCENARIOS.items() if n in names}, tmp_path_factory.mktemp("vast"))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_vast(ran, name):
    if ran[name] is not None:
        raise ran[name]
