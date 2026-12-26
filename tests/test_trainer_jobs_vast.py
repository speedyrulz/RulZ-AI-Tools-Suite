"""`train`, `lora-test` and `rental-end` on a rented vast.ai machine (rulztrainer/jobs_rent, jobs_vast, jobs_vast_test,
jobs_end; docs/workflow-steps.md in the suite repository, "On a rented machine"). The command runs as a real program with
its real Market, SendManager and Fleet over a pretend vast.ai (tests/trainer_jobs/vast_world.py). It is ended by force at
every point that matters and started again. What must never happen: a second rent for one key, a machine that runs with
nobody knowing, a result or a file that is lost. The scenarios run side by side when the module's tests start."""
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
    """Stop: the run saves and ends, its files come here, the machine is stopped. Resume is a new job with a new key
    that goes on from the saved state, and the first machine's saves belong to the result."""
    req = h.train_request(where=rent())
    got = train(h, req, {"stop_at": "train"})
    stopped(h, got)
    assert h.job()["rentals"][-1]["state"] == "stopped" and h.w.deletes() == 0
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
    h.w.no_stop = True
    (h.out / "STOP").touch()
    error(train(h, req), "rental-left")
    assert h.job()["state"] != "ended"
    h.w.no_stop = False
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


@scenario
def lora_stop(h):
    req = lora_request(h, held(h))
    got = lora(h, req, {"stop_at": "test"})
    assert got[0] == 3, got
    job = job_of(h.root / "test")
    assert job["state"] == "ended" and job["rentals"][0]["state"] == "stopped" and h.w.running() == []
    assert h.w.deletes() == 0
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
