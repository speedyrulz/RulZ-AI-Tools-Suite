"""A workflow's rental from rent to delete (scripts/vast/rulz_send.py, docs/vast-send-contract.md section 15), over
fakes: the real manager and Fleet, the real program with the hour limit on a fake machine, a fake vast.ai. Nothing here
rents or opens a connection."""
import os
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_fleet  # noqa: E402
import rulz_market as mk  # noqa: E402
import rulz_send as rs  # noqa: E402
import test_vast_boot_send as tb  # noqa: E402
import test_vast_cap as tc  # noqa: E402
import test_vast_market as tm  # noqa: E402
import test_vast_send as ts  # noqa: E402

KEY = "rulz-flow-9f3a51c27be04d18"
APPROVAL = {"gpus": ["RTX 5090"], "pricePerHour": 1.0, "hours": 8, "diskGb": 100, "mostTraffic": 1.0, "lookHours": 6,
            "mostCost": 12}
MINUTE, HOUR = 60, 3600


def limits(key=KEY, **change):
    return mk.approval_limits({**APPROVAL, **change}, 10, 1, key)


class StopVast(tc.Vast):
    def __call__(self, request, timeout=None):
        answer = super().__call__(request, timeout)
        if request.get_method() == "PUT":
            self.on_put()
        return answer


class FlowMachine(tb.BootMachine):
    """`out`: every file below output/ on the machine; a run that ends leaves one that no download asks for."""

    def __init__(self, iid, box=None):
        super().__init__(iid, box)
        self.out, self.problems, self.proofs, self.proof_answer = {}, [], 0, None
        self.times, self.has_output = {}, True

    def finish(self, state="done"):
        name = self.running
        super().finish(state)
        self.out[f"{name}/extra.bin"] = b"x" * 7

    def answer(self, args, config):
        if args[0] != "proof" or self.down:
            return super().answer(args, config)
        self.calls.append(tuple(args))
        self.proofs += "--list" not in args
        if self.proof_answer is not None:
            return self.proof_answer
        files = [{"path": p, "size": len(d), "mtime": self.times.get(p, 1), "sha256": hashlib.sha256(d).hexdigest()}
                 for p, d in self.out.items()]
        if "--list" in args:
            for f in files:
                del f["sha256"]
        return 0, {"v": 1, "complete": True, "files": files, "problems": self.problems, "base": "/out",
                   "output": self.has_output}, b""


PLAIN_RUN = ts.FakeRemote.run


class FlowRemote(tb.BootRemote):
    folder = "/workspace/RulzTrainer"

    def run(self, *args, **kwargs):
        if args[0] != rs.output_line(self.folder):
            return super().run(*args, **kwargs)
        done = PLAIN_RUN(self, *args, **kwargs)  # (what it prints: test_the_line_that_names_the_files)
        names = "".join(f"output/{p}\n" for p in self.machine.out)
        return done if done.returncode else SimpleNamespace(
            returncode=0, stdout=f"Welcome\nRULZ_OUT\n{names}RULZ_END\n".encode(), stderr=b"")


class FlowMarket(tb.BootMarket):
    def __init__(self, world):
        super().__init__(world)
        self.asked_with, self.price_says = [], ("ok", "")

    def rent(self, *args, **kwargs):
        self.asked_with.append(dict(kwargs))
        within = kwargs.get("limits")
        now = self.world.clock()
        if within:
            intent = {"label": f"rulz-trainer-{self.next_id}", "price": 0.9, "storage": 0.02, "gpu_name": "RTX 5090",
                      "created": now, "limits": within}
            try:
                kwargs["on_asked"](mk.rental_record(intent, "asked"))
            except Exception as e:  # noqa: BLE001
                raise mk.MarketError("called off", "aborted", True) from e
        self.world.within = within
        lost = self.lose_answer
        try:
            rental = super().rent(*args, **kwargs)
        finally:
            if within:
                extra = {"limits": within, "storage": 0.02, "created": now, "gpu_name": "RTX 5090"}
                (self.held if lost else self.rented[-1]).update(extra)
                for row in self.intent_rows:
                    row.update(extra, price=0.9)
        return rental

    def read_price(self, *args, **kwargs):
        ts.bound("market.read_price", mk.Market.read_price, self, *args, **kwargs)
        return self.price_says

    def check_intent(self, *args, **kwargs):
        ts.bound("market.check_intent", mk.Market.check_intent, self, *args, **kwargs)
        return {"found": False, "rental": None}

    def key_used(self, *args, **kwargs):
        got = ts.bound("market.key_used", mk.Market.key_used, self, *args, **kwargs)
        return any((r.get("limits") or {}).get("key") == got["key"] for r in self.rented + self.intent_rows)

    def rental_gone(self, *args, **kwargs):
        got = ts.bound("market.rental_gone", mk.Market.rental_gone, self, *args, **kwargs)
        next(r for r in self.rented if r["id"] == got["instance_id"])["destroyed"] = self.world.clock()

    def rental_back(self, *args, **kwargs):
        got = ts.bound("market.rental_back", mk.Market.rental_back, self, *args, **kwargs)
        next(r for r in self.rented if r["id"] == got["instance_id"])["destroyed"] = None

    def started_at(self, *args, **kwargs):
        ts.bound("market.started_at", mk.Market.started_at, self, *args, **kwargs)
        return None

    def destroy(self, *args, **kwargs):
        got = super().destroy(*args, **kwargs)
        self.world.machines[str(got["id"])].down = True
        return got


class FlowWorld(tb.BootWorld):
    def __init__(self, tmp_path, executor="inline"):
        self.within, self.vast_get = None, "ok"
        super().__init__(tmp_path, executor)
        self.market = FlowMarket(self)
        self.mgr = self.new_manager()

    def new_machine(self, iid, minutes):
        if not self.within:
            return super().new_machine(iid, minutes)
        box = None
        if minutes is not None:
            box = tc.CapBox(self.tmp / f"box{iid}", cap=self.within["cap"], get=self.vast_get, minutes=minutes,
                            clock=self.clock)
            box.vast.__class__ = StopVast
            box.vast.on_put = lambda: self.market.at_rest(iid)
        self.machines[str(iid)] = FlowMachine(iid, box)
        self.up(iid)

    @staticmethod
    def size_of(machine, name):
        if name in getattr(machine, "out", {}):
            return len(machine.out[name])
        return ts.World.size_of(machine, name)

    def send(self, then="hold", key=KEY, on_asked=None, **change):
        return self.mgr.rent_and_send("t1", self.config(), self.root, offer=ts.offer(), limits=limits(key, **change),
                                      then=then, on_asked=on_asked)["id"]

    def held(self, **kw):
        sid = self.send(**kw)
        assert self.run_to_end(sid)["state"] == "done", self.view(sid)
        return sid

    def end(self, then, key=KEY, confirm=None, limit=200):
        self.mgr.end_rental(key, then, confirm)
        for _ in range(limit):
            if self.mgr.ending(key)["state"] != "going":
                return self.mgr.ending(key)
            self.tick()
        raise AssertionError(f"never ended: {self.mgr.ending(key)}")

    def gone(self):
        self.until(lambda: self.mgr.rental(KEY)["state"] == "deleted", limit=8)

    def says(self, sid):
        return json.dumps(self.view(sid))


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("a test tried to reach the network")
    monkeypatch.setattr("urllib.request.urlopen", refuse)
    monkeypatch.setattr(mk, "_urlopen", refuse)
    for name in ("CONTAINER_ID", "CONTAINER_API_KEY", "VAST_CONTAINERLABEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ts, "FakeRemote", FlowRemote)


@pytest.fixture
def w(tmp_path):
    return FlowWorld(tmp_path)


def billed(w):
    """Every stop and destroy asked of vast.ai."""
    return [c[:2] for c in w.market.calls if c[0] in ("stop", "destroy")]


# ---------------------------------------------------------------- sends made by hand


def test_a_send_made_by_hand_asks_and_shows_what_it_always_did(w):
    sid = w.rent(after="stop")
    assert set(w.market.asked_with[0]) == {"boot_minutes"}
    assert "flow" not in w.view(sid) and "flow" not in w.mgr._raw(sid)
    assert w.run_to_end(sid)["state"] == "done" and billed(w) == [("stop", 500)] and w.m.box.__class__ is tb.Box
    assert not any(c[0] == "proof" for c in w.m.calls)


def test_hold_is_no_choice_of_a_send_made_by_hand(w):
    with pytest.raises(rs.SendError, match="leave running, stop or destroy"):
        w.rent(after="hold")
    assert w.market.of("rent") == [] and w.mgr.sends() == []
    sid = w.rent()
    with pytest.raises(rs.SendError, match="leave running, stop or destroy"):
        w.mgr.set_after(sid, "hold")


def test_hold_is_the_mildest_choice_and_downloads_like_a_destroy():
    assert rs.mildest(["hold", "leave"]) == "hold" and rs.mildest(["destroy", "stop", "hold"]) == "hold"
    rules = {k: "off" for k in rulz_fleet.DOWNLOAD_KINDS}
    assert rs.kinds_for("hold", rules) == rs.kinds_for("destroy", rules) != rs.kinds_for("stop", rules)


# ---------------------------------------------------------------- the rent


def test_the_caller_has_the_record_before_the_rent_and_can_call_it_off(w):
    asked = []

    def off(record):
        assert w.market.of("rent") == []
        asked.append(record)
        raise RuntimeError("the state could not be saved")
    with pytest.raises(mk.MarketError) as e:
        w.send(on_asked=off)
    assert e.value.definite and w.market.of("rent") == [] and w.mgr.sends() == [] and w.mgr.rental(KEY) is None
    assert asked[0]["state"] == "asked" and asked[0]["instance"] is None and asked[0]["pricePerHour"] == 0.9
    w.send()  # nothing was sent, so the same key is still good
    assert len(w.market.of("rent")) == 1


def test_a_start_key_rents_once(w):
    w.send()
    with pytest.raises(rs.SendError, match="never sent a second time"):
        w.mgr.rent_and_send("t2", w.config(), w.root, offer=ts.offer(), limits=limits(), then="hold")
    assert len(w.market.of("rent")) == 1


def test_a_price_over_the_approval_ends_the_rental_at_once(w):
    w.market.price_says = ("over", "it costs $1.200 per hour, more than the $1.000 allowed")
    sid = w.send()
    w.tick()
    view = w.view(sid)
    assert view["state"] == "failed" and "$1.200" in view["error"] and "is being ended" in view["error"]
    assert w.mgr.rental(KEY)["state"] != "deleted" and w.mgr.ending(KEY)["state"] == "going"
    w.gone()
    assert billed(w) == [("destroy", 500)] and w.mgr.rental(KEY)["state"] == "deleted"
    assert not w.sent and w.m.lines == []


def test_a_price_that_stays_unknown_for_5_minutes_ends_the_rental(w):
    w.market.price_says = ("unknown", "vast.ai does not show its price")
    sid = w.send()
    w.ticks(10)
    assert w.view(sid)["state"] == "waiting" and w.step(sid) in ("rent", "boot") and billed(w) == [] and w.m.lines == []
    w.restart()
    w.ticks(2)
    assert w.view(sid)["state"] == "failed" and "5 minutes" in w.view(sid)["error"] and billed(w) == [("destroy", 500)]


def test_a_price_that_shows_up_in_time_goes_on(w):
    w.market.price_says = ("unknown", "vast.ai does not show its price")
    sid = w.send()
    w.ticks(5)
    w.market.price_says = ("ok", "")
    assert w.run_to_end(sid)["state"] == "done" and billed(w) == []


def test_a_machine_that_cannot_read_itself_gets_nothing_and_is_deleted(w):
    w.vast_get = 401
    sid = w.send()
    w.ticks(6)
    assert w.step(sid) == "reach" and w.view(sid)["state"] == "waiting" and not w.sent
    w.until(lambda: w.view(sid)["state"] == "failed")
    w.gone()
    assert billed(w) == [("destroy", 500)] and not w.sent and w.mgr.rental(KEY)["state"] == "deleted"


def test_a_machine_without_the_hour_limit_gets_nothing(w):
    w.market.timer_state = "none"
    sid = w.send()
    w.until(lambda: w.view(sid)["state"] == "failed")
    assert billed(w) == [("destroy", 500)] and not w.sent


def test_a_lost_answer_is_unclear_until_the_machine_is_found_and_ended(w):
    w.market.lose_answer = True
    with pytest.raises(mk.MarketError):
        w.send()
    assert w.mgr.rental(KEY)["state"] == "unclear" and w.mgr.rental(KEY)["instance"] is None
    w.mgr.end_rental(KEY, "delete")
    w.ticks(2)
    assert w.mgr.ending(KEY)["state"] == "going" and billed(w) == []
    w.market.answer_found()
    w.until(lambda: w.mgr.ending(KEY)["state"] == "done")
    assert billed(w) == [("destroy", 500)] and len(w.market.of("rent")) == 1


def test_a_lost_answer_nobody_finds_is_never_called_ended(w):
    w.market.lose_answer = True
    with pytest.raises(mk.MarketError):
        w.send()
    w.market.intent_rows[0]["state"] = "unresolved"
    end = w.end("delete")
    assert end["state"] == "failed" and end["error"] == "unclear" and end["rental"]["state"] == "unclear"


# ---------------------------------------------------------------- hold


def test_a_held_machine_keeps_running_with_its_guards_on_and_everything_downloaded(w):
    sid = w.send()
    assert w.mgr.rental(KEY)["state"] == "starting" and w.mgr.rental(KEY)["timerEndsAt"] is None
    began = w.clock.t
    done = w.run_to_end(sid)
    assert done["state"] == "done" and billed(w) == [] and w.m.watchdog["armed"]
    assert "disarm" not in w.m.watch_calls and w.mgr._offs() == []
    assert {f.rsplit("/", 1)[-1] for _, files in w.fetched for f in files} >= {
        f"{k}.bin" for k in rulz_fleet.DOWNLOAD_KINDS if k != "states"}
    rental = w.mgr.rental(KEY)
    assert rental == {"key": KEY, "label": "rulz-trainer-500", "state": "running", "instance": 500, "gpu": "RTX 5090",
                      "pricePerHour": 0.9, "diskPerDay": pytest.approx(0.48), "mostTraffic": 1.0,
                      "startedAt": pytest.approx(began * 1000, abs=60_000), "timerEndsAt": rental["timerEndsAt"],
                      "held": True}
    assert abs(rental["timerEndsAt"] / 1000 - (began + 8.5 * HOUR)) <= 120
    assert done["flow"]["key"] == KEY and w.fleet.read()["instances"]["500"]["reserved"] == sid


def test_what_would_undo_a_hold_is_refused(w):
    sid = w.send()
    w.ticks(2)
    for call in (lambda: w.mgr.keep(sid), lambda: w.mgr.set_after(sid, "stop"), lambda: w.mgr.set_after(sid, "leave"),
                 lambda: w.mgr.cancel(sid, "keep")):
        with pytest.raises(rs.SendError, match="belongs to a workflow"):
            call()
    w.run_to_end(sid)
    with pytest.raises(rs.SendError, match="has not been deleted yet"):
        w.mgr.dismiss(sid)
    assert w.mgr._raw(sid)["after"] == "hold" and w.end("delete")["state"] == "done"
    w.mgr.dismiss(sid)
    assert w.mgr.sends() == []


def sent_before_the_hold(w, sid):
    """A send made by hand on a machine that is held: create() refuses one, so it was there first."""
    w.mgr._mut(sid, lambda x: x["flow"].update(released=True))
    other = w.create(job="mine", instance=500, after="stop")["id"]
    w.mgr._mut(sid, lambda x: x["flow"].update(released=False))
    return other


@pytest.mark.parametrize("after", ["leave", "stop", "destroy"])
def test_another_sends_choice_does_nothing_to_a_held_machine(w, after):
    sid = w.held()
    calls = len(w.m.watch_calls)
    with w.fleet.edit() as st:
        st["instances"]["500"].pop("reserved")
    other = sent_before_the_hold(w, sid)
    w.mgr._mut(other, lambda x: x.update(after=after, rented=True))
    done = w.run_to_end(other)
    assert done["state"] == "done" and "held for the workflow" in w.says(other)
    w.ticks(30)
    assert billed(w) == [] and "disarm" not in w.m.watch_calls[calls:] and w.mgr._offs() == []
    end = w.end("delete")  # and that run is nobody's this workflow knows: no delete
    assert end["state"] == "failed" and end["foreign"] == ["mine"] and billed(w) == [("stop", 500)]


def test_another_sends_failure_does_not_stop_a_held_machine(w):
    other = sent_before_the_hold(w, w.held())
    w.mgr._mut(other, lambda x: x.update(rented=True))
    w.mgr._fail(other, "broken")
    w.ticks(5)
    assert billed(w) == [] and "A workflow holds" in w.view(other)["error"]


def test_a_failed_send_that_sent_something_is_stopped_and_not_deleted(w):
    sid = w.send()
    w.until(lambda: w.step(sid) in ("queue", "run"))
    w.mgr._fail(sid, "broken")
    w.ticks(3)
    assert ("destroy", 500) not in billed(w)
    with pytest.raises(rs.SendError, match="resume the workflow"):
        w.mgr.retry(sid)


def test_a_cancelled_send_that_sent_nothing_is_deleted(w):
    sid = w.send()
    w.tick()
    w.mgr.cancel(sid, "stop")
    assert w.mgr.ending(KEY)["state"] == "going"  # saved first, done by the next look
    w.gone()
    assert billed(w) == [("destroy", 500)] and w.mgr.rental(KEY)["state"] == "deleted"


def test_the_machine_ends_at_its_own_limit_when_this_pc_is_off(w):
    sid = w.send()
    w.until(lambda: w.step(sid) == "run")
    w.pass_time(8.4 * HOUR)
    assert w.m.box.vast.stops == []  # (a run is going, and it is not time yet)
    w.pass_time(HOUR)
    assert len(w.m.box.vast.stops) == 1
    w.restart()
    w.ticks(3)
    assert w.view(sid)["state"] == "failed" and "hour limit" in w.view(sid)["error"] and billed(w) == []
    assert w.mgr.rental(KEY)["state"] == "stopped" and not w.mgr.rental(KEY)["held"]


# ---------------------------------------------------------------- delete, only with proof


def test_delete_after_the_run_fetches_what_the_downloads_left_and_then_deletes(w):
    sid = w.held(then="delete")
    assert billed(w) == [("destroy", 500)] and w.mgr.rental(KEY)["state"] == "deleted"
    assert any("t1/extra.bin" in files for _, files in w.fetched) and w.view(sid)["flow"]["files"]["proven"]


def test_an_older_program_would_stop_the_machine_and_not_delete_it(w):
    """It reads only `after`, and knows no proof."""
    sid = w.send(then="delete")
    assert w.mgr._raw(sid)["after"] == "stop"
    assert w.view(sid)["flow"]["then"] == "delete"


def test_the_proof_decides_and_not_how_the_run_ended(w):
    sid = w.send(then="delete")
    w.until(lambda: w.m.running)
    w.m.finish("error")
    w.run_to_end(sid)
    assert billed(w) == [("destroy", 500)]


def wrong_bytes(w):
    w.m.out["t1/extra.bin"] = b"y" * 7  # (what is fetched is "xxxxxxx": the same size, other bytes)


def not_fetched(w):
    w.size_of = lambda machine, name: 3 if name.endswith("lost.bin") else FlowWorld.size_of(machine, name)
    w.m.out["t1/lost.bin"] = b"x" * 9


def a_foreign_run(w):
    w.m.out["other/lora.safetensors"] = b"x"


def an_unknown_test(w):
    w.m.out["_tests/t-9/grid.png"] = b"x"


def changing(w):
    w.m.problems = [{"path": "t1/log.txt", "why": "changed while it was read"}]


def unreadable(w):
    w.m.proof_answer = (0, b"{", b"")


def too_old(w):
    w.m.proof_answer = (2, b"", b"invalid choice: 'proof'")


@pytest.mark.parametrize("what, name", [
    (wrong_bytes, "t1/extra.bin (not on this PC)"), (not_fetched, "t1/lost.bin (not on this PC)"),
    (a_foreign_run, "other (not started"), (an_unknown_test, "_tests/t-9 (not started"),
    (changing, "t1/log.txt (changed"), (unreadable, "Not every file is proven"), (too_old, "invalid choice")])
@pytest.mark.parametrize("when", ["after the run", "later"])
def test_without_a_whole_proof_the_machine_is_stopped_and_the_reason_named(w, what, name, when):
    sid = w.send(then="delete" if when == "after the run" else "hold")
    w.until(lambda: w.m.running)
    w.m.finish()
    what(w)
    w.run_to_end(sid, finish=False)
    if when == "later":
        assert billed(w) == []
        end = w.end("delete")
        assert end["state"] == "failed" and end["error"] == "files-missing" and name in end["text"]
    else:
        assert name in w.says(sid)
    w.ticks(3)  # (vast.ai's list is read every minute)
    assert billed(w) == [("stop", 500)] and w.mgr.rental(KEY)["state"] == "stopped"


def test_a_test_the_workflow_named_is_fetched_and_does_not_stop_the_delete(w):
    w.held()
    w.mgr.add_test(KEY, "t-9")
    an_unknown_test(w)
    w.m.out["_watchdog/watch.log"] = b"x"
    end = w.end("delete")
    assert end["state"] == "done" and end["rental"]["state"] == "deleted" and billed(w) == [("destroy", 500)]
    assert [r["what"] for r in end["left_out"]] == ["_watchdog"]
    assert (w.fleet.pulls / "500" / "_tests" / "t-9" / "grid.png").read_bytes() == b"x"
    for bad in ("../x", "", None):
        with pytest.raises(rs.SendError):
            w.mgr.add_test(KEY, bad)


# ---------------------------------------------------------------- ending a rental later


def test_stop_stops_and_a_stopped_machine_is_not_deleted_without_the_users_yes(w):
    w.held()
    end = w.end("stop")
    assert end["state"] == "done" and end["rental"]["state"] == "stopped" and billed(w) == [("stop", 500)]
    end = w.end("delete")
    assert end["state"] == "failed" and "cannot be compared" in end["text"] and billed(w) == [("stop", 500)]
    assert w.market.of("start") == []
    for confirm in (None, 501):
        with pytest.raises(rs.SendError, match="user's yes"):
            w.mgr.end_rental(KEY, "delete-anyway", confirm)
    assert w.end("delete-anyway", confirm=500)["state"] == "done" and billed(w)[-1] == ("destroy", 500)


def test_delete_waits_for_a_busy_machine_and_then_stops_it(w):
    sid = w.send()
    w.until(lambda: w.m.running)
    w.mgr.end_rental(KEY, "delete")
    w.ticks(5)
    assert w.view(sid)["state"] == "cancelled" and billed(w) == [] and "a run is going" in w.mgr.ending(KEY)["text"]
    w.until(lambda: w.mgr.ending(KEY)["state"] != "going")
    assert w.mgr.ending(KEY)["state"] == "failed" and w.mgr.ending(KEY)["error"] == "not-deleted"
    assert billed(w) == [("stop", 500)] and w.m.proofs == 0


def test_an_ending_goes_on_after_a_restart_and_proves_again(w):
    w.held()
    w.executor_kind = "deferred"
    w.mgr.end_rental(KEY, "delete")
    w.ticks(3)
    assert "comparing" in w.mgr.ending(KEY)["text"] and billed(w) == []
    w.jobs_deferred.clear()  # the app closes in the middle of it
    w.executor_kind = "inline"
    w.restart()
    assert w.mgr.hold()
    w.until(lambda: w.mgr.ending(KEY)["state"] == "done")
    w.mgr.release()
    assert billed(w) == [("destroy", 500)]


def test_a_proof_that_never_answers_is_no_proof(w):
    w.held()
    w.executor_kind = "deferred"
    w.mgr.end_rental(KEY, "delete")
    w.until(lambda: w.mgr.ending(KEY)["state"] != "going")
    assert w.mgr.ending(KEY)["error"] == "files-missing" and billed(w) == [("stop", 500)]


def test_a_delete_vast_refuses_becomes_a_stop(w, monkeypatch):
    w.held()

    def refuse(*a, **kw):
        raise mk.MarketError("not now", "refused", True)
    monkeypatch.setattr(w.market, "destroy", refuse)
    end = w.end("delete")
    assert end["state"] == "failed" and end["error"] == "not-deleted" and billed(w) == [("stop", 500)]


def test_a_machine_deleted_on_the_website_is_seen_as_deleted(w):
    w.held()
    w.market.rows.pop(500)
    w.m.down = True
    w.tick()
    assert w.mgr.rental(KEY)["state"] == "running"  # one list without it is no proof
    w.ticks(3)
    assert w.mgr.rental(KEY)["state"] == "deleted" and w.end("delete")["state"] == "done" and billed(w) == []


def test_an_ending_nobody_can_place_is_refused(w):
    for call in (lambda: w.mgr.end_rental(KEY, "stop"), lambda: w.mgr.add_test(KEY, "t")):
        with pytest.raises(rs.SendError, match="No rental"):
            call()
    with pytest.raises(rs.SendError, match="stop, delete or delete-anyway"):
        w.mgr.end_rental(KEY, "destroy")
    assert w.mgr.rental(KEY) is None and w.mgr.ending(KEY) is None


def test_files_outside_the_runs_are_fetched_too(w):
    w.held()
    w.m.out.update({"_compare/a/scores.json": b"x", "_tests/picks.json": b"xx", "notes.txt": b"xxx"})
    assert w.end("delete")["state"] == "done" and billed(w) == [("destroy", 500)]
    assert (w.fleet.pulls / "500" / "_compare" / "a" / "scores.json").is_file()


# ---------------------------------------------------------------- the real Market under the real manager


class Account(tm.Vast):
    """vast.ai's own side: a stop and a delete change what it shows. `no_page`: a machine's own page answers 200 with no
    row; `no_list`: so many lists come back empty; `deaf`: a delete is taken and nothing happens."""
    no_page, no_list, deaf = False, 0, False

    def __call__(self, method, url, headers, data, timeout):
        answer = super().__call__(method, url, headers, data, timeout)
        row = re.search(r"/api/v0/instances/(\d+)/", url)
        if method == "GET" and row and self.no_page:
            return 200, '{"instances": null}'
        if method == "GET" and "/api/v1/instances/" in url and self.no_list:
            self.no_list -= 1
            return 200, '{"instances": []}'
        if row and method == "DELETE":
            if not self.deaf:
                self.instances.pop(int(row.group(1)), None)
        elif row and method == "PUT" and "running" in str(data):
            self.instances[int(row.group(1))].update(actual_status="running", intended_status="running")
        elif row and method == "PUT" and "stopped" in str(data):
            self.instances[int(row.group(1))].update(actual_status="exited", intended_status="stopped")
        return answer


class RealWorld(FlowWorld):
    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        ssh = tmp_path / "ssh"
        ssh.mkdir()
        (ssh / "id_ed25519.pub").write_text(tm.PUBKEY + "\n", encoding="utf-8")
        self.vast = Account(tmp_path)
        self.vast.offers = [tm.offer_row(100, gpu_name="RTX 5090", inet_down_cost=0.002, inet_up_cost=0.002)]
        self.vast.rent_effect = self.rented
        api = mk.Api(opener=self.vast, key=tm.KEY, sleep=lambda s: None)
        self.market = mk.Market(home=tmp_path, api=api, now=self.clock, sleep=lambda s: None,
                                which=lambda n: "/bin/ssh", ssh_dir=ssh)
        self.within = limits()
        self.mgr = self.new_manager()

    def rented(self, body):
        self.vast.instances[555] = tm.inst_row(555, label=body["label"], dph_total=0.6, onstart=body["onstart"],
                                               start_date=self.clock.t)
        self.new_machine(555, 60)

    def up(self, iid):
        self.machines[str(iid)].down = False

    def go(self, then, on_asked=None):
        offer = self.market.choose(limits())["offer"]
        return self.mgr.rent_and_send("t1", self.config(), self.root, offer=offer, limits=limits(), then=then,
                                      on_asked=on_asked)["id"]


@pytest.fixture
def real(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", str(tmp_path / "vast-machines.json"))
    return RealWorld(tmp_path)


def test_the_real_market_from_the_choice_to_the_delete(real):
    seen = []

    def on_asked(record):
        seen.append((record, real.mgr.rental(KEY), len(real.vast.of("PUT", "asks"))))
    sid = real.go("hold", on_asked)
    record, inside, puts = seen[0]
    assert puts == 0 and record["state"] == "asked" and inside == record  # (the caller may read it back meanwhile)
    assert real.mgr.rental(KEY)["state"] == "starting" and real.mgr.rental(KEY)["instance"] == 555
    assert real.run_to_end(sid)["state"] == "done", real.view(sid)
    rental = real.mgr.rental(KEY)
    assert rental["held"] and rental["pricePerHour"] == 0.6 and rental["diskPerDay"] == pytest.approx(2.4)
    assert real.vast.of("DELETE", "instances") == []
    assert real.end("delete")["state"] == "done"
    assert len(real.vast.of("DELETE", "instances/555")) == 1 and len(real.vast.of("PUT", "asks")) == 1
    assert real.mgr.rental(KEY)["state"] == "deleted" and real.market.rentals()[0]["destroyed"]


def test_the_real_market_finds_a_lost_rent_and_the_ending_deletes_it(real):
    real.vast.rent_answer = (500, "")
    with pytest.raises(mk.MarketError):
        real.go("hold")
    assert real.mgr.rental(KEY)["state"] == "unclear"
    real.mgr.end_rental(KEY, "delete")
    for _ in range(10):
        real.market.settle()
        real.tick()
    assert real.mgr.ending(KEY)["state"] == "done" and len(real.vast.of("DELETE", "instances/555")) == 1
    assert len(real.vast.of("PUT", "asks")) == 1


def test_the_real_market_never_finds_it(real):
    real.vast.rent_answer, real.vast.rent_effect = (500, ""), None
    with pytest.raises(mk.MarketError):
        real.go("hold")
    real.mgr.end_rental(KEY, "delete")
    for _ in range(40):
        real.market.settle()
        real.tick()
    end = real.mgr.ending(KEY)
    assert end["state"] == "failed" and end["error"] == "unclear" and end["rental"]["state"] == "unclear"


def test_the_real_market_and_a_caller_that_calls_it_off(real):
    def off(record):
        raise OSError("disk full")
    with pytest.raises(mk.MarketError) as e:
        real.go("hold", off)
    assert e.value.kind == "aborted" and real.vast.of("PUT", "asks") == [] and real.mgr.sends() == []
    assert real.market.intents() == []


def test_the_real_market_and_a_contract_dearer_than_approved(real):
    real.vast.rent_effect = lambda body: (real.rented(body), real.vast.instances[555].update(dph_total=1.01))
    sid = real.go("hold")
    real.ticks(3)
    assert real.view(sid)["state"] == "failed" and "approval" in real.view(sid)["error"]
    assert len(real.vast.of("DELETE", "instances/555")) == 1


# ---------------------------------------------------------------- which rules the holder of the lock knows


def test_the_holder_says_which_rules_it_knows(w):
    assert rs.holder_state(w.tmp) == "free"
    other = w.new_manager()
    assert other.hold() and rs.holder_state(w.tmp) == "new"
    note = w.tmp / "send.rules.json"
    assert json.loads(note.read_text(encoding="utf-8"))["rules"] == rs.RULES
    note.write_text('{"rules": 0}', encoding="utf-8")
    assert rs.holder_state(w.tmp) == "old"
    other.release()
    assert rs.holder_state(w.tmp) == "free"


def test_an_older_program_with_the_lock_makes_a_workflow_wait(w):
    w.held()
    first = w.new_manager()
    assert first.hold()
    first.release()  # a good note stays behind
    old = rulz_fleet.try_lock(w.tmp / "send.lock")  # a program from before the rules: it takes only this one
    try:
        assert rs.holder_state(w.tmp) == "old"
        with pytest.raises(rs.SendBusy):
            w.mgr.end_rental(KEY, "stop")
        with pytest.raises(rs.SendBusy):
            w.send(key="rulz-flow-0000000000000000")
        assert len(w.market.of("rent")) == 1 and w.mgr.ending(KEY) is None
        w.rent()  # a send made by hand never asks
    finally:
        old.close()


def test_a_change_of_holder_is_no_older_version(tmp_path):
    """The two locks are taken and given back one after the other: a look in between waits a moment for the rest, and
    a workflow's step does not end with 'An older version of the Trainer runs the rented machines'."""
    import threading

    from rulz_fleet import try_lock

    note = tmp_path / "send.rules.json"
    held = try_lock(tmp_path / "send.lock")  # (given back: the second lock and the note went first)
    timer = threading.Timer(0.2, held.close)
    timer.start()
    assert rs.holder_state(tmp_path) == "free"
    timer.join()
    held, rules = try_lock(tmp_path / "send.lock"), []  # (taken: the second lock and the note come after)

    def say():
        note.write_text(json.dumps({"rules": rs.RULES, "pid": os.getpid()}), encoding="utf-8")
        rules.append(try_lock(tmp_path / "send.rules.lock"))
    timer = threading.Timer(0.2, say)
    timer.start()
    assert rs.holder_state(tmp_path) == "new"
    timer.join()
    rules[0].close()
    held.close()


# ---------------------------------------------------------------- a start that took too long


def failed(w, sid, limit=120):
    for _ in range(limit):
        if w.view(sid)["state"] == "failed":
            return w.view(sid)
        w.tick(60)
    raise AssertionError(w.view(sid))


def test_a_start_that_is_too_late_says_which_step_it_was(w):
    sid = w.send()
    w.market.rows[500].update(status="loading", actual_status="loading")
    view = failed(w, sid)
    assert view["late"] == "boot" and "25 minutes" in view["error"]


def test_a_setup_that_is_too_late_says_so_too(w):
    sid = w.send()
    w.m.webui = False
    assert "late" not in w.view(sid)
    view = failed(w, sid)
    assert view["late"] == "setup" and "45 minutes" in view["error"]


def test_a_pc_without_a_network_calls_no_start_late(w):
    """vast.ai's list cannot be read when the time is over: nobody knows how the machine is."""
    sid = w.send()
    w.market.rows[500].update(status="loading", actual_status="loading")
    w.ticks(3)

    def refuses(*a, **kw):
        raise mk.MarketError("no network", "network", False)
    w.market.instances = refuses
    view = failed(w, sid)
    assert "25 minutes" in view["error"] and "late" not in view


def test_a_setup_that_has_installed_too_little_to_say_so_is_late(w):
    """The Trainer's folder or its packages are not there yet: the snapshot fails, and ssh answers."""
    sid = w.send()
    w.until(lambda: w.step(sid) == "setup")
    answer = w.m.answer
    w.m.answer = lambda args, config: (1, b"", b"cd: no such folder") if args[0] == "snapshot" else answer(args, config)
    view = failed(w, sid)
    assert "45 minutes" in view["error"] and view["late"] == "setup"


def test_a_setup_without_an_answer_is_not_late(w):
    sid = w.send()
    w.m.webui = False
    w.until(lambda: w.step(sid) == "setup")
    w.m.down = True
    view = failed(w, sid)
    assert "45 minutes" in view["error"] and "late" not in view


def test_no_other_failure_is_late(w):
    w.market.price_says = ("over", "it costs too much")
    assert "late" not in failed(w, w.send())


def test_a_machine_that_ssh_does_not_reach_is_not_called_late(w):
    sid = w.send()
    w.m.ssh_ok = False
    view = failed(w, sid)
    assert "late" not in view and view["step"] == "reach"


def test_a_send_made_by_hand_never_has_the_mark(w):
    """It can be tried again, and would keep it."""
    sid = w.rent(after="stop")
    w.m.webui = False
    view = failed(w, sid)
    assert "45 minutes" in view["error"] and "late" not in view and "late" not in w.mgr._raw(sid)
