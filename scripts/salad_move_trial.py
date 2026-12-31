#!/usr/bin/env python3
"""The paid test at the end of phase 4 of docs/saladcloud-plan.md: does a run go on when SaladCloud takes its machine away, and does
SaladCloud end a machine by itself while this PC is off? Not part of the app. It uses the app's own code for the machine, the run and
its files (scripts/vast), in a folder of its own.

    python scripts/salad_move_trial.py run --gpu "RTX 3090 (24 GB)"            # shows the plan and the cost; creates nothing
    python scripts/salad_move_trial.py run --gpu "RTX 3090 (24 GB)" --spend    # asks you to type yes, then bills
    python scripts/salad_move_trial.py stop                                    # ends what the last test left (after a crash)

Needs SALAD_API_KEY, SALAD_ORGANIZATION and SALAD_PROJECT in the environment, an Ed25519 or RSA key in ~/.ssh, and room for
two machines in the account's quota. Turn off auto-recharge first: then the prepaid credit is a hard limit.

Two tests at the same time, each with a machine of its own:

`run` sends a small training run as the app does. Once a training state is on this PC and the run has gone on for a minute, it asks
SaladCloud for another machine (`reallocate`), which is what a lost machine looks like. The run has to go on there by itself from that
state, and end with every file here and no machine left.

`alone` starts a machine that does nothing (a small image) and from then on only watches, as if this PC were off. SaladCloud has to end
it at the time that was planned before the start. Then it is started twice more, shortly before a full hour: setting the group to 0
machines has to end it, and at the full hour SaladCloud has to do that by itself again.

`--only run` or `--only alone` does one of them. Both groups are stopped and removed at the end, after an error and on Ctrl+C. The
report never holds the API key or an address."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import re
import signal
import sys
import threading
import time
import uuid
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE / "vast")) if p not in sys.path]

import rulz_salad  # noqa: E402
import rulz_salad_market as sm  # noqa: E402
import salad_trial as st  # noqa: E402
from rulz_ids import SALAD  # noqa: E402
from rulz_market import MarketError, _save_json  # noqa: E402
from rulz_salad import SaladError  # noqa: E402

JOB = "salad_move_trial"
STEPS = 2400  # about 18 minutes on an RTX 3090: the first training state comes here after about 10
RUN = {
    "dataset_dir": f"datasets/{JOB}",
    "steps": STEPS,
    "resolution": 512,
    "save_every": 300,
    "sample_every": 800,
    "sample_prompts": ["a plain colored square"],
    "save_state": True,
}
SMALL_IMAGE = "docker.io/library/nginx:alpine"  # (about 20 MB, and it goes on running by itself)
RUN_HOURS = 1.75  # what the run's spending limit pays for
SHORT_HOURS = 1 / 3  # and that of the other machine: SaladCloud's planned end comes this long after its start
# Billed at most, also when this PC goes off: the run with two machines at once, and the other one started right before a full hour
# whose planned end it just misses.
WORST_HOURS = {"run": Decimal("3.5"), "alone": Decimal("1.5")}
RUN_LIMIT = 3 * 3600  # seconds for the whole run, also what is not billed
GOES_ON = 60  # seconds that a state is here before the machine is taken away: some steps have to be lost
TRIES = 3  # times that the machine is asked to go
TRY_WAIT = 180  # seconds in which that has to show
CLEARED = 1200  # seconds after a run in which the app has to have removed its machine by itself
LOOK = 10  # seconds between two looks at a group
ON_TIME = 300  # seconds after a planned end in which it counts as carried out
STAYS = 900  # seconds after which one that was not is given up (the second one comes after 600)
BEFORE_HOUR = 900  # seconds before a full hour at which the machine is started again: so near that this PC may go off then
HOUR_LEFT = 300  # seconds before it in which the machine is not started any more to be set to 0
LATE = 120  # seconds that this may be late, else the next full hour is taken
LOUD = 600  # seconds after which a stop that is not confirmed is said loudly
AGAIN = 60  # seconds after which it is asked for again
NOT_THERE = 3  # times in a row that SaladCloud has to say that a group without a record here does not exist
FAILS = 300  # seconds in which nothing but errors comes from the app's loops, after which the test ends
clock, sleep = time.time, time.sleep


class Trouble(Exception):
    """The test cannot go on. The text is for the user."""


def order_of(gpu: str, price: Decimal, hours: float = RUN_HOURS, **more) -> dict:
    order = {"gpus": [gpu], "priority": "high", "price": float(price), "dollars": round(float(price) * hours, 4)}
    return {**order, "window_hours": 1, "moves": 2, **more}


def short_order(gpu: str, price: Decimal) -> dict:
    return order_of(gpu, price, SHORT_HOURS, moves=0, cpu=1, ram_gb=4, disk_gb=20)


def quietly(note):
    """A line that cannot be written (the window or the program that reads it is gone) must not keep a machine from being stopped."""

    def said(text: str) -> None:
        with contextlib.suppress(OSError, ValueError):
            note(text)

    return said


class Part:
    """One test with its market. Its generators give the seconds until their next step."""

    name = "clearing up"

    def __init__(self, market: sm.SaladMarket, note):
        note = quietly(note)
        self.market, self.note = market, lambda text: note(f"[{self.name}] {text}")
        self.results, self.ended, self.finishing = {"passed": False}, None, False
        self.ids: set[str] = set()  # the groups that this test made
        self.keep = lambda: None  # is called when there is one more
        self.short_names: dict[str, dict] = {"instance": {}, "node": {}}  # (their ids are not for the report)
        self.shown = self.seen = self.ran_at = None  # (`ran_at`: when a machine was seen running last)
        self.asked_at = None  # since when the groups have to be gone
        self.billed, self.price = 0.0, 0.0  # seconds, as the looks showed them, and dollars per hour

    def run(self):
        try:
            yield from self.steps()
            self.ended = "complete"
        except Exception as e:  # noqa: BLE001  (whatever it is, the machine has to go)
            self.ended = str(e) if isinstance(e, (Trouble, MarketError, SaladError)) else f"{type(e).__name__}: {e}"
            self.note(f"ended: {self.ended}")
        yield from self.finish()

    def steps(self):
        return iter(())

    # -------- what SaladCloud shows

    def short(self, kind: str, found) -> str:
        known = self.short_names[kind]
        return known.setdefault(str(found), f"{kind} {len(known) + 1}")

    def look(self, rid: str) -> dict | None:
        """The group as SaladCloud lists it now, None without a usable answer. Each change goes into the report."""
        try:
            api, name = self.market.api_of(rid), SALAD.name(rid)
            group, rows = dict(api.group(name)), api.instances(name)
        except rulz_salad.Unknown:
            group, rows = {"replicas": 0, "current_state": {"status": "removed"}}, []
        except Exception:  # noqa: BLE001  (no answer, or one that nobody can read)
            return None
        rows = [r for r in rows if isinstance(r, dict)]
        now = {
            "at": api.time(),
            "before": self.seen["at"] if self.seen else None,  # when it was looked at last
            "status": sm.dict_of(group.get("current_state")).get("status"),
            "replicas": group.get("replicas"),
            "rows": [(self.short("instance", r.get("id")), self.short("node", r.get("machine_id")), r.get("state")) for r in rows],
            "running": any(r.get("state") == "running" for r in rows),
            "planned": group.get("scaling-actions") or [],
        }
        if self.seen and self.seen["running"]:
            self.billed += now["at"] - self.seen["at"]
        if now["running"]:
            self.ran_at = now["at"]
        self.seen, shown = now, (now["status"], now["replicas"], now["rows"])
        if shown != self.shown:
            self.shown = shown
            machines = ", ".join(f"{i} on {n}: {state}" for i, n, state in now["rows"]) or "no machine"
            self.note(f"SaladCloud shows: group {now['status']}, set to {now['replicas']}; {machines}")
        return now

    def tally(self) -> None:
        self.results.update(seen_running_s=round(self.billed), cost_as_seen=round(self.billed / 3600 * self.price, 4))

    # -------- the end

    def know(self, *ids) -> None:
        """Groups that this test made. They are kept outside the market's records too, which could be lost."""
        if not self.ids.issuperset(ids):
            self.ids.update(ids)
            self.keep()

    def left(self) -> dict:
        """{id: its record} of the groups that are not gone. None: there is no record of it (any more), so nobody knows."""
        rows = {r["id"]: r for r in self.market.rentals()}
        self.know(*rows)
        return {rid: rows.get(rid) for rid in sorted(self.ids) if rid not in rows or rows[rid]["state"] != "gone"}

    def finish(self):
        """Until no group of this test is left. It never gives up by itself while a machine may run."""
        self.asked_at = begun = self.asked_at or self.market.now()  # (an error in here must not set the alarm back)
        self.finishing, said, asked, gone, closed = True, 0.0, {}, {}, None
        while True:
            now, unread, there = self.market.now(), None, lambda rid: gone.get(rid, 0) < NOT_THERE
            try:
                left = {rid: rec for rid, rec in self.left().items() if there(rid)}
            except Exception as e:  # noqa: BLE001  (a stop goes out all the same)
                left, unread = {rid: None for rid in self.ids if there(rid)}, e
                self.note(f"the records cannot be read ({type(e).__name__}: {e})")
            if not left and not unread:
                self.results["removed"] = True
                return self.tally()
            for rid, rec in left.items():
                if now - asked.get(rid, -1e9) < AGAIN or rec and rec["want"] == "gone" and not rec["open"]:
                    continue
                if rid not in asked:
                    self.note("asking for its group to be stopped and removed")
                asked[rid] = now
                try:
                    self.market.destroy(rid)
                except Exception as e:  # noqa: BLE001  (tried again)
                    self.note(f"{type(e).__name__}: {e}")
                    gone[rid] = gone.get(rid, 0) + 1 if getattr(e, "kind", "") == "gone" else 0
            try:
                for event in self.market.tick():
                    self.note(event["text"] or event["event"])
            except Exception as e:  # noqa: BLE001
                self.note(f"the stop is tried again ({type(e).__name__}: {e})")
            shown = [self.look(rid) for rid in left]
            waited = self.market.now() - begun
            over = all(rec and not rec["open"] for rec in left.values()) and all(seen and not seen["rows"] for seen in shown)
            closed = (closed or now) if over else None
            if closed and now - closed > LOUD:
                self.results["removed"] = False
                self.note("stopped, but its group could not be removed. It costs nothing: delete it in https://portal.salad.com")
                return self.tally()
            if waited - said > LOUD and not closed:
                said = waited
                self.note("*** A MACHINE MAY STILL BE RUNNING AND BILLING. Still trying to stop it: leave this window open, or stop it "
                          "in https://portal.salad.com ***")
            yield 5


class Moves(Part):
    """A run whose machine is taken away in the middle of it. `beat`: one round of the app's loops, or what went wrong in them."""

    name = "run"

    def __init__(self, sends, order: dict, root: Path, note, beat, steps: int = STEPS):
        super().__init__(sends.market, note)
        self.sends, self.order, self.root, self.beat, self.total = sends, order, Path(root), beat, steps
        self.price = order["price"]
        self.sid, self.tries, self.asked, self.state_at, self.said = None, 0, 0.0, None, {}
        self.looked = 0.0
        self.turn = 1  # the machine that is asked to go
        self.failing = None  # since when nothing but errors comes

    def tell(self, **now) -> None:
        for what, text in now.items():
            if text and text not in self.said.values():
                self.note(text)
            self.said[what] = text

    def steps(self):
        folder = self.root / "datasets" / JOB
        folder.mkdir(parents=True, exist_ok=True)
        for n in range(4):
            (folder / f"{n}.png").write_bytes(st.picture(n * 60))
            (folder / f"{n}.txt").write_text("a plain colored square", encoding="utf-8")
        begun = self.market.now()
        self.sid = self.sends.create(JOB, {**RUN, "steps": self.total}, self.root, rent={"offer": self.order})["id"]
        self.know(self.rental()["id"])
        while True:
            send = self.steady(self.round)
            if send and send["state"] in ("done", "failed", "cancelled"):
                break
            if self.market.now() - begun > RUN_LIMIT:
                raise Trouble("The time limit of this test was reached.")
            yield 3
        self.judge(send)
        until = self.market.now() + CLEARED
        while self.left() and self.market.now() < until:  # (the app has to do that by itself)
            self.steady(self.beat)
            yield 5
        self.results["ended_by_the_app"] = not self.left()
        if send["state"] != "done":
            raise Trouble(send["error"] or send["result"] or f"The send ended as {send['state']}.")
        if self.results["machines"] < 2:
            raise Trouble("The run was over before its machine could be taken away.")
        self.results["passed"] = self.results["whole"] and self.results["ended_by_the_app"]
        if not self.results["passed"]:
            raise Trouble("The run ended, but not as it has to: see the report.")

    def steady(self, what):
        """One round. As in the app, one that fails is not the end: only when nothing else comes any more."""
        try:
            got, self.failing = what(), None
            return got
        except Trouble:
            raise
        except Exception as e:  # noqa: BLE001
            self.failing = self.failing or self.market.now()
            self.tell(errors=f"{type(e).__name__}: {e}")
            if self.market.now() - self.failing > FAILS:
                raise
            return None

    def round(self) -> dict:
        self.beat()
        send, rental = self.sends.get(self.sid), self.rental()
        if self.market.now() - self.looked >= LOOK:
            self.looked = self.market.now()
            self.look(rental["id"])
        run = self.sends.run_of(self.sends._raw(self.sid)) or {}
        self.follow(send, rental, run)
        if send["state"] == "running":
            self.take_away(rental, run)
        return send

    def rental(self) -> dict:
        return self.market.rentals()[-1]

    def follow(self, send: dict, rental: dict, run: dict) -> None:
        step = next((s for s in send["steps"] if s["key"] == send["step"]), {})
        self.tell(
            step=f"{step.get('label')}: {send['state']}",
            moved=send["moved"],
            warnings=" ".join(send["warnings"]),
            alert=rental["alert"],
            run=run and f"the run is {run.get('state')}, past step {(run.get('step') or 0) // (self.total // 8) * (self.total // 8)}",
        )
        while self.sends.errors:
            self.tell(errors=str(self.sends.errors.pop(0)))
        snap = self.sends.fleet.snapshots().get(rental["id"]) or {}
        if snap.get("gpus") or snap.get("no_gpu"):
            self.results["gpu_list"] = snap.get("gpus") or f"empty: {snap['no_gpu']}"

    def take_away(self, rental: dict, run: dict) -> None:
        """Ask SaladCloud for another machine, once a state is here and the run has gone on. Not when SaladCloud took one away by
        itself and the run went on from its state: that is the same proof."""
        now, raw = self.market.now(), self.sends._raw(self.sid)
        if rental["state"] != "running" or raw.get("resume") or self.tries and rental["turn"] != self.turn:
            return
        if not self.tries:
            state = self.sends._newest_state(raw)
            if state is None or (run.get("step") or 0) <= state["step"]:
                return
            if self.state_at is None:
                self.state_at = now
                self.note(f"the training state of step {state['step']} is here")
            if now - self.state_at < GOES_ON:
                return
            self.results["taken"], self.turn = {"state_step": state["step"], "at_step": run["step"], "answers": []}, rental["turn"]
        elif now - self.asked < TRY_WAIT:
            return
        answers = self.results["taken"]["answers"]
        if self.tries == TRIES:
            raise Trouble(f"The machine stayed, although it was asked to go {TRIES} times ({'; '.join(answers)}).")
        api, self.tries, self.asked = self.market.api_of(rental["id"]), self.tries + 1, now
        self.note(f"taking the machine away at step {run['step']}")
        try:
            api.change("POST", f"{api.groups}/{SALAD.name(rental['id'])}/instances/{rental['machine']['id']}/reallocate")
            answers.append("taken")
        except MarketError as e:
            answers.append(e.message)
        self.note(f"  SaladCloud's answer: {answers[-1]}")

    def judge(self, send: dict) -> None:
        rental, raw = self.rental(), self.sends._raw(self.sid)
        run = self.sends.run_of(raw) or {}
        folder = self.sends.fleet.pull_folder(run) if run else None
        files = {p.relative_to(folder).as_posix(): p.stat().st_size for p in sorted(folder.rglob("*")) if p.is_file()} if run else {}
        log = (folder / "train.log").read_text(encoding="utf-8", errors="replace").splitlines() if "train.log" in files else []
        goes_on = (raw.get("resume") or {}).get("step")
        self.results.update(
            state=send["state"],
            result=send["result"] or send["error"],
            machines=rental["turn"],
            moves=[{**m, "at": round(m["at"] - raw["created"])} for m in raw.get("moves") or []],
            went_on_from=goes_on,
            last_step=run.get("step"),
            files=files,
            log_says=[line[-300:] for line in log if "resum" in line.lower()][:5],
            cost=round(rental["spent"], 4),
            billed_s=round(rental["ran"]),
        )
        done = send["state"] == "done" and run.get("step") == self.total and files.get(f"{JOB}.safetensors", 0) > 0
        # What the app asked for proves nothing about what the trainer did there: its own log has to say it.
        self.results["log_proves_it"] = any(re.search(rf"Resumed training state from .* at step {goes_on}\b", line) for line in log)
        self.results["whole"] = bool(done and rental["turn"] > 1 and goes_on and self.results["log_proves_it"])


class Alone(Part):
    """A machine that this PC only starts. Everything after that is SaladCloud's own doing."""

    name = "alone"

    def __init__(self, market: sm.SaladMarket, order: dict, note):
        super().__init__(market, note)
        self.order, self.price, self.rid = order, order["price"], None

    def steps(self):
        self.rid = self.market.rent(self.order, note="move trial")["id"]
        self.know(self.rid)
        while True:
            (rec,) = self.market.rentals()
            if rec["want"] != "run" or not rec["open"]:
                raise Trouble(rec["message"] or "The machine was not started.")
            if rec["starts"]:
                break
            yield 5
            end = self.now() + SHORT_HOURS * 3600
            if sm.next_hour(end) - end > ON_TIME + LATE:  # (else the next planned end, at the full hour, could be taken for this one)
                self.market.tick()
        # From here on nothing asks SaladCloud for anything: a planned end that was set before the start has to be enough.
        yield from self.planned_end(rec["end"])
        yield from self.full_hour()
        self.results["passed"] = all(self.results[k]["works"] for k in ("planned_end", "full_hour", "zero"))
        if not self.results["passed"]:
            raise Trouble("Not everything worked: see the report.")

    def now(self) -> float:
        return self.market.api_of(self.rid).time()

    def until(self, test, by: float):
        """The first look that passes the test, None when none did by then."""
        while True:
            seen = self.look(self.rid)
            if seen and test(seen):
                return seen
            if self.now() >= by:
                return None
            yield min(LOOK, max(1, by - self.now()))

    @staticmethod
    def running(seen: dict) -> bool:
        return seen["running"]

    @staticmethod
    def over(seen: dict) -> bool:
        return seen["replicas"] == 0 and not seen["rows"]

    def ends(self, what: str, end: float, ran: dict | None):
        """Whether SaladCloud ends the machine at `end`, without a word from here."""
        self.note(f"only watching now: SaladCloud has to end it at {sm.clock(end)}")
        got = self.results[what] = {"works": False}
        gone = yield from self.until(self.over, end + STAYS)
        if gone is None:
            got["why"] = f"it still ran {STAYS // 60} minutes later"
            raise Trouble(f"SaladCloud did not end the machine at {sm.clock(end)}.")
        got["late_s"], before = round(gone["at"] - end), gone["before"] or end
        if ran is None:
            got["why"] = "no machine ran before that time, so this proves nothing about billing"
        elif gone["at"] < end - 30:
            got["why"] = "it was gone before that time"
        elif gone["at"] > end + ON_TIME and before < end + LATE:
            got["why"] = f"not clear when: this PC did not look for {round(gone['at'] - before)} seconds"
        elif gone["at"] > end + ON_TIME:
            got["why"] = "only a later one of the planned times ended it"
        elif self.ran_at < end - LATE:
            got["why"] = f"the machine was last seen running {round(end - self.ran_at)} seconds before that time"
        else:
            got.update(works=True, ran_s=round(gone["at"] - ran["at"]))
        self.note(f"SaladCloud ended it: {got}")

    def planned_end(self, end: float):
        ran = yield from self.until(self.running, end)
        yield from self.ends("planned_end", end, ran)
        self.results["planned_end"]["times_planned"] = len(self.seen["planned"])

    def full_hour(self):
        """The second and the third start: so late that SaladCloud's next planned end is near, whatever happens here."""
        free = self.now() + sm.REPEAT + ON_TIME  # (the second planned end must be over: it would end the machine too)
        while True:
            hour = sm.next_hour(max(free, self.now()) + BEFORE_HOUR)
            self.note(f"nothing runs until {sm.clock(hour - BEFORE_HOUR)}")
            back = yield from self.until(lambda seen: bool(seen["rows"]), hour - BEFORE_HOUR)
            if back:
                raise Trouble("A machine came back after SaladCloud had ended the group.")
            if self.now() <= hour - BEFORE_HOUR + LATE:
                break
        yield from self.zero(hour - HOUR_LEFT)
        ran = yield from self.again(hour - AGAIN)
        yield from self.ends("full_hour", hour, ran)

    def change(self, method: str, path: str = "", body: dict | None = None):
        """Send a change of the group that does no harm when it is sent twice: again when nobody knows whether it arrived."""
        api = self.market.api_of(self.rid)
        for more in (True, True, False):
            try:
                return api.change(method, f"{api.groups}/{SALAD.name(self.rid)}{path}", body)
            except MarketError as e:
                if not more or e.definite and e.status != 429:
                    raise
                self.note(f"sent again: {e}")
            yield 5

    def again(self, by: float):
        """Set the group to one machine again, when there is time for that and its price is not higher. Returns the first look
        at which it runs."""
        rec, api = self.market.rentals()[-1], self.market.api_of(self.rid)
        price = sm.current_price(rec["spec"], api.gpu_classes())
        if price > rec["price"] + 1e-9:
            raise Trouble(f"The price is ${price:.3f} per hour now, not ${rec['price']:.3f}: the machine is not started again.")
        if self.now() >= by:
            return None
        self.note("starting it again")
        yield from self.change("PATCH", body={"replicas": 1})
        seen = yield from self.until(lambda seen: bool(seen["rows"]), min(by, self.now() + 60))
        if not seen and self.seen["status"] in sm.STOPPED:
            yield from self.change("POST", "/start")
        return (yield from self.until(self.running, by))

    def zero(self, by: float):
        got = self.results["zero"] = {"works": False}
        if (yield from self.again(by)) is None:
            got["why"] = "no machine ran in time"
            return
        asked = self.now()
        self.note("setting the group to 0 machines")
        yield from self.change("PATCH", body={"replicas": 0})
        gone = yield from self.until(self.over, asked + ON_TIME)
        got.update(works=True, after_s=round(gone["at"] - asked)) if gone else got.update(why="it still ran 5 minutes later")
        self.note(f"set to 0: {got}")


class Loops:
    """The app's loops, each in a thread of its own as there: a slow one must not keep a spending limit waiting, nor what this
    script looks at. Called, it raises what went wrong at the last round of one of them."""

    def __init__(self, **steps):  # name=(function, seconds between two rounds)
        self.errors: dict[str, Exception] = {}
        for name, (step, every) in steps.items():
            threading.Thread(target=self.loop, args=(name, step, every), name=name, daemon=True).start()

    def loop(self, name: str, step, every: float) -> None:
        while True:
            try:
                step()
                self.errors.pop(name, None)
            except Exception as e:  # noqa: BLE001
                self.errors[name] = e
            time.sleep(every)

    def __call__(self) -> None:
        for error in list(self.errors.values()):
            raise error


def drive(parts, now, sleep, say, pressed=lambda: 0) -> None:
    """All parts at the same time, in one thread, until each has cleared up. `pressed`: how often Ctrl+C was pressed. It goes on to
    the clearing up, between two steps: cutting one off could leave a lock behind that the stop needs."""
    going, due, seen, broken, say = {part: part.run() for part in parts}, dict.fromkeys(parts, 0.0), 0, 0, quietly(say)
    while going:
        try:
            for part in list(going):
                if now() < due[part] or pressed() > seen:
                    continue
                try:
                    due[part] = now() + next(going[part])
                except StopIteration:
                    del going[part]
                except Exception as e:  # noqa: BLE001
                    say(f"{type(e).__name__}: {e}")
                    going[part], due[part] = part.finish(), now() + 5
            if going and pressed() == seen:
                sleep(max(0.2, min(due[part] for part in going) - now()))
                continue
        except KeyboardInterrupt:
            broken += 1
        if not going:
            return
        seen = pressed()
        say("Stopping: please wait until it says that everything is stopped.")
        for part in going:
            part.ended = part.ended or "stopped with Ctrl+C"
            if not part.finishing or broken:  # (what an interrupt cut off begins again)
                going[part], due[part] = part.finish(), 0.0
        if seen + broken >= 4:
            say("\n*** A MACHINE MAY STILL BE RUNNING AND BILLING. Stop it now in https://portal.salad.com, or run: "
                "python scripts/salad_move_trial.py stop ***\n")
            return


# ---------------------------------------------------------------- commands


def state_file() -> Path:
    return st.HOME / "move-trial.json"


def save_state(name: str, stopped: bool, ids: dict | None = None) -> None:
    """`ids`: {part: the groups that it made}."""
    _save_json(state_file(), {"name": name, "stopped": stopped, "ids": ids or {}})


def last_one() -> dict | None:
    try:
        state = json.loads(state_file().read_text(encoding="utf-8"))
        if re.fullmatch(r"rulz-move-[0-9a-f]{8}", state["name"]):
            return {**state, "stopped": state["stopped"] is True, "ids": {k: [SALAD.parse(i) for i in v] for k, v in state["ids"].items()}}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    raise Trouble(f"{state_file()} cannot be read. Check the Portal for a rulz-trainer group, then delete that file.")


def all_stopped() -> None:
    last = last_one()
    if last and not last["stopped"]:
        raise Trouble(f"The last test ({last['name']}) is not known to be stopped. Run `stop` first.")


def api_of() -> sm.Api:
    return sm.Api(*(os.environ[n] for n in ("SALAD_API_KEY", "SALAD_ORGANIZATION", "SALAD_PROJECT")))


def parts_of(folder: Path, api: sm.Api, gpu: str, price: Decimal, note) -> dict:
    """{name: makes the part}"""
    return {
        "run": lambda: moves_of(folder, api, gpu, price, note),
        "alone": lambda: Alone(sm.SaladMarket(folder / "alone", api=api, image=SMALL_IMAGE), short_order(gpu, price), note),
    }


def moves_of(folder: Path, api: sm.Api, gpu: str, price: Decimal, note) -> Moves:
    import rulz_salad_send as ss

    sends = ss.SaladSends(folder / "run", market=sm.SaladMarket(folder / "run", api=api))

    beat = Loops(
        fleet=(sends.fleet.step, 2.0),
        sends=(lambda: sends.step(money=False), 3.0),
        money=(lambda: sends.money() if sends.holder is not None else None, 10.0),
    )
    return Moves(sends, order_of(gpu, price), folder / "root", note, beat)


@contextlib.contextmanager
def undisturbed():
    """The PC stays awake, and a click into the window does not stop the script: in the classic Windows console it selects text,
    and every line that is printed then waits for a key. Ctrl+C is counted (see drive)."""
    presses, before = [], signal.signal(signal.SIGINT, lambda *_: presses.append(1))
    console = ctypes.WinDLL("kernel32") if sys.platform == "win32" else None
    mode, there = ctypes.c_ulong(), False
    if console:
        console.GetStdHandle.restype = ctypes.c_void_p
        window = ctypes.c_void_p(console.GetStdHandle(-10))
        there = console.GetConsoleMode(window, ctypes.byref(mode))
        there and console.SetConsoleMode(window, mode.value & ~0x40 | 0x80)
    try:
        with st.awake():
            yield lambda: len(presses)
    finally:
        there and console.SetConsoleMode(window, mode.value | 0x80)
        signal.signal(signal.SIGINT, before)


def scrubbed(report: dict, api: sm.Api) -> dict:
    text = json.dumps(report).replace(api.key, "<key>")
    return json.loads(re.sub(r"(?<![\d.])\d{1,3}(\.\d{1,3}){3}(?![\d.-])", "<address>", text))


def cmd_run(args, ask) -> int:
    all_stopped()
    st.make_api().check_project()
    sm.public_key()
    api = api_of()
    gpu = st.pick_gpu(api.gpu_classes(), args.gpu)
    price = st.price_of(gpu, "high")
    names = [args.only] if args.only else list(WORST_HOURS)
    cost = price * sum(WORST_HOURS[name] for name in names)
    most, used = sm.SaladMarket(st.HOME, api=api)._quota(api)
    print(f"GPU:       {gpu['name']} ({gpu.get('gpu_class_type') or 'type not given'}), high priority, "
          f"{len(names)} machine{'s' * (len(names) > 1)}\n"
          f"Price:     ${price} per hour for each while it runs (searching and image download are not billed)\n"
          f"Expected:  about half an hour billed for each, ${price * len(names) / 2:.2f} in all. The test takes 1 to 2.5 hours\n"
          f"Limit:     at most ${cost:.2f}, also when this PC goes off (you allow ${args.max_dollars})\n"
          "Not covered: SaladCloud not carrying out its own planned stop while this PC is off, which is what is tested here. Turn off "
          "auto-recharge, and keep this PC on.")
    if cost > args.max_dollars:
        raise Trouble("That is over --max-dollars. Nothing was created.")
    if most is not None and used is not None and most - used < len(names):
        raise Trouble(f"This needs {len(names)} machines, and the account has room for {int(most - used)} (stopped groups count too).")
    if not args.spend:
        print("Nothing was created. Add --spend to run it.")
        return 0
    if ask("Type yes to start billing: ").strip().lower() != "yes":
        print("Nothing was created.")
        return 0
    all_stopped()  # (another window may have begun one meanwhile)
    name, begun, log = f"rulz-move-{uuid.uuid4().hex[:8]}", clock(), []

    def note(text: str) -> None:
        text = scrubbed({"": text}, api)[""]
        log.append(f"{clock() - begun:6.0f} s  {text}")
        print(log[-1], flush=True)

    print("Keep this window open until it says that everything is stopped: closing it skips the stop. Do not click into it: in some "
          "windows that holds everything up until a key is pressed.")
    save_state(name, False)
    folder, parts = st.HOME / name, {}
    say = quietly(lambda text: print(text, flush=True))

    def keep() -> None:
        with contextlib.suppress(OSError):  # (the groups are on record in their folders too)
            save_state(name, False, {key: sorted(part.ids) for key, part in parts.items()})

    with undisturbed() as pressed:
        made = parts_of(folder, api, gpu["id"], price, note)
        for key in names:
            parts[key] = made[key]()
            parts[key].keep = keep
        try:
            drive(list(parts.values()), clock, sleep, note, pressed)
        finally:
            stopped = all(part.results.get("removed") is not None for part in parts.values())
            for part in parts.values():
                part.tally()
            report = {key: {**part.results, "ended": part.ended} for key, part in parts.items()}
            report.update(stopped=stopped, gpu=gpu["name"], price=str(price), version=sm.__version__, platform=sys.platform, log=log)
            try:
                _save_json(st.HOME / f"{name}.json", scrubbed(report, api))
                say(f"\nReport: {st.HOME / f'{name}.json'}")
            except OSError as e:
                say(f"\nThe report could not be saved ({e}):\n{json.dumps(scrubbed(report, api))}")
            if stopped:
                with contextlib.suppress(OSError):  # (then `stop` looks once more, which does no harm)
                    save_state(name, True)
            for part in parts.values():
                say(f"Test `{part.name}`: {'passed' if part.results['passed'] else 'NOT PASSED'} ({part.ended})")
            say("Everything is stopped." if stopped else "A MACHINE MAY STILL BE RUNNING: run `stop`.")
    return 0 if stopped and all(part.results["passed"] for part in parts.values()) else 1


def cmd_stop() -> int:
    last = last_one()
    if not last:
        print("No test was started from this PC.")
        return 0
    st.make_api()
    api, parts = api_of(), []
    for name in WORST_HOURS:
        home = st.HOME / last["name"] / name
        if last["ids"].get(name) or (home / "rentals.json").exists():
            part = Part(sm.SaladMarket(home, api=api), print)
            part.name = name
            part.know(*last["ids"].get(name, []))
            parts.append(part)
    if not parts:
        print(f"No group of the last test is on record on this PC. Look in {sm.PORTAL} that no group named rulz-trainer-... runs there.")
    with undisturbed() as pressed:
        drive(parts, clock, sleep, print, pressed)
    if all(part.results.get("removed") is not None for part in parts):
        save_state(last["name"], True)
        if parts:
            print("Nothing of the last test runs.")
        return 0
    return 1


def main(argv=None, ask=input) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--gpu", required=True, help="a GPU's name or id, as `salad_trial.py check` lists it")
    run.add_argument("--only", choices=list(WORST_HOURS), help="one of the two tests")
    run.add_argument("--max-dollars", type=st.dollars, default=Decimal("1.00"))
    run.add_argument("--spend", action="store_true", help="really run it (asks once more)")
    sub.add_parser("stop")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # (a letter that the window does not have must not end anything)
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")
    try:
        return cmd_stop() if args.cmd == "stop" else cmd_run(args, ask)
    except (Trouble, st.TrialError, MarketError, SaladError) as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # (a transfer that hangs with a machine that is gone must not keep the window open)
