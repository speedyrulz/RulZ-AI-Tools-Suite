"""The rented machine of a workflow's step, as the job commands see it (docs/workflow-steps.md in the suite repository,
"On a rented machine"; the rules are docs/job-contract.md's "Rentals"). `train` (jobs_vast), `lora-test`
(jobs_vast_test) and `rental-end` (jobs_end) share it.

The renting, the sending, the hour limit, the proof before a delete and the delete itself are scripts/vast's (Market,
SendManager, Fleet). A command only builds them in its own process, runs them while no other program of this PC does
(beat), and copies what they know of a rental into its job.json (sync). It never sends a rent again, never deletes
through anything but SendManager.end_rental, and calls Market.stop itself only for its own machine, when no program
that runs the sends moves its ending on.

Light: the standard library and the app's light modules; scripts/vast is imported in modules()."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

from . import rulz_job as rj

BEAT = 3.0  # seconds between two looks
SEARCH = 600.0  # seconds a command looks at vast.ai's list for a machine nobody knows to exist
SEARCH_EVERY = 30.0
HOLDER_WAIT = 300.0  # seconds the program that runs the sends may leave a stop untouched, before this command stops it
PROOF_WAIT = 3000.0  # the same for a delete: comparing the files says nothing new for up to 40 minutes
STOP_AGAIN = 120.0  # seconds between two stops this command sends itself
OVER_WAIT = 180.0  # seconds vast.ai's list may lag behind an ending that is over
RESERVE = 1800.0  # seconds between the end of the approved hours and the machine's own timer (rulz_boot.cap_minutes)
SETTLED = ("stopped", "deleted", "none")
FIELDS = ("label", "state", "instance", "gpu", "pricePerHour", "diskPerDay", "mostTraffic", "startedAt", "timerEndsAt")
OLD_HOLDER = ("An older version of the Trainer runs the rented machines on this PC. Update it or close it, then try "
              "again.")

now = time.time  # the wall clock, for what a machine's timer says
clock = time.monotonic  # for waits


def pause(job: rj.Job, seconds: float) -> None:
    job.wait(seconds)


def modules() -> SimpleNamespace:
    folder = str(Path(__file__).resolve().parents[1] / "scripts" / "vast")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import rulz_fleet
    import rulz_market
    import rulz_plan
    import rulz_remote
    import rulz_send

    return SimpleNamespace(fleet=rulz_fleet, market=rulz_market, plan=rulz_plan, remote=rulz_remote, send=rulz_send)


def market(v: SimpleNamespace):
    """The vast.ai client of this command (a test puts another one here, and in build())."""
    return v.market.Market()


def build(v: SimpleNamespace):
    """The SendManager this command runs."""
    return v.send.SendManager(fleet=v.fleet.Fleet(), market=market(v))


def log(text) -> None:
    print(f"rental: {text}", file=sys.stderr)


def size_text(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e8 else f"{max(size / 1e6, 0.1):.1f} MB"


def some(names: list[str], most: int = 5) -> str:
    """The first names, and how many more there are."""
    more = len(names) - most
    return ", ".join(names[:most]) + (f" and {more} more" if more > 0 else "")


def rentals(job: rj.Job) -> "Rentals":
    """The one Rentals of this command: run() and end() share it. A second SendManager would find the locks taken by the
    first one, which nobody moves on any more, and only watch."""
    if getattr(job, "_rentals", None) is None:
        job._rentals = Rentals(job)
    return job._rentals


class Rentals:
    def __init__(self, job: rj.Job):
        self.job, self.v = job, modules()
        self.m = build(self.v)
        self.fleet, self.market = self.m.fleet, self.m.market
        self._under_way: set[str] = set()  # keys whose rent was still being looked for when this command first looked
        self._search: dict[str, float] = {}
        self._asked: dict[str, float] = {}
        self._stopped_here: dict[str, float] = {}

    # -- the programs

    def beat(self) -> None:
        """One step of the sends and of the Fleet, when no other program runs them. JobError busy while an older
        program does: it would treat a workflow's machine as one rented by hand."""
        if self.m.holder is None and self.v.send.holder_state(self.m.home) == "old":
            raise rj.JobError("busy", OLD_HOLDER, retry=True)
        for step in (self.m.step, self.fleet.step):
            try:
                step()
            except (Exception, SystemExit) as e:  # noqa: BLE001 - (the next step tries again: it must not end the command)
                log(f"{type(e).__name__}: {e}")
        while self.m.errors:
            log(self.m.errors.pop(0))

    def push(self, key: str) -> None:
        """beat() for an ending that must not wait for an older program: then this command stops the machine itself."""
        try:
            self.beat()
        except rj.JobError:
            self.stop_here(key)

    # -- what is known

    def known(self, key: str) -> dict | None:
        """The rental as this command's job.json has it."""
        return next((r for r in self.job.long.rentals if r["key"] == key), None)

    def intent(self, key: str) -> dict | None:
        """A rent of this key that vast.ai has not answered."""
        return next((i for i in self.market.intents() if (i.get("limits") or {}).get("key") == key), None)

    def send(self, key: str) -> dict | None:
        return next((v for v in self.m.sends() if (v.get("flow") or {}).get("key") == key), None)

    def run(self, view: dict | None) -> dict | None:
        """The Fleet's record of the training a send started."""
        if view is None or view["instance"] is None:
            return None
        return next((r for r in self.fleet.runs(instance=view["instance"]) if r.get("entry") == view["id"]), None)

    def record(self, key: str) -> dict | None:
        """The rental as the app knows it now, in the contract's words, without `held`; None: it knows no such key. A
        rent that is still being looked for stays `asked`: `unclear` is said once the search is over."""
        r = self.m.rental(key)
        if r is None:
            return None
        out = {k: r[k] for k in FIELDS}
        if out["state"] == "unclear":
            i = self.intent(key)
            if i is not None and i["state"] != "unresolved":
                out["state"] = "asked"
        out["gpu"] = (str(out["gpu"] or "").strip() or "GPU")[:60]
        return out

    def sync(self, key: str) -> dict | None:
        """job.json and a `rental` line for what changed. Answers the rental as job.json has it."""
        old = self.known(key)
        try:
            new = self.record(key)
        except (Exception, SystemExit) as e:  # noqa: BLE001 - (a file of the app could not be read just now)
            log(f"{type(e).__name__}: {e}")
            return old
        if new is None or (key in self._stopped_here and old and old["state"] in SETTLED):
            return old
        if old:
            if old["state"] == "unclear" and new["state"] == "asked":
                new["state"] = "unclear"
            if old["instance"] is not None and new["instance"] != old["instance"]:
                return old
            new["label"] = old["label"]
            new["startedAt"] = new["startedAt"] or old["startedAt"]
            at, was = new["timerEndsAt"], old["timerEndsAt"]
            if was is not None and (at is None or abs(at - was) < 60_000):  # (each look reads it a little differently)
                new["timerEndsAt"] = was
            if all(old[k] == v for k, v in new.items()):
                return old
        return self.job.rental(key, **new)

    def ending(self, key: str) -> dict | None:
        try:
            return self.m.ending(key)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            log(f"{type(e).__name__}: {e}")
            return {"then": "", "state": "going", "text": "", "error": None}

    def seconds_left(self, rental: dict) -> float | None:
        """Until the approved hours are over (the machine's own timer ends it RESERVE seconds later)."""
        ends = rental.get("timerEndsAt")
        return None if ends is None else ends / 1000 - RESERVE - now()

    # -- not known whether it was rented

    def unclear(self, key: str):
        r = self.known(key)
        if r is not None and r["state"] != "unclear":
            r = self.job.rental(key, state="unclear", instance=None)
        name = f" called {r['label']}" if r else ""
        raise rj.JobError("rental-unclear", f"It is not known whether vast.ai rented a machine: its list shows none{name}. "
                                            "Look at your instances on vast.ai. A Resume looks once more.")

    def searching(self, key: str) -> bool:
        """True while the rent of this key is looked for on vast.ai's list. The app does that for ten minutes after a
        lost answer; a command that comes later looks for ten minutes again. Then rental-unclear."""
        i = self.intent(key)
        if i is None:
            return False
        if i["state"] != "unresolved":
            self._under_way.add(key)
            return True
        t = clock()
        if key in self._under_way or t - self._search.setdefault(key, t) >= SEARCH:
            self.unclear(key)
        if t - self._asked.get(key, -1e18) >= SEARCH_EVERY:
            self._asked[key] = t
            try:
                self.market.check_intent(i["label"])
            except self.v.market.MarketError as e:
                log(e.message)
        return True

    # -- the end of a rental

    def ask_end(self, key: str, then: str, confirm: int | None = None) -> None:
        try:
            self.m.end_rental(key, then, confirm)
        except self.v.send.SendBusy:
            raise rj.JobError("busy", OLD_HOLDER, retry=True) from None

    def left(self, key: str):
        r = self.known(key) or {}
        raise rj.JobError("rental-left", f"The rented machine {r.get('instance') or r.get('label') or ''} may still be "
                                         "running: vast.ai did not confirm that it stopped. Look at your instances on "
                                         "vast.ai.")

    def stop_here(self, key: str) -> None:
        """Stops this command's own machine through vast.ai itself (never a delete), and says so in job.json once
        vast.ai reports it at rest."""
        r = self.known(key)
        if r is None or r["instance"] is None or r["state"] in SETTLED:
            return
        try:
            state = self.market.stop_state(r["instance"])
            if state["stopped"]:
                self._stopped_here.setdefault(key, clock())
                self.job.rental(key, state="deleted" if state["status"] == "gone" else "stopped")
            elif clock() - self._stopped_here.get(key, -1e18) >= STOP_AGAIN:
                self._stopped_here[key] = clock()
                self.market.stop(r["instance"])
        except self.v.market.MarketError as e:
            log(e.message)

    def drive(self, work: dict, stopping: bool = False) -> dict:
        """Runs one waiting (a generator: it yields what to show and returns its answer) for each key side by side, one
        look every BEAT seconds. Answers {key: its answer, or its rental-left or rental-unclear}. `stopping`: a Stop,
        which goes on under an older program as well."""
        work, out, many = dict(work), {}, len(work)
        while True:
            try:
                self.beat()
            except rj.JobError:
                if not stopping:
                    raise
                for key in work:
                    self.stop_here(key)
            text = None
            for key in list(work):
                try:
                    says = next(work[key])
                    text = text or says
                except StopIteration as e:
                    out[key] = e.value
                    del work[key]
                except rj.JobError as e:  # (the others are ended all the same)
                    if e.code not in ("rental-left", "rental-unclear"):
                        raise
                    out[key] = e
                    del work[key]
            if not work:
                return out
            self.job.progress(f"{text} (machine {len(out) + 1} of {many})" if many > 1 else text)
            pause(self.job, BEAT)

    def alone(self, key: str, waiting, stopping: bool = False) -> dict:
        got = self.drive({key: waiting}, stopping)[key]
        if isinstance(got, rj.JobError):
            raise got
        return got

    def settle(self, key: str, most: float, text: str, stopping: bool = False) -> dict:
        """Follows the ending of a rental until vast.ai says that the machine is stopped or gone. Answers the ending ({}
        when there was none to follow). rental-left or rental-unclear when that is not known within `most` seconds."""
        return self.alone(key, self.settling(key, most, text), stopping)

    def settling(self, key: str, most: float, text: str):
        began = moved = clock()
        seen, over = None, None
        while True:
            rental, e = self.sync(key), self.ending(key)
            state = rental["state"] if rental else "none"
            if state in SETTLED and (e is None or e["state"] != "going" or key in self._stopped_here):
                return e or {}
            t = clock()
            if state in ("asked", "unclear"):
                self.searching(key)
                if e and e["error"] == "unclear" and e["state"] != "going":
                    self.unclear(key)
            elif e and e["state"] != "going":
                over = t if over is None else over
                if t - over >= 2 * OVER_WAIT:
                    self.left(key)
                if t - over >= OVER_WAIT:  # (the app's own record does not say so: vast.ai is asked, and told to stop it)
                    self.stop_here(key)
            says = e and (e["state"], e["text"])
            if says != seen:
                seen, moved = says, t
            if key in self._stopped_here or (self.m.holder is None and e and e["state"] == "going" and
                                             t - moved >= (HOLDER_WAIT if e["then"] == "stop" else PROOF_WAIT)):
                self.stop_here(key)  # (another program runs the sends and does nothing for this one)
            if t - began >= most:
                self.left(key)
            yield f"{text}: {e['text']}" if e and e["text"] else text

    def adrift(self, key: str, most: float = 1500.0) -> None:
        """A rental the app's own records do not know any more (they were cleared): only vast.ai's list tells. The
        machine is found by its label, stopped, and never deleted: nobody can say what is on it."""
        self.alone(key, self.drifting(key, most), True)

    def drifting(self, key: str, most: float):
        began, gone, asked, looked, row = clock(), None, None, -1e18, None
        while True:
            r, t = self.known(key), clock()
            if r["state"] == "none":
                return {}
            if row is None and t - looked < SEARCH_EVERY:
                yield "Looking for the rented machine on vast.ai"
                continue
            looked = t
            try:
                rows = self.market.instances()
            except self.v.market.MarketError as e:
                log(e.message)
                rows = None
            row = next((x for x in rows or [] if x["label"] == r["label"] and r["instance"] in (None, x["id"])), None)
            if row is not None:
                gone = None
                rest = not row["billing"] and row["status"] != "running"
                state = "stopped" if rest else "running" if r["timerEndsAt"] else "starting"
                if r["instance"] is None or r["state"] != state:
                    self.job.rental(key, state=state, instance=row["id"])
                if rest:
                    return {}
                if asked is None or t - asked >= STOP_AGAIN:
                    asked = t
                    try:
                        self.market.stop(row["id"])
                    except self.v.market.MarketError as e:
                        log(e.message)
            elif rows is not None:
                gone = t if gone is None else gone
                if r["instance"] is not None and t - gone >= 60:  # (not on two lists a while apart)
                    self.job.rental(key, state="deleted")
                    return {}
            if r["instance"] is None and row is None and t - began >= SEARCH:
                self.unclear(key)
            if t - began >= most:
                self.left(key)
            yield "Looking for the rented machine on vast.ai" if row is None else "Stopping the rented machine"

    # -- what became of its files, for a person

    def tell(self, e: dict) -> None:
        """Notes for what an ending left out, did not get or kept beside."""
        for x in (e.get("left_out") or [])[:5]:
            files = x.get("files") or 0
            self.job.note(f"Left on the machine and not fetched: {x['what']} ({files} file{'' if files == 1 else 's'}, "
                          f"{size_text(x.get('size') or 0)}): {x['why']}.", "info")
        if e.get("kept"):
            self.job.note("Files on this PC that differed from the machine's were not written over. They were kept beside "
                          f"them: {some(e['kept'])}.", "warning")
        names = self.missing(e)
        if names:
            self.job.note(f"Not on this PC, only on the stopped machine: {some(names)}.", "warning")

    @staticmethod
    def paths(e: dict) -> list[str]:
        """The files a delete was refused for, as they are called on the machine; for a run or test that something else
        made there, its folder."""
        return [m["path"] for m in e.get("missing") or []] + [str(x) for x in e.get("foreign") or []]

    @staticmethod
    def missing(e: dict) -> list[str]:
        """The same for a person, with how many more there are."""
        names = [m["path"] for m in e.get("missing") or []]
        names += [f"{name} (made there by something else than this workflow)" for name in e.get("foreign") or []]
        more = (e.get("missing_count") or 0) - len(e.get("missing") or [])
        return names + ([f"and {more} more files"] if more > 0 else [])

    def files_missing(self, key: str, e: dict):
        names = self.missing(e)
        what = f": {some(names)}." if names else ". " + (e.get("text") or "They could not be compared with this PC.")
        raise rj.JobError("files-missing", f"Not every file on the rented machine is on this PC{what} The machine is "
                                           f"stopped, not deleted. {self.price_text(key)}")

    def price_text(self, key: str) -> str:
        disk = (self.known(key) or {}).get("diskPerDay")
        return "Its disk still costs money until it is deleted." if disk is None else \
            f"Its disk costs ${disk:.2f} per day until it is deleted."
