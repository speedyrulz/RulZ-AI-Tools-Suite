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

import contextlib
import json
import shlex
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

from . import jobs_common as jc
from . import rulz_job as rj

BEAT = 3.0  # seconds between two looks
SEARCH = 600.0  # seconds a command looks at vast.ai's list for a machine nobody knows to exist
SEARCH_EVERY = 30.0
HOLDER_WAIT = 300.0  # seconds the program that runs the sends may leave a stop untouched, before this command stops it
PROOF_WAIT = 3000.0  # the same for a delete: comparing the files says nothing new for up to 40 minutes
STOP_AGAIN = 120.0  # seconds between two stops this command sends itself
OVER_WAIT = 180.0  # seconds vast.ai's list may lag behind an ending that is over
ONCE_MORE = 30.0  # seconds after an ending that left the machine alone, until it is asked for once more when nobody uses it
ASK_AGAIN = 60.0  # seconds a machine that does not answer is asked again whether the user's own run goes on there
GONE_AFTER = 60.0  # seconds between two whole lists of vast.ai without a machine, before it counts as deleted
UNREADABLE = 120.0  # seconds the app's record of its sends may be unreadable, before a machine is ended without it
RESERVE = 1800.0  # seconds between the end of the approved hours and the machine's own timer (rulz_boot.cap_minutes)
WORK_WAIT = 1800.0  # seconds one copy to or from a machine may take, its tries together
LATE = 1200.0  # seconds after the approved hours in which files may still be fetched: ten minutes are left for the end
CUT_WAIT = 150.0  # seconds a copy that was ended may need to be over (a short question to the machine has 120)
CLOCK = 60.0  # seconds this PC's clock may be set back by without a word: it is corrected a little now and then
STOP_NOTE = "stop.json"  # in .work: {"key", "at"}, when this job was first stopped (wall clock)
SLOW_NOTE = "slow.json"  # in .work: {"machines": [{"key", "machine", "host"}]}, the machines this step found too slow
DELETE_BY = 1140.0  # seconds after that until a delete is given up for a stop (9 minutes): the runner waits 30 in all
SETTLED = ("stopped", "deleted", "none")
FIELDS = ("label", "state", "instance", "gpu", "pricePerHour", "diskPerDay", "mostTraffic", "startedAt", "timerEndsAt")
OLD_HOLDER = ("An older version of the Trainer runs the rented machines on this PC. Update it or close it, then try "
              "again.")
HUNG = ("Another program on this PC runs the rented machines, and it does nothing for this one. Close it (an open Trainer or "
        "Fleet window), then try again.")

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


# ---- copies over ssh that can be ended -------------------------------------------------------------------------------

here = threading.local()  # .cut in a thread of Rentals.within: the event that ends the ssh program it runs


@contextlib.contextmanager
def ssh_program(args: list[str], **pipes):
    """One ssh program with its input as a pipe, for as long as the block. It is ended when the thread's `cut` is set, and
    never left behind."""
    cut, over = here.cut, threading.Event()
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, **pipes)

    def watch() -> None:
        while not over.is_set():
            if cut.wait(0.2):
                proc.kill()
                return
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield proc
    finally:
        over.set()
        if proc.stdout is not None:
            with contextlib.suppress(OSError):
                proc.stdout.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        with contextlib.suppress(OSError, ValueError):
            proc.stdin.close()
        watcher.join()


def fetcher(v: SimpleNamespace):
    """rulz_remote.fetch; within() over an ssh program that can be ended: the same command, the same checks of what comes."""
    def fetch(target, base: str, files: list[str], dest: Path, *, progress=None) -> list[str]:
        if getattr(here, "cut", None) is None:  # (the app's own downloads)
            return v.remote.fetch(target, base, files, dest, progress=progress)
        shell = f"tar -cf - -C {shlex.quote(base)} -T -"
        with ssh_program(target.command(shell, in_folder=False), stdout=subprocess.PIPE) as proc:
            def feed() -> None:  # (a long list would fill the pipe while tar waits for its output to be taken)
                with contextlib.suppress(OSError, ValueError):
                    proc.stdin.write(("\n".join(files) + "\n").encode("utf-8"))
                    proc.stdin.close()
            threading.Thread(target=feed, daemon=True).start()
            written = set(v.remote.extract(proc.stdout, dest, progress=progress, allowed=files))
        if here.cut.is_set():  # (Windows gives an ended program the code 1 too)
            raise SystemExit("the copy was ended before it was complete")
        if proc.returncode not in (0, 1):  # (1: a file changed while it was read, as a log does)
            raise SystemExit(f"tar on the instance ended with {proc.returncode}: the copy may be incomplete")
        return [f for f in files if PureWindowsPath(f).as_posix() not in written]
    return fetch


def sender(v: SimpleNamespace):
    """rulz_remote.send; the plain copy a command makes in within() over an ssh program that can be ended."""
    def send(target, items: list, folder: str, hidden: bool = True, *, staged: bool = False, marks=None, progress=None) -> None:
        if getattr(here, "cut", None) is None or hidden or staged or marks or progress:
            return v.remote.send(target, items, folder, hidden, staged=staged, marks=marks, progress=progress)
        quoted = shlex.quote(folder)
        with ssh_program(target.command(f"mkdir -p {quoted} && tar -xf - -C {quoted}")) as proc:
            try:
                with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
                    for path, name in items:
                        tar.add(path, arcname=name, filter=v.remote.without_hidden)
                proc.stdin.close()
            except OSError as e:
                if not v.remote._pipe_gone(e):  # (a file here; else the far end went away, and its code says so)
                    raise
            code = proc.wait()
        if code != 0:
            raise SystemExit(f"tar on the instance ended with {code}: the copy may be incomplete")
        return None
    return send


def market(v: SimpleNamespace):
    """The vast.ai client of this command (a test puts another one here, and in build())."""
    return v.market.Market()


def build(v: SimpleNamespace):
    """The SendManager this command runs."""
    return v.send.SendManager(fleet=v.fleet.Fleet(fetch=fetcher(v), send=sender(v)), market=market(v))


def log(text) -> None:
    print(f"rental: {text}", file=sys.stderr)


def size_text(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e8 else f"{max(size / 1e6, 0.1):.1f} MB"


def some(names: list[str], most: int = 5) -> str:
    """The first names, and how many more there are."""
    more = len(names) - most
    return ", ".join(names[:most]) + (f" and {more} more" if more > 0 else "")


class Unreadable(Exception):
    """The app's record of its sends cannot be read just now."""


class Overdue(Exception):
    """A copy to or from a machine took too long and was ended."""


def runner_here(job: rj.Job) -> bool:
    """Whether the runner still listens: its end of stdin is open (or was never watched)."""
    watch = getattr(job, "_watch", None)
    return watch is None or not watch.gone.is_set()


def stopped_at(job: rj.Job) -> float:
    """When this job was first stopped. Written down: a command that was killed and started again does not begin anew. A
    time that is still to come (the clock was set back) says nothing: then the time for a delete counts as used up."""
    if getattr(job, "_stopped_at", None) is not None:
        return job._stopped_at
    t, data = now(), jc.read_json(job.out / ".work" / STOP_NOTE) or {}
    at = data.get("at")
    if data.get("key") == job.long.key and type(at) in (int, float):
        job._stopped_at = min(at, t) if at <= t + CLOCK else t - DELETE_BY
        return job._stopped_at
    job._stopped_at = t
    try:
        jc.write_json(job.work / STOP_NOTE, {"key": job.long.key, "at": t})
    except OSError as e:
        log(f"the time of the Stop could not be written: {e}")
    return t


def resumed(job: rj.Job) -> None:
    """The step goes on: an earlier Stop does not count for the next one."""
    try:
        (job.out / ".work" / STOP_NOTE).unlink(missing_ok=True)
    except OSError as e:
        log(f"the time of an earlier Stop could not be removed: {e}")


def number(v) -> int | None:
    return v if type(v) is int and v > 0 else None


def slow_ones(job: rj.Job) -> list[dict]:
    """The machines this step found too slow, by an earlier start of it too: {"key", "machine", "host"}, None for a number
    that vast.ai did not say. A list that cannot be read is empty: then they are measured again."""
    if getattr(job, "_slow", None) is None:
        rows = (jc.read_json(job.out / ".work" / SLOW_NOTE) or {}).get("machines")
        job._slow = [{"key": x["key"], "machine": number(x.get("machine")), "host": number(x.get("host"))}
                     for x in (rows if isinstance(rows, list) else ()) if isinstance(x, dict) and isinstance(x.get("key"), str)]
    return job._slow


def is_slow(job: rj.Job, key: str) -> bool:
    return any(x["key"] == key for x in slow_ones(job))


def add_slow(job: rj.Job, key: str, machine, host) -> None:
    """Written down before the machine is ended: a Resume goes on with that."""
    if not is_slow(job, key):
        _keep_slow(job, [*slow_ones(job), {"key": key, "machine": number(machine), "host": number(host)}])


def drop_slow(job: rj.Job, key: str) -> None:
    """The run on this machine trains after all: it is not given up."""
    _keep_slow(job, [x for x in slow_ones(job) if x["key"] != key])


def _keep_slow(job: rj.Job, rows: list[dict]) -> None:
    job._slow = rows  # (this command knows it also when the file cannot be written)
    try:
        jc.write_json(job.work / SLOW_NOTE, {"machines": rows})
    except OSError as e:
        log(f"the list of slow machines could not be written: {e}")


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
        self._waited: dict[str, float] = {}
        self._absent: dict[int, float] = {}  # machines the last whole list did not show, and since when
        self._listed_at: dict[int, float] = {}
        self._unread: float | None = None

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

    # -- what is known

    def known(self, key: str) -> dict | None:
        """The rental as this command's job.json has it."""
        return next((r for r in self.job.long.rentals if r["key"] == key), None)

    def intent(self, key: str) -> dict | None:
        """A rent of this key that vast.ai has not answered."""
        return next((i for i in self.market.intents() if (i.get("limits") or {}).get("key") == key), None)

    def send(self, key: str, patience: float = UNREADABLE) -> dict | None:
        """The app's send of a key. None: it has none, or its record could not be read for `patience` seconds, which comes
        to the same (nobody can follow it any more). Unreadable until then."""
        try:
            views = self.m.sends()
        except (Exception, SystemExit) as e:  # noqa: BLE001
            log(f"{type(e).__name__}: {e}")
            t = clock()
            self._unread = t if self._unread is None else self._unread
            if t - self._unread >= patience:
                return None
            raise Unreadable(str(e)) from None
        self._unread = None
        return next((v for v in views if (v.get("flow") or {}).get("key") == key), None)

    def surely(self, key: str) -> dict | None:
        """send(), waited for while the record cannot be read."""
        while True:
            try:
                return self.send(key)
            except Unreadable:
                self.job.progress("The Trainer's record of the rented machines cannot be read just now")
                pause(self.job, BEAT)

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

    def held(self, key: str) -> bool:
        """The app still holds this machine for the next step. Not once its own hour limit is used up, also while it runs
        after a new start to save its files. (True as well when the app's record cannot be read just now.)"""
        try:
            return bool((self.m.rental(key) or {}).get("held"))
        except (Exception, SystemExit) as e:  # noqa: BLE001
            log(f"{type(e).__name__}: {e}")
            return True

    def still(self, key: str) -> bool:
        """Whether a rental that was settled a while ago still is, asked anew: vast.ai can list a machine again that it
        had left out for long enough to count as deleted, and the app then takes up its ending again."""
        r = self.known(key)
        if key in self._stopped_here:  # (the app's record did not say it, vast.ai did)
            state = self.market.stop_state(r["instance"])
            if state["stopped"] or not state["known"]:  # (a look that failed says nothing)
                return True
            del self._stopped_here[key]
            self.job.rental(key, state=self.up(r))
            return False
        r = self.sync(key)
        e = self.ending(key) if self.m.holder is not None else None  # (a program that hangs never says that it is over)
        return r["state"] in SETTLED and (e is None or e["state"] != "going" or bool(e.get("unread")))

    @staticmethod
    def up(rental: dict) -> str:
        """The state of a machine that is not at rest. `running` needs the time of its own timer."""
        return "running" if rental["timerEndsAt"] else "starting"

    def awake(self, key: str) -> bool:
        """Whether a machine that is `stopped` in job.json runs again: somebody started it. One that is gone for good is
        written down as `deleted`. vast.ai is asked itself, and what it does not say changes nothing."""
        began = clock()
        while True:
            r = self.known(key)
            state = self.market.stop_state(r["instance"])
            if state["status"] != "gone":
                return state["known"] and not state["stopped"]
            if self.gone(r):
                self.job.rental(key, state="deleted")
                return False
            if clock() - began >= OVER_WAIT:
                return False
            self.job.progress("Looking for the rented machine on vast.ai")
            pause(self.job, BEAT)

    def reopen(self) -> None:
        """The job of a step goes on, because its machine runs again: job.json cannot say that of one that is ended."""
        long = self.job.long
        with long._lock:
            if long.state == "ended":
                long._save({**long.data, "state": "started"})

    def make_room(self) -> None:
        """Rents that vast.ai refused must not use up the places in job.json: with all of them taken the oldest `none` goes.
        That is minutes after it was written, so the runner has read it as `none` and keeps it so; it needs no ending."""
        long = self.job.long
        with long._lock:
            rentals = long.rentals
            old = next((r for r in rentals if r["state"] == "none"), None)
            if len(rentals) >= rj.RENTALS_MAX and old is not None:
                long._save({**long.data, "rentals": [r for r in rentals if r is not old]})

    def released(self, key: str) -> bool:
        """The machine was at rest since the workflow used it, whatever stopped it: when it runs, the user started it."""
        try:
            return bool((self.m._flow_send(key) or {"flow": {}})["flow"].get("released"))
        except (Exception, SystemExit) as e:  # noqa: BLE001 - (the record cannot be read just now)
            log(f"{type(e).__name__}: {e}")
            return False

    def price_known(self, key: str) -> bool:
        """The app has checked the price of this machine's contract. (False as well when its record cannot be read.)"""
        try:
            return bool((self.m._flow_send(key) or {"flow": {}})["flow"].get("price_ok"))
        except (Exception, SystemExit) as e:  # noqa: BLE001
            log(f"{type(e).__name__}: {e}")
            return False

    def in_use(self, key: str, ask: bool = False) -> bool:
        """The user took this machine back (they started it after it was at rest) and something of their own goes on there, by
        what the app's own idle check looks at: a send, a run that this rental's send did not start, one that waits for this
        machine in the Fleet's queue or in its own, a LoRA test. No command touches it then. `ask`: the machine itself says
        what no program has seen yet. False when the app's record cannot be read, or the machine does not answer for a
        minute: nobody could say so, and a machine that is not stopped costs money."""
        try:
            flow = self.m._flow_send(key)
            iid = flow and flow["instance"]
            if not iid or not flow["flow"]["released"]:
                return False
            if any(x["instance"] == iid and x["id"] != flow["id"] and x["state"] not in self.v.send.FINAL for x in self.m.sends()):
                return True
            if any(x["id"] != flow["id"] for x in self.v.send.entries_on(self.fleet.read(), iid)):
                return True
            runs = [r for r in self.fleet.runs(instance=iid, state="running") if r.get("entry") != flow["id"]]
            # (a record that no program moves on may be old: the machine itself is asked)
            if any(self.m.holder is not None or not self.run_over(r) for r in runs):
                return True
            if not ask or (self.known(key) or {}).get("state") in SETTLED:
                return False
            snap, began = self.look(iid), clock()
            while not snap.get("ok") and clock() - began < ASK_AGAIN:  # (one look that failed must not cost the user a run)
                pause(self.job, BEAT)
                snap = self.look(iid)
            if snap.get("ok") and (snap.get("tests_running") or (snap.get("queue") or {}).get("waiting")):
                return True
            own = {r["job"] for r in self.fleet.runs(instance=iid) if r.get("entry") == flow["id"] and r["state"] in ("running", "lost")}
            return bool(snap.get("ok") and snap.get("job_running")) and (snap.get("job") or {}).get("job") not in own
        except rj.Stopped:
            raise
        except (Exception, SystemExit) as e:  # noqa: BLE001
            log(f"{type(e).__name__}: {e}")
            return False

    def taken(self, key: str):
        r = self.known(key)
        raise rj.JobError("rental-left", f"The rented machine {r['instance']} is in use by a run or a LoRA test that is not this "
                                         f"workflow's. It was left alone and still costs ${r['pricePerHour']:.2f} per hour. End "
                                         "it in the Trainer.")

    def ending(self, key: str) -> dict | None:
        try:
            return self.m.ending(key)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            log(f"{type(e).__name__}: {e}")
            return {"then": "", "state": "going", "text": "", "error": None, "unread": True}

    def seconds_left(self, rental: dict) -> float | None:
        """Until the approved hours are over (the machine's own timer ends it RESERVE seconds later)."""
        ends = rental.get("timerEndsAt")
        return None if ends is None else ends / 1000 - RESERVE - now()

    def within(self, most: float, work, text: str, look=None):
        """work(), a copy to or from a machine, in a thread of its own; progress lines and look() go on beside it. It is
        ended, its ssh program too, after `most` seconds (Overdue) and when a Stop or an error of look() ends the waiting."""
        if most <= 0:
            raise Overdue("there is no time left for it")
        cut, got, began = threading.Event(), {}, clock()

        def run() -> None:
            here.cut = cut
            try:
                got["answer"] = work()
            except BaseException as e:  # noqa: BLE001 - (raised in the command's own thread below)
                got["error"] = e
        thread = threading.Thread(target=run, name="rulz-copy", daemon=True)
        thread.start()
        try:
            while True:
                thread.join(BEAT)
                if not thread.is_alive():
                    break
                if clock() - began >= most:
                    raise Overdue(f"it was not through after {most:.0f} seconds")
                self.job.progress(text)
                if look is not None:
                    look()
                pause(self.job, 0)
        finally:
            cut.set()
            thread.join(CUT_WAIT)
        if "error" in got:
            raise got["error"]
        return got["answer"]

    # -- its run, asked on the machine itself

    def target(self, instance: int):
        """The ssh connection to a machine, also to one the Fleet does not list yet."""
        return self.fleet.remote_for(self.fleet.read()["instances"].get(str(instance)) or {"id": instance})

    def look(self, instance: int) -> dict:
        return self.fleet.poll(self.fleet.read()["instances"].get(str(instance)) or {"id": instance})

    def stop_run(self, rec: dict, kill: bool = False) -> None:
        """The Trainer's Stop for this run on its own machine. (Fleet.stop_run looks for the name on every machine, and by
        a machine's number it stops whatever runs there.) It needs no lock. `kill`: ended at once, without its last save."""
        done = self.target(rec["instance"]).agent("stop", *(["--kill"] if kill else []), "--job", rec["job"], retry=False)
        if done.returncode != 0:
            raise RuntimeError((done.stderr or b"").decode("utf-8", "replace").strip() or "the machine did not take the stop")
        self.fleet.update_run(rec["key"], lambda r: r.update(stopped_by_user=True))

    def run_over(self, rec: dict) -> bool:
        """The machine says that this run is over. For when no program moves the Fleet's record of it on."""
        snap = self.look(rec["instance"])
        return bool(snap.get("ok")) and not (snap.get("job_running") and (snap.get("job") or {}).get("job") == rec["job"])

    def listing(self, rec: dict) -> dict[str, int]:
        """{name in the run's folder: size} of every file of a run on its machine but the training states."""
        done = self.target(rec["instance"]).agent("files", rec["job"], "--what", "tree")
        if done.returncode != 0:
            raise RuntimeError((done.stderr or b"").decode("utf-8", "replace").strip() or "no answer")
        files = json.loads(done.stdout)["files"]
        problem = self.v.remote.listing_problem(files, under=rec["job"])
        if problem:
            raise ValueError(problem)
        return {f["path"].partition("/")[2]: f["size"] for f in files}

    def newest_state(self, rec: dict) -> int | None:
        """The step of the newest whole training state of a run on its machine, None when it has none. Raises when the
        machine does not say it."""
        done = self.target(rec["instance"]).agent("files", rec["job"], "--what", "states")
        if done.returncode != 0:
            raise RuntimeError((done.stderr or b"").decode("utf-8", "replace").strip() or "no answer")
        files = json.loads(done.stdout)["files"]
        problem = self.v.remote.listing_problem(files, under=rec["job"])
        if problem:
            raise ValueError(problem)
        return max((int(f["path"].split("/")[1].removeprefix("state_")) for f in files), default=None)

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
        t = clock()
        try:
            i = self.intent(key)
        except self.v.market.MarketError as e:  # (the app's record of its rents cannot be read)
            log(e.message)
            i = {"state": "unreadable"}
        if i is None:
            return False
        if i["state"] != "unresolved":
            # (whoever runs the sends is through in ten minutes: a program that hangs is not waited for)
            if t - self._waited.setdefault(key, t) >= 2 * SEARCH:
                self.unclear(key)
            self._under_way.add(key)
            return True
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
        if self.in_use(key, ask=True):
            self.taken(key)
        try:
            self.m.end_rental(key, then, confirm)
        except self.v.send.SendBusy:
            raise rj.JobError("busy", OLD_HOLDER, retry=True) from None

    def finish(self, key: str, then: str, most: float, text: str, stopping: bool = False) -> dict:
        """Ends this command's machine and follows it to the end; answers the ending as settle() does."""
        return self.alone(key, self.finishing(key, then, most, text, stopping), stopping, first=True)

    def finishing(self, key: str, then: str, most: float, text: str, stopping: bool = False, confirm: int | None = None):
        """An ending that holds whatever the app's own record is worth: when that cannot be read or written, or has no such
        send, the machine is stopped through vast.ai's list and never deleted. `stopping`: also under an older program."""
        since = clock()
        while True:
            try:
                self.ask_end(key, then, confirm)
                break
            except rj.JobError as e:  # (an older program runs the sends)
                if not stopping or e.code == "rental-left":
                    raise
                self.stop_here(key)
                break
            except (Exception, SystemExit) as e:  # noqa: BLE001
                log(f"{type(e).__name__}: {e}")
                try:
                    known = self.send(key) is not None
                except Unreadable:
                    known = True
                if not known or clock() - since >= UNREADABLE:
                    return (yield from self.drifting(key, most))
            yield text
        return (yield from self.settling(key, most, text))

    def finish_stop(self, key: str, then: str, fetched: bool, most: float) -> None:
        """The end of a machine after a Stop. `delete`: this command proves the files and deletes the machine itself, since
        nobody can once it is stopped: when the work there is over and was `fetched`, or when a delete is under way already
        (nothing is asked twice). DELETE_BY after the Stop, or when that fails, it is stopped instead."""
        since = stopped_at(self.job)
        if then != "delete":
            self.finish(key, "stop", most, "Stopping the rented machine", stopping=True)
            return
        self.surely(key)
        e, got = self.ending(key), None
        under_way = e is not None and e["then"] == "delete"
        left = since + DELETE_BY - now()
        if left > 0 and (under_way or fetched):
            try:
                if not under_way:
                    self.ask_end(key, "delete")
                got = self.alone(key, self.settling(key, left, "Deleting the rented machine"), stopping=True, first=True)
            except rj.JobError as x:
                if x.code == "rental-unclear":
                    raise
                log(x)
            except (Exception, SystemExit) as x:  # noqa: BLE001 - (the app's record cannot be written: a stop needs none)
                log(f"{type(x).__name__}: {x}")
        if got is None:
            got = self.finish(key, "stop", most, "Stopping the rented machine", stopping=True)
        self.tell(got, key)
        if self.known(key)["state"] == "stopped" and not self.missing(got):
            why = got["text"] if got.get("error") else "The rented machine was stopped, not deleted: its files were not proven " \
                                                       "to be on this PC in time."
            self.job.note(f"{why} {self.price_text(key)}", "warning")

    def gone(self, r: dict, rows: list[dict] | None = None) -> bool:
        """vast.ai has this machine no more. `deleted` is final, so it takes what the app's own sender asks for: not on two
        whole lists a while apart, and for a machine nobody has reached yet not for ten minutes after the rent either.
        Asked at every look; a list that could not be read says nothing."""
        iid, t = r["instance"], clock()
        if rows is None:
            if t - self._listed_at.get(iid, -1e18) < SEARCH_EVERY:
                return False
            self._listed_at[iid] = t
            try:
                rows = self.market.instances()
            except self.v.market.MarketError as e:
                log(e.message)
                return False
        if any(x["id"] == iid for x in rows):
            self._absent.pop(iid, None)
            return False
        first = self._absent.setdefault(iid, t)
        return t - first >= GONE_AFTER and (r["timerEndsAt"] is not None or now() - (r["startedAt"] or 0) / 1000 >= SEARCH)

    def left(self, key: str):
        r = self.known(key) or {}
        raise rj.JobError("rental-left", f"The rented machine {r.get('instance') or r.get('label') or ''} may still be "
                                         "running: vast.ai did not confirm that it stopped. Look at your instances on "
                                         "vast.ai.")

    def stop_here(self, key: str) -> None:
        """Stops this command's own machine through vast.ai itself (never a delete), and says so in job.json once
        vast.ai reports it at rest. rental-left for one that the user uses."""
        r = self.known(key)
        if r is None or r["instance"] is None or r["state"] in SETTLED:
            return
        try:
            state = self.market.stop_state(r["instance"])
            if state["status"] == "gone":
                if self.gone(r):
                    self._stopped_here.setdefault(key, clock())
                    self.job.rental(key, state="deleted")
            elif state["stopped"]:
                self._stopped_here.setdefault(key, clock())
                self.job.rental(key, state="stopped")
            elif clock() - self._stopped_here.get(key, -1e18) >= STOP_AGAIN:
                if self.in_use(key, ask=True):
                    self.taken(key)
                self._stopped_here[key] = clock()
                self.market.stop(r["instance"])
        except self.v.market.MarketError as e:
            log(e.message)

    def drive(self, work: dict, stopping: bool = False, first: bool = False) -> dict:
        """Runs one waiting (a generator: it yields what to show and returns its answer) for each key side by side, one
        look every BEAT seconds. Answers {key: its answer, or its rental-left or rental-unclear}. `stopping`: a Stop,
        which goes on under an older program as well. `first`: what the waitings ask for is asked before the sends move on
        (else a delete that is under way could be through before the stop that takes its place)."""
        work, out, many = dict(work), {}, len(work)
        while True:
            try:
                if not first:
                    self.beat()
                first = False
            except rj.JobError:
                if not stopping:
                    raise
                for key in list(work):
                    try:
                        self.stop_here(key)
                    except rj.JobError as e:
                        out[key] = e
                        del work[key]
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
                except (Exception, SystemExit) as e:  # noqa: BLE001 - (nor does an error with one keep the others running)
                    if many == 1:
                        raise
                    log("".join(traceback.format_exception(e)))
                    out[key] = rj.JobError("rental-left", "A rented machine could not be ended; the log says why. Look at your "
                                                          "instances on vast.ai.")
                    del work[key]
            if not work:
                return out
            self.job.progress(f"{text} (machine {len(out) + 1} of {many})" if many > 1 else text)
            pause(self.job, BEAT)

    def drive_all(self, keys: list[str], waiting, most: float, stopping: bool = False, first: bool = False) -> dict:
        """drive() for several machines, each with waiting(key, its seconds). One that ended early is looked at again when
        the last one is through, and ended again when it is there after all."""
        began, out, todo = clock(), {}, list(keys)
        while todo:
            left = most - (clock() - began)
            out.update(self.drive({key: waiting(key, left) for key in todo}, stopping, first))
            todo = [key for key in keys if not isinstance(out[key], rj.JobError) and not self.still(key)]
            if todo and clock() - began >= most:
                for key in todo:
                    out[key] = rj.JobError("rental-left", f"The rented machine {self.known(key)['instance']} is listed again by "
                                                          "vast.ai and may be running. Look at your instances on vast.ai.")
                break
            if todo:
                pause(self.job, BEAT)
        return out

    def alone(self, key: str, waiting, stopping: bool = False, first: bool = False) -> dict:
        got = self.drive({key: waiting}, stopping, first)[key]
        if isinstance(got, rj.JobError):
            raise got
        return got

    def settle(self, key: str, most: float, text: str, stopping: bool = False) -> dict:
        """Follows the ending of a rental until vast.ai says that the machine is stopped or gone. Answers the ending ({}
        when there was none to follow). rental-left or rental-unclear when that is not known within `most` seconds."""
        return self.alone(key, self.settling(key, most, text), stopping)

    def settling(self, key: str, most: float, text: str):
        began = moved = clock()
        seen, over, again = None, None, False
        while True:
            rental, e = self.sync(key), self.ending(key)
            state, t = rental["state"] if rental else "none", clock()
            says = e and (e["state"], e["text"])
            if says != seen:
                seen, moved = says, t
            idle = t - moved if e and e["state"] == "going" else 0.0
            # (at rest is all a stop wants, also when the program that runs the sends does not say so)
            if state in SETTLED and (e is None or e["state"] != "going" or key in self._stopped_here or (
                    self.m.holder is None and (e["then"] == "stop" or idle >= PROOF_WAIT))):
                return e or {}
            if state in ("asked", "unclear"):
                self.searching(key)
                if e and e["error"] == "unclear" and e["state"] != "going":
                    self.unclear(key)
            elif e and e["state"] != "going":
                over = t if over is None else over
                if self.in_use(key):
                    self.taken(key)
                if e["error"] == "not-deleted" and not again and t - over >= ONCE_MORE:
                    # (left alone for a run that is over by now, or that was only on an old record: ended as it was asked)
                    again, over = True, None
                    try:
                        self.ask_end(key, e["then"], rental["instance"])
                    except (Exception, SystemExit) as x:  # noqa: BLE001 - (then it is stopped below)
                        if isinstance(x, rj.JobError) and x.code == "rental-left":
                            raise
                        log(f"{type(x).__name__}: {x}")
                elif t - over >= 2 * OVER_WAIT:
                    self.left(key)
                elif t - over >= OVER_WAIT:  # (the app's own record does not say so: vast.ai is asked, and told to stop it)
                    self.stop_here(key)
            if key in self._stopped_here or (idle >= OVER_WAIT and e.get("unread")) or (
                    idle and self.m.holder is None and idle >= (HOLDER_WAIT if e["then"] == "stop" else PROOF_WAIT)):
                self.stop_here(key)  # (another program runs the sends and does nothing for this one, or nobody can)
            if t - began >= most:
                if state in ("asked", "unclear"):
                    self.unclear(key)
                self.left(key)
            yield f"{text}: {e['text']}" if e and e["text"] else text

    def adrift(self, key: str, most: float = 1500.0) -> None:
        """A rental the app's own records do not know any more (they were cleared): only vast.ai's list tells. The
        machine is stopped and never deleted: nobody can say what is on it. Its number decides when it is known: vast.ai
        gives each contract its own, and it came from vast.ai's answer to this rent, or from the row with the label of this
        rent, which nobody else has. A label can be changed on vast.ai's site. Without a number the label finds it."""
        self.alone(key, self.drifting(key, most), True)

    def drifting(self, key: str, most: float):
        began, asked, looked, row = clock(), None, -1e18, None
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
            row = next((x for x in rows or [] if (x["label"] == r["label"] if r["instance"] is None else
                                                  x["id"] == r["instance"])), None)
            if row is None and rows is not None and r["instance"] is not None:
                try:  # (a list of an odd shape reads as an empty one: its own page is asked too)
                    row = self.market.look(r["instance"])
                except self.v.market.MarketError as e:
                    log(e.message)
                    rows = None
            if row is not None:
                self._absent.pop(row["id"], None)
                look = self.market.stop_state(row["id"])  # (the list alone does not tell a machine that waits for its card)
                rest = look["stopped"] and look["status"] != "gone"
                if not rest and (asked is None or t - asked >= STOP_AGAIN):
                    if self.in_use(key, ask=True):
                        self.taken(key)
                    asked = t
                    try:  # (first: a job.json that cannot be written must not keep the machine running)
                        self.market.stop(row["id"])
                    except self.v.market.MarketError as e:
                        log(e.message)
                state = "stopped" if rest else self.up(r)
                if r["instance"] is None or (look["known"] and look["status"] != "gone" and r["state"] != state):
                    self.job.rental(key, state=state, instance=row["id"])
                if rest:
                    return {}
            if row is None and rows is not None and r["instance"] is not None and self.gone(r, rows):
                self.job.rental(key, state="deleted")
                return {}
            if r["instance"] is None and row is None and t - began >= SEARCH:
                self.unclear(key)
            if t - began >= most:
                self.left(key)
            yield "Looking for the rented machine on vast.ai" if row is None else "Stopping the rented machine"

    # -- what became of its files, for a person

    def tell(self, e: dict, key: str, price: bool = True) -> None:
        """Notes for what an ending left out, did not get or kept beside."""
        for x in (e.get("left_out") or [])[:5]:
            files = x.get("files") or 0
            self.job.note(f"Not fetched from the machine: {x['what']} ({files} file{'' if files == 1 else 's'}, "
                          f"{size_text(x.get('size') or 0)}): {x['why']}.", "info")
        if e.get("kept"):
            self.job.note("Files on this PC that differed from the machine's were not written over. They were kept beside "
                          f"them: {some(e['kept'])}.", "warning")
        names = self.missing(e)
        if names and (self.known(key) or {}).get("state") == "deleted":
            self.job.note(f"Not on this PC, and the machine does not exist any more: {some(names)}.", "warning")
        elif names:
            self.job.note(f"Not on this PC, only on the stopped machine: {some(names)}."
                          f"{' ' + self.price_text(key) if price else ''}", "warning")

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

    def files_missing(self, key: str, e: dict, then: str = "fetch them in the workflow"):
        """`then`: what gets the files once the user has started the machine."""
        names = self.missing(e)
        what = f": {some(names)}." if names else ". " + (e.get("text") or "They could not be compared with this PC.")
        if (self.known(key) or {}).get("state") == "deleted":
            raise rj.JobError("files-missing", f"Not every file of the rented machine came to this PC{what} The machine does "
                                               "not exist any more.")
        raise rj.JobError("files-missing", f"Not every file on the rented machine is on this PC{what} The machine is "
                                           f"stopped, not deleted. {self.price_text(key)} {self.how(then)}")

    @staticmethod
    def how(then: str, what: str = "them") -> str:
        return f"To get {what}, start it in the Trainer (Rent GPUs), then {then}."

    def price_text(self, key: str) -> str:
        if (self.known(key) or {}).get("state") == "deleted":
            return "The machine does not exist any more."
        disk = (self.known(key) or {}).get("diskPerDay")
        return "Its disk still costs money until it is deleted." if disk is None else \
            f"Its disk costs ${disk:.2f} per day until it is deleted."
