"""A run on SaladCloud, from the click until every file is on this PC and the machine is gone (docs/saladcloud-plan.md,
"Phase 3 in detail", part 2). No screen uses it yet.

The steps are those of a vast.ai send (rulz_send.SendManager), with a folder, a Fleet and a market of their own. What differs:

- Each run gets a machine of its own, which ends with it: a stop loses the disk, so there is nothing to keep or start again.
- What the machine costs is the money layer's (rulz_salad_market.SaladMarket). This module asks it for a machine, and ends every
  rental whose send is over. There is no watchdog and no boot timer on the machine: SaladCloud's own schedule is that.
- Files come here while the run goes, because a machine can vanish. After the run everything in output/ has to be here, proven
  by SHA-256 (as for a workflow's machine on vast.ai), before the machine ends. When files do not come, the app tries for
  two hours, says so after ten minutes, and then ends the machine (the owner's decision 2 in the plan).
- When SaladCloud takes the machine away and the order allows it, the send begins again on the next one, whose disk is empty, and
  the run goes on from its newest training state on this PC ("Phase 4 in detail"). `turn` says which machine a send works on.
- Whatever else does not go on has such a clock too (LIMITS), because nothing on the machine would end it. Only time in
  which the app could try counts: not the hours in which it was closed, or the PC asleep or offline.

Standard library only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import rulz_files
import rulz_fleet
import rulz_remote as remote
import rulz_salad
import rulz_send
from rulz_fleet import Fleet, Refused
from rulz_ids import SALAD
from rulz_market import MarketError
from rulz_salad import SaladError
from rulz_salad_market import ENDED, PORTAL, SaladMarket, clock, search_costs
from rulz_send import ALL_HERE, FINAL, SendError, SendManager, after_decision, choice_for, clean

MONEY_EVERY = 10.0  # seconds between two looks at the rentals
HOUR = 3600.0
# What does not go on, and for how long that may be before the machine is ended: "work" (a step before the run stands still),
# "retry" (it fails each time), "start" (the run does not start), "files" (they do not come). The user decides about a silent
# machine under a run ("run"), which may be fine, and about a run that makes no step any more ("hung"): these are only said.
LIMITS = {"work": 2 * HOUR, "retry": HOUR / 2, "start": HOUR / 2, "files": 2 * HOUR, "run": None, "hung": None}
ALERT = 600.0  # seconds after which it is said
FIRST_WAIT, LONGEST_WAIT = 30.0, 600.0  # seconds between two tries: doubled each time
TOGETHER = 600.0  # seconds between the end of a run and that of its machine, up to which the machine ended both
STILL = 600.0  # seconds without any change after which a step or a download counts as one that does not go on
HUNG = HOUR  # and a run without a new step
SLOWEST = 5e6 / 8  # bytes per second for an upload that does not say how far it is (5 Mbit/s)
BREAKS = 5  # comparisons that break off while bytes arrive: the time of these does not count
COUNTED = 300.0  # the most that counts between two looks at SaladCloud: in a longer gap the app could not try
HOLDS = 900.0  # seconds a comparison of the files is good for: names, sizes and times are looked at again before the stop
LOOK_EVERY = 60.0  # seconds between two looks at what goes on on a machine without a send
UNREADABLE = 60.0  # seconds after which it is said that rentals.json cannot be read
NEW_CLOCK = {"spent": 0.0, "at": None, "said": False, "tries": 0, "breaks": 0, "moving": False}  # (see _stuck)
WHY = 150  # the most letters of a reason in an alert
FILE_STEPS = ("download", "cache", "after")
AGAIN = "trying again"
NO_SENDS = "This app cannot follow its runs at SaladCloud now"
QUIET_EVENTS = ("started", "running", "moved", "ended")  # the send says these itself
STATES_EVERY = 600.0  # seconds between two looks for a newer training state: what came after it is lost with the machine
STATE_FILES = ("lora.safetensors", "adapter_native.safetensors", "train_state.pt")  # (the last one makes a state whole)
LOG_SUFFIXES = {".log", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".csv"}  # the small files of a run, as rulz_agent.py has them
RENAMED = {"train.log", "console.log", "status.json"}  # what a run writes anew (as rulztrainer.jobs_train.keep_earlier_logs)
IN_VAIN = "The run finished, but SaladCloud took the machine away before every file was here, and no training state is here that it "
IN_VAIN += "can go on from."
MOST_BARREN = 2  # machines in a row that brought no newer training state, after which a run does not go on
AWAY = "SaladCloud took the machine away and looks for another one"
NO_STATE = (FileNotFoundError, NotADirectoryError, ValueError, KeyError, TypeError, AttributeError)  # what a damaged one gives
LATE_LOOK = 2 * rulz_fleet.POLL_DEADLINE  # seconds in which a look at a machine that is gone can still arrive
OWN_MACHINE = "On SaladCloud each run gets a machine of its own, which ends with it."
BUSY = "reachable"  # (rulz_send.CONDITIONS: every other one means that something still goes on there)


def _nothing(*args, **kwargs) -> None:
    """For what a SaladCloud machine does not have."""


def turn_of(row: dict) -> int:
    """Which machine this is about (of a rental, a send or the Fleet's machine): 1 is the first, each empty disk counts."""
    return row.get("turn") or 1


def saves_states(config: dict) -> bool:
    """Whether a run with these settings can save training states: then another machine can go on from the newest one."""
    return not (config.get("race") or config.get("finetune"))


class SaladRemote(remote.Remote):
    """The machine under a rental, looked up in the project that the rental was made in."""

    def __init__(self, market: SaladMarket, instance: str, key: str | None, folder: str, conn: dict | None = None):
        self.market = market
        super().__init__(instance, key, folder, conn=conn, remember=False)

    def _find(self) -> dict:
        """Never a machine that the rental does not know yet: its limits are not set there, and its disk is empty."""
        try:
            found = rulz_salad.find_connection(self.instance, self.key, api=self.market.api_of(self.instance))
            rental = next((r for r in self.market.rentals() if r["id"] == self.instance and r["ours"]), None)
        except (SaladError, MarketError) as e:
            raise remote.Unreachable(str(e)) from None
        if rental and rental["state"] in ("running", "moving"):
            now, before = (rental["machine"] or {}).get("id"), getattr(self, "conn", None)
            if found.get("allocation") != now:
                raise remote.Unreachable("SaladCloud has another machine there, which this app has not taken over yet.")
            if before and before.get("allocation") == now and remote.moved(before, found):
                self.market.emptied(self.instance, now)
        return found


class SaladFleet(Fleet):
    """The Fleet of SaladCloud's machines, in a folder of its own."""

    needs_all = True  # (a machine can be gone at any moment: "its files came" has to be true without a comparison)

    def __init__(self, home, market: SaladMarket, connect=None, fetch=None, send=None, now=time.time, **kwargs):
        self.market, home = market, home or rulz_salad.HOME / "fleet"  # (never vast.ai's, which is the default there)
        super().__init__(
            home=home, connect=connect, list_instances=self._list, fetch=fetch, send=send, now=now, ids=SALAD, **kwargs
        )
        self._turns: dict[str, int] = {}  # which machine the connection that is kept in mind belongs to

    def _connect(self, inst: dict) -> SaladRemote:
        conn = inst.get("conn")
        with suppress(MarketError):
            rental = next((r for r in self.market.rentals() if r["id"] == str(inst["id"]) and r["ours"]), None)
            now = ((rental or {}).get("machine") or {}).get("id")
            if conn and now and turn_of(rental) == turn_of(inst) and conn.get("allocation") != now:
                conn = None  # (of the machine before this one: somebody saved it late)
        return SaladRemote(self.market, self.ids.parse(inst["id"]), self.key, self.folder, conn=conn)

    def remote_for(self, inst: dict):
        iid, turn = str(inst["id"]), turn_of(inst)
        with self.guard:
            if self._turns.setdefault(iid, turn) != turn:
                self.remotes.pop(iid, None)
                self._turns[iid] = turn
        found = super().remote_for(inst)
        with self.guard:
            if self._turns.get(iid) != turn and self.remotes.get(iid) is found:  # (the next machine came meanwhile)
                self.remotes.pop(iid)
        return found

    def pull(self, inst: dict, key: str, kinds: list[str], final: bool = False, **kwargs) -> dict:
        return self._gone(key) or super().pull(inst, key, kinds, final, **kwargs)

    def pull_states(self, inst: dict, key: str, final: bool = False) -> dict:
        return self._gone(key) or super().pull_states(inst, key, final)

    def _gone(self, key: str) -> dict:
        """Why nothing more comes of a run. (Its folder may belong to the next one, and its name to a run there.)"""
        return {"error": "SaladCloud took its machine away."} if (self.load_run(key) or {}).get("moved") else {}

    def pull_folder(self, rec: dict) -> Path:
        """A run that got a folder at its takeover never uses another one, also when that one could not be made then: the usual
        folder has the files of the run before it."""
        folder = rec.get("folder")
        if folder and rec.get("own_folder") and not Path(folder).is_dir() and self.pulls_missing() is None:
            return Path(folder)
        return super().pull_folder(rec)

    def _read(self) -> dict:
        data = super()._read()
        data["settings"]["states_every"] = min(data["settings"]["states_every"], STATES_EVERY)
        return data

    def _list(self) -> list[dict]:
        """The project's machines with RulZ AI Trainer. One that nobody can tell about is as it was: not gone. Nor is the machine of
        a rental that goes on: one odd list proves nothing, and the rentals ask more than once before they give it up."""
        try:
            rows = [row for row in self.market.instances() if row["is_rulz"]]
            going = [r for r in self.market.rentals() if r["ours"] and r["want"] == "run" and r["state"] in ("running", "moving")]
        except MarketError as e:
            raise remote.Unreachable(e.message) from None
        known = self.read()["instances"]
        for row in rows:
            if not row["actual_status"]:
                row["actual_status"] = (known.get(row["id"]) or {}).get("status") or ""
        by_id = {row["id"]: row for row in rows}
        for rec in going:
            inst = known.get(rec["id"]) or {}
            if inst.get("status") == "running" and not inst.get("gone"):
                if rec["id"] not in by_id:
                    rows.append({"id": rec["id"], "label": rec["label"], "gpu_name": rec["gpu"], "dph_total": rec["rate"]})
                    by_id[rec["id"]] = rows[-1]
                by_id[rec["id"]]["actual_status"] = "running"
        return [row for row in rows if row["actual_status"]]

    def interruptible(self, rec: dict) -> bool:
        return True

    def enqueue(self, job: str = "", config: dict | None = None, entries: list[dict] | None = None, **options):
        if not entries or not all(e.get("send") for e in entries):
            raise Refused(OWN_MACHINE)
        return super().enqueue(entries=entries)

    def continue_run(self, key, instance=None, local_state=None) -> list[dict]:
        raise Refused("A SaladCloud machine ends with its run, so nothing can go on there. Send the run again.")

    def auto_continue(self, snaps: dict) -> None:
        """Nothing: a machine that comes back has an empty disk. (The send brings the training state there.)"""

    # -------- a machine that was taken away

    def stop_run(self, name: str, kill: bool = False, instance=None) -> dict:
        for rec in self.runs(instance=instance, state="running") if instance is not None else []:
            if rec["job"] == name:
                self.note_stop(rec["key"], self.now())
        return super().stop_run(name, kill, instance)

    def note_stop(self, key: str, at: float | None) -> float | None:
        """The user's wish that a run ends, noted before it is sent: the machine can be gone before its answer is here. Returns
        what was noted before. (A disk that takes no note does not hold the stop up.)"""
        before = []

        def change(rec):
            before.append(rec.get("stop_asked"))
            rec["stop_asked"] = at

        with suppress(OSError):
            self.update_run(key, change)
        return before[0] if before else None

    def stopped(self, rec: dict) -> bool:
        """Whether the user ended this run. A stop without an answer counts until the machine was seen for long after it."""
        seen = (self.read()["instances"].get(str(rec["instance"])) or {}).get("last_seen") or 0
        asked = rec.get("stop_asked")
        return bool(rec.get("stopped_by_user") or asked and seen - asked < TOGETHER)

    def leave(self, iid: str, turn: int, entry: str, takes_over: dict) -> None:
        """Forget the machine before this one, and what was on its way there. `takes_over`: what the next run has of the one
        that ran there (see _taken_over). All of it under the lock: a look that was asked for before finds everything, or nothing."""
        with self.edit() as st:
            for rec in self.runs(instance=iid):
                if not rec.get("moved") or rec.get("state") == "running":  # (whoever began it: it is gone with the disk)
                    self.update_run(rec["key"], self._left)
            looks = self.snapshots()
            if looks.pop(iid, None):
                self._write_json(self.snaps_file, looks)
            q = st["queue"]
            for name in ("waiting", "active", "recent"):
                q[name] = [e for e in q[name] if e.get("id") != entry]
            inst = st["instances"].get(iid)
            if inst is not None and turn_of(inst) != turn:
                for name in ("conn", "down", "error", "dispatching"):
                    inst.pop(name, None)
                inst.update(turn=turn, since=self.now(), takes_over=takes_over)

    def _left(self, rec: dict) -> None:
        """Nothing more comes of a run whose machine is gone."""
        if rec.get("state") == "running":
            rec.update(state="lost", ended=self.now(), lost_at=self.now(), lost_intended=None)
            rec["error"] = rec.get("error") or "SaladCloud took the machine away"
        rec.update(moved=True, fill=False, final_pull=False, states_final=True, drive_final=False)

    def next_run_has(self, iid: str, takes_over: dict) -> None:
        with self.edit() as st:
            if iid in st["instances"]:
                st["instances"][iid]["takes_over"] = takes_over

    def observe(self, st: dict, inst: dict, snap: dict) -> None:
        if 0 < (inst.get("since") or 0) - (snap.get("polled") or 0) < LATE_LOOK:  # (at the machine before this one)
            return
        super().observe(st, inst, snap)
        if inst.get("takes_over"):
            self._taken_over(inst)

    def _taken_over(self, inst: dict) -> None:
        """The first look that shows the next run. In the same moment, before anything of it is downloaded: it goes on in the
        folder of the one before it, with its training states and its beginning, and the old record leads to it. A run that
        begins again (`goes_on` False) gets a folder of its own, so that nothing of the old one is written over."""
        plan, runs = inst["takes_over"], self.runs(instance=inst["id"])
        new = next((r for r in runs if r["job"] == plan["job"] and not r.get("moved")), None)
        if new is None:
            return
        old = next((r for r in runs if r["key"] == plan["run"]), None) if plan["goes_on"] else None
        with suppress(OSError):  # (else the first download makes it, see pull_folder)
            if plan["folder"]:
                Path(plan["folder"]).mkdir(parents=True, exist_ok=True)
        fields = {"folder": plan["folder"], "own_folder": True} if plan["folder"] else {}
        if old is not None:
            fields.update(started=old.get("started") or new.get("started"), continued_from=old["key"])
            fields["states_pulled"] = [had for had in old.get("states_pulled") or [] if self._now_of(had, new["key"])]
        self.update_run(new["key"], lambda r: r.update(fields))
        if old is not None:
            self.update_run(old["key"], lambda r: r.update(moved_to=new["key"]))
        del inst["takes_over"]

    def _now_of(self, had: dict, key: str) -> bool:
        """A training state here belongs to the run that went on from it: so it is not fetched again, and goes when a newer
        one is here."""
        try:
            path = Path(had["path"]) / "pulled.json"
            marker = self._read_json(path)
            if isinstance(marker, dict) and marker.get("run") != key:
                self._write_json(path, {**marker, "run": key})
            return isinstance(marker, dict)
        except (OSError, KeyError, TypeError):
            return False

    def reboot(self, iid, force: bool = False, kill: bool = False) -> dict:
        raise Refused("SaladCloud's machines cannot be rebooted from here.")

    def check_update(self, iid) -> dict:
        raise Refused("A SaladCloud machine has the version of its image, which goes with this app.")

    def update_trainer(self, iid, discard: bool = False, force: bool = False, reinstall: bool = False) -> dict:
        return self.check_update(iid)

    def webui_link(self, iid) -> dict:
        raise Refused("The WebUI of a SaladCloud machine has no address of its own.")


class SaladSends(SendManager):
    """The sends to SaladCloud. step() moves them on; money() looks after the rentals, and is also called by step()."""

    CLOUD = "SaladCloud"
    NAME_TAKEN = "A run called {job} is already on its way. Give this run another name, or wait until that one trains."
    DRIVE = False  # (the list of what is in Google Drive is vast.ai's: a dataset goes up from this PC)
    # setup: everything is in the image, it only has to start. queue and run: _held_up has their clock.
    DEADLINES = {**rulz_send.DEADLINES, "setup": 15 * 60.0, "queue": float("inf"), "run": float("inf")}
    # Everything but a file of this PC that cannot be read ("local"). A failed step would end the machine, with all that was
    # sent there, and what does not pass has the "retry" clock.
    PASSING = ("ssh", "hf", "remote", "checksum", "expired", "withheld", "error")

    def __init__(self, home=None, market=None, fleet=None, files=None, now=time.time, sleep=time.sleep, executor=None):
        home = Path(home) if home else rulz_salad.HOME
        if home.resolve() == Path(remote.STATE).resolve():
            raise SendError("SaladCloud's runs need a folder of their own, not the one of vast.ai.")
        market = market or SaladMarket(home)
        fleet = fleet or SaladFleet(home / "fleet", market, now=now)
        super().__init__(home, fleet, market, files, now, sleep, executor, SALAD)
        self._money_at = self._stepped_at = -1e18
        self._not_ended: set[str] = set()  # rentals whose end could not be asked for, which was said
        self._clocks: dict[str, dict | None] = {}  # what does not go on, by send (saved as its "stuck" when that is possible)
        self._moved: dict[str, dict] = {}  # how far a step before the run was, and since when
        self._again: dict[str, tuple[float, str]] = {}  # when such a step may be tried again, and why it failed (by the workers)
        self._stepped: dict[str, tuple] = {}  # how far the run was, and since when
        self._came: dict[str, tuple] = {}  # how many bytes of a send are here, since when, and when that was looked at
        self._idle: dict[str, float] = {}  # since when no run goes on on the machine of a send that waits for its end
        self._rests: set[str] = set()  # sends whose machine answered in this round, and no run goes on there
        self._complete: set[str] = set()  # sends whose files are all here
        self._alone: set[str] = set()  # machines without a send, which was said
        self._quiet: dict[str, tuple[float, bool]] = {}  # whether nothing goes on on a machine without a send
        self._unread: dict[str, dict] = {}  # for how long a file could not be read, and whether that was said
        self._away: set[str] = set()  # sends whose machine was taken away: none of their steps goes on

    # -------- what the user asks for

    def run_of(self, send: dict) -> dict | None:
        """The Fleet's record of the run of a send."""
        return self._run_of(send) or self._last_run(send)

    def _view(self, s: dict) -> dict:
        """`between`: SaladCloud took the machine away, and no other one has the run yet. `moved`: what the user must know of
        the machines that it took away."""
        between, moved = self._moved_text(s)
        return {**super()._view(s), "moves": s.get("moves") or [], "between": between, "moved": moved}

    def _moved_text(self, s: dict) -> tuple[bool, str]:
        moves, live = s.get("moves") or [], s["state"] not in FINAL
        if live and s["warnings"].get("away"):
            return True, s["warnings"]["away"]
        if not moves:
            return False, ""
        there, step = self._run_of(s) is not None and not s.get("leaving"), (s.get("resume") or {}).get("step")
        text = "SaladCloud took the machine away" + (f" {len(moves)} times, the last time" if len(moves) > 1 else "")
        text += f" at step {moves[-1]['step']}." if moves[-1]["step"] else "."
        where = f"from step {step}" if step else "from the start"
        if there:
            text += f" The run {'continued' if step else 'began'} {where} on another machine."
        elif live:
            text += f" The run {'continues' if step else 'begins'} {where} on another machine, once its files are there."
        return live and not there, text

    def preview(self, config: dict, root, gpus: int = 1, links: dict | None = None, drive: bool = True):
        """A run whose files Windows cannot store under its name is not sent: they would be lost with the machine."""
        plan = super().preview(config, root, gpus, links, drive)
        job = str(config.get("job_name") or "")
        if set(job) & set('<>:"|?*') or job and not remote.windows_safe_part(job):
            reason = "Windows cannot store files under this name, so its files could not come to your PC. Rename the run"
            plan.blockers.append({"key": "job_name", "path": job, "reason": reason})
        return plan

    def create(self, job: str, config: dict, root, *, rent: dict | None = None, instance=None, **kwargs) -> dict:
        """Save a send, order its machine (rent: {"offer": the order, as SaladMarket.rent takes it}) and begin."""
        if instance is not None or set(rent or {}) != {"offer"} or set(kwargs) - {"choices", "press", "links"}:
            raise SendError(OWN_MACHINE)
        moves = rent["offer"].get("moves")
        if not saves_states(config) and isinstance(moves, int) and moves > 1:  # (each time it would begin from the start)
            rent = {"offer": {**rent["offer"], "moves": 1}}
        return super().create(job, config, root, rent=rent, after="destroy", **kwargs)

    def _ask_rent(self, rent: dict, job: str, sid: str, boot_minutes: int | None, within: dict) -> dict:
        return self.market.rent(rent["offer"], sid, f"send {job}")

    def cancel(self, sid: str, instance_action: str = "stop") -> dict:
        super().cancel(sid, "stop")
        self._mut(sid, lambda s: s.update(result="Cancelled; its machine is being stopped."))
        self._waits_no_more(sid)
        return self.get(sid)

    def retry(self, sid: str) -> dict:
        raise SendError("Its machine is gone, with everything on it. Send the run again.")

    def keep(self, sid: str) -> dict:
        raise SendError(OWN_MACHINE)

    def set_after(self, sid: str, after: str) -> dict:
        raise SendError(OWN_MACHINE)

    def rent_and_send(self, *args, **kwargs) -> dict:
        raise SendError("Workflows cannot use SaladCloud yet.")

    def _page(self, iid) -> dict | None:
        return None  # (SaladMarket.instances raises for every odd answer, so its list alone is proof)

    def instances(self) -> list[dict]:
        return [{**row, "selectable": False, "reason": OWN_MACHINE} for row in super().instances()]

    # -------- the loop

    def step(self, money: bool = True) -> bool:
        """`money` False: the caller has a loop of its own for money()."""
        if not self.hold():
            return False
        if self.now() < self._stepped_at - 60:  # (this PC's clock was set back: no time that was kept in mind is right any more)
            self._forget()
            self._money_at = -1e18
        self._stepped_at = self.now()
        if money and self.now() - self._money_at >= MONEY_EVERY:
            self._money_at = self.now()
            self.money()
        self.tick()
        return True

    def money(self) -> None:
        """The rentals' next steps, what they have to say, and the end of each one that no send needs any more."""
        for part in (self._rentals_on, self._rentals_readable, self._sends_readable, self._rentals_say, self._rentals_end):
            try:
                part()
            except Exception as e:  # noqa: BLE001  (each part is tried, and all of them again at the next call)
                self._caught(part.__name__, e)

    def _caught(self, where: str, e: Exception) -> None:
        self.errors.append(f"{where}: {clean(getattr(e, 'message', None) or repr(e))}")

    def _tell(self, text: str, **fields) -> bool:
        """An alert. One that cannot be written keeps nothing else from going on."""
        try:
            self._event("send_alert", error=clean(text), **fields)
        except Exception as e:  # noqa: BLE001
            self._caught("alert", e)
            return False
        return True

    def _each(self, rows: list[dict], step) -> None:
        """One that fails keeps no other from its turn."""
        for row in rows:
            try:
                step(row)
            except Exception as e:  # noqa: BLE001
                self._caught(row["id"], e)

    def _rentals_on(self) -> None:
        for event in self.market.tick():
            if event["event"] not in QUIET_EVENTS:
                self._tell(event["text"], send=event["send"], instance=event["id"])

    def _rentals_readable(self) -> None:
        self._readable(
            self.market.rentals,
            "This app cannot keep the spending limits at SaladCloud now",
            f"Look in {PORTAL} whether a machine still runs: only an end that SaladCloud had confirmed ends it now.",
        )

    def _sends_readable(self) -> None:
        self._readable(
            self._peek,
            NO_SENDS,
            "If that stays so for 2 hours in all, each machine is stopped once nothing goes on there, and what is not on this PC "
            "then is lost.",
            self.home / "sends-unread.json",
        )

    def _readable(self, read, trouble: str, still: str, kept: Path | None = None) -> None:
        """`kept`: where the time is saved, so that a restart does not begin it anew. (It counts only while the app runs.)"""
        now, row = self.now(), self._unread.get(trouble)
        try:
            read()
        except (MarketError, SendError, OSError) as e:
            if row is None:
                row = self._unread[trouble] = {"spent": self._spent_in(kept), "at": now, "said": False}
            row["spent"] += min(max(0.0, now - row["at"]), COUNTED)
            row["at"] = now
            if not row["said"] and row["spent"] >= UNREADABLE:
                row["said"] = self._tell(f"{trouble}: {getattr(e, 'message', None) or e} {still}")
            if kept:
                with suppress(OSError):
                    kept.write_text(json.dumps({"spent": row["spent"]}), encoding="utf-8")
            raise
        self._unread[trouble] = {"spent": 0.0, "at": now, "said": False}
        if kept:
            with suppress(OSError):
                kept.unlink(missing_ok=True)

    @staticmethod
    def _spent_in(kept: Path | None) -> float:
        try:
            spent = float(json.loads(kept.read_text(encoding="utf-8"))["spent"]) if kept else 0.0
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return 0.0
        return min(spent, LIMITS["files"]) if spent > 0 else 0.0

    def _rentals_say(self) -> None:
        """What is wrong with a rental stands on its send for as long as it is true."""
        sends = {s["id"]: s for s in self._peek()}

        def say(rental):
            send, text = sends.get(rental["send"]), clean(rental["alert"])
            if send is not None and (send["warnings"].get("money") or "") != text:
                self._warn(send["id"], "money", text)

        self._each(self.market.rentals(), say)

    def _rentals_end(self) -> None:
        rentals = self.market.rentals()
        try:
            sends = {s["id"]: s for s in self._peek()}
        except (SendError, OSError):
            if (self._unread.get(NO_SENDS) or {"spent": 0.0})["spent"] < LIMITS["files"]:
                raise
            sends = {}  # (nobody can tell whose a machine is, as when there is no send)

        def end(rental):
            sid = rental["send"]
            if rental["ours"] and rental["want"] != "gone" and rental["state"] != "gone" and sid not in self._asking:
                send = sends.get(sid)
                if send["state"] in FINAL if send else self._nothing_there(rental):
                    self._end(rental["id"])

        self._each(rentals, end)
        # (a machine whose record is lost stands in no list: only its send knows of it)
        left = self._not_ended | {s["instance"] for s in sends.values() if s.get("unended")}
        self._each([{"id": iid} for iid in sorted(left - {r["id"] for r in rentals})], lambda row: self._end(row["id"]))

    def _nothing_there(self, rental: dict) -> bool:
        """Whether a machine without a send can be ended: the user may still want what goes on there. (The spending limit
        ends it in any case.)"""
        iid, now = rental["id"], self.now()
        if rental["state"] != "running":
            return True
        if iid not in self._alone:
            known = False
            with suppress(SendError, OSError), self._edit() as data:
                known = iid in data["alerted"]
                data["alerted"] += [] if known else [iid]
            self._alone.add(iid)
            if not known:
                text = f"{rental['label']} runs at SaladCloud for ${rental['rate']:.2f} per hour, and no send belongs to it any more. "
                text += "It is stopped when nothing goes on there, or at its spending limit. What is not on this PC then is lost."
                self._tell(text, instance=iid)

        def look():  # (a worker's: a silent machine can hold it up for minutes)
            quiet = after_decision("stop", self._after_facts(iid, [], [], "stop"))["go"]
            self._quiet[iid] = (self.now(), quiet)

        at, quiet = self._quiet.get(iid, (-1e18, False))
        if now - at >= LOOK_EVERY:
            self.executor(iid, ("look", iid), look)
            at, quiet = self._quiet.get(iid, (at, quiet))
        return quiet and now - at < 2 * LOOK_EVERY

    def _end(self, iid: str) -> bool:
        """Stop a machine and remove its group. The money layer follows that until SaladCloud shows no machine."""
        try:
            self.market.destroy(iid)
        except (MarketError, OSError) as e:  # (asked again at the next look, unless there is no such group)
            text, gone = clean(getattr(e, "message", None) or e), getattr(e, "kind", "") == "gone"
            self.errors.append(f"{iid}: {text}")
            if gone:
                text += " If its project is not the one in the settings any more, check there that it is stopped."
            new = iid not in self._not_ended
            self._unended(iid, not gone)
            if new:
                self._tell(text, instance=iid)
            return gone
        self._unended(iid, False)
        return True

    def _unended(self, iid: str, left: bool) -> None:
        """Keep in mind, also after a restart, that a machine still has to be ended."""
        (self._not_ended.add if left else self._not_ended.discard)(iid)
        with suppress(SendError, OSError):
            for s in self._peek():
                if s["instance"] == iid and bool(s.get("unended")) != left:
                    self._mut(s["id"], lambda x: x.update(unended=left))

    def _request_stop(self, iid, send_ids: list[str], after_run: bool) -> str:
        return "requested" if self._end(self.ids.parse(iid)) else "failed"

    def _stop_after_failure(self, s: dict) -> str:
        iid = s["instance"]
        if iid is None:
            return ""
        try:
            rental = self._rental(iid) or {"want": "run", "state": ""}
        except (MarketError, OSError):
            rental = {"want": "run", "state": ""}
        if rental["state"] == "gone":  # (removed, or left alone: the user said so)
            return ""
        ending = rental["want"] != "run"
        ended = self._end(iid)
        if not ended:
            return "Its machine could not be stopped yet, and the app keeps trying."
        return "" if ending else "Its machine is being stopped."

    def dismiss(self, sid: str) -> None:
        if (self._raw(sid) or {}).get("unended"):
            raise SendError("Its machine is not stopped yet, and only this entry knows of it.")
        super().dismiss(sid)

    def _fail(self, sid: str, text: str, *args, only=None, **kwargs) -> None:
        try:
            super()._fail(sid, text, *args, only=only, **kwargs)
            self._waits_no_more(sid)
        except (OSError, SendError):  # (it cannot be saved: the machine is ended all the same)
            with suppress(OSError, SendError):
                for s in self._peek():
                    if s["id"] == sid and s["instance"] is not None and (only is None or only(s)):
                        self._end(s["instance"])
            raise

    def _waits_no_more(self, sid: str) -> None:
        """What was said of the search for another machine is over with its send."""
        if (self._raw(sid) or {"warnings": {}})["warnings"].get("away"):
            self._mut(sid, lambda s: (s["warnings"].pop("away", None), s["steps"][s["step"]].update(text=""))
                      if s["state"] in FINAL else None)

    def _warn(self, sid: str, key: str, text: str | None) -> None:
        try:
            super()._warn(sid, key, text)
        except OSError as e:  # (a full disk: what goes on is more important than the note about it)
            self._caught(sid, e)

    # -------- the steps

    def _rental(self, iid: str) -> dict | None:
        return next((r for r in self.market.rentals() if r["id"] == iid), None)

    def _advance_send(self, s: dict) -> None:
        """No step goes on without a machine that is paid for within a limit."""
        sid, iid = s["id"], s["instance"]
        self._count(s)
        if iid is not None:
            try:
                rental = self._rental(iid)
            except (MarketError, OSError) as e:  # (for a moment: _rentals_readable says it when it stays so)
                return self._warn(sid, "money", clean(getattr(e, "message", None) or e))
            if rental is None:
                return self._fail(
                    sid, "rentals.json has no record of its machine any more, so nothing keeps its spending limit."
                )
            if rental["want"] != "run" or rental["state"] in ENDED:
                if sid in self._complete:
                    return self._finish(s)
                why = rental["message"] or "Its machine was told to stop."  # (whether it has stopped: its own record)
                return self._fail(sid, f"{why}{self._what_is_here(s)}")
        try:
            if iid is not None and self._moves_on(s, rental):
                return None
            if not self._held_up(s) and not (s["step"] in rulz_send.WORK_STEPS and self._waits(self._again.get(sid, (0, ""))[0])):
                super()._advance_send(s)
        except Exception as e:  # (such as a full disk)
            if iid is not None:
                kind = "run" if self._may_run(s) and not {sid} & (self._idle.keys() | self._rests) else "work"
                self._stuck(s, kind, f"this PC cannot go on with it ({e or type(e).__name__})")
            raise
        return None

    def _retry(self, sid: str, text: str) -> None:
        """Not a number of tries, as for vast.ai: with the machine all that was sent there would be lost. The clock decides."""
        self._again[sid] = (self.now() + FIRST_WAIT, clean(text))
        self._note(sid, f"{AGAIN} after a failure: {clean(text)}", waiting=True)

    def _unexpected(self, sid: str, e: Exception) -> None:
        self._retry(sid, str(e) if isinstance(e, (SendError, Refused)) else f"unexpected error ({type(e).__name__})")

    def _what_is_here(self, s: dict) -> str:
        try:
            rec = self.run_of(s)
            if rec is None:
                return ""
            folder = self.fleet.pull_folder(rec)
            count = sum(1 for path in folder.rglob("*") if path.is_file()) if folder.is_dir() else 0
        except OSError:  # (a network folder that is gone)
            return ""
        return f" {count} file(s) of the run are on this PC."

    def _do_boot(self, s: dict) -> None:
        """SaladCloud's image and machine. The money layer has the deadlines: nothing of this is billed."""
        sid, rental = s["id"], self._rental(s["instance"])
        if rental["state"] == "running":
            disk, turn = float(rental["spec"]["disk_gb"]), turn_of(rental)
            if s.get("turn") not in (None, turn):  # (one more was taken away meanwhile, which only the Fleet looked at)
                run = (self._last_run(s) or {}).get("key")
                self.fleet.leave(str(s["instance"]), turn, sid, self._takes_over({**s, "turn": turn}, run, s.get("resume")))
            self._mut(sid, lambda x: x.update(per_hour=rental["rate"], disk_gb=disk, turn=turn))
            return self._advance(sid, "boot", f"{rental['gpu']} runs")
        text = {
            "asked": "SaladCloud takes the order",
            "preparing": "SaladCloud prepares the image, which takes about 8 minutes",
            "leaving": "That machine took too long: SaladCloud looks for another one",
            "moving": AWAY,
        }.get(rental["state"], "SaladCloud looks for a machine")
        row = self._rows().get(s["instance"]) or {}
        if rental["state"] == "starting" and "download" in str(row.get("status_msg")):
            text = f"The machine is {row['status_msg']}"
        self._note(sid, self._without_machine(text, rental), waiting=True)
        return None

    @staticmethod
    def _without_machine(text: str, rental: dict) -> str:
        return f"{text}. {search_costs(rental)}" if rental["on"] else f"{text} (not billed)"

    def _do_setup(self, s: dict) -> None:
        """The machine looks at itself first (scripts/salad/boot.py): a GPU that cannot train is no reason to wait."""
        try:
            done = self._remote(s).run(f"cat {rulz_salad.BOOT_FILE}", in_folder=False, timeout=30)
            boot = json.loads(done.stdout) if done.returncode == 0 else {}
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError, ValueError):
            boot = {}
        boot = boot if isinstance(boot, dict) else {}
        problems = boot.get("problems") if isinstance(boot.get("problems"), list) else []
        if boot.get("state") == "ready" and problems:
            return self._fail(s["id"], f"The machine cannot train: {'; '.join(map(str, problems))}.", step="setup")
        if boot.get("state") != "ready" and not self._late(s, "setup"):
            return self._note(s["id"], "waiting for the machine to look at itself", waiting=True)
        return super()._do_setup(s)

    def _free_gb(self, s: dict, snap: dict) -> float | None:
        """The machine shows the whole disk of its owner's PC. What was ordered is the most that it gives."""
        free = super()._free_gb(s, snap)
        return s["disk_gb"] if free is None else min(s["disk_gb"], float(free))

    def _entry(self, s: dict, config: dict) -> dict:
        entry = super()._entry(s, config)
        entry["download"] = dict.fromkeys(rulz_fleet.DOWNLOAD_KINDS, "during")
        entry["download_to"] = dict(ALL_HERE)
        if s.get("resume"):
            entry.update(continued_from=s["resume"]["run"], continues=len(s["moves"]))
        return entry

    # (no watchdog, no boot timer, no other cloud's list that would say more than the rental)
    _watch = _arm = _disarm = _pending_offs = _follow_stops = _pending_stops = _endings = _nothing
    _say_alive = staticmethod(_nothing)

    def _guard_instance(self, s: dict) -> bool:
        return False

    def _release_reserved(self, s: dict) -> None:
        """Never: the machine takes no other run, also not between the end of this one and its own."""

    # -------- a machine that SaladCloud took away

    def _runs_of(self, s: dict) -> list[dict]:
        """Every record of this send's run, on all its machines, the newest first."""
        return [r for r in self.fleet.runs(instance=s["instance"]) if s["id"] in (r.get("entry"), r.get("send"))]

    def _run_of(self, s: dict) -> dict | None:
        """Only on the machine that the send works on."""
        return next((r for r in self._runs_of(s) if not r.get("moved")), None)

    def _last_run(self, s: dict) -> dict | None:
        """The newest one that has not led to another one."""
        rows = [r for r in self._runs_of(s) if not r.get("moved_to")]
        return max(rows, key=lambda r: r.get("first_seen") or 0, default=None)

    def _cancelled(self, sid: str) -> bool:
        return sid in self._away or super()._cancelled(sid)

    def _moves_on(self, s: dict, rental: dict) -> bool:
        """Whether no step of the send may go on now: its machine was taken away, and maybe the next one runs."""
        sid = s["id"]
        if s.get("leaving"):  # (the program ended in the middle of it)
            self._leave(s)
            return True
        if s["step"] in ("rent", "boot"):  # (nothing of it is on a machine yet)
            return False
        there = rental["state"] == "running"
        if there and turn_of(rental) == turn_of(s):
            if sid in self._away or s["warnings"].get("away"):  # (the same machine came back, with its disk as it was)
                self._away.discard(sid)
                self._warn(sid, "away", None)
            return False
        if sid in self._complete:
            self._finish(s)
            return True
        self._away.add(sid)
        if not there:
            text = f"{AWAY}. {search_costs(rental)}"
            if s["state"] != "waiting" or s["warnings"].get("away") != text:
                self._warn(sid, "away", text)
                self._mut(sid, lambda x: x.update(state="waiting") if x["state"] not in FINAL else None)
                self._note(sid, self._without_machine(AWAY, rental), waiting=True)
            return True
        why = "a transfer to or from the machine before still hangs" if self._busy_with(s) else ""
        try:
            if not why:
                self._take_over(s, rental)
        except OSError as e:  # (a file that another program holds is not a damaged one)
            why = f"the training state on this PC cannot be read ({e})"
        if why and not self._wait(s):
            self._stuck(s, "work", why)
        return True

    def _over_before(self, s: dict, rec: dict | None, rental: dict) -> bool:
        """Whether the run had ended by itself, and not with its machine. The send may not have noted that any more."""
        known = [(s["steps"].get("run") or {}).get("ended") if s["step"] in ("download", "after") else None]
        known.append(rec.get("ended") if rec and rec.get("state") == "ended" else None)
        ends = [at for at in known if at]
        return bool(ends) and (rental.get("moved_at") or self.now()) - min(ends) > TOGETHER

    def _busy_with(self, s: dict) -> bool:
        """Whether something still goes on with the old machine, in this program or another window's. It would go on with the new
        one, or say something of it."""
        keys = [r["key"] for r in self._runs_of(s)]
        names = {s["id"], str(s["instance"]), *keys}
        with self.fleet.guard:
            if s["id"] in self._running or any(mark[1] in names for mark in self.fleet.busy):
                return True
        return self._starts(s) or any(self.fleet.downloading(key, "pc") for key in keys)

    def _take_over(self, s: dict, rental: dict) -> None:
        """The next machine runs. What to do there, saved in one step; _leave() does the rest, also after a restart."""
        sid, rec = s["id"], self._run_of(s) or self._unclaimed(s, gone=True)
        state = self._newest_state(s)
        step, total = (rec or {}).get("step"), (rec or {}).get("total")
        how, moves = (rec or {}).get("state"), s.get("moves") or []
        stopped = rec and (self.fleet.stopped(rec) or how == "done" and (step or 0) < (total or 0))
        gone, why = "SaladCloud took the machine away", ""
        if rec and rec.get("pulled_final") and how not in ("running", "lost"):
            return self._done_without_it(s, rec)
        if stopped:
            why = f"{gone} after the run was stopped, before every file was here."
        elif how == "error":
            why = f"The run failed ({clean(rec.get('error') or 'no reason is known')}), and {gone} before every file was here."
        elif how == "done" and state is None:
            why = IN_VAIN
        elif how != "done" and self._over_before(s, rec, rental):  # (killed there, or nobody knows how it ended)
            why = f"The run had ended before it was done, and {gone} before every file was here."
        elif self._barren([*(m["state"] for m in moves), state and state["step"]]) >= MOST_BARREN:
            why = f"{gone} {MOST_BARREN} times in a row, and no newer training state came in between. The way to one more machine "
            why += "would cost more than it brings."
        if why:
            return self._fail(sid, f"{why}{self._what_is_here(s)}")
        ran = f" at step {step}" if rec and step else ""
        goes = f"continues from step {state['step']} on" if state else "begins again on" if rec else "is sent to"
        text = f"SaladCloud took the machine of {s['job']} away{ran}. The run {goes} another machine."
        now, first = self.now(), rulz_send.STEP_KEYS.index("boot")

        def change(x):
            if x["state"] in FINAL:
                return
            for key in rulz_send.STEP_KEYS[first:]:
                if key in x["steps"] and x["steps"][key]["state"] != "skipped":
                    x["steps"][key].update(state="waiting", started=None, ended=None, text="", frac=None)
            x["steps"]["boot"].update(state="going", started=now)
            x.update(step="boot", state="going", sent={}, renames={}, queued=None, queueing=None, entry=None, run=None, proof=None)
            x.update(stuck=None, used=False, queue_idle=0.0, queue_tick=None, fails=0, result="", turn=turn_of(rental))
            x.update(resume=state, moves=[*moves, {"at": now, "step": step, "state": state and state["step"]}])
            x["leaving"] = {"run": state["run"] if state else (self._last_run(s) or {}).get("key"), "text": text}
            for name in ("away", "stuck", "kept", "paused"):
                x["warnings"].pop(name, None)

        saved = self._mut(sid, change)
        if saved is not None and saved.get("leaving"):
            self._leave(saved)

    @staticmethod
    def _barren(steps: list[int | None]) -> int:
        """How many of the last machines brought no newer training state than was here before."""
        best, barren = -1, 0
        for step in steps:
            step = -1 if step is None else step
            best, barren = max(best, step), 0 if step > best else barren + 1
        return barren

    def _leave(self, s: dict) -> None:
        """What the app knew of the old machine goes, and the way is free for the new one. Every part can be done twice."""
        sid, iid = s["id"], str(s["instance"])
        self.fleet.leave(iid, turn_of(s), sid, self._takes_over(s, s["leaving"]["run"], s["resume"]))
        for known in (self._moved, self._again, self._stepped, self._came, self._idle, self._clocks, self._plans, self._noted):
            known.pop(sid, None)
        for known in (self._looks, self._proving, self._proven):
            known.pop(iid, None)
        self._rests.discard(sid)
        self._mut(sid, lambda x: x.pop("leaving", None))
        self._away.discard(sid)
        self._tell(s["leaving"]["text"], send=sid, instance=s["instance"])

    def _takes_over(self, s: dict, run: str | None, state: dict | None) -> dict:
        """What the next run has of the one before it (see SaladFleet._taken_over)."""
        rec = self.fleet.load_run(run) if run else None
        folder = str(self.fleet.pull_folder(rec)) if rec else None
        if rec and not state:
            folder = str(self.fleet.pulls / f"{self.ids.path(s['instance'])}_{turn_of(s)}" / s["job"])
        return {"job": s["job"], "run": run, "folder": folder, "goes_on": bool(state)}

    def _done_without_it(self, s: dict, rec: dict) -> None:
        """The run is over and its files came, but the machine is gone before they were compared."""
        sid, iid = s["id"], s["instance"]
        text = f"{s['result'] or 'The run is over.'} Its files are on this PC. SaladCloud took the machine away before all of them "
        text += "were compared."
        if self.fleet.state_parts(rec, self.fleet.read()["settings"])[0]:
            text += " Its newest training state may be missing here."

        def change(x):
            if x["state"] not in FINAL:
                for key, row in x["steps"].items():
                    if key == x["step"] or key == "after":
                        row.update(state="done", started=row["started"] or self.now(), ended=self.now(), text="")
                    elif row["state"] == "waiting":
                        row.update(state="skipped")
                x.update(state="done", step="after", stuck=None, proof=None, result=text)
                for name in ("away", "stuck"):
                    x["warnings"].pop(name, None)

        self._complete.add(sid)
        try:
            self._mut(sid, change)
            self._event("instance_destroyed_after_run", instance=iid, sends=[sid])
        finally:
            self._end(iid)

    # the training state

    def _newest_state(self, s: dict) -> dict | None:
        """The newest training state of this send's run that is on this PC: {"path", "step", "run"}."""
        found, runs = [], self._runs_of(s)
        for rec in runs:
            for had in rec.get("states_pulled") or []:
                with suppress(*NO_STATE):
                    folder = Path(had["path"])
                    marker = json.loads((folder / "pulled.json").read_text(encoding="utf-8"))
                    names = set(marker["sha256"])
                    whole = {STATE_FILES[0], STATE_FILES[-1]} <= names <= set(STATE_FILES)
                    ours = marker["run"] in [r["key"] for r in runs]
                    if whole and ours and all((folder / name).is_file() for name in names):
                        found.append({"path": str(folder), "step": int(marker["step"]), "run": rec["key"]})
        return max(found, key=lambda state: state["step"], default=None)

    def _plan(self, s: dict):
        """A run that goes on does not need what it began with."""
        if s.get("resume"):
            s = {**s, "config_in": {**s["config_in"], "resume_state": ""}}
        return super()._plan(s)

    def _final_config(self, s: dict) -> dict:
        config, rental = super()._final_config(s), self._rental(s["instance"])
        if s.get("resume"):
            config["resume_state"] = f"output/{s['job']}/{Path(s['resume']['path']).name}"
        if rental and rental.get("moves_max") and saves_states(config):
            # (two, so that the one that is on its way here is not removed meanwhile; 0 keeps all of them)
            keep = config.get("keep_states", 1)
            config.update(save_state=True, keep_states=max(2, int(keep)) if keep else 0)
        return config

    def _w_files(self, s: dict) -> None:
        if s.get("resume") and not self._brought_back(s):
            return None  # (the state here is damaged: the step begins again without it)
        return super()._w_files(s)

    def _brought_back(self, s: dict) -> bool:
        """Put the training state and the small files of the run so far into output/<job>/ there, as after a stop on one PC. The
        state comes last: where it is, everything is. False: it cannot be used, and the run begins with another one or anew."""
        sid, job, folder = s["id"], s["job"], Path(s["resume"]["path"])
        there, target = f"output/{job}", self._remote(s)
        asked = target.run(f"test -e {shlex.quote(f'{there}/{folder.name}/{STATE_FILES[-1]}')}", timeout=60)
        if asked.returncode == 0:
            return True
        if asked.returncode != 1:
            raise rulz_send._Retry("the machine did not answer")
        self._note(sid, "looking at the training state on this PC", waiting=False)
        sums = self._sums_of(folder, [r["key"] for r in self._runs_of(s)])
        if sums is None:
            self._begin_without(s)
            return False
        total, done = sum((folder / name).stat().st_size for name in sums) or 1, 0
        name12 = hashlib.sha256(json.dumps([sid, turn_of(s), sums], sort_keys=True).encode()).hexdigest()[:12]
        source = f"models/sent/{name12}/{folder.name}"
        for name in (n for n in STATE_FILES if n in sums):

            def progress(d, _t, base=done):
                self._progress(sid, f"training state of step {s['resume']['step']}: uploading", (base + d) / total)

            size = (folder / name).stat().st_size
            try:
                self.files.upload_file(target, folder / name, f"{source}/{name}", sha256=sums[name], progress=progress,
                                       cancel=lambda: self._cancelled(sid), sleep=self.sleep, home=self.home)
            except rulz_files.FilesError as e:
                if e.kind != "local":
                    raise
                # (another program holds the file, or it is gone: the next try looks at the whole state again)
                raise rulz_send._Retry(f"the training state on this PC cannot be read ({e})") from None
            done += size
        small = self._small_files(folder.parent)
        if small:
            self.fleet.send(target, small, there)
        moved = f"mkdir -p {shlex.quote(there)} && mv -T {shlex.quote(source)} {shlex.quote(f'{there}/{folder.name}')}"
        if target.run(moved, timeout=60).returncode != 0:
            raise rulz_send._Retry("the training state could not be put in its place on the machine")
        return True

    @staticmethod
    def _sums_of(folder: Path, ours: list[str]) -> dict | None:
        """The SHA-256 of a state's files, when they still are what came from the machine, of one of these runs. One that cannot
        be read now is not damaged: that goes up, and is tried again."""
        try:
            marker = json.loads((folder / "pulled.json").read_text(encoding="utf-8"))
            sums = marker["sha256"]
            return sums if marker["run"] in ours and all(rulz_fleet.file_sha256(folder / name) == sums[name] for name in sums) else None
        except NO_STATE:
            return None

    def _begin_without(self, s: dict) -> None:
        """A training state that is damaged here is none."""
        sid, bad = s["id"], s["resume"]
        self.fleet.update_run(bad["run"], lambda r: r.update(
            states_pulled=[had for had in r.get("states_pulled") or [] if str(had.get("path")) != bad["path"]]))
        state = self._newest_state(s)
        if state is None and (self._last_run(s) or {}).get("state") == "done":  # (all of it would be paid for once more)
            raise rulz_send._Fatal(f"{IN_VAIN}{self._what_is_here(s)}")
        self.fleet.next_run_has(str(s["instance"]), self._takes_over(s, bad["run"], state))
        at = state["step"] if state else None

        def change(x):
            x["resume"] = state
            for move in x["moves"]:  # (what counts as newer from here on: see _barren)
                if move["state"] is not None and (at is None or move["state"] > at):
                    move["state"] = at

        self._mut(sid, change)
        text = f"The training state of step {bad['step']} on this PC is damaged or incomplete. "
        text += f"The run continues from step {at}." if state else "The run begins again."
        self._warn(sid, "state", text)
        self._tell(f"{s['job']}: {text}", send=sid, instance=s["instance"])

    @staticmethod
    def _small_files(folder: Path) -> list[tuple[Path, str]]:
        """The logs, settings and notes of a run, as (file, its name there). What the next run writes anew goes under the name
        that it would get after a stop on one PC. (A status.json there would show a run that has ended.)"""
        out = []
        for path in sorted({*folder.glob("*"), *folder.glob("*/*")}):
            name = path.relative_to(folder).as_posix()
            if path.suffix.lower() not in LOG_SUFFIXES or name.startswith((".", "state_")) or "/." in name or not path.is_file():
                continue
            if name in RENAMED:
                n = 1
                while path.with_name(f"{path.stem}_segment{n}{path.suffix}").exists():
                    n += 1
                name = f"{path.stem}_segment{n}{path.suffix}"
            out.append((path, name))
        return out

    # -------- the files, and then the end

    def _recover(self) -> None:
        super()._recover()
        self._forget()
        self._clocks.clear()

        def again(data):
            for s in data["sends"]:
                if (s.get("proof") or {}).get("state") == "going":
                    s["proof"] = None

        try:
            with self._edit() as data:
                again(data)
        except SendError as e:
            self.errors.append(clean(e))

    def _forget(self) -> None:
        for known in (self._moved, self._again, self._stepped, self._came, self._idle, self._away):
            known.clear()

    # what does not go on

    def _clock(self, s: dict) -> dict | None:
        if s["id"] not in self._clocks:
            self._clocks[s["id"]] = {**s["stuck"], "at": None} if s.get("stuck") else None
        return self._clocks[s["id"]]

    def _count(self, s: dict) -> None:
        """Let the clock go on by the time since the last look at SaladCloud, and say what does not go on."""
        stuck = self._clock(s)
        if not stuck:
            return
        rental = None
        with suppress(MarketError, OSError):
            rental = self._rental(s["instance"])
        if not rental or rental["state"] == "moving":  # (nobody asks SaladCloud, or nothing is billed: that does not count)
            stuck["at"] = None
            return
        seen = max(rental["seen"] or 0, self.market.answered.get(rental["id"], 0))
        if stuck["at"] is None:  # (this answer may be from long ago: it counts from the next one on)
            stuck.update(at=seen, old=True)
        elif seen != stuck["at"]:
            stuck["spent"] += 0.0 if stuck.get("old") else min(max(0.0, seen - stuck["at"]), COUNTED)
            stuck.update(at=seen, old=False)
        if stuck["said"] or stuck["spent"] < ALERT:
            return
        job, kind, limit = s["job"], stuck["kind"], LIMITS[stuck["kind"]]
        if limit is None:
            text = f"The run of {job} at SaladCloud makes no step any more" if kind == "hung" else \
                f"This app cannot follow the run of {job} at SaladCloud: {stuck['why']}. The run may go on there"
            text += f". Its machine still bills, at most until the spending limit of ${rental['limit']:.2f}. "
            text += "Stop the machine if you do not want to wait."
        else:
            until = clock(self.now() + limit - stuck["spent"])
            if kind == "files":
                text = f"Files of {job} do not come to this PC, and its machine at SaladCloud still bills. The app keeps trying "
                text += f"until {until}. Then the machine is stopped, and what is missing is lost: {stuck['why']}"
            else:
                text = f"{job} does not go on at SaladCloud, and its machine still bills. If that stays so, the machine is stopped "
                text += f"at {until}: {stuck['why']}"
        self._warn(s["id"], "stuck", text)
        stuck["said"] = self._tell(text, send=s["id"], instance=s["instance"])

    def _stuck(self, s: dict, kind: str, why: str) -> bool:
        """One more try failed. The next one waits longer, and at the clock's end the machine is ended: True then. The clock
        starts anew when files came since the last try."""
        sid, now, got, stuck = s["id"], self.now(), self._here(s)[0], self._clock(s)
        phase = "files" if s["step"] in FILE_STEPS else "start" if s["step"] in ("queue", "run") else s["step"]
        if stuck and (stuck["phase"] != phase or got > stuck["got"]):  # (something new, with a clock of its own)
            stuck = None
        if stuck and (LIMITS[kind] is None) != (LIMITS[stuck["kind"]] is None):
            # What is only said has no end, and so a clock of its own. The one from before it goes on afterwards.
            if LIMITS[kind] is None:
                stuck = {**NEW_CLOCK, "phase": phase, "got": got, "before": {**stuck, "at": None}}
            else:
                before = stuck.get("before")
                stuck = before and {**before, "said": before["said"] and not stuck["said"]}
        if not stuck:
            stuck = {**NEW_CLOCK, "phase": phase, "got": got}
            self._warn(sid, "stuck", None)
        # (less than before: a folder that is away for a moment)
        stuck = {**stuck, "got": max(got, stuck["got"]), "breaks": stuck["breaks"] + stuck["moving"], "moving": False}
        if kind == "retry" and stuck.get("kind") == "work":  # (one clock for both, with the longer time)
            kind = "work"
        limit, wait = LIMITS[kind], min(LONGEST_WAIT, FIRST_WAIT * 2 ** stuck["tries"])
        if limit is not None:
            wait = min(wait, max(FIRST_WAIT / 2, limit - stuck["spent"]))
        why = clean(why)
        why = why if len(why) <= WHY else f"{why[:WHY].rstrip()}..."  # (what it costs and until when comes after it)
        stuck = {**stuck, "kind": kind, "why": why, "tries": min(stuck["tries"] + 1, 10), "next": now + wait}
        self._clocks[sid] = stuck
        with suppress(OSError, SendError):
            self._mut(sid, lambda x: x.update(stuck=dict(stuck), proof=None))
            if kind == "files":
                self._note(sid, f"{AGAIN}: {why}", waiting=True)
        if limit is None or stuck["spent"] < limit:
            return False
        asked = self.now()
        if kind == "files" and self._used_there(s) or kind == "start" and self._begins(s):
            return False
        if kind == "files":
            text = f"Not everything came to this PC within {limit / HOUR:.0f} hours, and what is missing is lost: "
            text += f"{stuck['why']}{self._what_is_here(s)}"
        elif kind == "start":
            self._unqueue(sid)
            if self._sending(s, asked):  # (too late to take it back: the next looks show whether it got there)
                return False
            text = f"The run did not start within {limit / 60:.0f} minutes: {stuck['why']}."
        elif kind == "retry":
            text = f"It keeps failing: {stuck['why']}."
        else:
            text = f"It did not go on for {limit / HOUR:.0f} hours: {stuck['why']}."
        got_on = []

        def only(saved):
            """The worker of a step before the run may get on until the moment in which the send is marked failed."""
            if s["step"] in rulz_send.WORK_STEPS:
                got_on[:] = [(saved["step"], saved["steps"][s["step"]]) != (s["step"], s["steps"][s["step"]])]
            return not any(got_on)

        self._fail(sid, text, only=only)
        return not any(got_on)

    def _sending(self, s: dict, asked: float) -> bool:
        """Whether the Fleet starts the run right now, or did since the machine was `asked`."""
        return any(line.get("state") and (line.get("time") or 0) >= asked for line in self._lines(s["id"])) or self._starts(s)

    def _starts(self, s: dict) -> bool:
        """Whether a Fleet, this one or another window's, starts the run right now. (A start that has not reported for long is
        taken for dead, as in the Fleet.)"""
        st = self.fleet.read()
        since = ((st["instances"].get(str(s["instance"])) or {}).get("dispatching") or {}).get("since") or -1e18
        return any(e["id"] == s["id"] for e in st["queue"]["active"]) and self.now() - since < rulz_fleet.DISPATCH_STALE

    def _begins(self, s: dict) -> bool:
        """Whether the run begins after all while its time is over. The last look at the machine is some seconds old."""
        snap = self._look(s["instance"], fresh=True)
        return bool(snap.get("job_running")) if snap.get("ok") else self._may_run(s)

    def _used_there(self, s: dict) -> bool:
        """Whether a run or a test goes on there after the send's own run, which only somebody at the machine can have begun.
        Its machine is not ended then: that is no failure, and the spending limit holds."""
        try:
            snap = self._look(s["instance"], fresh=True)
        except Exception as e:  # noqa: BLE001  (nobody can see it: as if there were none)
            self._caught(s["id"], e)
            return False
        used = bool(snap.get("ok") and (snap.get("job_running") or snap.get("tests_running")))
        if used:
            with suppress(OSError, SendError):
                self._leave_it(s)
        return used

    def _leave_it(self, s: dict) -> None:
        self._idle.pop(s["id"], None)
        self._comes(s)
        self._mut(s["id"], lambda x: x.update(proof=None, used=True))
        self._note(s["id"], "waiting: something else runs on the machine", waiting=True)

    def _no_answer(self, s: dict) -> bool:
        """The machine is silent after the send's own run. What somebody began there since then may go on, as the own run may."""
        if (self._raw(s["id"]) or s).get("used"):
            return self._stuck(s, "run", "the machine does not answer, and another run was going there")
        return self._stuck(s, "files", "the machine did not answer")

    def _comes(self, s: dict) -> None:
        """It goes on."""
        if self._clock(s):
            self._clocks[s["id"]] = None
            self._mut(s["id"], lambda x: x.update(stuck=None))
            self._warn(s["id"], "stuck", None)

    def _waits(self, until: float) -> bool:
        return 0 < until - self.now() <= LONGEST_WAIT  # (a longer wait is none: this PC's clock was set back)

    def _wait(self, s: dict) -> bool:
        return self._waits((self._clock(s) or {}).get("next", 0))

    def _here(self, s: dict) -> tuple[int, int]:
        """How many bytes of the machine's files are on this PC: in whole files, and with those that are on their way. (The copies
        of files that differed do not count: they get more each time, also when nothing new comes.)"""
        whole = every = 0
        try:
            rec = self._run_of(s)
            own = self.fleet.pulls / self.ids.path(s["instance"])
            for base, _, names in os.walk(self.fleet.pull_folder(rec).parent if rec else own):
                staged = remote.PARTIAL_PREFIX in base or ".proof-" in base
                for name in names:
                    with suppress(OSError):  # (moved to its place meanwhile)
                        size = 0 if ".pc-copy-" in name else os.stat(os.path.join(base, name)).st_size
                        every += size
                        whole += 0 if staged else size
        except Exception:  # noqa: BLE001  (what cannot be counted did not come)
            return 0, 0
        return whole, every

    def _quiet_for(self, s: dict) -> float:
        """For how long no byte has come here."""
        now = self.now()
        last, since, looked = self._came.get(s["id"]) or (None, now, -1e18)
        if now - looked >= FIRST_WAIT / 2:
            every = self._here(s)[1] or last or 0  # (nothing at all: the folder is away for a moment)
            if last is not None and every > last:  # (than at the last look: a large file that broke off comes from its beginning)
                since = now
                self._comes(s)
            self._came[s["id"]] = (every, since, now)
        return now - since

    def _still(self, s: dict) -> float:
        """For how long a step before the run has stood still. An upload that broke off begins at its start again: that is
        movement too, but not without an end."""
        sid, step, row, now = s["id"], s["step"], s["steps"][s["step"]], self.now()
        known = self._moved.get(sid)
        if known is None or known["step"] != step:
            known = self._moved[sid] = {"step": step, "best": {}, "last": {}, "breaks": 0, "at": now}
            self._comes(s)
        what, frac = re.sub(r"\d+", "#", row["text"]), row.get("frac") or 0.0
        if not what.startswith(AGAIN):
            best, last = known["best"].get(what, -1.0), known["last"].get(what, -1.0)
            known["breaks"] += frac < last
            if frac > best or frac > last and known["breaks"] <= BREAKS:
                known["at"] = now
                self._comes(s)
            known["best"][what], known["last"][what] = max(best, frac), frac
        return now - known["at"]

    def _to_bucket(self, s: dict) -> int:
        """How many bytes still have to go to the user's Hugging Face bucket."""
        files = self._plans[s["id"]].files if s["id"] in self._plans else []
        how = {e["path"]: (choice_for(e, s["choices"]) or {}).get("how") for e in files}
        return sum(e["bytes"] for e in files if how[e["path"]] == "bucket" and e["path"] not in s["sent"])

    def _unclaimed(self, s: dict, gone: bool = False) -> dict | None:
        """The record of a run that was seen before its start was answered: the Fleet had not noted then what it sent (whose run
        it is, and which files come here). Nobody else starts a run on this machine. gone: nor does an answer come any more."""
        iid, job = str(s["instance"]), s["job"]
        with self.fleet.edit() as st:
            pending = (st["instances"].get(iid) or {}).get("pending") or {}
            noted = pending.get(job) or {}
            if noted.get("entry") != s["id"]:
                if not gone:
                    return None
                noted = {"entry": s["id"], "send": s["id"]}
            rows = [r for r in self.fleet.runs(instance=s["instance"]) if r["job"] == job and not r.get("moved")]
            rec = next((r for r in rows if r.get("entry") in (None, s["id"])), None)
            if rec is not None:
                rec = self.fleet.update_run(rec["key"], lambda r: r.update(noted))
                pending.pop(job, None)
        return rec

    def _may_run(self, s: dict) -> bool:
        """Whether the run can go on there while nobody here sees it: it was seen or taken there once (it is past the queue), or
        its start was sent and no answer came. (With a clear no the Fleet has a plain entry in its queue again.)"""
        if s["step"] != "queue":
            return s["step"] == "run"
        queue = self.fleet.read()["queue"]
        if self.fleet.state_problem:  # (the Fleet's file cannot be read, so nobody can tell more than that it was queued)
            return bool(s["queued"] or s.get("queueing"))
        rows = [e.get("uncertain") or e.get("sent_to") for e in queue["waiting"] + queue["active"] if e["id"] == s["id"]]
        return any(rows) or any(line.get("state") for line in self._lines(s["id"]))

    def _lines(self, sid: str) -> list[dict]:
        """What the Fleet noted about the starts of this send's run."""
        return [line for line in self.fleet.read()["queue"]["recent"] if line.get("id") == sid]

    def _held_up(self, s: dict) -> bool:
        """The steps up to the end of the run. True when there is nothing more to do for the send now."""
        sid, step, now = s["id"], s["step"], self.now()
        self._rests.discard(sid)
        if step in rulz_send.WORK_STEPS:
            text, (tried, why) = s["steps"][step]["text"], self._again.get(sid, (-1e18, ""))
            size = self._to_bucket(s) if text.endswith("to the bucket") else 0
            if self._still(s) < STILL + size / SLOWEST or self._wait(s):
                return False
            if now - tried < STILL:
                return self._stuck(s, "retry", why)
            return self._stuck(s, "work", f"nothing moved in the step '{text or step}'")
        if step not in ("queue", "run"):
            return False
        snap, lines = self._look(s["instance"]), self._lines(sid)
        going = snap.get("ok") and snap.get("job_running")
        if snap.get("ok") and not going:
            if any(0 <= (line.get("time") or 0) - (snap.get("polled") or 0) < STILL for line in lines):
                return False  # (a look from before the start says nothing about the run)
            self._rests.add(sid)  # (before anything is written: this PC's disk may be full)
        rec = self._run_of(s) or self._unclaimed(s)
        if going:
            self._idle.pop(sid, None)
            job = snap.get("job") or {}
            at, known = [job.get(key) for key in ("job", "step", "total", "stage")], self._stepped.get(sid)
            if known is None or known[0] != at:
                known = self._stepped[sid] = (at, now)
            if now - known[1] < HUNG:
                self._comes(s)
            elif not self._wait(s):
                return self._stuck(s, "hung", "no new step for an hour")
            return False
        if rec is not None and step == "queue":
            self._mut(sid, lambda x: x.update(queued=x["queued"] or now, entry=sid))
            self._advance(sid, step, "queued")
            return True
        sent = [line.get("state") for line in lines]
        taken = sent or step == "run"  # (a run that is past the queue was seen there, also when the Fleet lost its notes)
        gone = bool(taken and snap.get("webui_running") and not (snap.get("queue") or {}).get("waiting"))
        ran = rec is not None or "running" in sent or gone  # (gone: it was in the machine's queue, and is no more)
        if ran and snap.get("ok"):
            self._idle.setdefault(sid, now)
        # (the Fleet calls a run lost after one list without its machine. The money layer says when a machine is really gone.)
        lost = rec is not None and rec.get("state") == "lost" and not snap.get("ok")
        if rec is not None and rec.get("state") != "running" and not lost:  # (the run is over, and the send goes on)
            return False
        if ran and snap.get("ok"):
            if now - self._idle[sid] < STILL:
                return False
            # (it is over, but the Fleet does not see it or knows nothing of it: the comparison finds what it left)
            self._mut(sid, lambda x: x.update(state="going", result="The run ended."))
            self._advance(sid, step, "the run ended")
            return True
        if self._wait(s):
            return lost
        if not snap.get("ok"):
            self._stepped.pop(sid, None)  # (nobody can see its steps now)
            return self._stuck(s, "run" if ran or self._may_run(s) else "start", "the machine does not answer") or lost
        if not snap.get("webui_running"):
            why = "the WebUI on the machine does not run"
        elif (snap.get("queue") or {}).get("waiting"):
            why = "it waits in the queue on the machine, which does not go on"
        else:
            why = "it waits in the queue on this PC"
        return self._stuck(s, "start", why)

    def _late_guard(self, s: dict) -> bool:
        """The download step: it may take as long as it needs while bytes arrive. The comparison brings what is missing then."""
        if s["step"] != "download":
            return False
        quiet = self._quiet_for(s)
        if self._wait(s):
            return False
        if not self._look(s["instance"]).get("ok"):
            return self._no_answer(s)
        if quiet >= STILL:
            self._advance(s["id"], "download", "nothing more came by itself")
            return True
        return False

    def _after_runs(self) -> None:
        def after(s):
            try:
                self._after(s)
            except Exception as e:  # noqa: BLE001  (whatever it is: the clock goes on)
                self._stuck(s, "files", clean(str(e) or type(e).__name__))
                raise

        rows = [s for s in self._live() if s["step"] == "after" and s["state"] in ("going", "waiting")]
        self._each([s for s in rows if s["id"] not in self._away], after)

    def _after(self, s: dict) -> None:
        """The run is over: everything in output/ on the machine against the files here, then the end."""
        sid, iid, now, proof = s["id"], s["instance"], self.now(), s.get("proof") or {}
        if self._wait(s):
            return None
        if proof.get("state") == "going":
            why, stuck = self._proof_stuck(iid, proof["started"]), self._clock(s)
            if why:
                return self._stuck(s, "files", why)
            watch = self._proving.get(iid) or {}
            if stuck and stuck["breaks"] < BREAKS and (watch.get("seen") or (0, 0))[1] and now - watch["at"] < COUNTED:
                stuck.update(moving=True, at=None)  # (bytes arrive: this time does not count)
            return None
        if proof.get("state") == "failed":
            return self._stuck(s, "files", proof["why"])
        facts = self._after_facts(iid, [s], [], "stop")
        if not facts[BUSY]:
            return self._no_answer(s)
        if not (facts["no_job"] and facts["no_tests"]):  # (see _used_there)
            return self._leave_it(s)
        if s.get("used"):
            self._mut(sid, lambda x: x.update(used=False))
        # (no other run is handed out to this machine. The comparison needs nothing of the Fleet, which may not go on.)
        waited = min(now - self._idle.setdefault(sid, now), self._quiet_for(s)) >= STILL
        decision = after_decision("stop", {**facts, "no_entries": True})
        if not decision["go"] and not waited and proof.get("state") != "done":
            return self._note(sid, "waiting: " + "; ".join(decision["wait"]), waiting=True)
        if proof.get("state") == "done" and now - proof["at"] <= HOLDS:
            same = self._unchanged(iid, proof["mark"], proof["here"])
            if same:
                return self._finish(s)
            why = "the machine did not answer" if same is None else "files changed while they were compared"
            return self._stuck(s, "files", why)
        started = {"state": "going", "started": now}

        def work():
            files = self._prove(iid, every=True)
            if files["kept"]:
                names = ", ".join(files["kept"][:5]) + (" and more" if len(files["kept"]) > 5 else "")
                self._warn(sid, "kept", f"Files on this PC that differed from the machine's lie beside them: {names}")
            if files["proven"]:
                done = {"state": "done", **{key: files[key] for key in ("at", "mark", "here")}}
            else:
                done = {"state": "failed", "why": self._unproven(files)}
            self._mut(sid, lambda x: x.update(proof=done) if x.get("proof") == started else None)  # (else given up)

        self._mut(sid, lambda x: x.update(proof=started))
        self._note(sid, "comparing the files on the machine with this PC", waiting=True)
        if self.executor(iid, ("proof", iid), work) is False:
            self._stuck(s, "files", "an earlier comparison of the files still hangs")
        return None

    def _finish(self, s: dict) -> None:
        sid, iid = s["id"], s["instance"]
        self._complete.add(sid)
        text = "All results are on this PC, so this app ends the machine."  # (rulz_proof has what is none)
        try:  # (the send is over first: should the next line not happen, _rentals_end does it)
            self._comes(s)
            self._mut(sid, lambda x: x.update(result=f"{x['result'].removesuffix(text)} {text}".strip()))
            self._advance(sid, "after", text)
            self._event("instance_destroyed_after_run", instance=iid, sends=[sid])
        finally:
            self._end(iid)

    @staticmethod
    def _sort_out(listing, recs: dict, tests: set) -> dict:
        """Nothing on this machine is somebody else's: every run and test there counts as the send's own. A run that ended
        early may have left nothing; one that is done has to be there."""
        paths = [
            str(rulz_salad.dict_of(e).get("path")) for key in ("files", "problems") for e in listing.get(key) or []
        ]
        tops = {path.partition("/")[0] for path in paths if "/" in path and not path.startswith("_")}
        tests = {path.split("/")[1] for path in paths if path.startswith("_tests/") and path.count("/") > 1}
        jobs = tops | {job for job, rec in recs.items() if rec.get("state") == "done"}
        return rulz_send.rulz_proof.sort_out(listing, jobs, tests)
