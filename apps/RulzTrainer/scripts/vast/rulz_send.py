#!/usr/bin/env python3
"""Sending a run to a vast.ai instance from this computer, as a job that survives a closed WebUI (docs/vast-send-contract.md,
sections 7, 9 and 10).

A send is one run on its way to an instance: rent (or start, or pick) the instance -> wait for vast.ai -> reach it by ssh
-> wait for RulZ AI Trainer there -> (update it) -> model files -> datasets -> the agent's dry run -> the Fleet's queue ->
the run -> its downloads -> (save the dataset caches) -> the after-run action (stop, destroy or leave running). `SendManager.tick()` moves every send
one step on and never blocks for long: uploads, the dry run and an update run on a worker per instance. A restart of the
program continues where it was (every step that was going starts again; all of them can be repeated).

Money (contract section 2): only `create()` rents or starts, from a click. `tick()` can only stop (a failed setup, the
after-run action) and destroy (the after-run action, an instance this app rented). Nothing here keeps a token, an
address or an environment value; what is shown is scrubbed (rulz_files.scrub). A rental with after-run stop or destroy
also has a timer in its own start command (rulz_boot, contract section 14): it stops the machine when this PC does not
connect, until the watchdog guards it. A send keeps what it knows of it in `timer`.

A workflow's send (contract section 15) has a `flow` part: the approval's limits, the machine's own hour limit, and the
after-run choice "hold". rent_and_send() makes one, end_rental() ends its machine later, rental() says how it stands.

State: sends.json (+ .lock) in the state folder, send.lock (the one process that runs the sends), send.rules.lock and
send.rules.json (which rules that process knows). Standard library only."""
from __future__ import annotations

import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _path in (str(HERE), str(HERE.parents[1])):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rulz_boot  # noqa: E402
import rulz_drive  # noqa: E402
import rulz_files  # noqa: E402
import rulz_fleet  # noqa: E402
import rulz_market  # noqa: E402
import rulz_plan  # noqa: E402
import rulz_proof  # noqa: E402
import rulz_remote as remote  # noqa: E402
from rulz_fleet import Fleet, Refused  # noqa: E402
from rulz_ids import VAST  # noqa: E402
from rulz_market import MarketError  # noqa: E402

from rulztrainer import drivelib, ignoremask, storage  # noqa: E402  (standard library only)
from rulztrainer.train_queue import QueueLock, file_names  # noqa: E402  (standard library only)

STEPS = (("rent", "Rent the instance"), ("boot", "Instance starting"), ("reach", "Connect"),
         ("setup", "RulZ AI Trainer ready"), ("update", "Update RulZ AI Trainer"), ("files", "Model files"),
         ("datasets", "Datasets"), ("check", "Check the run"), ("queue", "Queue the run"), ("run", "Training"),
         ("download", "Download results"), ("cache", "Save dataset caches"), ("after", "After the run"))
STEP_KEYS = tuple(k for k, _ in STEPS)
LABELS = dict(STEPS)
WORK_STEPS = ("update", "files", "datasets", "check")  # the steps a worker does (the rest are looks of tick())
FINAL = ("done", "failed", "cancelled")
LIVE = ("going", "waiting", "running", "interrupted")
AFTERS = ("leave", "stop", "destroy")  # what a send made by hand can choose
AFTER_RANK = {"hold": -1, "leave": 0, "stop": 1, "destroy": 2}  # the mildest choice of several sends wins
# the job contract's `then` as a workflow's send keeps it in `after`. A delete is kept as "stop": an older program that
# runs the sends knows nothing of the proof, and then it stops the machine
FLOW_AFTER = {"hold": "hold", "stop": "stop", "delete": "stop"}
ENDINGS = ("stop", "delete", "delete-anyway")  # what end_rental() can do
RULES = 1  # raised when a holder of send.lock has to know something new to run every send (see holder_state)
HANDOVER = 1.0  # seconds a holder may need between its two locks (see holder_state)
PROOF_TIMEOUT = 25 * 60.0  # seconds the machine has to hash everything in output/
PROOF_LIMIT = 40 * 60.0  # a proof that made no progress for this long counts as failed (more than PROOF_TIMEOUT)
CAP_PER_START = 120.0  # what the machine adds to its running time at every new start (rulz_boot.Cap)
START_FRESH = 300.0  # seconds a start this app made counts as the click clear_stop() is called for
PROOF_RESERVE = 10 * 60.0  # a proof this old ends when the machine's own hour limit is this near
ALIVE_EVERY = 120.0  # seconds between two notes to the idle watchdog while a proof goes on (it waits 10 minutes or more)
PROOF_HOLDS = 120.0  # seconds a proof is good for a delete
END_WAIT = 600.0  # seconds a delete waits for a busy or silent machine before it becomes a stop
END_AGAIN = 60.0  # seconds before an ending asks vast.ai for the same thing again
END_TRIES = 5  # deletes that got no clear answer, before the machine is stopped instead
AFTER_WAIT = 1800.0  # seconds a machine whose run is over may be out of reach before it is stopped
KEPT_NAMES = 200  # file names of a proof kept on the send (the counts are always whole)
DEADLINES = {"boot": 25 * 60.0, "reach": 10 * 60.0, "setup": 45 * 60.0, "queue": 30 * 60.0, "run": 20 * 60.0}
RACY_NS = 200_000_000  # a sends.json newer than this (ns) is read again next time (see _shared)
DCHECK_LIMIT = 600.0  # a check before a destroy that has not answered in this long counts as failed
DRIVE_DCHECK_LIMIT = 2 * 3600.0  # the same when files are in Google Drive: the instance hashes every one of them
DESTROY_TRIES = 3  # requests to destroy without a clear answer, before the instance is stopped instead
COUNTDOWN = 180.0  # seconds from "every condition holds" to the after-run action
LOOK_EVERY = 15.0  # seconds between this manager's own looks at an instance (the Fleet's last look is used when newer)
LIST_EVERY = 20.0  # seconds between looks at vast.ai's list
RETRIES = 5  # dropped connections in a row a worker step puts up with
IDLE_STEP_CAP = 120.0  # the most one tick adds to the queue deadline (a long gap between ticks is not idle time)
STOP_EVERY = rulz_market.STOP_EVERY
STOP_LIMIT = rulz_market.STOP_LIMIT
RENT_GRACE = 120.0  # a rent call in flight is waited for this long before no intent and no rental means failure
# The "cache" step (contract section 13) is in a send only when one of its Hugging Face zip datasets saves its cache:
# a send without it (every send made before it existed included) has the same steps as before.
OPTIONAL_STEPS = ("cache",)
CACHE_LIMIT = 60 * 60.0  # the most the cache step may keep the after-run action waiting (from the step's start)
CACHE_TRIES = 2  # tries per dataset when the instance drops out of reach while its cache is saved
RESTORE_LIMIT = 20 * 60.0  # the most putting a saved cache back (fetch, unzip, place) may hold up the datasets step
STANDBY_HOLDS = 600.0  # seconds: how long "the watchdog guards" is believed without another look that says so
STOPPING_HOLDS = 300.0  # seconds: a machine that said it was about to stop may answer once more before it goes down
CANNOT_STOP = "The instance cannot stop itself: keep this PC on until the run is done."
STOPPED = "The machine was stopped: only its disk still bills."
NOT_RENTED = "No machine was rented."
ENDED_FIRST = "The workflow ended this rental before it was sent."
OF_WORKFLOW = "This send belongs to a workflow, which decides itself what happens to the machine."
UPLOADS = "cache_uploads"  # in the state folder: the packs pulled here while they go up to Hugging Face
# a dataset cache pack that a rental uploads to Google Drive (docs/drive-to-rentals-contract.md, section 7)
PACK_TIMES = 20  # a pack larger than its dataset's zip times this is not uploaded
PACK_MOST = 200 * 10 ** 9  # nor one larger than this
PACKS_EVERY = 600.0  # seconds between two looks for packs whose upload nobody saw the end of
PACK_LOST = 24 * 3600.0  # such an upload that Google does not have after this long is given up


def job_name_problem(job) -> str:
    """Why a job name is refused ("" when it is fine): what the WebUI accepts goes (spaces, non-ASCII); a name that
    would leave its folder or cannot be a folder does not."""
    if not isinstance(job, str) or not job.strip():
        return "it is empty"
    if len(job) > 100:
        return "it is longer than 100 characters"
    if any(c in job for c in "/\\") or any(ord(c) < 32 or ord(c) == 127 for c in job):
        return "it has a path separator or a control character"
    if job in (".", "..") or job[0] in "-." or job[-1] in ". ":
        return "it starts with - or a dot, or ends with a dot or a space"
    return ""


class SendError(Exception):
    """A request that can't be carried out; its message is the answer."""

    @property
    def message(self) -> str:  # what vastui.sentence() shows
        return str(self)


class SendBusy(SendError):
    """Another program runs the sends and does not know the rules this request needs: try again later."""


KEPT_BACK = ("withheld", "expired")  # kinds of FilesError: Google did not hand out a file of Google Drive in time


class _Wait(Exception):
    """A worker step that has to wait for something (the instance to be idle): tick() starts it again."""


class _Retry(Exception):
    """A worker step that did not get through (a dropped connection): tried again, up to RETRIES in a row."""


class _Fatal(Exception):
    """A worker step that can't go on; its message ends the send."""


ALL_HERE = dict.fromkeys(rulz_fleet.DRIVE_KINDS, "pc")  # a run whose files all go to this PC (`download_to`)


def clean(text) -> str:
    return rulz_files.scrub(str(text)).strip()[:400]


# ---------------------------------------------------------------- pure decisions

# (fact, what is wrong when it does not hold): the conditions of contract section 2 rule 6 and amendment 9
CONDITIONS = (("sends_over", "another send to this instance is still going"),
              ("reachable", "the instance did not answer"),
              ("no_job", "a run is going there"),
              ("queue_empty", "its own queue is not empty"),
              ("no_tests", "a LoRA test is running there"),
              ("no_entries", "a run of the Fleet queue is waiting for it"),
              ("no_download", "a download of it is going"),
              ("finals_done", "a run's final download has not finished"),
              ("not_rebooting", "it is rebooting"),
              ("not_updating", "it is updating"))
DESTROY_CONDITIONS = (("runs_done", "a run of this app did not end as done"),
                      ("no_foreign", "a run there was not started by this app"),
                      ("tests_empty", "output/_tests is not empty"),
                      ("tree_ok", "files of a run are not all downloaded here"))


def mildest(actions) -> str:
    """The choice that wins when several sends share an instance: leave over stop over destroy."""
    return min((a for a in actions if a in AFTER_RANK), key=AFTER_RANK.get, default="leave")


def after_decision(action: str, facts: dict) -> dict:
    """What the after-run action may do now. facts: True for every condition that holds (absent counts as not
    holding). {"go", "action" (what to do: "stop" when a destroy had to fall back), "wait" (the conditions that do not
    hold), "downgrade" (why destroy became stop, or "")}."""
    if action not in ("stop", "destroy"):
        return {"go": False, "action": None, "wait": [], "downgrade": ""}
    wait = [text for key, text in CONDITIONS if not facts.get(key)]
    if wait:
        return {"go": False, "action": action, "wait": wait, "downgrade": ""}
    if action == "destroy":
        bad = [text for key, text in DESTROY_CONDITIONS if not facts.get(key)]
        if bad:
            return {"go": True, "action": "stop", "wait": [], "downgrade": "; ".join(bad)}
    return {"go": True, "action": action, "wait": [], "downgrade": ""}


def kinds_for(after: str, modes: dict) -> dict:
    """The download rule of every kind for a run that ends with this after-run action: choosing destroy (or a workflow's
    hold, which ends in one) raises every "off" to "end" (the disk is about to go)."""
    kinds = rulz_fleet.DOWNLOAD_KINDS
    if after not in ("destroy", "hold"):
        return {}
    return {k: ("end" if modes.get(k, "off") == "off" else modes[k]) for k in kinds}


def takes_all(s: dict) -> bool:
    """Whether every kind of file of this send's run is downloaded, whatever the Fleet's rules say."""
    return s["after"] == "destroy" or bool(s.get("flow"))


def output_line(folder: str) -> str:
    """The shell line that names every file in output/ of an install, also on a machine that has none yet."""
    return (f"echo RULZ_OUT; if ! cd {shlex.quote(folder)} 2>/dev/null || ! [ -e output ]; then echo RULZ_END; "
            "elif find output ! -type d; then echo RULZ_END; fi")


def holder_state(home=None) -> str:
    """Which program runs the sends now: "free" (none), "new" (it knows this file's rules, RULES) or "old" (it does not:
    a workflow's rent and an ending must wait, because it would treat them as sends made by hand). A holder keeps a
    second lock beside send.lock, so a note left by a program that is gone never speaks for the one that holds the lock
    now. A look takes the locks for a moment itself, so looks go one at a time (send.probe.lock): a lock that is held is
    then the holder's. A program takes and gives back its two locks one after the other, so "old" has to hold for
    HANDOVER seconds. Whatever stays unclear is "old"."""
    home = Path(home) if home else remote.STATE
    until = time.monotonic() + HANDOVER
    while (state := _holder_look(home)) == "old" and time.monotonic() < until:
        time.sleep(0.05)
    return state


def _holder_look(home: Path) -> str:
    """One look for holder_state()."""

    def free(name):
        fh = rulz_fleet.try_lock(home / name)
        if fh is None:
            return False
        fh.close()
        return True
    if not (home / "send.lock").exists():
        return "free"
    for _ in range(50):
        probe = rulz_fleet.try_lock(home / "send.probe.lock")
        if probe is not None:
            break
        time.sleep(0.02)
    else:
        return "old"
    try:
        if free("send.lock"):
            return "free"
        if not (home / "send.rules.lock").exists() or free("send.rules.lock"):
            return "old"
    finally:
        probe.close()
    try:
        note = json.loads((home / "send.rules.json").read_text(encoding="utf-8"))
        rules, alive = note["rules"], storage.pid_alive(note["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return "old"
    if not alive:  # (left by a program that is gone)
        return "old"
    return "new" if isinstance(rules, int) and rules >= RULES else "old"


def entries_on(st: dict, iid) -> list[dict]:
    """The Fleet queue's entries that wait for, are being sent to or are uncertain on this instance. An unpinned entry
    waits for no instance in particular, so it does not count (amendment 3)."""
    q, iid = st["queue"], str(iid)
    out = [e for e in q["waiting"] if str(e.get("instance")) == iid or str(e.get("uncertain")) == iid]
    return out + [e for e in q["active"] if str(e.get("sent_to")) == iid or str(e.get("instance")) == iid]


def _bytes_below(folder: Path) -> int:
    """The size of what is in a folder now, files that are still being written included."""
    total = 0
    for base, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.stat(os.path.join(base, name)).st_size
            except OSError:  # (moved to its place meanwhile)
                pass
    return total


def tree_missing(listing: dict, dest: Path) -> list[str]:
    """The files of a `files --what tree` listing that are not here at their size (path and size, not time). A listing
    with a path that is not a plain relative one (remote.listing_problem) is refused (ValueError) before any file here
    is looked at: the tree is then not proven, so the instance is stopped rather than destroyed."""
    problem = remote.listing_problem(listing.get("files") or [])
    if problem:
        raise ValueError(problem)
    out = []
    for f in listing.get("files") or []:
        path = Path(dest) / f["path"]
        if not path.is_file() or path.stat().st_size != f["size"]:
            out.append(f["path"])
    return out


def hf_mark(ds: dict) -> str:
    """The mark an hf_zip dataset's folder carries on the instance (as a pushed folder carries its digest)."""
    return "hfzip:" + str(ds["source"]["sha256"]).lower()


def hf_versioned(ds: dict) -> str:
    """The name an hf_zip dataset gets on the instance when its own name is taken by other files."""
    return f"{ds['name']}_{str(ds['source']['sha256']).lower()[:8]}"


def drive_uids(plan) -> list[str]:
    """The files of the Google Drive library that a plan's machine downloads: LoRAs, zips and saved caches."""
    sources = [e["source"] for e in plan.files + plan.datasets if isinstance(e.get("source"), dict)]
    sources += [x["cache"] for x in sources if isinstance(x.get("cache"), dict)]
    return sorted({x["uid"] for x in sources if x.get("store") == "drive"})


def in_drive(entry: dict) -> bool:
    """Whether a plan's dataset or file, a source or a cache record says that its file is in the user's Google Drive."""
    return (entry.get("source") or entry).get("store") == "drive"


def zip_password(source: dict, name: str = "", root=None) -> str | None:
    """The zip's password from this PC's password file (rulztrainer.hfzip), read at the moment of the unpack step. That
    of a zip in Google Drive goes by the dataset's name in the datasets folder root and the zip's uid: the dataset may
    have been saved again meanwhile, with another password (rulztrainer.drivezip)."""
    try:
        from rulztrainer import hfzip
        if in_drive(source):
            from rulztrainer import drivezip
            return drivezip.password_for(name, root, source.get("uid") or "")
    except ImportError:
        return None
    return hfzip.password_for(source["repo_type"], source["repo_id"], source["path"])


def reached_training(rec: dict | None) -> bool:
    """Whether a run got past its caching (its cache is whole then): it finished, or it counted training steps."""
    if not rec:
        return False
    if rec.get("state") == "done":
        return True
    return (rec.get("step") or 0) > 0 and not str(rec.get("stage") or "").startswith("caching")


def cache_text(s: dict) -> str:
    """The cache step's text: each dataset's word on it ("anna: saved (12 MB)")."""
    return "; ".join(f"{k}: {v}" for k, v in (s.get("cache_saved") or {}).items())


def own_cache_dir(config: dict) -> bool:
    """A run config (or one of its race rows) that keeps its cache outside the datasets' folders on the instance: a
    relative cache_dir (an absolute one is cleared for the instance, rulz_plan's changes)."""
    rows = [config] + [row for _, row in rulz_plan.race_rows(config)]
    return any(isinstance(r.get("cache_dir"), str) and r["cache_dir"].strip() and not rulz_plan._absolute(r["cache_dir"])
               for r in rows)


def strip_link_token(link: str) -> str:
    """A model link without a pasted token= (rulztrainer.modellink.strip_token), as it may be kept in a send."""
    try:
        return rulz_plan._modellink().strip_token(link)
    except Exception:  # noqa: BLE001  (the module could not be loaded: the link's query goes, token or not)
        return str(link).split("?", 1)[0]


def choice_for(entry: dict, choices: dict) -> dict | None:
    """The choice made for a model file of a plan (as rulz_plan.apply finds it), the standard file when there is one and
    nothing was chosen, else None."""
    if entry.get("kind") == "link":  # a model link: the instance downloads it itself, there is nothing to choose
        return {"how": "link"}
    path = entry["path"]
    choice = choices.get(path) or next((v for k, v in choices.items() if str(k).casefold() == path.casefold()), None)
    return choice or ({"how": "standard"} if entry.get("standard") else None)


# ---------------------------------------------------------------- the manager


def _unfinished(item: dict) -> bool:
    """Whether something is left to do for a pack in the Google Drive library that a send saved."""
    return bool(item.get("send") and (item.get("unrecorded") or item.get("unused") or item.get("replaces")))


class SendManager:
    """`home` is the state folder (remote.STATE by default); fleet, market and files default to real ones built on it
    (files: a module with rulz_files' functions). now / sleep are replaced by tests; executor(instance, mark, func)
    runs a worker job (by default on the Fleet's own lane per instance, so uploads never block tick()). ids: what an
    instance id is (rulz_ids.py), by default the fleet's. rulz_salad_send.py derives SaladCloud's from this one."""

    CLOUD = "vast.ai"  # its name in the messages that both have
    DEADLINES = DEADLINES
    DRIVE = True  # whether a send may take files from the user's Google Drive
    NAME_TAKEN = ("A run called {job} is already being sent: wait until its run is queued (or cancel that send), then "
                  "send again.")
    PASSING = ("ssh",)  # the kinds of FilesError after which a step is tried again

    def __init__(self, home=None, fleet=None, market=None, files=None, now=time.time, sleep=time.sleep,
                 executor=None, ids=None):
        self.home = Path(home) if home else remote.STATE
        if ids is None:
            ids = getattr(fleet, "ids", None)
        self.ids = VAST if ids is None else ids
        self.fleet = fleet or Fleet(home=self.home / "fleet" if home else None, ids=self.ids)
        self.market = market or rulz_market.Market(home=self.home if home else None)
        self.files = files or rulz_files
        self.now, self.sleep = now, sleep
        self.executor = executor or (lambda iid, mark, func: self.fleet.submit(str(iid), "send", mark, func))
        self.path = self.home / "sends.json"
        self.lock = QueueLock(self.home / "sends.json.lock")
        self.holder = None
        self.rules_lock = None
        self.errors: list[str] = []  # what tick() caught (a bug must not stop the other sends)
        self._ticking = threading.Lock()
        self._guard = threading.Lock()
        self._cancel: dict[str, threading.Event] = {}
        self._running: set[str] = set()
        self._asking: set[str] = set()  # the sends whose rent this program is inside of now (see _do_rent)
        self._plans: dict[str, rulz_plan.SendPlan] = {}
        self._looks: dict[str, tuple[float, dict]] = {}
        self._rows_map: dict[int, dict] = {}
        self._rows_at = -1e18
        self._rows_ok = False
        self._parsed: tuple | None = None  # (_stamp, sends.json as _read gives it): see _shared
        self._noted: dict[str, float] = {}
        self._gone_seen: dict[int, float] = {}
        self._pages: dict[int, tuple[float, dict | None, bool]] = {}  # see _unlisted
        # of the proofs this process made or makes, by instance: how far one is (_proof_stuck), and the files of this PC
        # a finished one read, with what identifies them (_unchanged). Not known (after a restart): proven again
        self._proving: dict[int, dict] = {}
        self._proven: dict[int, tuple[str, dict]] = {}
        self._deletes: set[str] = set()  # the endings whose delete this program sent itself
        self._ran_seen: dict[int, float] = {}  # when a workflow's machine was last seen running
        self._settled: set[str] = set()  # sends whose end this process has written down everywhere (_settle_over)
        self._caching: set[str] = set()  # sends whose cache step has a worker now
        self._cache_halt: set[str] = set()  # sends whose cache step is over: their worker stops at its next look
        self._staged: set[str] = set()  # the folders below UPLOADS whose upload runs in this process
        self._packs_at = -1e18  # when the packs in Google Drive are looked at next: at the start, then PACKS_EVERY
        # uploader(func): runs a pulled pack's upload to Hugging Face after the cache step ended (a thread of this
        # process: the instance is not kept for it; a process that exits mid-upload records nothing)
        self.uploader = lambda func: threading.Thread(target=func, daemon=True, name="rulz-cache-upload").start()

    # ---------------------------------------------------------------- the lock

    def hold(self) -> bool:
        """Become the process that runs the sends (True when this object is, from now or from before)."""
        if self.holder is None:
            self.holder = rulz_fleet.try_lock(self.home / "send.lock")
            if self.holder is not None:
                self._say_rules()
                self._recover()
        return self.holder is not None

    def _say_rules(self) -> None:
        """Which rules the holder knows, for holder_state(). Without the second lock this holder counts as an old one,
        which only makes workflows wait."""
        path = self.home / "send.rules.json"
        try:
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"rules": RULES, "pid": os.getpid(), "since": self.now()}), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as e:
            self.errors.append(f"send.rules.json could not be written: {type(e).__name__}")
            return
        for _ in range(20):  # another program's holder_state() takes it for a moment
            self.rules_lock = rulz_fleet.try_lock(self.home / "send.rules.lock")
            if self.rules_lock is not None:
                return
            time.sleep(0.02)

    def release(self) -> None:
        if self.rules_lock is not None:
            try:
                (self.home / "send.rules.json").unlink(missing_ok=True)
            except OSError:
                pass
            self.rules_lock.close()
            self.rules_lock = None
        if self.holder is not None:
            self.holder.close()
            self.holder = None

    def _recover(self) -> None:
        """A new holder starts from the saved state: a countdown begins again from its start (amendment 9), and what a
        dead worker left going (a check before a destroy) starts again."""
        def reset(data):
            for s in data["sends"]:
                s["countdown_at"] = None
                if s.get("tree") == "going":
                    s["tree"] = None
                if (s.get("dcheck") or {}).get("state") == "going":
                    s["dcheck"] = None
                end = (s.get("flow") or {}).get("end") or {}
                if (end.get("proof") or {}).get("state") == "going":  # (that one does not count as a try)
                    end.update(proof=None, proofs=max(0, end["proofs"] - 1))
        self._running.clear()
        uploads = self.home / UPLOADS  # packs of uploads a closed program never finished: the next run saves again
        if uploads.is_dir():
            for stage in uploads.iterdir():
                if str(stage) not in self._staged:
                    shutil.rmtree(stage, ignore_errors=True)
        try:
            with self._edit() as data:
                reset(data)
        except SendError as e:
            self.errors.append(clean(e))

    def step(self) -> bool:
        """For a loop: does nothing unless this object holds the lock; settles open rents, then tick(), whatever went
        wrong before it: tick() follows the stops of every machine."""
        if not self.hold():
            return False
        try:
            self.market.settle()
        except MarketError as e:
            self.errors.append(clean(e.message))
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"settle: {e!r}")
        try:
            self._check_orphans()
        except (SendError, MarketError) as e:
            self.errors.append(clean(getattr(e, "message", e)))
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"_check_orphans: {e!r}")
        self.tick()
        return True

    def _check_started(self, sends: dict, done: set) -> None:
        """An instance a send started (not rented) that the send left billing before it reached it."""
        for send in sends.values():
            iid = send["instance"]
            if (not send.get("started") or send.get("rented") or send.get("joined") or iid is None
                    or send["state"] not in ("cancelled", "failed") or send["after"] == "leave" or send.get("keep_ok")):
                continue
            row = self._rows().get(iid)
            if not row or not row["billing"] or any(o["instance"] == iid and o["state"] not in FINAL
                                                   for o in sends.values() if o["id"] != send["id"]):
                continue
            text = (f"Instance {iid} was started by a send that ended, and it still bills ${row['per_hour']:.2f}/hour. "
                    "Stop it on vast.ai or start a send on it.")
            self._warn(send["id"], "orphan", text)
            if f"s{iid}" in done:
                continue
            with self._edit() as data:
                data["alerted"].append(f"s{iid}")
            self._event("send_alert", instance=iid, error=clean(text))

    def _check_orphans(self) -> None:
        """A rental of this app that no send owns any more (the send is gone, or ended before it reached the instance)
        and that vast.ai still bills: one loud alert, and a warning on the send. Nothing is stopped silently. vast.ai's
        list is asked for only when there is such a rental to look up in it."""
        sends = {s["id"]: s for s in self._peek()}
        done = set(self._shared()["alerted"])
        self._check_started(sends, done)
        for rental in self.market.rentals():
            sid, iid = rental.get("send"), rental["id"]
            if not sid:
                continue
            if rental.get("destroyed"):
                if sid in sends or not rental.get("limits") or iid not in self._rows():
                    continue  # (a workflow's send that is still there sees it itself: _flow_listed)
                self.market.rental_back(iid)  # "gone" was wrong, and its send was dismissed since
                if str(iid) in done:  # (what was said about it before it was gone is no news of this)
                    done.discard(str(iid))
                    with self._edit() as data:
                        data["alerted"] = [x for x in data["alerted"] if x != str(iid)]
            send = sends.get(sid)
            if send is not None and not (send["state"] in ("cancelled", "failed") and not send.get("joined")):
                continue
            if send is not None and (send["after"] == "leave" or send.get("keep_ok")):
                continue  # left running by choice
            if send is not None and ((send.get("flow") or {}).get("end") or {}).get("state") == "going":
                continue  # (a workflow's machine that is being ended: _endings)
            row = self._rows().get(iid)
            if not row or not row["billing"]:
                continue
            text = (f"Instance {iid} was rented by this app but no send is using it, and it still bills "
                    f"${row['per_hour']:.2f}/hour. Stop it on vast.ai or start a send on it.")
            if send is not None:
                self._warn(sid, "orphan", text)
            if str(iid) in done:
                continue
            with self._edit() as data:
                data["alerted"].append(str(iid))
            self._event("send_alert", instance=iid, error=clean(text))

    # ---------------------------------------------------------------- storage

    def _read_file(self, path: Path):
        """(data, problem): data is None for a missing file; problem is "" or why the file cannot be used. A sharing
        violation is tried again for a moment."""
        last = ""
        for attempt in range(5):
            try:
                text = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return None, ""
            except OSError as e:
                last = type(e).__name__
                if attempt < 4:
                    time.sleep(0.05)
                continue
            try:
                data = json.loads(text)
            except ValueError:
                return None, f"{path.name} is not valid JSON, so it is left alone. Look at the file in {self.home}."
            if not isinstance(data, dict):
                return None, f"{path.name} is not what was expected, so it is left alone ({self.home})."
            return data, ""
        return None, f"{path.name} could not be read ({last}), so it is left alone ({self.home})."

    def _read(self, first=None) -> dict:
        """sends.json. Only a missing file starts empty. One that is empty, unreadable or not what it should be is
        replaced by the last good copy (sends.json.bak) with the bad one kept beside it and an alert; without a good
        copy it raises SendError and is never written over. `first`: the _read_file answer for it, when that was
        asked for already."""
        data, problem = self._read_file(self.path) if first is None else first
        if problem:
            good, bad = self._read_file(self.path.with_name(self.path.name + ".bak"))
            if good is None or bad:
                raise SendError(problem)
            kept = self.path.with_name(f"{self.path.name}.bad-{int(time.time())}")
            try:
                os.replace(self.path, kept)
                self._write_file(good)
            except OSError as e:
                raise SendError(f"{problem} (the last good copy could not be put back: {type(e).__name__})") from None
            text = f"sends.json was unreadable: the last good copy is back and the bad file is kept as {kept.name}."
            self.errors.append(text)
            try:
                self._event("send_alert", error=text)
            except Exception:  # noqa: BLE001
                pass
            data = good
        return self._normal(data or {})

    @staticmethod
    def _normal(data: dict) -> dict:
        for name in ("sends", "stops", "pending_stops", "alerted", "timer_offs"):
            if not isinstance(data.get(name), list):
                data[name] = []
        return data

    def _stamp(self):
        """What tells one version of sends.json from another. Every write puts a new file in place (os.replace), so the
        file index changes with it even when two writes land in one clock tick at the same size. None: no file, or
        a file system without file indexes (then nothing is kept)."""
        try:
            st = self.path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino, st.st_dev) if st.st_ino else None

    def _shared(self) -> dict:
        """sends.json as _read gives it, parsed again only when the file is another version (_stamp). Shared between
        callers and threads: nothing may change it. A file that is missing or bad is never kept: _read decides then
        (the last good copy, the alert). A file written in the last RACY_NS is read again next time, in case a
        coarse clock lets a second write look like the first."""
        with self._locked():
            at = time.time_ns()
            stamp = self._stamp()  # (before the read: a file replaced meanwhile only makes the next look read again)
            kept = self._parsed
            if stamp is not None and kept is not None and kept[0] == stamp:
                return kept[1]
            self._parsed = None
            data, problem = self._read_file(self.path)
            if problem or data is None:
                return self._read((data, problem))
            data = self._normal(data)
            if stamp is not None and at - stamp[0] >= RACY_NS:
                self._parsed = (stamp, data)
            return data

    def _write_file(self, data: dict) -> None:
        """Whole or not at all: written and fsynced beside it, the last good file kept as .bak, then put in place."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, default=str)
            f.flush()
            os.fsync(f.fileno())
        try:
            if self.path.exists() and self.path.stat().st_size > 0:
                shutil.copy2(self.path, self.path.with_name(self.path.name + ".bak"))
        except OSError:
            pass
        for attempt in range(20):  # Windows refuses the replace while another process reads the file
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    @contextmanager
    def _locked(self):
        """The file lock; when it cannot be had (QueueLock goes on without it then) nothing is read or written."""
        with self.lock:
            if self.lock.file is None:
                raise SendError(f"sends.json could not be locked ({self.home}), so nothing was changed.")
            yield

    @contextmanager
    def _edit(self):
        """sends.json, read under the lock and written back when the block ends, if the block changed it."""
        with self._locked():
            data = self._read()
            before = json.dumps(data, default=str)
            yield data
            if json.dumps(data, default=str) != before or not self.path.is_file():
                self._write_file(data)

    def _all(self) -> list[dict]:
        """Every send, as copies the caller may change."""
        return copy.deepcopy(self._shared()["sends"])

    def _live(self) -> list[dict]:
        """Every send that is not over, as copies the caller may change."""
        return copy.deepcopy([s for s in self._shared()["sends"] if s["state"] not in FINAL])

    def _peek(self) -> list[dict]:
        """Every send, shared: for a caller that only reads them and does not hand them on to one that changes them."""
        return self._shared()["sends"]

    def _raw(self, sid: str) -> dict | None:
        """One send as a copy the caller may change (None: no such send)."""
        return copy.deepcopy(next((s for s in self._peek() if s["id"] == sid), None))

    def _mut(self, sid: str, change) -> dict | None:
        """Apply change(send) to the saved send and return a copy of it (None: no such send)."""
        with self._edit() as data:
            s = next((x for x in data["sends"] if x["id"] == sid), None)
            if s is None:
                return None
            change(s)
            return copy.deepcopy(s)

    def _event(self, kind: str, **fields) -> None:
        with self.fleet.edit() as st:
            self.fleet.event(st, kind, **fields)

    # ---------------------------------------------------------------- the steps' bookkeeping

    def _note(self, sid: str, text: str, frac=None, waiting: bool = False, step: str | None = None,
              no_frac: bool = False) -> None:
        """no_frac: the step has no fraction now (an earlier one is cleared; frac=None alone keeps it)."""
        def change(s):
            if s["state"] in FINAL:
                return
            row = s["steps"][step or s["step"]]
            row["text"] = clean(text)
            if frac is not None:
                row["frac"] = round(max(0.0, min(1.0, frac)), 4)
            elif no_frac:
                row["frac"] = None
            if s["state"] in ("going", "waiting"):
                s["state"] = "waiting" if waiting else "going"
        self._mut(sid, change)

    def _progress(self, sid: str, text: str, frac) -> None:
        """A note from a transfer's callback: at most one write of sends.json every 2 seconds (and the last one)."""
        now = time.monotonic()
        if frac is not None and frac < 1.0 and now - self._noted.get(sid, -1e9) < 2.0:
            return
        self._noted[sid] = now
        self._note(sid, text, frac=frac)

    def _warn(self, sid: str, key: str, text: str | None) -> None:
        def change(s):
            if text:
                s["warnings"][key] = clean(text)
            else:
                s["warnings"].pop(key, None)
        self._mut(sid, change)

    def _advance(self, sid: str, key: str, text: str = "") -> None:
        """Step `key` is done: the next one that is not skipped begins."""
        def change(s):
            if s["state"] in FINAL or s["step"] != key:
                return
            now = self.now()
            row = s["steps"][key]
            row.update(state="done", ended=now, frac=1.0, text=clean(text) or row["text"])
            s["fails"] = 0
            later = [k for k in STEP_KEYS[STEP_KEYS.index(key) + 1:]
                     if k in s["steps"] and s["steps"][k]["state"] != "skipped"]
            if not later:
                s["state"] = "done"
                return
            s["step"] = later[0]
            s["steps"][later[0]].update(state="going", started=now, ended=None, text="")
            if s["state"] in ("going", "waiting"):
                s["state"] = "going"
        self._mut(sid, change)

    def _fail(self, sid: str, text: str, stop: bool = True, step: str | None = None, late: bool = False,
              only=None) -> None:
        """The send can't go on. A setup that failed stops the instance when this app rented or started it and the
        choice is not "leave running" (never destroys it: rule 5), unless something else is running there. `late`: only
        because the step's time was over, which a workflow takes for a slow machine (kept as the send's `late`). `only`:
        asked with the saved send, in the same moment in which it is marked failed: nothing happens when it says no."""
        first = []

        def change(s):
            if s["state"] in ("done", "cancelled", "failed") or (only is not None and not only(s)):
                return
            first.append(True)
            s["failed_step"] = step or s["step"]
            if late and s.get("flow"):  # (a send made by hand can be tried again: it would keep the mark)
                s["late"] = s["failed_step"]
            row = s["steps"].get(s["failed_step"])
            if row is not None and row["state"] != "done":
                row.update(state="failed", ended=self.now())
            s["state"], s["error"], s["countdown_at"] = "failed", clean(text), None
            if s.get("flow") and s["instance"] is not None and not s["flow"]["end"]:  # saved with it: see _endings
                s["flow"]["end"] = self._new_end("stop", "failed")
        s = self._mut(sid, change)
        if s is None or not first:
            return
        if s.get("flow"):
            suffix = "Its machine is being ended." if s["instance"] is not None else ""
        else:
            self._release_reserved(s)
            suffix = self._stop_after_failure(s) if stop else ""
        if suffix:
            self._mut(sid, lambda x: x.update(error=clean(f"{x['error']} {suffix}")))
        self._event("send_failed", send=sid, job=s["job"], instance=s["instance"], error=clean(text) + (
            f" {suffix}" if suffix else ""), step=s["failed_step"])

    def _stop_after_failure(self, s: dict) -> str:
        iid = s["instance"]
        if iid is None:
            return ""
        if s["after"] == "leave":
            return "The instance is left running, as chosen: it still bills."
        if not (s.get("rented") or s.get("started")):
            return "This app did not rent or start the instance, so it is left running."
        if any(o["instance"] == iid and o["state"] not in FINAL and o["id"] != s["id"] for o in self._peek()):
            return "Another send is using the instance, so it is left running."
        if self._held(iid, but=s["id"]):
            return "A workflow holds the instance, so it is left as it is."
        if s["steps"]["reach"]["state"] == "done":
            verdict, why = self._stop_verdict(iid)
            if verdict == "leave":
                return f"{why}, so the instance is left running."
            if verdict == "unknown":
                self._add_pending_stop(s)
                return ("The instance could not be looked at, so the app will stop it as soon as it can see that "
                        "nothing is running there.")
        outcome = self._request_stop(iid, [s["id"]], after_run=False)
        if outcome == "failed":
            return "It could not be stopped: stop it on vast.ai, it still bills."
        return "The instance was stopped, not destroyed: its disk keeps what was sent."

    def _downloading(self, iid) -> bool:
        return any(e.get("instance") == self.ids.parse(iid) and e.get("state") == "going"
                   for e in self.fleet.downloads()) \
            or any(self.fleet.downloading(r["key"]) for r in self.fleet.runs(instance=iid))

    def _stop_verdict(self, iid) -> tuple[str, str]:
        """("stop", ""), ("leave", why) or ("unknown", ""): a fresh look that shows no job, an empty instance queue, no
        LoRA test, no upload to Google Drive and no download going says stop; a look that fails decides nothing."""
        snap = self._look(iid, fresh=True)
        if not snap.get("ok"):
            return "unknown", ""
        if snap.get("job_running"):
            return "leave", "A run is going on the instance"
        if (snap.get("queue") or {}).get("waiting"):
            return "leave", "The instance's own queue is not empty"
        if snap.get("tests_running"):
            return "leave", "A LoRA test is running there"
        if snap.get("drive_running"):
            return "leave", "A file of the instance is being saved to Google Drive"
        if self._downloading(iid):
            return "leave", "A download of the instance is going"
        return "stop", ""

    def _add_pending_stop(self, s: dict) -> None:
        now = self.now()
        with self._edit() as data:
            if not any(p["instance"] == s["instance"] for p in data["pending_stops"]):
                data["pending_stops"].append({"instance": s["instance"], "send": s["id"], "since": now,
                                              "next": now + 2 * LOOK_EVERY, "alerted": False,
                                              "created": s["created"]})

    def _pending_stops(self) -> None:
        """Stops that wait for a look at the instance to succeed (see _stop_after_failure). After 30 minutes without
        one: an alert, and the stop when this app never saw a run there since the send began."""
        now = self.now()
        with self._locked():
            pending = copy.deepcopy(self._shared()["pending_stops"])
        for p in pending:
            if now < p["next"]:
                continue
            iid = p["instance"]
            row = self._row(iid)
            # (_rows_ok: an old list may be from before its start)
            if (row is None and self._confirmed_gone(iid)) or (self._rows_ok and self._rests(row)):
                self._drop_pending(iid)
                continue
            if any(x["instance"] == iid and x["state"] in LIVE for x in self._peek()):
                self._drop_pending(iid)  # a Retry, or another send, uses the instance now: its own end decides
                self._warn(p["send"], "stop", None)
                continue
            if self._held(iid, but=p["send"]):
                self._drop_pending(iid)
                continue
            verdict, why = self._stop_verdict(iid)
            if verdict == "stop":
                self._drop_pending(iid)
                self._request_stop(iid, [p["send"]], after_run=False)
                self._warn(p["send"], "stop", None)
                continue
            if verdict == "leave":
                self._drop_pending(iid)
                self._warn(p["send"], "stop", f"{why}, so the instance is left running.")
                continue
            quiet = not any((r.get("first_seen") or 0) >= p["created"] for r in self.fleet.runs(instance=iid))
            queued = self._waits(row) and bool(entries_on(self.fleet.read(), iid))  # (goes on once the machine is back)

            def later(data, iid=iid):
                for x in data["pending_stops"]:
                    if x["instance"] == iid:
                        x["next"] = now + 2 * LOOK_EVERY
                        x["alerted"] = x["alerted"] or now - x["since"] >= 1800
            if now - p["since"] >= 1800 and not p["alerted"]:
                text = f"Instance {iid} has not answered for 30 minutes and it still bills."
                if self._waits(row):
                    text = (f"Instance {iid} has not answered for 30 minutes. vast.ai shows it as {row['status']}, but it "
                            "may start again by itself and bill.")
                self._event("send_alert", instance=iid, error=text)
                self._warn(p["send"], "stop", text + (" A run in the queue waits for it, so it is not stopped." if queued
                                                     else " It is being stopped: no run was ever seen there." if quiet
                                                     else " A run was seen there, so it is not stopped."))
            if now - p["since"] >= 1800 and quiet and not queued:
                self._drop_pending(iid)
                self._request_stop(iid, [p["send"]], after_run=False)
                continue
            with self._edit() as data:
                later(data)

    def _drop_pending(self, iid) -> None:
        with self._edit() as data:
            data["pending_stops"] = [x for x in data["pending_stops"] if x["instance"] != iid]

    def _release_reserved(self, s: dict) -> None:
        iid = s.get("instance")
        if iid is None:
            return
        with self.fleet.edit() as st:
            inst = st["instances"].get(str(iid))
            if inst is not None and inst.get("reserved") == s["id"]:
                inst.pop("reserved", None)

    def _ensure_reserved(self, s: dict) -> None:
        """A reserved instance takes only this send's entry (amendment 3)."""
        iid = str(s["instance"])
        with self.fleet.edit() as st:
            inst = st["instances"].get(iid)
            if inst is not None and not inst.get("reserved"):
                inst["reserved"] = s["id"]

    # ---------------------------------------------------------------- looking at vast.ai and at an instance

    def _rows(self, fresh: bool = False) -> dict[int, dict]:
        """vast.ai's list of the account's instances, by id (kept LIST_EVERY seconds)."""
        with self._guard:
            if fresh or self.now() - self._rows_at >= LIST_EVERY:
                try:
                    self._rows_map = {r["id"]: r for r in self.market.instances()}
                    self._rows_ok = True
                    for seen in [k for k in self._gone_seen if k in self._rows_map]:
                        self._gone_seen.pop(seen)
                except MarketError:
                    self._rows_ok = False
                except Exception as e:  # noqa: BLE001  (a list nobody can read is no list: the stops are still followed)
                    self._rows_ok = False
                    self.errors.append(f"instances: {e!r}")
                self._rows_at = self.now()
            return dict(self._rows_map)

    def _page(self, iid) -> dict | None:
        """The instance as its own page shows it, None when it is not there. Raises MarketError when nobody can tell."""
        return self.market.look(iid)

    def _unlisted(self, iid, fresh: bool = False) -> tuple[dict | None, bool]:
        """(row, gone) of an instance the list has not shown on two reads a list interval apart. The list alone is no
        proof that it is gone (a 200 of an odd shape reads as an empty list), so its own page is asked too, at most once
        per list interval unless `fresh`. (None, False): not clear (yet)."""
        if iid in self._rows() or not self._rows_ok:
            self._gone_seen.pop(iid, None)
            return None, False
        now = self.now()
        if now - self._gone_seen.setdefault(iid, now) < LIST_EVERY:
            return None, False
        at, row, gone = self._pages.get(iid, (-1e18, None, False))
        if fresh or not 0 <= now - at < LIST_EVERY:
            try:
                row = self._page(iid)
                gone = row is None
            except MarketError:
                row, gone = None, False
            except Exception as e:  # noqa: BLE001  (as _rows: no answer, and the other stops are still followed)
                row, gone = None, False
                self.errors.append(f"page of {iid}: {e!r}")
            self._pages[iid] = (now, row, gone)
        return row, gone

    def _row(self, iid, fresh: bool = False) -> dict | None:
        """The instance's row: the list's, or its own page's while the list leaves it out. None: gone (_confirmed_gone) or
        not clear."""
        row = self._rows(fresh=fresh).get(iid)
        return row if row is not None else self._unlisted(iid, fresh)[0]

    def _seen_at(self, iid) -> float:
        """When what _row says was asked: the list, or the instance's own page."""
        return self._rows_at if iid in self._rows() else self._pages.get(iid, (-1e18,))[0]

    def _confirmed_gone(self, iid) -> bool:
        """Neither two reads of the list nor the instance's own page have it. A look that failed is no proof."""
        return self._unlisted(iid)[1]

    def _fleet_inst(self, iid) -> dict:
        return dict(self.fleet.read()["instances"].get(str(iid)) or {"id": self.ids.parse(iid)})

    def _look(self, iid, fresh: bool = False) -> dict:
        """The instance's snapshot: this manager's own look when it is `fresh` (a decision) or older than LOOK_EVERY,
        else the newest of that and the Fleet's last."""
        iid, now = str(iid), self.now()
        mine = self._looks.get(iid)
        if not fresh:
            last = (self.fleet.snapshots().get(iid) or {})
            if last.get("ok") and now - (last.get("polled") or 0) < LOOK_EVERY:
                return last
            if mine and now - mine[0] < LOOK_EVERY:
                return mine[1]
        snap = self.fleet.poll(self._fleet_inst(iid))
        self._looks[iid] = (now, snap)
        return snap

    # ---------------------------------------------------------------- the plan of a send

    def preview(self, config: dict, root, gpus: int = 1, links: dict | None = None,
                drive: bool = True) -> rulz_plan.SendPlan:
        """What a config needs from this PC (slow: it walks the file system, and asks Civitai / Hugging Face about a
        model link, and Google about a LoRA in Google Drive, once, here: rulz_plan.check_links and _check_drive_loras,
        unless `links` gives the checked sources). drive: rulz_plan.plan_send's (False for a workflow)."""
        drive = drive and self.DRIVE
        if links is None:
            links = {**rulz_plan.check_links(config), **(self._check_drive_loras(config) if drive else {})}
        return rulz_plan.plan_send(config, Path(root), gpus, links=links, drive=drive)

    def _check_drive_loras(self, config: dict) -> dict:
        """{the setting's text: what is checked of that LoRA in Google Drive, or {"error": why not}}: that it is in the
        library or in a run's record, and that Google still has it as recorded, asked now. No file id is in it."""
        out = {}
        for loc, _key, value in rulz_plan.drive_loras(config):
            if loc != (rulz_plan.DRIVE_LORA_KEY,) or value in out:
                continue
            uid, _name = drivelib.parse_lora(value)
            try:
                self.fleet._need_drive()
                entry = self.fleet.library.lora_entry(uid, self.fleet.runs())
                if entry is None:
                    out[value] = {"error": self.fleet.library.problem() or drivelib.NOT_THERE.rstrip(".")}
                    continue
                why = self.fleet.library.check({uid: entry}, self.fleet.drive)[uid]
                out[value] = {"error": why} if why else {"store": "drive", "uid": uid, "name": entry["name"],
                                                         "sha256": entry["sha256"], "size": entry["size"]}
            except (Refused, ValueError, rulz_drive.DriveError) as e:  # (LibraryError is a ValueError)
                out[value] = {"error": clean(getattr(e, "message", None) or e).rstrip(".")}
        return out

    def drive_in_use(self, uid: str) -> bool:
        """Whether a send on its way may still fetch this file of the Google Drive library: nobody removes it then."""
        return any(uid in (s.get("drive_uids") or []) for s in self._peek()
                   if s["state"] in LIVE and not s.get("queued"))

    def _plan(self, s: dict) -> rulz_plan.SendPlan:
        plan = self._plans.get(s["id"])
        if plan is None:  # (a model link stays pinned to the source checked when the send was made)
            plan = rulz_plan.plan_send(s["config_in"], Path(s["root"]), s["gpus"], links=s.get("links") or {},
                                       drive=self.DRIVE and not s.get("flow"))
            if plan.blockers:
                raise _Fatal("The run's files changed since it was sent: " + "; ".join(
                    f"{b['reason']}: {b['path']}" for b in plan.blockers[:3]))
            uids = drive_uids(plan)
            if not set(uids) <= set(s.get("drive_uids") or []):  # (a dataset was saved to Google Drive again meanwhile)
                self._mut(s["id"], lambda x: x.update(drive_uids=sorted({*uids, *(x.get("drive_uids") or [])})))
            self._plans[s["id"]] = plan
        return plan

    def _final_config(self, s: dict) -> dict:
        """The config the instance runs: the plan applied with the files' places there, datasets repointed."""
        config = rulz_plan.apply(self._plan(s), s["choices"])
        for name, new in (s.get("renames") or {}).items():
            config = rulz_fleet.repoint_dataset(config, name, new)
        return config

    # ---------------------------------------------------------------- the interface the UI uses

    def instances(self) -> list[dict]:
        """vast.ai's instances joined with the Fleet's last look (section 10)."""
        rows, snaps, st = self._rows(), self.fleet.snapshots(), self.fleet.read()
        by_instance: dict[int, list[str]] = {}
        for s in self._peek():
            if s["instance"] is not None and s["state"] in LIVE:
                by_instance.setdefault(s["instance"], []).append(s["id"])
        out = []
        for iid, row in sorted(rows.items()):
            snap = snaps.get(str(iid)) or {}
            status = row["status"]
            if status == "running" and row["is_rulz"]:
                selectable, reason = True, ""
            elif status == "running":
                selectable, reason = False, "it is not set up for RulZ AI Trainer"
            elif status in ("stopped", "exited"):
                selectable, reason = True, f"stopped: starting it bills ${row['dph_total']:.3f}/hour"
            else:
                selectable, reason = False, f"it is {status or 'not available'}"
            if selectable and self._past_limit(iid):
                selectable, reason = False, "its hour limit is used up: it only runs to save files"
            job = (snap.get("job") or {}).get("job") if snap.get("job_running") else None
            waiting = len((snap.get("queue") or {}).get("waiting") or []) + len(
                [e for e in st["queue"]["waiting"] if str(e.get("instance")) == str(iid)])
            out.append({"id": iid, "gpu_name": row["gpu_name"], "num_gpus": row["num_gpus"],
                        "gpu_ram_mb": row["gpu_ram_mb"], "per_hour": row["per_hour"], "dph_total": row["dph_total"],
                        "storage_per_hour": row["storage_per_hour"], "status": status, "label": row["label"],
                        "ours": row.get("ours", False), "is_rulz": row["is_rulz"], "selectable": selectable,
                        "reason": reason, "free_gb": snap.get("disk_free_gb"),
                        "version": (snap.get("trainer") or {}).get("version"), "job": job, "waiting": waiting,
                        "ignore_masks": snap.get("ignore_masks"),  # does its Trainer know them? None: not looked at
                        "sends": by_instance.get(iid, [])})
        return out

    def create(self, job: str, config: dict, root, *, instance=None, start: bool = False, rent: dict | None = None,
               choices: dict | None = None, after: str = "stop", idle_minutes: int = 60,
               update: bool = False, shown=None, press: str | None = None, links: dict | None = None,
               flow: dict | None = None) -> dict:
        """Save a send and begin it. With `rent` the instance is rented here (after the send was saved), with
        start=True a stopped instance is started here: both only from a click (`shown`: the price per hour the dialog
        showed for that start; refused when the fresh price is more than 0.5% above it). Raises SendError / MarketError (kind
        "pending": the send exists and waits for the rent's intent). `press`: the caller's id of the click, kept on the
        send (and in its view) so a caller that lost the answer finds exactly this send; `links`: the model-link sources
        the caller's confirm showed (rulz_plan.check_links' answer), used instead of asking Civitai / Hugging Face again,
        so a link that moved since cannot be sent. `flow` is rent_and_send()'s alone."""
        if bool(instance) == bool(rent):
            raise SendError("Say where to send it: one instance, or an offer to rent (not both).")
        if job_name_problem(job):
            raise SendError(f"Not a job name ({job_name_problem(job)}): {job!r}")
        if after not in (FLOW_AFTER.values() if flow else AFTERS):
            raise SendError("After the run: leave running, stop or destroy.")
        if after == "destroy" and instance and not any(r["id"] == self.ids.parse(instance) and not r.get("destroyed")
                                                       for r in self.market.rentals()):
            raise SendError("Destroy is offered only for an instance this app rented.")
        if not isinstance(config, dict) or not config:
            raise SendError("The run has no settings.")
        idle = int(min(1440, max(10, idle_minutes)))
        choices = {str(k): dict(v) for k, v in (choices or {}).items()}
        config = dict(copy.deepcopy(config), job_name=job)
        for loc, _key, link, _eff in rulz_plan.config_links(config):  # a pasted token= never goes into the send
            kept = strip_link_token(link)
            if kept != link:
                rulz_plan.set_at(config, loc, kept)
        row, gpus, per_hour, hours = None, 1, None, ""
        if instance:
            row = next((r for r in self._rows(fresh=True).values() if r["id"] == self.ids.parse(instance)), None)
            if row is None:
                raise SendError(f"Instance {instance} is not on your vast.ai account.")
            if row["status"] == "running" and not row["is_rulz"]:
                raise SendError(f"Instance {instance} is not set up for RulZ AI Trainer.")
            if row["status"] in ("stopped", "exited") and not start:
                raise SendError(f"Instance {instance} is stopped: starting it bills ${row['dph_total']:.3f}/hour, "
                                "so it has to be started first.")
            if row["status"] not in ("running", "stopped", "exited"):
                raise SendError(f"Instance {instance} is {row['status'] or 'not available'}.")
            if start and shown is not None and row["status"] in ("stopped", "exited")                     and row["dph_total"] > float(shown) * rulz_market.PRICE_RISE_REFUSE:
                raise SendError(f"The price rose from ${float(shown):.3f} to ${row['dph_total']:.3f} per hour, so "
                                "nothing was started. Look at the new price and try again.")
            gpus, per_hour = row["num_gpus"], row["dph_total"]
            hours = self._of_a_workflow(row)
        else:
            offer = rent.get("offer")
            gpus = int(getattr(offer, "num_gpus", None) or (offer or {}).get("num_gpus") or 1) if offer else 1
        plan = self.preview(config, root, gpus, links=links, **({"drive": False} if flow else {}))
        if plan.blockers:
            raise SendError("It cannot be sent: " + "; ".join(f"{b['reason']}: {b['path'] or b['key']}"
                                                              for b in plan.blockers[:4]))
        if instance and not update:  # ignored areas and a Trainer that does not know them: said before anything bills
            painted = ignoremask.painted_datasets(plan.datasets, config.get("reg_dir"))
            if painted:
                snap = self._look(instance, fresh=True) if row["status"] == "running" else \
                    self.fleet.snapshots().get(str(instance)) or {}
                if snap.get("ignore_masks") is False:
                    raise SendError(ignoremask.refusal(painted))
        for entry in plan.files:
            if entry.get("kind") == "link":  # the instance downloads it from its signed address (no choice)
                continue
            choice = choice_for(entry, choices)
            if choice is None or choice.get("how") not in ("upload", "bucket", "standard"):
                raise SendError(f"Choose how to send {Path(entry['path']).name}.")
            if choice["how"] == "standard" and not entry.get("standard"):
                raise SendError(f"{Path(entry['path']).name} has no standard file: upload it.")
            if choice["how"] in ("upload", "bucket") and not rulz_plan.remote_ok(
                    f"models/sent/{'0' * 12}/{rulz_files.clean_name(Path(entry['path']).name)}"):
                raise SendError(f"{Path(entry['path']).name} has a name the instance would not accept: rename it.")
            if choice["how"] == "bucket":
                try:
                    self.files.check_bucket_id(choice.get("bucket") or "")
                except rulz_files.FilesError as e:
                    raise SendError(str(e)) from None
            choices.setdefault(entry["path"], choice)
        queue = self.fleet.read()["queue"]
        queued = {e["job"].casefold() for e in queue["waiting"] + queue["active"]}
        sid, now = uuid.uuid4().hex[:10], self.now()
        steps = {k: {"state": "waiting", "text": "", "frac": None, "started": None, "ended": None} for k in STEP_KEYS}
        first = "rent" if rent else "boot"
        if not rent:
            steps["rent"].update(state="skipped", text="an existing instance")
        if not update:
            steps["update"].update(state="skipped")
        steps[first].update(state="going", started=now)
        caches = [{"name": d["name"], "source": {k: d["source"][k] for k in ("store", "repo_type", "repo_id", "path")
                                                 if k in d["source"]},
                   "protected": bool(d.get("protected"))}
                  for d in plan.datasets if d.get("kind") == "hf_zip" and d.get("save_cache")]
        if not caches:
            for k in OPTIONAL_STEPS:
                steps.pop(k)
        send = {"id": sid, "job": job, "created": now, "instance": self.ids.parse(instance) if instance else None,
                "label": "",
                "after": after, "idle_minutes": idle, "update": bool(update), "state": "going", "step": first,
                "steps": steps, "error": None, "warnings": {}, "per_hour": per_hour, "rented": bool(rent),
                "started": bool(instance and start), "run": None, "entry": None, "queued": None, "root": str(root),
                "config_in": config, "choices": choices, "gpus": gpus, "sent": {}, "renames": {}, "fails": 0,
                "countdown_at": None, "action": None, "result": "", "joined": None, "queue_idle": 0.0,
                "queue_tick": None, "renting_since": now if rent else None, "watch": {}, "failed_step": None,
                "started_event": False, "tree": None, "after_at": None, "links": dict(plan.links),
                "press": press if isinstance(press, str) and press else None,
                "timer": self._rental_timer(instance) if instance else None}
        if flow:
            send["flow"] = {k: v for k, v in flow.items() if k != "on_asked"}
        if hours:
            send["warnings"]["hours"] = hours
        if caches:  # the datasets whose cache is saved after the run (their sources are asked again then)
            send["caches"] = caches
        if drive_uids(plan):
            send["drive_uids"] = drive_uids(plan)
        used = bool(flow) and self.market.key_used(flow["key"])
        with self._edit() as data:  # the taken-name check and the save are one step: two dialogs cannot both pass
            live = [x for x in data["sends"] if x["state"] in LIVE]
            # a send of this name that has not queued its run yet (it rents, boots, uploads): refused, as ever. That
            # is the same click made twice, or a second try while the first still waits, and a second send could
            # rent a second instance
            if any(x["job"].casefold() == job.casefold() and not x.get("queued") for x in live):
                raise SendError(self.NAME_TAKEN.format(job=job))
            taken = queued | {x["job"].casefold() for x in live}
            if flow and (used or
                         any((x.get("flow") or {}).get("key") == flow["key"] for x in data["sends"])):
                raise SendError("This start key was used before: a rent is never sent a second time.")
            if job.casefold() in taken:
                # a run of this name waits in the Fleet queue or is running from an earlier send: not refused since
                # 4.140.0 ("... is already being sent or queued"). The send takes the next free name (the trainer's
                # own numbering), here where two sends cannot both take one, and says so on its card
                from rulztrainer import runplan

                was, job = job, next(c for c in runplan.numbered(job) if c.casefold() not in taken)
                send["job"], send["config_in"] = job, dict(config, job_name=job)
                send["renamed_from"] = was
                send["warnings"]["renamed"] = clean(f"This run is named {job}: a run called {was} is already queued "
                                                    f"or running.")
            data["sends"].append(send)  # saved before anything bills
        if instance and start:
            self.clear_stop(instance)  # a stop asked for earlier must not stop this start again
            for x in self._all():
                if x["instance"] == self.ids.parse(instance) and (x.get("flow") or {}).get("released"):
                    self._release_reserved(x)
        off_added = False
        if instance and after == "leave" and self._timer_there(send):  # "nothing stops this machine by itself"
            off_added = not any(x["instance"] == self.ids.parse(instance) for x in self._offs())
            self._add_off(send)
        if instance and start:
            try:
                self.market.start(self.ids.parse(instance))
            except Exception as e:  # noqa: BLE001
                if isinstance(e, MarketError) and e.definite:
                    if off_added:  # (one that another send asked for stays)
                        self._drop_off(self.ids.parse(instance), sid)
                    self._drop(sid)
                    raise
                # no clear answer: the start may have been made, so the send stays and boot's deadline stops it
                self._mut(sid, lambda s: s.update(state="waiting"))
                self._warn(sid, "start", "vast.ai gave no clear answer to the start request: the app waits to see "
                                         "whether the instance runs.")
                return self.get(sid)
            self._mut(sid, lambda s: s["steps"]["boot"].update(text="vast.ai is starting it"))
        if rent:
            within = {}  # (a send made by hand asks exactly as before)
            if flow:
                within = {"limits": flow["limits"], "on_asked": lambda record: self._asked(sid, record, flow)}
            else:  # (a workflow's rent that was given up is called off before the request: _asked)
                self._asking.add(sid)
            try:
                rental = self._ask_rent(rent, job, sid, None if after == "leave" else rulz_boot.wait_minutes(idle), within)
            except Exception as e:  # noqa: BLE001
                if isinstance(e, MarketError) and e.definite:
                    self._not_rented(sid, flow)
                    raise
                label = ((getattr(e, "data", None) or {}).get("label") or "") if isinstance(e, MarketError) else ""
                now = self.now()

                def unsettled(s):
                    if s["state"] == "failed":  # given up meanwhile by another program: see _adopt_rental
                        s["steps"]["rent"].update(state="going", ended=None)
                    s.update(label=label or s["label"], state="waiting", error=None, failed_step=None,
                             renting_since=None if label else now)
                self._mut(sid, unsettled)
                self._note(sid, f"{self.CLOUD} gave no clear answer: the app is checking your account for the rent",
                           waiting=True)
                if isinstance(e, MarketError):
                    raise
                raise MarketError("The rent request got no clear answer, so it may have been made. The app is "
                                  f"checking your {self.CLOUD} instances for it.", "pending", False) from None
            finally:  # (by now the rental, an intent or a new renting_since says how it went)
                self._asking.discard(sid)
            self._adopt_rental(sid, rental)
        return self.get(sid)

    def _ask_rent(self, rent: dict, job: str, sid: str, boot_minutes: int | None, within: dict) -> dict:
        return self.market.rent(rent.get("offer"), rent.get("filters"), rent.get("template"), rent.get("disk"),
                                f"send {job}", rent.get("bid"), sid, boot_minutes=boot_minutes, **within)

    def _drop(self, sid: str) -> None:
        with self._edit() as data:
            data["sends"] = [s for s in data["sends"] if s["id"] != sid]

    def _adopt_rental(self, sid: str, rental: dict) -> None:
        def change(s):
            if s["state"] == "failed" and s["step"] == "rent" and s["instance"] is None and not s.get("flow"):
                # given up while another program was still renting (or this PC slept): the machine is there and bills,
                # so the send goes on with it. A workflow's send has an ending of its own for this (_flow_look)
                s["state"], s["error"], s["failed_step"] = "going", None, None
                s["steps"]["rent"].update(state="going", ended=None)
            s["instance"] = self.ids.parse(rental["id"])
            s["label"], s["renting_since"] = rental.get("label") or "", None
            s["per_hour"] = rental.get("real_price") or rental.get("price")
            if rental.get("price_over") and rental.get("note"):
                s["warnings"]["price"] = clean(rental["note"])
            s["timer"] = self._timer_record(rental, s["created"])
            text = rulz_boot.record_text(s["timer"]) if s["timer"] and s["after"] != "leave" else ""
            if text:
                s["warnings"]["boot_timer"] = clean(text)
        s = self._mut(sid, change)
        if s is not None and s["after"] == "leave" and self._timer_there(s):  # changed while the rent was unsettled
            self._add_off(s)

    def sends(self, active: bool = False) -> list[dict]:
        """Every send, newest first (active: only those under way: going, waiting, running, interrupted)."""
        items = sorted(self._peek(), key=lambda s: s["created"], reverse=True)
        return [self._view(s) for s in items if not active or s["state"] in LIVE]

    def get(self, sid: str) -> dict:
        s = next((x for x in self._peek() if x["id"] == sid), None)  # (_view builds a new dict from it)
        if s is None:
            raise SendError(f"No send {sid!r}.")
        return self._view(s)

    def _view(self, s: dict) -> dict:
        now = self.now()
        steps = [{"key": k, "label": LABELS[k], **{f: s["steps"][k].get(f) for f in
                                                  ("state", "text", "frac", "started", "ended")}} for k in STEP_KEYS
                 if k in s["steps"]]
        return {"id": s["id"], "job": s["job"], "created": s["created"], "instance": s["instance"],
                "label": s["label"], "after": s["after"], "idle_minutes": s["idle_minutes"], "state": s["state"],
                "step": s["step"], "steps": steps, "error": s["error"], "warnings": list(s["warnings"].values()),
                "per_hour": s["per_hour"], "rented": bool(s["rented"]), "started": bool(s.get("started")),
                "run": s["run"], "entry": s["entry"],
                "countdown": None if not s.get("countdown_at") else max(0, round(s["countdown_at"] - now)),
                "action": s.get("action"), "result": s.get("result") or "", "press": s.get("press"),
                **({"late": s["late"]} if s.get("late") else {}),
                **({"flow": self._flow_view(s)} if s.get("flow") else {})}

    def cancel(self, sid: str, instance_action: str = "keep") -> dict:
        """End a send that has not queued its run (its files stay). instance_action "stop": also stop the instance when
        this app rented or started it. After the run is queued only the Fleet's Stop does it."""
        s = self._raw(sid)
        if s is None:
            raise SendError(f"No send {sid!r}.")
        if s["state"] in FINAL:
            raise SendError("That send has already ended.")
        if s["queued"]:
            raise SendError("The run is already queued: stop it from the Fleet (Stop).")
        if instance_action not in ("keep", "stop"):
            raise SendError("Keep the instance running, or stop it.")
        if s.get("flow") and instance_action == "keep":
            raise SendError(OF_WORKFLOW)
        if s["step"] == "rent" and s["instance"] is None and (
                s.get("renting_since") or any(i.get("send") == sid for i in self.market.intents())):
            raise SendError(f"{self.CLOUD} has not answered the rent yet; the app is checking. Try again when that is "
                            "settled.")
        with self._guard:
            self._cancel.setdefault(sid, threading.Event()).set()

        late = []

        def change(x):
            if x["queued"]:  # queued while this click was under way
                late.append(True)
                return
            x["state"], x["error"], x["countdown_at"] = "cancelled", "Cancelled.", None
            x["keep_ok"] = instance_action == "keep"
            if x.get("flow") and x["instance"] is not None:
                x["flow"]["end"] = self._new_end("stop", "cancel")
            row = x["steps"].get(x["step"])
            if row is not None and row["state"] == "going":
                row.update(state="failed", ended=self.now(), text="Cancelled.")
        s = self._mut(sid, change)
        if late:
            with self._guard:
                self._cancel.pop(sid, None)
            raise SendError("The run is already queued: stop it from the Fleet (Stop).")
        self._unqueue(sid)  # an entry that went in between the decision to queue and its save
        if s.get("flow"):
            if s["instance"] is not None:
                self._mut(sid, lambda x: x.update(result="Cancelled; its machine is being ended."))
            return self.get(sid)
        self._release_reserved(s)
        if s["instance"] is None:
            return self.get(sid)
        stopped = False
        if instance_action == "stop" and (s.get("rented") or s.get("started")) and not any(
                o["instance"] == s["instance"] and o["state"] not in FINAL for o in self._peek()):
            stopped = self._request_stop(s["instance"], [sid], after_run=False) != "failed"
        if not stopped and (instance_action == "keep" or not (s.get("rented") or s.get("started"))):
            self._disarm(s)  # (a stop that was asked for and did not get through leaves the machine's own guards on)
        self._mut(sid, lambda x: x.update(result="Cancelled; the instance was stopped." if stopped else
                                          "Cancelled; the instance keeps running."))
        return self.get(sid)

    def _cancelled(self, sid: str) -> bool:
        """The cancel flag of a send: a worker looks at it between pieces."""
        with self._guard:
            flag = self._cancel.get(sid)
        return bool(flag and flag.is_set())

    def retry(self, sid: str) -> dict:
        """Start a failed send again from the step that failed. Renting is never retried, and neither is a start (it
        bills, so only the Start button does it). A run that is queued or going is never queued a second time."""
        s = self._raw(sid)
        if s is None:
            raise SendError(f"No send {sid!r}.")
        if s["state"] != "failed":
            raise SendError("Only a send that failed can be tried again.")
        if s.get("flow"):
            raise SendError("A workflow's send is not tried again here: resume the workflow.")
        step = s.get("failed_step") or s["step"]
        if step == "rent" or s["instance"] is None:
            raise SendError("Renting is not tried again: rent another instance.")
        row = self._rows(fresh=True).get(s["instance"])
        if row is None and self._rows_ok:
            raise SendError(f"Instance {s['instance']} is no longer on your vast.ai account.")
        if row is not None and not self._up(row) and not self._rests(row):
            raise SendError(f"Instance {s['instance']} is not running yet (vast.ai says: {row['status']}). Wait until it "
                            "runs, then press Retry.")
        if self._rests(row):
            raise SendError(f"Instance {s['instance']} is stopped. Start it from the Rent GPUs tab (it bills "
                            f"${row['dph_total']:.3f}/hour while it runs), then press Retry.")
        if self._past_limit(s["instance"]):
            raise SendError(rulz_fleet.PAST_LIMIT.format(s["instance"]))
        rec = self._run_of(s)
        in_queue = any(e["id"] == sid for e in self.fleet.read()["queue"]["waiting"] + self.fleet.read()["queue"]["active"])
        if step in ("queue", "run") and rec is None:
            step = "queue"
        elif rec is not None and step in ("queue", "run"):
            step = "run"
        fresh_queue = rec is None and not in_queue
        failed_at = (s["steps"].get(s.get("failed_step") or s["step"]) or {}).get("ended") or 0

        def change(x):
            now = self.now()
            x["state"], x["error"], x["step"], x["fails"], x["countdown_at"] = "going", None, step, 0, None
            for k in STEP_KEYS[STEP_KEYS.index(step):]:
                if k in x["steps"] and x["steps"][k]["state"] != "skipped":
                    x["steps"][k].update(state="waiting", ended=None, text="", frac=None)
            x["steps"][step].update(state="going", started=now)
            x["queue_idle"], x["queue_tick"], x["failed_step"] = 0.0, None, None
            x["warnings"].pop("interrupted", None)
            # the machine may have been started again since: what was known of its guards is from before
            x.pop("stop_asked", None)
            if x["after"] != "leave":
                x["watch"] = {}
            if x.get("timer"):
                started = x["timer"].get("from") or 0  # (by clear_stop: the Start button)
                self._timer_anew(x["timer"], started if started > failed_at else now)
            if fresh_queue and STEP_KEYS.index(step) <= STEP_KEYS.index("queue"):
                x["queued"] = x["queueing"] = None  # nothing of it is queued or running: it queues once more
                x["entry"] = None
        self._mut(sid, change)
        with self._edit() as data:  # a stop that did not get through is asked for again: not under this try
            data["stops"] = [x for x in data["stops"] if x["instance"] != s["instance"] or not x.get("failed")]
            for x in data["stops"]:  # (the run of this try is wanted: newer than the stop, under the same id)
                if x["instance"] == s["instance"]:
                    x["queued"] = [e for e in x.get("queued") or () if e != sid]
        with self._guard:
            self._cancel.pop(sid, None)
        return self.get(sid)

    def keep(self, sid: str) -> dict:
        """Keep running: the after-run action becomes "leave running" and the watchdog on the instance is switched off."""
        self.set_after(sid, "leave")
        return self.get(sid)

    def set_after(self, sid: str, after: str) -> dict:
        s = self._raw(sid)
        if s is None:
            raise SendError(f"No send {sid!r}.")
        if s.get("flow"):
            raise SendError(OF_WORKFLOW)
        if after not in AFTERS:
            raise SendError("After the run: leave running, stop or destroy.")
        if after == "destroy" and not s.get("rented"):
            raise SendError("Destroy is offered only for an instance this app rented.")
        def change(x):
            x["after"], x["countdown_at"], x["action"] = after, None, None
            if after == "leave":
                x["watch"]["need_disarm"] = bool(x["watch"].get("armed"))
                x["warnings"].pop("boot_timer", None)
            elif x.get("timer"):
                x["timer"]["phase"] = ""  # an `off` that is there has to go: the next look tells the machine
        self._mut(sid, change)
        if after == "leave":
            self._disarm(self._raw(sid))
        elif s["instance"] is not None:
            self._drop_off(s["instance"])
        return self.get(sid)

    def dismiss(self, sid: str) -> None:
        """Remove an ended send from the list."""
        s = self._raw(sid)
        if s is None:
            return
        if s["state"] not in FINAL:
            raise SendError("That send has not ended yet.")
        if s.get("flow") and (not self._flow_over(s) or (s["flow"]["end"] or {}).get("state") == "going"):
            raise SendError("Its machine has not been deleted yet: the workflow still needs this record.")
        self._release_reserved(s)
        self._drop(sid)
        self._plans.pop(sid, None)

    def clear_stop(self, instance_id: int) -> None:
        """An instance is being started on purpose (a send's start, or the Start button): a stop that was asked for
        earlier, and one waiting for a look, no longer apply."""
        flows = [x for x in self._peek() if x["instance"] == self.ids.parse(instance_id) and x.get("flow")]
        # the list may show it running by now, so the start on record counts too: there is none for one that ran already
        free = bool(flows) and (self._rests(self._rows().get(self.ids.parse(instance_id))) or (
            self.market.started_at(self.ids.parse(instance_id)) or 0) >= self.now() - START_FRESH)
        with self._edit() as data:
            data["stops"] = [x for x in data["stops"] if x["instance"] != self.ids.parse(instance_id)]
            data["pending_stops"] = [x for x in data["pending_stops"] if x["instance"] != self.ids.parse(instance_id)]
            for x in data["sends"]:
                if x["instance"] == self.ids.parse(instance_id):
                    end = (x.get("flow") or {}).get("end") or {}
                    stopping = end.get("state") == "going" and end["stopping"]
                    if x.get("flow") and x["state"] in FINAL and (free or stopping):
                        x["flow"]["released"] = True  # started by hand after a stop: no longer the workflow's
                        end.pop("gone", None)
                        if stopping:
                            end.update(state="failed" if end["error"] else "done")
                    x.pop("stop_asked", None)
                    if x.get("timer"):
                        self._timer_anew(x["timer"], self.now())

    def _stale_stop(self, stop: dict, row: dict | None) -> bool:
        """A stop asked for before the instance was started again: for a newer send, from the Start button, or with a
        run or a queue entry there that is newer than the stop. What was there already when Stop was pressed is what
        the stop is for, so it says nothing, and neither does a machine that waited for its GPU (outbid) and started by
        itself before vast.ai took the stop (`waited`; `taken`: when it took one that had failed)."""
        iid = stop["instance"]
        if any(x["instance"] == iid and x["state"] in LIVE and x["created"] > stop["requested"] for x in self._peek()):
            return True
        if row is not None and not self._waited(stop, row) and \
                (row.get("started") or 0) > (stop.get("taken") or stop["requested"]) + 5:
            return True
        queued = stop.get("queued") or ()  # (the queue sends on to a machine that did not stop: no sign of a new start)
        if any((e.get("added") or 0) > stop["requested"] and e["id"] not in queued
               for e in entries_on(self.fleet.read(), iid)):
            return True
        return any(r.get("state") == "running" and (r.get("started") or r.get("first_seen") or 0) > stop["requested"]
                   and r.get("entry") not in queued for r in self.fleet.runs(instance=iid))

    def _waited(self, stop: dict, row: dict | None) -> bool:
        return bool(stop.get("failed") and (stop.get("waited") or self._waits(row)))

    def follow_stop(self, instance_id: int) -> None:
        """Follow a stop somebody else sent (a click on Stop) until vast.ai no longer reports the instance running; a
        still-running instance after ten minutes is a loud alert (amendment 6)."""
        iid, now, queue = self.ids.parse(instance_id), self.now(), self.fleet.read()["queue"]
        queued = [e["id"] for e in queue["waiting"] + queue["active"]]
        with self._edit() as data:
            self._mark_stop(data, iid)
            # (a send on its way there queues its run under its own id, maybe only after this)
            queued += [x["id"] for x in data["sends"] if x["instance"] == iid and x["state"] in LIVE]
            new = {"requested": now, "next": now + STOP_EVERY, "alerted": False, "queued": queued}
            known = next((x for x in data["stops"] if x["instance"] == iid), None)
            if known is None:
                data["stops"].append({"instance": iid, "after_run": False, "sends": [], **new})
            else:  # clicked again: what came between the two clicks is meant too
                known.update(new, failed=False, sent_at=now, waited=False, taken=now, unclear=False)

    # ---------------------------------------------------------------- tick

    def tick(self) -> None:
        """Move every send one step on. Never rents or starts; never blocks for long: uploads, the update, the dry run
        and the checks before a destroy are a worker's, and every ssh call here is a short agent command with its own
        timeout."""
        if not self._ticking.acquire(blocking=False):
            return
        try:
            try:
                saved = self._shared()  # (nothing on its way and nothing to follow: vast.ai is not asked)
                if any(saved[k] for k in ("stops", "pending_stops", "timer_offs")) or any(
                        s["state"] not in FINAL for s in saved["sends"]):
                    self._rows()
                sends = self._live()
            except SendError as e:  # sends.json cannot be read or locked: nothing is done this round
                self.errors.append(clean(e))
                return
            for s in sends:
                if s["state"] in FINAL:
                    continue
                try:
                    self._advance_send(s)
                except _Fatal as e:
                    self._fail(s["id"], str(e))
                except Exception as e:  # noqa: BLE001  (one send's bug must not stop the others)
                    self.errors.append(f"{s['id']}: {e!r}")
                    try:
                        self._warn(s["id"], "internal", f"Internal error: {type(e).__name__}")
                    except SendError:
                        pass
            for part in (self._after_runs, self._endings, self._pending_stops, self._pending_offs, self._follow_stops,
                         self._packs):
                try:
                    part()
                except Exception as e:  # noqa: BLE001
                    self.errors.append(f"{part.__name__}: {e!r}")
        finally:
            self._ticking.release()

    def _advance_send(self, s: dict) -> None:
        if s.get("flow"):
            if s["flow"]["end"]:  # from here on _endings() moves it
                return
            if s["instance"] is not None and not s["flow"]["price_ok"] and self._price_look(s):
                return
        if s["state"] == "interrupted" or s["step"] in ("reach", "setup", "update", "files", "datasets", "check",
                                                         "queue", "run"):
            if self._guard_instance(s):
                return
            s = self._raw(s["id"]) or s
        step = s["step"]
        if step in WORK_STEPS:
            if step != "update" and s["steps"]["reach"]["state"] == "done":
                self._ensure_reserved(s)
            if s.get("flow") and not s["flow"]["sent"]:  # from here on the machine may hold something of the user's
                self._mut(s["id"], lambda x: x["flow"].update(sent=True))
            self._watch(s)
            if s["id"] not in self._running and not self._cancelled(s["id"]):
                self._running.add(s["id"])
                if self.executor(s["instance"], ("send", s["id"]), lambda sid=s["id"]: self._work(sid)) is False:
                    self._running.discard(s["id"])  # not taken (the lane still had its mark): next tick again
            return
        ending = bool(s.get("flow")) and s["flow"]["then"] != "hold"  # (its own ending looks after the last step)
        if step in ("download", "cache", "after") and not (ending and step == "after") and self._late_guard(s):
            return
        handler = getattr(self, "_do_" + step, None)
        if handler is not None:
            handler(s)

    # ---- instance guard: gone and interrupted

    def _late_guard(self, s: dict) -> bool:
        """The download, cache and after steps: an instance that stopped (the watchdog, by hand, outbid) or is gone ends
        them;
        one that is running but out of reach for 30 minutes is an alert, and is stopped (never destroyed) when the run
        is over and the choice is stop or destroy. True when the send is over."""
        sid, iid, now = s["id"], s["instance"], self.now()
        row = self._row(iid)
        gone = row is None and self._confirmed_gone(iid)
        # one that waits to start again bills later: only a send that leaves it as it is may end now
        waits = self._waits(row)
        if gone or self._rests(row) or (waits and s["after"] in ("leave", "hold")):
            text = "the instance is gone" if gone else "the instance stopped before the last download; the files " \
                                                       "are on its disk"
            if waits:
                text += "; it may start again by itself and bill"
            self._mut(sid, lambda x: x.update(result=(x["result"] + " " + text.capitalize() + ".").strip()))
            if s["step"] == "download":
                self._advance(sid, "download", text)
            self._cache_halt.add(sid)
            self._advance(sid, "cache", "not saved: " + text)  # (nothing unless the send is at that step now)
            self._mut(sid, lambda x: x.update(countdown_at=None, action=None))
            if s.get("flow") and s["flow"]["then"] != "hold":
                return True
            self._advance(sid, "after", "the instance is gone" if gone else
                          "it waits to start again" if waits else "already stopped")
            self._release_reserved(s)
            return True
        snap = self._look(iid)
        if snap.get("ok"):
            if s.get("unreach_since"):
                self._mut(sid, lambda x: x.update(unreach_since=None))
            return False
        since = s.get("unreach_since") or now
        if not s.get("unreach_since"):
            self._mut(sid, lambda x: x.update(unreach_since=since))
        # a run in the Fleet queue, or another send on its way there, goes on once the machine is back: not stopped under it
        queued = waits and (any(e["id"] != sid for e in entries_on(self.fleet.read(), iid)) or any(
            x["instance"] == iid and x["id"] != sid and x["state"] not in FINAL
            and x["step"] not in ("download", "cache", "after") for x in self._peek()))
        if waits and not s.get("unreach_waits"):
            self._mut(sid, lambda x: x.update(unreach_waits=True))
        elif s.get("unreach_waits") and row is not None and self._up(row):  # back: it gets its time to answer
            self._mut(sid, lambda x: x.update(unreach_waits=False, unreach_since=now, unreach_alerted=False,
                                              unreach_queued=False))
            return False
        if now - since >= 1800 and (not s.get("unreach_alerted") or (s.get("unreach_queued") and not queued)):
            text = f"Instance {iid} is {'waiting to start' if waits else 'running'} but has not answered for 30 minutes."
            rec = self._run_of(s)
            stopping = s["after"] in ("stop", "destroy") and rec is not None and rec.get("state") in (
                "done", "error", "ended") and not queued and not self._held(iid, but=sid)
            if stopping:
                text += " The run is over, so it is being stopped (not destroyed)."
            self._mut(sid, lambda x: x.update(unreach_alerted=True, unreach_queued=queued))
            self._warn(sid, "unreachable", text)
            self._event("send_alert", send=sid, instance=iid, error=text)
            if stopping and s.get("flow"):
                self._fail(sid, text)
            elif stopping:
                self._request_stop(iid, [sid], after_run=False)
        return False

    def _guard_instance(self, s: dict) -> bool:
        """The instance left vast.ai, or stopped under a send that had reached it. True when the send is not to go on
        this tick."""
        iid = s["instance"]
        row = self._row(iid)
        if row is None:
            if self._confirmed_gone(iid):
                self._fail(s["id"], "The instance is no longer on your vast.ai account.", stop=False)
                return True
            return False
        running = self._up(row)
        # (one already seen at rest before the wait was over was stopped by somebody: more time does not change that)
        itself = "" if running or s["state"] == "interrupted" else self._stopped_itself(s, row)
        if itself:
            self._fail(s["id"], itself, stop=False)
            return True
        ends = (s.get("flow") or {}).get("ends_at")
        if not running and ends and self.now() >= ends - 60:
            self._fail(s["id"], "The machine reached its hour limit and stopped itself.", stop=False)
            return True
        if running and self._past_limit(iid):  # (it stops itself, and what is on it can be fetched until then)
            self._fail(s["id"], "The machine has used up its hour limit, so the run cannot go on there. It stops itself; "
                                f"after a new start it runs for {rulz_boot.CAP_WINDOW} minutes, to save its files.",
                       stop=False)
            self._unqueue(s["id"])
            return True
        if s["state"] == "interrupted":
            if not running:
                return True
            snap = self._look(iid, fresh=True)
            if not snap.get("ok"):
                return True
            if snap.get("job_running"):  # a run kept going: the send picks it up again
                self._warn(s["id"], "interrupted", None)
                self._mut(s["id"], lambda x: x.update(state="going"))
                return False
            self._mut(s["id"], lambda x: x.update(after=x["after"] if x.get("flow") else
                                                  "stop" if x["after"] != "leave" else "leave"))
            self._fail(s["id"], "The instance was interrupted (a lost bid or a host reboot) and is back with no run "
                                "going. Continue it from the saved state with Retry on the instance's own page.")
            return True
        if rulz_market.at_rest(row) is None:
            return False  # (vast.ai says nothing about it: looked at again, like one that a list left out)
        if not running and not self._stopping(iid):
            self._warn(s["id"], "interrupted", "The instance was interrupted (a lost bid or a host reboot): the app "
                                               "keeps watching and goes on when it is back.")
            self._mut(s["id"], lambda x: x.update(state="interrupted"))
            return True
        return False

    def _stopping(self, iid) -> bool:
        with self._locked():
            return any(x["instance"] == self.ids.parse(iid) for x in self._shared()["stops"])

    # ---- the watchdog (contract section 6, amendment 1)

    def _watch(self, s: dict, touch: bool = True) -> None:
        """Arm the instance's watchdog when the choice is stop or destroy (first contact, again when a look finds it
        gone), touch its alive file while the send is before the run, switch it off for "leave running"."""
        iid, watch = s["instance"], s["watch"]
        if s["steps"]["reach"]["state"] != "done" or self.now() - (watch.get("at") or 0) < LOOK_EVERY:
            return
        self._mut(s["id"], lambda x: x["watch"].update(at=self.now()))
        snap = self._look(iid)
        block = (snap.get("watchdog") if snap.get("ok") else None) or {}
        if s["after"] == "leave":
            if watch.get("armed") or watch.get("need_disarm"):
                self._disarm(s)
            return
        if self._timer_look(s, snap):
            watch = dict(watch, armed=False)  # an `off` nobody wants any more: arming takes it away
        if snap.get("ok") and snap.get("autostop", {}).get("armed"):
            self._warn(s["id"], "autostop", "AutoStop is armed on the instance and may stop it before the last "
                                            "download.")
        if watch.get("armed") and snap.get("ok") and block and not block.get("armed") and not block.get("fired"):
            watch = dict(watch, armed=False)  # the look says it is gone: arm again
        if not watch.get("armed") or watch.get("minutes") != s["idle_minutes"]:
            self._arm(s)
            return
        if not touch:
            return
        try:
            self.fleet.remote_for(self._fleet_inst(iid)).agent("watchdog", "alive")
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError, ValueError):
            pass

    def _arm(self, s: dict) -> None:
        try:
            done = self.fleet.remote_for(self._fleet_inst(s["instance"])).agent(
                "watchdog", "arm", "--idle-minutes", str(s["idle_minutes"]))
            reply = json.loads(done.stdout or b"{}")
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError, ValueError):
            return  # not there yet (the install folder may not exist): tried again at the next look
        if done.returncode != 0 or not isinstance(reply, dict):
            return
        can = reply.get("can_stop") is not False
        self._mut(s["id"], lambda x: x["watch"].update(armed=True, minutes=s["idle_minutes"], can_stop=can,
                                                       need_disarm=False))
        if not can:
            self._warn(s["id"], "can_stop", CANNOT_STOP)
        else:
            self._warn(s["id"], "can_stop", None)
            self._warn(s["id"], "boot_timer", None)  # the watchdog guards now, whatever became of the boot timer
            self._still_wanted(s["id"])

    def _disarm(self, s: dict | None) -> None:
        """Nothing on the machine is to stop it any more: the watchdog off, and the boot timer (the agent's disarm
        writes its `off` too). What does not get through now is tried again at each look (_pending_offs), also after the
        send ended."""
        if not s or s.get("instance") is None or s.get("flow") or self._held(s["instance"]):
            return
        armed = bool(s["watch"].get("armed"))
        if armed or self._timer_there(s):  # kept before the machine is asked: this app may be closed while ssh tries
            self._mut(s["id"], lambda x: x["watch"].update(need_disarm=True))
            self._add_off(s)
        if any(x["instance"] == s["instance"] and x["id"] != s["id"] and x["state"] in LIVE and x["after"] != "leave"
               for x in self._peek()):  # another send still needs the guards: this one's turn comes when that is over
            return
        if self._switch_off(s["instance"], self._timer_there(s), armed):
            self._mut(s["id"], lambda x: x["watch"].update(armed=False, need_disarm=False))
            self._drop_off(s["instance"])
            return
        self._mut(s["id"], lambda x: x["watch"].update(need_disarm=True))

    # ---- the boot timer in the machine's own start command (contract section 14)

    @staticmethod
    def _timer_record(rental: dict | None, since: float) -> dict | None:
        """A send's `timer` from its instance's rental record: {"minutes", "state", "why"} of the record, "from" (the
        start of the machine or this PC's last contact, whichever is later, as far as this PC knows), "contact" (the last
        contact since that start), "seen" (the machine itself answered), "phase" (what it said last), "stopping" (when it
        said that it was about to stop, at the last contact or just before it)."""
        timer = (rental or {}).get("boot_timer")
        if not isinstance(timer, dict):
            return None
        return {"minutes": timer.get("minutes"), "state": timer.get("state"), "why": timer.get("why") or "",
                "from": since, "contact": None, "seen": False, "phase": "", "stopping": False}

    def _rental_timer(self, iid) -> dict | None:
        try:
            rental = next((r for r in self.market.rentals() if r["id"] == self.ids.parse(iid)
                           and not r.get("destroyed")), None)
        except MarketError:  # the file cannot be read just now: there may be one, the first contact says so
            rental = {"boot_timer": {"minutes": None, "state": "unknown"}}
        return self._timer_record(rental, self.now())

    @staticmethod
    def _timer_anew(timer: dict, since: float) -> None:
        """The machine is started again: what it said before says nothing about this start."""
        timer.update({"from": since, "contact": None, "phase": "", "stopping": False})

    @staticmethod
    def _timer_there(s: dict) -> bool:
        """Whether the send's machine has, or may have, a boot timer."""
        timer = s.get("timer")
        return bool(timer) and (bool(timer.get("seen")) or timer.get("state") != "uncovered")

    def _mark_stop(self, data: dict, iid: int) -> None:
        """A stop of ours, kept on the sends: the entry in `stops` goes as soon as vast.ai shows the machine at rest, and
        it must not read as a machine that stopped itself then."""
        for x in data["sends"]:
            if x["instance"] == iid and x["state"] not in FINAL:
                x["stop_asked"] = self.now()

    def _timer_line(self, iid, line: str) -> tuple[bool, dict | None]:
        """One of rulz_boot's shell lines, which need no install there: (ssh answered, what the timer answered)."""
        try:
            done = self.fleet.remote_for(self._fleet_inst(iid)).run(line, in_folder=False, timeout=30)
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError):
            return False, None
        return done.returncode == 0, rulz_boot.parse_answer(done.stdout) if done.returncode == 0 else None

    def _timer_look(self, s: dict, snap: dict) -> bool:
        """At each look while the choice is stop or destroy: the snapshot told the timer about this PC and carries its
        state; while no install answers one (or one from before the boot timer does), the shell line does, unless the
        machine itself said a short time ago that the watchdog guards. True: an `off` is there that has to go."""
        if snap.get("ok") and "boot_timer" in snap:
            state = rulz_boot.timer_state(snap["boot_timer"])
            self._timer_said(s["id"], state)
            return bool(state and state["off"])
        timer = s.get("timer") or {}
        guarded = timer.get("phase") == "standby" and self.now() - (timer.get("contact") or 0) < STANDBY_HOLDS
        if self._timer_there(s) and not guarded:
            answered, state = self._timer_line(s["instance"], rulz_boot.CONTACT_LINE)
            if answered:
                self._timer_said(s["id"], state)
                self._still_wanted(s["id"])
        return False

    def _still_wanted(self, sid: str) -> None:
        """After something that switches the machine's guards on: a Keep running (or a cancel that keeps the machine)
        clicked while that was under way wins, so they are switched off again."""
        s = self._raw(sid)
        if s is not None and (s["after"] == "leave" or (s["state"] == "cancelled" and s.get("keep_ok"))):
            self._add_off(s)

    def _timer_said(self, sid: str, state: dict | None) -> None:
        """What the machine said about its timer at a contact (None: it has none): kept on the send, and its warning
        says what is true now."""
        def change(x):
            timer, text = x.get("timer"), ""
            if state is None:
                if not timer:
                    return
                timer["phase"], timer["stopping"] = "", False
                text = rulz_boot.NO_TIMER_TEXT if timer.get("state") != "uncovered" else x["warnings"].get("boot_timer")
            else:
                if not timer:  # a timer this PC has no record of
                    timer = x["timer"] = {"minutes": state["minutes"], "state": "found", "why": ""}
                now, said = self.now(), timer.get("stopping")
                timer.update({"from": now, "contact": now, "seen": True, "phase": state["phase"],
                              "stopping": now if state["phase"] == "stopping" else
                              said if said and now - said < STOPPING_HOLDS else False})
                text = "" if state["alive"] else rulz_boot.NO_TIMER_TEXT
                if x.get("flow"):
                    x["flow"].update(self._hours(state, now))
                if state["stop_failed"]:
                    x["warnings"]["can_stop"] = CANNOT_STOP
                elif x["watch"].get("can_stop") is not False:  # (that one is the watchdog's own answer)
                    x["warnings"].pop("can_stop", None)
            if text and not x["watch"].get("armed"):
                x["warnings"]["boot_timer"] = clean(text)
            else:
                x["warnings"].pop("boot_timer", None)
        s = self._mut(sid, change)
        if s is not None and state is not None:
            self.market.boot_timer_switched(s["instance"], state["off"])
            hours = {} if s.get("flow") else self._hours(state, self.now())
            for x in self._peek() if hours else ():  # (its hour limit is kept with the workflow's send)
                if x["instance"] == s["instance"] and x.get("flow"):
                    self._mut(x["id"], lambda y: y["flow"].update(hours))

    @staticmethod
    def _hours(state: dict | None, seen: float) -> dict:
        """What a machine said at `seen` about its hour limit, as the fields of a workflow's send ({}: nothing).
        `spent`: the limit is used up, and stays so."""
        ends = rulz_boot.cap_ends_at(state, seen) if state and state["alive"] else None
        return {} if ends is None else {"ends_at": ends, "ends_seen": seen, "left": None,
                                        **({"spent": True} if rulz_boot.cap_reached(state) else {})}

    def past_limit(self, iid) -> bool:
        """A workflow rented this machine and its hour limit is used up: after a start it runs for half an hour, to save
        its files, and then stops itself. For one at rest the time it had left when it stopped tells."""
        flows = [x["flow"] for x in self._peek() if x["instance"] == iid and x.get("flow")]
        return self._past_limit(iid) or any(f.get("left") is not None and f["left"] <= CAP_PER_START for f in flows)

    def _past_limit(self, iid) -> bool:
        """Whether this machine's own hour limit is used up, as far as this app knows: nothing new goes there. (The
        machine itself refuses it too.)"""
        return any(x["instance"] == iid and (x.get("flow") or {}).get("spent") for x in self._peek()) or \
            rulz_fleet.past_limit(self.fleet.snapshots().get(str(iid))) or \
            rulz_fleet.past_limit((self._looks.get(str(iid)) or (0, None))[1])

    def _stopped_itself(self, s: dict, row: dict) -> str:
        """The failure text when the machine's own timer stopped it before the watchdog ever guarded it, else "" (then an
        instance at rest is what it always was: interrupted, or late). vast.ai does not say who stopped an instance, so
        everything has to fit: a timer that was there and in charge, a stop on request that is none of ours, before
        any run was queued, and no contact for as long as the timer waits (or the timer said it was about to stop)."""
        timer, iid = s.get("timer") or {}, s["instance"]
        if not (s.get("rented") or s.get("started")) or s.get("queued") or s.get("stop_asked") or self._stopping(iid):
            return ""
        if not (timer.get("seen") or timer.get("state") in ("set", "unknown")):
            return ""
        if s["watch"].get("armed") or timer.get("phase") in ("standby", "off"):
            return ""
        if row["billing"] or row["status"] not in rulz_market.STOPPED_STATUSES or not self._rests(row) or \
                row.get("intended_status") != "stopped":
            return ""
        minutes = int(timer.get("minutes") or rulz_boot.wait_minutes(s["idle_minutes"]))
        if not timer.get("stopping") and self.now() - (timer.get("from") or s["created"]) < (minutes - 1) * 60:
            return ""
        if s.get("flow"):
            return "The machine stopped itself: this PC did not connect in time. Nothing ran on it."
        return rulz_boot.stopped_itself_text(minutes, contacted=bool(timer.get("contact")))

    def _switch_off(self, iid, timer: bool, armed: bool) -> bool:
        """Watchdog and boot timer off on the machine; False when that did not get through. The shell line writes the
        timer's `off` besides the agent: without an install there the agent cannot run (enough then, unless a watchdog
        was armed), and an install from before the boot timer does not know it."""
        try:
            code = self.fleet.remote_for(self._fleet_inst(iid)).agent("watchdog", "disarm").returncode
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError, ValueError):
            return False
        if not timer or code in (remote.SSH_FAILED, remote.TIMED_OUT):
            return code == 0
        _, state = self._timer_line(iid, rulz_boot.OFF_LINE)
        done = bool(state and state["done"])
        if done:
            self.market.boot_timer_switched(iid, True)
        return done and (code == 0 or not armed)

    def _add_off(self, s: dict) -> None:
        """Remember that this machine is to be left running, apart from the send: that may end and be dismissed first."""
        if s.get("flow") or self._held(s["instance"]):
            return  # a workflow's guards are not another send's to switch off
        now = self.now()
        with self._edit() as data:
            known = [x for x in data["timer_offs"] if x["instance"] == s["instance"]]
            data["timer_offs"] = [x for x in data["timer_offs"] if x["instance"] != s["instance"]]
            data["timer_offs"].append({
                "instance": s["instance"], "send": s["id"], "next": now,
                "since": known[0]["since"] if known and known[0]["send"] == s["id"] else now,  # (when it was chosen)
                "timer": self._timer_there(s) or any(x["timer"] for x in known),
                "armed": bool(s["watch"].get("armed")) or any(x["armed"] for x in known)})

    def _offs(self) -> list[dict]:
        with self._locked():
            return copy.deepcopy(self._shared()["timer_offs"])

    def _drop_off(self, iid, send: str | None = None) -> None:
        """`send`: only when that send asked for it last."""
        with self._edit() as data:
            data["timer_offs"] = [x for x in data["timer_offs"] if x["instance"] != self.ids.parse(iid)
                                  or (send is not None and x["send"] != send)]

    def _pending_offs(self) -> None:
        """The machines to be left running that could not be told yet: told as soon as they answer, also after a stop and
        start (an `off` that got through outlasts those too). Over when the instance is gone, or when it is to stop after
        all (the choice changed back, or a later send)."""
        now = self.now()
        for p in self._offs():
            if now < p["next"]:
                continue
            iid = p["instance"]
            wants = [x for x in self._peek() if x["instance"] == iid and x["state"] in LIVE and x["after"] != "leave"]
            if any(x["id"] == p["send"] or x["created"] > p["since"] for x in wants):
                self._drop_off(iid)
                continue
            row = self._row(iid)
            if row is None:
                if self._confirmed_gone(iid):
                    self._drop_off(iid)
                continue
            if row["status"] != "running" or wants:
                continue  # an earlier send still uses its guards; this one's turn comes when that is over
            if self._switch_off(iid, p["timer"], p["armed"]):
                self._drop_off(iid)
                self._mut(p["send"], lambda x: x["watch"].update(armed=False, need_disarm=False))
                continue
            with self._edit() as data:
                for x in data["timer_offs"]:
                    if x["instance"] == iid:
                        x["next"] = now + LOOK_EVERY

    # ---- rent, boot, reach, setup

    def _do_rent(self, s: dict) -> None:
        sid = s["id"]
        if s["instance"] is not None:
            self._advance(sid, "rent", "rented")
            return
        # its reads before the request can take longer than the grace (a slow vast.ai). Looked at before the two reads
        # here, and the intent before the rentals: a rent that is settled in between would be in neither
        renting = sid in self._asking or self._renting(s)
        intent = next((i for i in self.market.intents() if i.get("send") == sid), None)
        rental = next((r for r in self.market.rentals() if r.get("send") == sid), None)
        if rental is not None:
            self._adopt_rental(sid, rental)
            self._advance(sid, "rent", "rented")
            return
        if intent is not None:
            self._mut(sid, lambda x: x.update(label=intent["label"]))
            text = intent.get("message") or "checking your vast.ai account for the rent"
            self._note(sid, text, waiting=True)
            return
        if renting:
            return
        self._fail(sid, "The rent request was not settled: no instance of it was found. Nothing was rented that this "
                        "app knows of.", stop=False, step="rent")

    def _do_boot(self, s: dict) -> None:
        sid, row = s["id"], self._rows().get(s["instance"])
        if row is not None and row["status"] == "running":
            self._mut(sid, lambda x: x.update(per_hour=row["per_hour"] or x["per_hour"]))
            self._advance(sid, "boot", "vast.ai says it is running")
            return
        itself = self._stopped_itself(s, row) if row else ""
        if itself:  # (before the deadline: this PC may have been off since the rent)
            self._fail(sid, itself, stop=False, step="boot")
            return
        text = f"vast.ai says: {row['status']}" if row else "waiting for vast.ai to list it"
        if self._late(s, "boot"):
            self._fail(sid, "The instance did not start within 25 minutes.", step="boot",
                       late=self._rows_ok)  # (a list that cannot be read says nothing about the machine)
            return
        self._note(sid, text, waiting=True)

    def _late(self, s: dict, step: str) -> bool:
        started = s["steps"][step].get("started")
        return bool(started) and self.now() - started > self.DEADLINES[step]

    def _do_reach(self, s: dict) -> None:
        sid, iid = s["id"], s["instance"]
        error, state = "", None
        try:
            target = self.fleet.remote_for(self._fleet_inst(iid))
            # the first contact: it also tells the boot timer that this PC is here (a plain answer where there is none)
            done = target.run("true" if s["after"] == "leave" else rulz_boot.CONTACT_LINE, in_folder=False, timeout=30)
            if done.returncode != 0:
                error = (done.stderr or b"").decode("utf-8", "replace").strip() or "ssh did not answer"
            elif s["after"] != "leave":
                if s.get("flow") and not s["flow"]["answered"]:
                    self._mut(sid, lambda x: x["flow"].update(answered=True))
                state = rulz_boot.parse_answer(done.stdout)
                if s.get("flow"):  # its own hour limit has to run before anything is sent there
                    verdict, why = rulz_boot.cap_check(state, s["flow"]["limits"]["cap"])
                    if verdict == "bad" or (verdict == "wait" and self._late(s, "reach")):
                        self._fail(sid, why, step="reach")
                        return
                    if verdict == "wait":
                        self._note(sid, f"waiting for the machine's own hour limit: {why}", waiting=True)
                        return
                    self._mut(sid, lambda x: x["flow"].update(cap_ok=True))
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError) as e:
            error = str(e) or "ssh did not answer"
        if not error:
            self._join(s)
            if s["after"] != "leave":
                self._timer_said(sid, state)
                if state is not None:
                    self._still_wanted(sid)
            self._advance(sid, "reach", "ssh answers")
            return
        if self._late(s, "reach"):
            self._fail(sid, f"The instance could not be reached by ssh within 10 minutes ({clean(error)}).",
                       step="reach")
            return
        self._note(sid, f"waiting for ssh: {error}", waiting=True)

    def _ssh_answers(self, iid) -> bool:
        """ssh gets in now, whatever is installed there yet (a snapshot needs the Trainer's folder and its packages). No:
        this PC may have no network, which says nothing about the machine."""
        try:
            return self.fleet.remote_for(self._fleet_inst(iid)).run("true", in_folder=False, timeout=30).returncode == 0
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError):
            return False

    def _join(self, s: dict) -> None:
        """The rental joins the Fleet once vast says it runs and ssh answers (amendment 10). A rented instance is
        reserved for its send from now; an existing one only while it uploads and queues."""
        iid, now = str(s["instance"]), self.now()
        row = self._rows().get(s["instance"]) or {}
        with self.fleet.edit() as st:
            st["ignored"] = [x for x in st["ignored"] if x != iid]
            new = iid not in st["instances"]
            inst = st["instances"].setdefault(iid, {"id": self.ids.parse(iid), "enabled": True, "added": now})
            inst.update({k: v for k, v in (("gpu", row.get("gpu_name")), ("dph", row.get("dph_total")),
                                           ("status", "running"), ("label", s.get("label") or None)) if v is not None})
            inst.pop("gone", None)
            if s.get("rented"):
                inst["reserved"] = s["id"]
            if new:
                self.fleet.event(st, "instance_added", instance=self.ids.parse(iid),
                                 gpu=row.get("gpu_name"), send=s["id"])
        self._mut(s["id"], lambda x: x.update(joined=now))

    def _do_setup(self, s: dict) -> None:
        sid = s["id"]
        snap = self._look(s["instance"])
        if snap.get("ok") and snap.get("webui_running") and (snap.get("trainer") or {}).get("version"):
            self._advance(sid, "setup", "RulZ AI Trainer " + str(snap["trainer"]["version"]))
            return
        if self._late(s, "setup"):
            self._fail(sid, "RulZ AI Trainer was not ready on the instance within "
                            f"{self.DEADLINES['setup'] / 60:.0f} minutes.", step="setup",
                       late=bool(snap.get("ok")) or self._ssh_answers(s["instance"]))
            return
        self._watch(s)
        text = "waiting for RulZ AI Trainer to be installed and its WebUI to start"
        if not snap.get("ok") and snap.get("error"):
            text += f" ({clean(snap['error'])})"
        self._note(sid, text, waiting=True)

    # ---- the worker: update, files, datasets, check

    def _work(self, sid: str) -> None:
        """One worker per instance does the steps that take long: the update, the uploads, the dry run. Each is
        repeatable, so a worker that starts again after a restart (or a dropped connection) goes on from what is there."""
        try:
            while True:
                s = self._raw(sid)
                if s is None or s["state"] in FINAL or s["step"] not in WORK_STEPS or self._cancelled(sid):
                    return
                getattr(self, "_w_" + s["step"])(s)
        except _Wait:
            return
        except rulz_files.Cancelled:
            return
        except _Retry as e:
            self._retry(sid, str(e))
        except _Fatal as e:
            self._fail(sid, str(e))
        except rulz_files.FilesError as e:
            if e.kind in self.PASSING:
                self._retry(sid, str(e))
            else:
                self._fail(sid, rulz_files.scrub(str(e)))
        except rulz_drive.DriveError as e:
            if e.kind == "cancelled":  # by a cancel, or because this program ends: then the send goes on at its next start
                return
            if e.waits or e.kind == "ssh":
                self._retry(sid, e.message)
            else:
                self._fail(sid, clean(e.message))
        except (SystemExit, remote.Unreachable, OSError, subprocess.SubprocessError) as e:
            self._retry(sid, str(e) or type(e).__name__)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"{sid}: {e!r}")
            self._unexpected(sid, e)
        finally:
            self._running.discard(sid)

    def _unexpected(self, sid: str, e: Exception) -> None:
        self._fail(sid, f"Unexpected error: {type(e).__name__}")

    def _retry(self, sid: str, text: str) -> None:
        s = self._mut(sid, lambda x: x.update(fails=x["fails"] + 1))
        if s is None or s["state"] in FINAL:
            return
        if s["fails"] > RETRIES:
            self._fail(sid, f"It keeps failing: {clean(text)}")
            return
        self._note(sid, f"trying again after a failure: {clean(text)}", waiting=True)

    def _w_update(self, s: dict) -> None:
        sid, iid = s["id"], s["instance"]
        snap = self._look(iid, fresh=True)
        if not snap.get("ok"):
            raise _Retry(snap.get("error") or "the instance did not answer")
        if snap.get("job_running") or (snap.get("queue") or {}).get("waiting"):
            self._note(sid, "waiting for the instance to be idle before updating it", waiting=True)
            raise _Wait()
        if self.fleet._updating(self._fleet_inst(iid), snap) or self.fleet._rebooting(self._fleet_inst(iid)):
            # an update that was under way when this program last ran: its guard clears when a look sees it end
            self._note(sid, "waiting for an update that is going on there", waiting=True)
            raise _Wait()
        self._note(sid, "checking for a newer RulZ AI Trainer")
        try:
            plan = self.fleet.check_update(iid)
            if (plan.get("behind") or 0) > 0:
                self._note(sid, "updating RulZ AI Trainer and restarting its WebUI")
                self.fleet.update_trainer(iid)
        except Refused as e:
            raise _Fatal(f"The update failed: {e}") from None
        self._advance(sid, "update", "up to date")

    def _remote(self, s: dict):
        return self.fleet.remote_for(self._fleet_inst(s["instance"]))

    def _w_files(self, s: dict) -> None:
        sid = s["id"]
        plan = self._plan(s)
        painted = ignoremask.painted_datasets(plan.datasets, s["config_in"].get("reg_dir"))
        if painted:  # an instance create() could not look at, or one whose update brought nothing newer
            snap = self._look(s["instance"], fresh=True)
            if not snap.get("ok"):
                raise _Retry(snap.get("error") or "the instance did not answer")
            if snap.get("ignore_masks") is False:
                raise _Fatal(ignoremask.refusal(painted))
        todo = []
        for entry in plan.files:
            choice = choice_for(entry, s["choices"]) or {}
            if choice.get("how") in ("upload", "bucket", "link"):
                todo.append((entry, choice))
        total = sum(e["bytes"] for e, _ in todo) or 1
        self._check_disk(s, plan, [e for e, _ in todo if e["path"] not in s["sent"]])
        done = sum(e["bytes"] for e, _ in todo if e["path"] in s["sent"])
        cancel = lambda: self._cancelled(sid)  # noqa: E731
        for entry, choice in todo:
            path = entry["path"]
            if path in s["sent"]:
                continue
            name, size, base = Path(path).name, entry["bytes"], done
            if entry.get("kind") == "link":
                name, dest, remote_ = entry["name"], entry["dest"], self._remote(s)
                if not rulz_plan.remote_ok(dest):
                    raise _Fatal(f"{name} cannot be sent: its name is not one the instance accepts ({clean(dest)}).")

                place = "Google Drive" if in_drive(entry) else "the link"

                def linked(d, _t, base=base, size=size,
                           said=f"{name}: the instance is downloading it from {place}"):
                    self._progress(sid, said, (base + min(d, size)) / total)

                if in_drive(entry):
                    self._fetch_drive_lora(s, entry, remote_, linked, cancel)
                else:
                    self.files.fetch_from_link(remote_, entry["source"], dest, progress=linked, cancel=cancel,
                                               sleep=self.sleep)
                done += size

                def got(x, p=path, d=dest):
                    x["sent"][p] = d
                    x["choices"][p] = {"how": "link", "remote": d}
                s = self._mut(sid, got) or s
                continue

            def progress(d, _t, base=base, name=name, how=choice["how"], size=size):
                self._progress(sid, f"{name}: " + ("uploading" if how == "upload" else "to the bucket"),
                               (base + min(d, size) * (1.0 if how == "upload" else 0.5)) / total)

            target = self.files.target_for(path, home=self.home, cancel=cancel)
            dest, remote_ = target["dest"], self._remote(s)
            if not rulz_plan.remote_ok(dest):
                raise _Fatal(f"{name} cannot be sent: its name is not one the instance accepts ({clean(dest)}).")
            if choice["how"] == "upload":
                if target["kind"] == "folder":
                    self.files.upload_tree(remote_, path, progress=progress, cancel=cancel, sleep=self.sleep,
                                           home=self.home, target=target)
                else:
                    self.files.upload_file(remote_, path, dest, sha256=target["sha256"], progress=progress,
                                           cancel=cancel, sleep=self.sleep, home=self.home)
            else:
                bucket = choice.get("bucket") or ""
                up = self.files.upload_to_bucket(bucket, path, progress=progress, cancel=cancel, home=self.home,
                                                 target=target)

                def fetching(d, _t, base=base, name=name, size=size):
                    self._progress(sid, f"{name}: the instance is downloading it", (base + size * 0.5 + d / 2) / total)

                if target["kind"] == "folder":
                    self.files.fetch_tree_from_bucket(remote_, up, dest, progress=fetching, cancel=cancel,
                                                      sleep=self.sleep)
                else:
                    self.files.fetch_from_bucket(remote_, bucket, up["files"][0]["bucket_path"], dest,
                                                 target["size"], target["sha256"], progress=fetching, cancel=cancel,
                                                 sleep=self.sleep)
            done += size

            def sent(x, p=path, d=dest, c=choice):
                x["sent"][p] = d
                x["choices"][p] = {**c, "remote": d}
            s = self._mut(sid, sent) or s
        self._advance(sid, "files", f"{len(todo)} file(s) on the instance" if todo else "nothing to upload")

    def _fetch_drive_lora(self, s: dict, entry: dict, remote_, progress, cancel) -> None:
        """A LoRA of the user's Google Drive onto the instance, through a copy that is lent for it. The list, or a run's
        record of what it replaced since, must still name the very file that was checked when the send was made. When it
        is gone, or Google keeps refusing, and the same file is on this PC, it goes up from here, with a warning."""
        sid, src, name = s["id"], entry["source"], entry["name"]
        got = self.fleet.library.lora_entry(src["uid"], self.fleet.runs()) or self.fleet.replaced_file(src["sha256"])
        if got is None or (got["sha256"], got["size"]) != (src["sha256"], src["size"]):
            trouble = _Fatal(f"{name}: " + (self.fleet.library.problem() or drivelib.NOT_THERE))
            said = f"{name} is not in the list of Google Drive files any more"
        else:
            try:
                self.files.fetch_from_drive(remote_, self.fleet.drive, got, entry["dest"], progress=progress,
                                            cancel=cancel, sleep=self.sleep)
                return
            except rulz_files.FilesError as e:
                if e.kind not in KEPT_BACK:
                    raise
                trouble, said = e, f"Google Drive did not hand out {name}"
            except rulz_drive.DriveError as e:
                if e.kind != "gone":
                    raise
                trouble, said = e, f"{name} is no longer in Google Drive"
        here = self._lora_here(s, src, cancel)
        if here is None:
            raise trouble
        self._warn(sid, f"drive:{src['uid']}", f"{said}, so it is sent from this PC.")
        self.files.upload_file(remote_, str(here), entry["dest"], sha256=src["sha256"],
                               progress=lambda d, t: progress(d, t, said=f"{name}: uploading"), cancel=cancel,
                               sleep=self.sleep, home=self.home)

    def _lora_here(self, s: dict, src: dict, cancel) -> Path | None:
        """A LoRA of Google Drive on this PC, by its bytes: where its run's files were downloaded to (also when the run
        has saved another file of that name in Google Drive since), or in the output folder."""
        places, item = [], self.fleet.library.get(src["uid"]) or {}
        for run in self.fleet.runs():
            for path, kept in (run.get("drive_files") or {}).items():
                if isinstance(kept, dict) and src["name"] in (kept.get("name"), path.rpartition("/")[2]):
                    with suppress(rulz_drive.DriveError):
                        places.append(self.fleet.pull_folder(run).joinpath(*rulz_drive.path_parts(path)[1:]))
        job = item.get("job")
        if isinstance(job, str) and not job_name_problem(job):
            folders = [Path(s["root"]) / "output"]
            with suppress(OSError):  # (nothing was downloaded yet)
                folders += self.fleet.pulls.iterdir()
            places += [folder / job / src["name"] for folder in folders]
        for place in places:
            with suppress(OSError, ValueError):
                if place.is_file() and place.stat().st_size == src["size"] and self.files.target_for(
                        str(place), home=self.home, cancel=cancel)["sha256"] == src["sha256"]:
                    return place
        return None

    def _check_disk(self, s: dict, plan, files: list[dict]) -> None:
        """The free disk there against the bytes still to come, plus 10% (amendment 11)."""
        snap = self._look(s["instance"], fresh=True)
        if not snap.get("ok"):
            raise _Retry(snap.get("error") or "the instance did not answer")
        have, marks = set(snap.get("datasets") or []), snap.get("dataset_marks") or {}

        def there(d) -> bool:  # as _w_datasets decides it: one that changed goes beside the old, so it needs its room
            if d["name"] not in have or d.get("kind") == "files" or not Path(d["path"]).exists():
                return d["name"] in have
            digest = remote.dataset_digest(Path(d["path"]))
            return digest in (marks.get(d["name"]), marks.get(f"{d['name']}_{digest[:8]}"))
        need = sum(f["bytes"] for f in files) + sum(d["bytes"] for d in plan.datasets
                                                    if d.get("kind") != "hf_zip" and not there(d))
        for d in plan.datasets:  # a zip from Hugging Face: the zip and its unpacked copy are there at once
            if d.get("kind") == "hf_zip":
                mark = hf_mark(d)
                if mark not in (marks.get(d["name"]), marks.get(hf_versioned(d))):
                    need += 2 * d["bytes"]
        free = self._free_gb(s, snap)
        if free is not None and need * 1.1 > float(free) * 1e9:
            raise _Fatal(f"There is not enough disk on the instance: {need / 1e9:.1f} GB (plus 10%) have to go up and "
                         f"{float(free):.1f} GB are free. Rent a bigger disk.")

    def _free_gb(self, s: dict, snap: dict) -> float | None:
        return snap.get("disk_free_gb")

    def _w_datasets(self, s: dict) -> None:
        """Push each dataset the instance lacks, the Fleet's way (a mark with the folder's digest beside it; one that
        changed goes beside the old as <name>_<digest8>), after looking again at the instance's marks."""
        sid = s["id"]
        plan = self._plan(s)
        total = sum(d["bytes"] for d in plan.datasets) or 1
        done = 0
        for ds in plan.datasets:
            name, size = ds["name"], ds["bytes"]
            snap = self._look(s["instance"], fresh=True)  # a fresh snapshot for every decision about marks
            if not snap.get("ok"):
                raise _Retry(snap.get("error") or "the instance did not answer")
            have, marks = set(snap.get("datasets") or []), snap.get("dataset_marks") or {}
            if ds.get("kind") == "hf_zip":
                here = self._hf_zip(s, ds, have, marks, done, total)
                if here is None:
                    done += size
                    self._note(sid, f"{name}: on the instance", frac=done / total)
                    continue
                ds = here  # (Google did not hand out the zip: the folder goes up from this PC, as every other one)
            stage = None
            try:
                local = Path(ds["path"]) if ds.get("kind") != "files" else None
                if ds.get("kind") == "files":
                    stage = Path(tempfile.mkdtemp(prefix="rulz_send_"))
                    local = stage / name
                    local.mkdir()
                    for f in ds["files"]:
                        shutil.copy2(f["path"], local / f["name"])
                if not local.exists():
                    raise _Fatal(f"The dataset folder {local.name} is no longer here.")
                digest = remote.dataset_digest(local)
                final = name
                if name not in have or marks.get(name) == digest:  # (an earlier try may have gone beside it)
                    self._mut(sid, lambda x, a=name: x["renames"].pop(a, None))
                if name in have and marks.get(name) == digest:
                    done += size
                    continue
                if name in have:
                    final = f"{name}_{digest[:8]}"
                    self._mut(sid, lambda x, a=name, b=final: x["renames"].__setitem__(a, b))
                    if final in have and marks.get(final) == digest:
                        done += size
                        continue
                counted = [0]

                def progress(n, _files, base=done, size=size, name=name):
                    counted[0] += n
                    self._progress(sid, f"{name}: sending", (base + min(counted[0], size)) / total)

                self.fleet.send(self._remote(s), [(local, final)], "datasets", hidden=False, staged=True,
                                marks={final: digest}, progress=progress)
                done += size
            finally:
                if stage is not None:
                    shutil.rmtree(stage, ignore_errors=True)
            self._note(sid, f"{name}: on the instance", frac=done / total)
        self._advance(sid, "datasets", f"{len(plan.datasets)} dataset(s) on the instance")

    def _hf_zip(self, s: dict, ds: dict, have: set, marks: dict, base: int, total: int) -> dict | None:
        """A dataset from a Hugging Face or Google Drive zip: the instance downloads the zip itself (a signed address
        from this PC, or that of a copy that is lent for it, never the token) and unpacks it into datasets/<name> with
        the mark hfzip:<sha256>. The same mark there: nothing to do. That name there with other files:
        datasets/<name>_<sha8> (recorded in renames), so nothing is ever unpacked over a folder a run may be reading.
        The password is read from this PC's password file only now, for
        the unpack call's ssh stdin, and kept nowhere. Then, when a cache was saved for its source (contract section
        13), that cache is put back (_put_back_cache: a failure there is only a warning).
        Returns None; or, when Google Drive kept the zip back and the unchanged folder is on this PC, the dataset as
        that folder, to be sent like every other one. The send remembers it, so that a restart does not ask Google
        again, nor takes the folder that came there meanwhile for somebody else's."""
        sid, name = s["id"], ds["name"]
        folder = {"path": str(self._datasets_root(s) / name), "name": name, "kind": "folder", "bytes": ds["bytes"]}
        if name in (s.get("from_here") or []):
            return folder  # (_w_datasets says it when it is gone)
        try:
            final = self._hf_zip_folder(s, ds, have, marks, base, total)
        except rulz_files.FilesError as e:
            if not in_drive(ds) or e.kind not in KEPT_BACK or not self._folder_here(s, ds):
                raise

            def change(x):
                x["from_here"] = sorted({*(x.get("from_here") or []), name})
                x["warnings"][f"drive:{name}"] = clean(f"Google Drive did not hand out the zip of {name}, so its "
                                                       "folder is sent from this PC.")
            self._mut(sid, change)
            return folder
        if isinstance(ds["source"].get("cache"), dict):
            self._put_back_cache(s, ds, final)
        return None

    def _folder_here(self, s: dict, ds: dict) -> bool:
        """Whether the folder of a dataset whose zip is in Google Drive is on this PC and still what that zip holds: the
        zip of this send's plan, not one that was saved meanwhile."""
        return any(r["name"] == ds["name"] and r["here"] and r["uid"] == ds["source"].get("uid")
                   for r in rulz_plan.drive_zips(self._datasets_root(s)))

    def _fetch_zip(self, remote_, source: dict, dest: str, **ways) -> None:
        """The instance downloads a zip or a saved cache from where it is kept."""
        if in_drive(source):
            self.files.fetch_zip(remote_, source, dest, drive=self.fleet.drive, entry_of=self.fleet.library.entry,
                                 sleep=self.sleep, **ways)
        else:
            self.files.fetch_from_repo(remote_, source, dest, sleep=self.sleep, **ways)

    def _hf_zip_folder(self, s: dict, ds: dict, have: set, marks: dict, base: int, total: int) -> str:
        """_hf_zip's dataset part; returns the folder's name on the instance."""
        sid, name, src = s["id"], ds["name"], ds["source"]
        mark, final = hf_mark(ds), name
        if name not in have or marks.get(name) == mark:  # (an earlier try may have gone beside it)
            self._mut(sid, lambda x, a=name: x["renames"].pop(a, None))
        if name in have and marks.get(name) == mark:
            return final
        if name in have:
            final = hf_versioned(ds)
            self._mut(sid, lambda x, a=name, b=final: x["renames"].__setitem__(a, b))
            if final in have:
                if marks.get(final) == mark:
                    return final
                raise _Fatal(f"{name}: datasets/{final} on the instance holds other files; rename or remove it there.")
        size = max(1, int(src["size"]))
        cancel = lambda: self._cancelled(sid)  # noqa: E731
        remote_ = self._remote(s)
        dest = self.files.zip_dest(src)
        if not rulz_plan.remote_ok(dest):
            raise _Fatal(f"{name}: the zip's name is not one the instance accepts ({clean(dest)}).")
        place = "Google Drive" if in_drive(src) else "Hugging Face"

        def fetching(d, _t):
            self._progress(sid, f"{name}: the instance downloads the zip from {place}",
                           (base + min(d, size) * 0.5) / total)

        said = [""]  # the instance's note: an old ZipCrypto zip that Python decrypts says how slow that is

        def unpacking(d, t):
            text = f"{name}: {said[0]}" if said[0] else f"{name}: unpacking on the instance"
            self._progress(sid, text, (base + size * 0.5 + size * 0.5 * (min(d, t) / t if t else 0)) / total)

        def noted(text):
            said[0] = text
            self._note(sid, f"{name}: {text}" if text else f"{name}: unpacking on the instance")

        self._fetch_zip(remote_, src, dest, progress=fetching, cancel=cancel)
        password = zip_password(src, name, self._datasets_root(s))
        try:
            self.files.unzip_on_instance(remote_, dest, final, mark, password, progress=unpacking, cancel=cancel,
                                         sleep=self.sleep, note=noted)
        finally:
            password = None
        return final

    # ---- saved dataset caches (contract section 13)

    def _put_back_cache(self, s: dict, ds: dict, final: str) -> None:
        """The cache saved for an hf_zip dataset goes back into datasets/<final>/.rulz_cache: nothing when the folder's
        cache-state already names this pack; else the instance downloads the pack zip (_fetch_zip, pinned to its commit
        or its bytes), unpacks it into datasets/<final>.rulzcache with the mark hfzip:<pack sha256> and the DATASET's
        password (read only now), and cache-place (at most twice) moves it in. All of it within RESTORE_LIMIT. Any
        failure, and running out of time, is a warning: the run still goes and computes its cache. A cancel of the
        send goes through. A pack made in another folder (root_same false) is a warning too: only the caches keyed
        by name (face and body analysis, text features) are found there."""
        sid, name, src = s["id"], ds["name"], ds["source"]
        cache = src["cache"]
        key = f"cache_put:{name}"
        began = self.now()
        cancel = lambda: self._cancelled(sid) or self.now() - began > RESTORE_LIMIT  # noqa: E731
        try:
            remote_ = self._remote(s)
            mark = "hfzip:" + str(cache.get("sha256") or "").lower()
            if self.files.cache_mark(remote_, final, cancel=cancel, sleep=self.sleep) == mark:
                self._warn(sid, key, None)
                return
            self._note(sid, f"{name}: putting back the saved cache")
            pack_src = cache if in_drive(cache) else {
                "repo_type": src["repo_type"], "repo_id": src["repo_id"],
                **{k: cache.get(k) for k in ("path", "sha256", "size", "commit")}}
            dest = self.files.zip_dest(pack_src)
            if not rulz_plan.remote_ok(dest):
                raise rulz_files.FilesError("its name is not one the instance accepts", "local")
            pack = f"{final}.rulzcache"
            self._fetch_zip(remote_, pack_src, dest, cancel=cancel)
            password = zip_password(src, name, self._datasets_root(s))
            try:
                self.files.unzip_on_instance(remote_, dest, pack, mark, password, cancel=cancel, sleep=self.sleep)
            finally:
                password = None
            left = max(60.0, RESTORE_LIMIT - (self.now() - began))
            placed = self.files.place_cache(remote_, final, pack, cancel=cancel, sleep=self.sleep, timeout=left)
            self._warn(sid, key, None)
            placed = placed if isinstance(placed, dict) else {}
            if placed.get("root_same") is False:
                self._warn(sid, f"cache_root:{name}", f"{name}: the saved cache was made in another folder, so only "
                                                      "face and body analysis and text features are reused.")
            matched = placed.get("matched")
            self._note(sid, f"{name}: the saved cache is back" + (
                f" ({matched} pictures matched)" if isinstance(matched, int) else ""))
        except rulz_files.Cancelled:
            if self._cancelled(sid):
                raise
            self._warn(sid, key, f"Putting back the saved cache of {name} took longer than "
                                 f"{int(RESTORE_LIMIT // 60)} minutes, so it was left: the run computes it again.")
        except (Exception, SystemExit) as e:  # noqa: BLE001  (optional: the run computes its cache instead)
            why = rulz_files.scrub(getattr(e, "message", None) or str(e) or type(e).__name__)
            self._warn(sid, key, f"The saved cache of {name} could not be put back ({why}): the run computes it again.")

    def _datasets_root(self, s: dict) -> Path:
        """The WebUI's datasets folder of a send (where its zip sources are kept: rulz_plan's default)."""
        return Path(s["root"]).resolve() / "datasets"

    def _cache_note(self, sid: str, text: str, frac=None) -> None:
        """A note on the cache step only while the send is at it (a worker that outlived its step writes nothing)."""
        now = time.monotonic()
        if frac is not None and frac < 1.0 and now - self._noted.get(sid, -1e9) < 2.0:
            return
        self._noted[sid] = now

        def change(s):
            if s["state"] in FINAL or s["step"] != "cache":
                return
            row = s["steps"]["cache"]
            row["text"] = clean(text)
            if frac is not None:
                row["frac"] = round(max(0.0, min(1.0, frac)), 4)
        self._mut(sid, change)

    def _cache_skip(self, s: dict) -> str:
        """Why the cache step saves nothing for this send ("" when it goes on): the run did not get past its caching,
        or the run keeps its cache outside the dataset folders."""
        if not reached_training(self._run_of(s)):
            return "not saved: the run did not reach training"
        if own_cache_dir(s.get("config_in") or {}):
            self._warn(s["id"], "cache", "The dataset caches were not saved: the run sets its own cache folder "
                                         "(cache_dir), so they are not in the dataset folders.")
            return "not saved: the run sets its own cache folder"
        return ""

    def _do_cache(self, s: dict) -> None:
        """Save the dataset caches (the worker _w_cache). The after-run action waits for this step (it acts only on
        sends at "after"), but never longer than CACHE_LIMIT from the step's start, across restarts: then the step
        ends with a warning and the worker is told to stop."""
        sid = s["id"]
        started = s["steps"]["cache"].get("started") or self.now()
        if self.now() - started > CACHE_LIMIT:
            self._cache_halt.add(sid)
            self._packs_at = min(self._packs_at, self.now() + 60.0)  # (a pack may be in Google Drive all the same)
            self._warn(sid, "cache", f"Saving the dataset caches took longer than {int(CACHE_LIMIT // 60)} minutes, so "
                                     "it was left: the next run computes what is missing.")
            self._advance(sid, "cache", "not saved: it took too long")
            return
        if sid in self._caching:
            return
        skip = self._cache_skip(s)
        if skip:
            self._advance(sid, "cache", skip)
            return
        self._cache_halt.discard(sid)
        self._caching.add(sid)
        if self.executor(s["instance"], ("cache", sid), lambda: self._w_cache(sid)) is False:
            self._caching.discard(sid)  # not taken (the lane still had its mark): next tick again

    def _w_cache(self, sid: str) -> None:
        """The worker of the cache step: each dataset of the send that saves its cache, in turn (one already done
        before a restart is not done again). Never fails the send: what goes wrong is a warning and the step ends."""
        uploads = []
        try:
            s = self._raw(sid)
            if s is None or s["state"] in FINAL or s["step"] != "cache":
                return
            items = [i for i in s.get("caches") or [] if isinstance(i, dict) and i.get("name")]
            for n, item in enumerate(items):
                name = item["name"]
                if self._cache_over(sid):
                    return
                if not (s.get("cache_saved") or {}).get(name):
                    result, upload = self._save_cache(s, item, n, len(items))
                    self._mut(sid, lambda x, a=name, b=result: x.setdefault("cache_saved", {}).__setitem__(a, b))
                    if upload is not None:
                        uploads.append(upload)
            s = self._raw(sid) or s
            if not self._cache_over(sid):
                self._advance(sid, "cache", cache_text(s) or "nothing to save")
        except rulz_files.Cancelled:
            return
        except Exception as e:  # noqa: BLE001  (a bug: the send goes on to its after-run action all the same)
            self.errors.append(f"{sid}: {e!r}")
            self._warn(sid, "cache", f"The dataset caches were not saved: internal error {type(e).__name__}.")
            self._advance(sid, "cache", "not saved")
        finally:
            self._caching.discard(sid)
            for upload in uploads:  # the instance is not needed for these: they go up while "after" goes on
                self.uploader(upload)

    def _cache_result(self, sid: str, name: str, result: str) -> None:
        """An upload's end: its word in the send's cache_saved and the cache step's text (the send may have ended)."""
        def change(x):
            x.setdefault("cache_saved", {})[name] = result
            row = x["steps"].get("cache")
            if row is not None and row.get("state") != "waiting":
                row["text"] = clean(cache_text(x))
        self._mut(sid, change)

    def _cache_over(self, sid: str) -> bool:
        return sid in self._cache_halt or self._cancelled(sid)

    def _cache_source(self, s: dict, item: dict) -> tuple[dict | None, str]:
        """The dataset's source as it is now ((source, "") or (None, why not)): still saving its cache, and still the
        same zip the send unpacked (a name pointed at another zip since is not saved over)."""
        try:
            if in_drive(item):
                from rulztrainer import drivezip as zips
            else:
                from rulztrainer import hfzip as zips
            src = next((x for x in zips.list_sources(self._datasets_root(s), digests=False)
                        if x["name"] == item["name"]), None)
        except Exception as e:  # noqa: BLE001
            return None, f"its source could not be read ({type(e).__name__})"
        if src is None:
            return None, "its source is no longer in the list"
        if not src.get("save_cache"):
            return None, "save cache was turned off"
        if any(src.get(k) != item["source"].get(k) for k in ("repo_type", "repo_id", "path")):
            return None, "its source points at another zip now"
        return src, ""

    def _save_cache(self, s: dict, item: dict, n: int, count: int):
        """One dataset: the instance packs its .rulz_cache (with the zip's password, read only now) and the pack comes
        to a folder below the state folder's UPLOADS, checked. Returns (the step's word on it, the upload job or None):
        the job (run by `uploader` once the step is over) uploads it to the source's repository, records it in the
        source and deletes the folder. Not saved, with the reason: the dataset sits in a renamed folder there (its cache
        would not match later), nothing new was computed since the saved pack was placed (cache-state: the same mark
        and the same listing), a password-protected zip whose password is no longer here (never uploaded
        unencrypted). A dropped connection is tried again CACHE_TRIES times in all; anything else is a warning.
        The pack of a dataset whose zip is in Google Drive never comes here: _cache_to_drive."""
        sid, name = s["id"], item["name"]
        folder = (s.get("renames") or {}).get(name, name)
        key = f"cache:{name}"
        if folder != name:
            return (f"not saved: on the instance it is in another folder ({folder}), whose cache would not match "
                    "later", None)
        src, why = self._cache_source(s, item)
        if src is None:
            return f"not saved: {why}", None
        over = lambda: self._cache_over(sid)  # noqa: E731
        share = 1.0 / max(1, count)

        def part(lo, hi, text):
            def progress(d, t):
                self._cache_note(sid, text, (n + lo + (hi - lo) * (min(d, t) / t if t else 0)) * share)
            return progress

        saved = src.get("cache") if isinstance(src.get("cache"), dict) else None
        if saved and saved.get("sha256"):
            try:
                state = self.files.cache_state(self._remote(s), folder, cancel=over, sleep=self.sleep)
            except rulz_files.Cancelled:
                raise
            except (Exception, SystemExit):  # noqa: BLE001  (not known: it is packed)
                state = {}
            if (state.get("mark") == "hfzip:" + str(saved["sha256"]).lower() and state.get("listing")
                    and state.get("listing") == state.get("placed_listing")):
                return "cache unchanged: nothing to save", None
        password = zip_password(src, name, self._datasets_root(s))
        try:
            if not password and (item.get("protected") or src.get("has_password") or src.get("encrypted")):
                self._warn(sid, key, f"The dataset cache of {name} was not saved: the zip's password is no longer on "
                                     "this PC, and a password-protected dataset's cache is never uploaded unencrypted.")
                return "not saved: no password", None
            tries = 0
            while True:
                stage = None
                try:
                    self._cache_note(sid, f"{name}: packing the cache on the instance", n * share)
                    remote_ = self._remote(s)
                    if in_drive(src):
                        return self._cache_to_drive(s, name, src, password, remote_, over, part), None
                    state = self.files.pack_on_instance(remote_, folder, password, cancel=over, sleep=self.sleep,
                                                        progress=part(0.0, 0.5, f"{name}: packing the cache on the "
                                                                                "instance"))
                    stage = self.home / UPLOADS / f"{sid}-{n}"
                    shutil.rmtree(stage, ignore_errors=True)
                    stage.mkdir(parents=True)
                    local = self.files.pull_pack(remote_, state["path"], stage, size=state["bytes"],
                                                 sha256=state["sha256"], cancel=over,
                                                 progress=part(0.5, 1.0, f"{name}: copying the cache to this PC"))
                    upload = self._upload_job(s, name, src, local, stage)
                    stage = None  # the upload job owns it now
                    return "uploading to Hugging Face", upload
                except rulz_files.Cancelled:
                    raise
                except rulz_files.FilesError as e:
                    if e.kind == "empty":
                        return "nothing to save (no cache on the instance)", None
                    why = rulz_files.scrub(e.message)
                    again = e.kind == "ssh"
                except rulz_drive.DriveError as e:
                    if e.kind == "cancelled":
                        raise rulz_files.Cancelled() from None
                    why, again = clean(e.message), e.waits or e.kind == "ssh"
                except (Refused, ValueError) as e:  # (LibraryError is a ValueError)
                    why, again = clean(e), False
                except (SystemExit, remote.Unreachable, OSError, subprocess.SubprocessError) as e:
                    why, again = clean(str(e) or type(e).__name__), True
                finally:
                    if stage is not None:
                        shutil.rmtree(stage, ignore_errors=True)
                tries += 1
                if again and tries < CACHE_TRIES and not over():
                    self._cache_note(sid, f"{name}: trying again after a failure: {why}")
                    continue
                if over():
                    raise rulz_files.Cancelled()
                self._warn(sid, key, f"The dataset cache of {name} was not saved: {why}")
                return "not saved", None
        finally:
            password = None

    # ---- a pack that the rental uploads to Google Drive (docs/drive-to-rentals-contract.md, section 7)
    #
    # The library's item of a pack is the one record of its upload, written before the address leaves this PC:
    # "uploading" while Google does not have it whole, and "unrecorded" until its dataset names it. So a restart at any
    # point, and the hour of the step running out, leave something that _settle_packs can finish.

    def _cache_to_drive(self, s: dict, name: str, src: dict, password: str | None, remote_, over, part) -> str:
        """The instance packs the cache of a dataset and uploads the pack straight to Google Drive; the word on it once
        Google has said that it is there whole and the dataset's record names it. An upload of this very step from
        before a restart is asked about first and gone on with: packing again would break it."""
        from rulztrainer import drivezip, hfzip

        self.fleet._need_drive()
        sid, root, library, drive = s["id"], self._datasets_root(s), self.fleet.library, self.fleet.drive
        key, pack = f"cache:{name}", rulz_drive.CachePack(name)
        state = began = None
        for uid, item in library.items("cache").items():
            if item.get("send") != sid or item.get("dataset") != name or not item.get("unrecorded"):
                continue
            word = self._settle_pack(uid, item)
            if word is not None:
                return word
            there = remote_.agent_json("cache-pack-state", "--name", name)
            if isinstance(there, dict) and there.get("state") == "done":
                there = rulz_files._pack_done(there)
                if there["sha256"] == item["sha256"]:
                    state, began = there, item
                    continue
            library.drop(uid)  # (Google does not have it and the instance no longer has that pack)
        if state is None:
            state = self.files.pack_on_instance(remote_, name, password, cancel=over, sleep=self.sleep, progress=part(
                0.0, 0.5, f"{name}: packing the cache on the instance"))
        size, uid = state["bytes"], drivelib.uid_of(state["sha256"])
        left = None if began else drive.room()
        why = ("it is much larger than the dataset itself" if size > min(PACK_TIMES * int(src["size"]), PACK_MOST) else
               "Google Drive has too little room for it" if left is not None and left < size else "")
        if why:
            self._warn(sid, key, f"The dataset cache of {name} ({size / 1e9:.1f} GB) was not saved: {why}.")
            return "not saved: too large"
        about = {"dataset": name, "root": str(root), "send": sid, "zip": src["uid"], "encrypted": bool(password),
                 "unrecorded": True}
        kept = library.get(uid)
        if kept is not None and kept["state"] == "ready":
            if self._pack_there(kept):  # (these very bytes are there already)
                library.update(uid, at=round(self.now()), **about)
                return self._record_pack(uid)
            library.drop(uid)
        rows = rulz_drive.hash_files(remote_, pack, [state["path"]], cancel=over, sleep=self.sleep)["files"]
        file = rows.get(state["path"])
        if file is None or (file["sha256"], file["size"]) != (state["sha256"], size):
            raise rulz_files.FilesError("the packed cache changed on the instance.", "remote")
        entry = rulz_drive.send_file(
            drive, remote_, pack, file, f"{drivezip.FOLDER}/{name}/{name}{hfzip.CACHE_SUFFIX}",
            pending=lambda record: library.add("cache", record, "uploading", at=round(self.now()), **about),
            began=began, progress=part(0.5, 1.0, f"{name}: the instance saves the cache to Google Drive"), cancel=over,
            sleep=self.sleep, marks={"rulz": "cache", "uid": uid})
        library.add("cache", entry, "ready")
        return self._record_pack(uid)

    def _pack_there(self, item: dict) -> bool:
        """Whether Google has this pack whole. DriveError when that cannot be said now."""
        found = rulz_drive.problem(item, self.fleet.drive.confirm([item["id"]])[item["id"]])
        if found == "unsure":
            raise rulz_drive.DriveError("offline", "Google has not said the checksum of the saved cache yet.")
        return not found

    def _settle_pack(self, uid: str, item: dict) -> str | None:
        """What became of the upload of a pack: its word when Google has it whole (it is on record then), None when
        Google does not have it. DriveError when that cannot be said now."""
        if not self._pack_there(item):
            return None
        self.fleet.library.update(uid, state="ready")
        return self._record_pack(uid)

    def _record_pack(self, uid: str) -> str:
        """A pack that Google has whole becomes its dataset's saved cache, and the one it replaces is removed from
        Google Drive. One whose dataset is gone, or got another zip with a password (perhaps another one), is
        removed itself. Every step can be done again; ValueError when the datasets' records cannot be read now, which
        says nothing about the dataset: nothing is changed then."""
        from rulztrainer import drivezip

        library = self.fleet.library
        item = library.get(uid)
        name, root = item["dataset"], Path(item["root"])
        if not root.is_dir():  # (a drive that is not connected says nothing about the dataset)
            raise ValueError("the datasets folder is not there.")
        row = next((r for r in drivezip.list_sources(root, digests=False, strict=True) if r["name"] == name), None)
        if row is None or (row["uid"] != item.get("zip") and (row["encrypted"] or item.get("encrypted"))):
            library.update(uid, unrecorded=False, unused=True)
            with suppress(rulz_drive.DriveError, ValueError):  # (at a later look)
                self._remove_pack(uid)
            return "not saved: the dataset got another zip meanwhile" if row else "not saved: the dataset is gone"
        old = (row["cache"] or {}).get("uid")
        if old and old != uid and ((library.get(old) or {}).get("at") or 0) > (item.get("at") or 0):
            # an upload that took longer than its cache step: a later send has saved a newer cache meanwhile
            library.update(uid, unrecorded=False, unused=True)
            with suppress(rulz_drive.DriveError, ValueError):  # (at a later look)
                self._remove_pack(uid)
            return "not saved: a newer cache was saved meanwhile"
        if old != uid:
            olds = [*(item.get("replaces") or []), old, *((library.get(old or "") or {}).get("replaces") or [])]
            library.update(uid, replaces=[u for u in dict.fromkeys(olds) if u and u != uid])
            drivezip.set_cache(name, {"uid": uid, "sha256": item["sha256"], "size": item["size"]}, root)
        library.update(uid, unrecorded=False, unused=False)
        with suppress(rulz_drive.DriveError, ValueError):  # (the old pack is removed at a later look)
            self._drop_replaced(uid)
        return f"saved ({item['size'] / 1e6:.0f} MB)"

    def _drop_replaced(self, uid: str) -> None:
        library = self.fleet.library
        olds = (library.get(uid) or {}).get("replaces") or []
        left = [old for old in olds if not self._remove_pack(old)]
        if left != olds:
            library.update(uid, replaces=left)

    def _remove_pack(self, uid: str) -> bool:
        """Delete a pack that nothing uses from Google Drive. False: it is still used, or lent to a rental. ValueError
        when a dataset's record cannot be read, DriveError when Google cannot answer now."""
        from rulztrainer import drivezip

        library, drive = self.fleet.library, self.fleet.drive
        item = library.get(uid)
        if item is None or item["kind"] != "cache":
            return True
        if drivezip.uses(uid) or self.drive_in_use(uid) or drive.lent_of([item]):
            return False
        try:
            drive.remove(item["id"], item["name"], item["parent"])
        except rulz_drive.DriveError as e:
            if e.waits:
                raise
            library.update(uid, unused=False)
            return True  # (the user renamed or moved it: it stays there, and in the list)
        library.drop(uid)
        return True

    def _packs(self) -> None:
        """Now and then, and at the start: hand the packs that something is left to do for to a worker (it asks
        Google)."""
        now, library = self.now(), getattr(self.fleet, "library", None)
        if now < self._packs_at or library is None:
            return
        self._packs_at = now + PACKS_EVERY
        if any(_unfinished(item) for item in library.items("cache").values()):
            self.executor("", ("packs",), self._settle_packs)

    def _packs_left(self, iid: int) -> int:
        """How many packs an instance may still be uploading although the hour of their cache step is over: these hold
        nothing up any more (a run's own files do, see finals_done)."""
        over = {s["id"] for s in self._live() if s["instance"] == iid and s["step"] != "cache"}
        return sum(item["state"] == "uploading" and item.get("send") in over
                   for item in self.fleet.library.items("cache").values())

    def _settle_packs(self) -> None:
        """Finish what an ended program, or a cache step whose hour was over, left of the packs in Google Drive."""
        library = self.fleet.library
        for uid, item in library.items("cache").items():
            sid, name = item.get("send"), item.get("dataset")
            s = self._raw(sid) or {}
            if not _unfinished(item) or sid in self._caching or (s.get("step") == "cache" and s["state"] not in FINAL):
                continue  # (that send's own worker does it)
            try:
                if item.get("unrecorded"):
                    word = self._settle_pack(uid, item)
                    if word is None:
                        if self.now() - item["at"] > PACK_LOST:
                            library.drop(uid)
                        continue
                    if len(s.get("caches") or []) == 1:
                        self._warn(sid, "cache", None)  # (that the step took too long)
                    self._warn(sid, f"cache:{name}", None)
                    self._cache_result(sid, name, word)
                elif item.get("unused"):
                    self._remove_pack(uid)
                else:
                    self._drop_replaced(uid)
            except (rulz_drive.DriveError, ValueError):
                continue  # (asked again at the next look)
            except Exception as e:  # noqa: BLE001  (one pack's trouble must not stop the others)
                self.errors.append(f"_settle_packs: {type(e).__name__}")

    def _upload_job(self, s: dict, name: str, src: dict, local: Path, stage: Path):
        """The job that uploads a pulled pack (no instance needed): upload_pack, hfzip.set_cache, the folder deleted;
        its result goes to the send (_cache_result, and a warning when it failed)."""
        sid, root, key = s["id"], self._datasets_root(s), f"cache:{name}"
        self._staged.add(str(stage))

        def job():
            try:
                info = self.files.upload_pack(src, local, name=name)
                from rulztrainer import hfzip
                hfzip.set_cache(name, info, root=root)
                result = f"saved ({info['size'] / 1e6:.0f} MB)"
                self._warn(sid, key, None)
            except Exception as e:  # noqa: BLE001  (FilesError, a source forgotten meanwhile, a bug: all say so)
                if not isinstance(e, (rulz_files.FilesError, ValueError)):
                    self.errors.append(f"{sid}: {e!r}")
                why = rulz_files.scrub(getattr(e, "message", None) or str(e) or type(e).__name__)
                result = "not saved"
                self._warn(sid, key, f"The dataset cache of {name} was not saved: {why}")
            finally:
                shutil.rmtree(stage, ignore_errors=True)
                self._staged.discard(str(stage))
            self._cache_result(sid, name, result)
        return job

    def _entry(self, s: dict, config: dict) -> dict:
        rules = self.fleet.read()["settings"]["download"]
        modes = kinds_for("destroy" if takes_all(s) else s["after"], rules)
        if modes and "states" not in rules and self.fleet.interruptible({"instance": s["instance"]}):
            modes["states"] = "during"  # Automatic on an interruptible rental: "at the end" would be less than that
        if isinstance(config, dict) and "job_name" in config:  # (the send's name, which the check may have numbered)
            config = dict(config, job_name=s["job"])
        try:
            entry = self.fleet.plan(s["job"], config, instance=s["instance"], push=[], download=modes, overwrite=False,
                                    label=f"send {s['job']}", entry_id=s["id"], send=s["id"])[0]
        except Refused as e:
            raise _Fatal(f"The run cannot be queued: {e}") from None
        if s.get("flow"):  # a workflow goes on with the files on this PC, whatever the Fleet's rules say
            entry["download_to"] = dict(ALL_HERE)
        return entry

    def _w_check(self, s: dict) -> None:
        sid = s["id"]
        self._note(sid, "the instance checks the run")
        entry = self._entry(s, self._final_config(s))
        # (the other sends under way hold their names too: a new name never takes one of theirs)
        others = {x["job"] for x in self._peek() if x["id"] != sid and x["state"] in LIVE}
        try:
            plans = rulz_fleet.check_entries(self.fleet, [entry], taken=others)
        except Refused as e:
            message = re.sub(r"^\S+ on instance \d+: ", "", str(e))
            raise _Fatal(f"The instance refused the run: {clean(message)}") from None
        if not plans or plans[0].get("arch") is None:  # the instance dropped out of reach: asked again
            raise _Retry((plans[0].get("note") if plans else "") or "the instance did not answer")
        named = ""
        if entry["job"] != s["job"]:
            # the job name is taken on the instance (a run of it runs or waits there, or its folder holds an earlier
            # run's files): not refused since 4.140.0. The check gave the entry the next free name, which the instance
            # passed: the send takes it before anything is queued, so the run is looked for under the name it has
            was, new = s["job"], entry["job"]
            why = (plans[0].get("note") or "").split(". ")[0].removeprefix(f"named {new}: ")

            def rename(x):
                x.setdefault("renamed_from", x["job"])
                x["job"] = new
                if isinstance(x.get("config_in"), dict):
                    x["config_in"] = dict(x["config_in"], job_name=new)
                x["warnings"]["renamed"] = clean(f"This run is named {new}, not {was}: "
                                                 f"{why or 'that name is taken on the instance'}.")
            self._mut(sid, rename)
            named = f", named {new}"
        self._advance(sid, "check", f"{plans[0].get('arch')}, {plans[0].get('steps')} steps{named}")

    # ---- queue, run, download

    def _run_of(self, s: dict) -> dict | None:
        """The run record of this send: matched by its entry id, never by job name."""
        return next((r for r in self.fleet.runs(instance=s["instance"]) if r.get("entry") == s["id"]), None)

    def _do_queue(self, s: dict) -> None:
        sid, iid, now = s["id"], s["instance"], self.now()
        st = self.fleet.read()
        q = st["queue"]
        rec = self._run_of(s)
        in_queue = any(e["id"] == sid for e in q["waiting"] + q["active"])
        snap = self._look(iid)
        found = Fleet.found_there(snap, s["job"]) if snap.get("ok") else ""
        self._warn(sid, "paused", "The Fleet queue is paused: resume it for the run to start." if q["paused"] else None)
        self._ensure_reserved(s)
        self._watch(s)
        if rec is None and not in_queue and not found and not s["queued"]:
            self._queue_entry(s)
            return
        if not s["queued"]:
            self._mut(sid, lambda x: x.update(queued=now, entry=sid))
        if rec is not None or found == "running":
            self._advance(sid, "queue", "queued")
            return
        # (a line from before this queueing is an earlier try's, which Retry left behind: it says nothing about this one)
        line = next((r for r in q["recent"] if r.get("id") == sid
                     and (r.get("time") or 0) >= (s.get("queueing") or 0)), None)
        if line and line.get("error"):
            self._fail(sid, f"The instance refused the run: {clean(file_names(line['error']))}", step="queue")
            return
        if not in_queue and not found and not line:
            self._fail(sid, "The run is no longer in the queue: it was removed before it started.", step="queue")
            return
        if not in_queue and (found or line):  # sent to the instance: its own queue or already going
            self._advance(sid, "queue", "sent to the instance")
            return
        # still waiting for its turn: the deadline counts only the time the instance is idle and free for it, and the
        # time the Fleet has it as gone (it gets no run then, and this send keeps its watchdog quiet)
        inst = st["instances"].get(str(iid)) or {}
        last = s.get("queue_tick")
        counts = inst.get("gone") or self.fleet.idle(inst, snap)
        idle_for = s.get("queue_idle", 0.0) + (min(now - last, IDLE_STEP_CAP) if last and counts else 0.0)
        self._mut(sid, lambda x: x.update(queue_tick=now, queue_idle=idle_for))
        if idle_for > self.DEADLINES["queue"]:
            if any(e["id"] == sid for e in q["waiting"]):
                self.fleet.queue_edit("remove", sid)
                self._fail(sid, "The run was not started within 30 minutes of the instance being free for it"
                                + (" (the Fleet queue is paused)." if q["paused"] else "."), step="queue")
            return
        self._note(sid, "waiting for the Fleet queue" + (" (paused)" if q["paused"] else ""), waiting=True)

    def _unqueue(self, sid: str) -> None:
        """Take this send's entry out of the Fleet queue when it is still waiting there (one that is already being
        sent is the Fleet's Stop)."""
        try:
            self.fleet.queue_edit("remove", sid)
        except Refused:
            pass

    def _queue_entry(self, s: dict) -> None:
        sid, marked = s["id"], []

        def mark(x):
            if x["state"] not in FINAL:  # a send that ended (cancelled) queues nothing
                x["queueing"] = self.now()
                marked.append(True)
        self._mut(sid, mark)
        if not marked:
            return
        entry = self._entry(s, self._final_config(s))
        self._mut(sid, lambda x: x.update(entry=entry["id"]))  # the entry's id is the send's: saved before enqueue
        try:
            self.fleet.enqueue(entries=[entry])
        except Refused as e:
            raise _Fatal(f"The run could not be queued: {e}") from None
        after = self._mut(sid, lambda x: x.update(queued=self.now(), queue_tick=self.now()))
        if after is None or after["state"] in FINAL:  # cancelled while the entry went in: it goes out again
            self._unqueue(sid)
            return
        self._note(sid, "in the Fleet queue", waiting=True)

    def _do_run(self, s: dict) -> None:
        sid, iid = s["id"], s["instance"]
        rec = self._run_of(s)
        if rec is None:
            snap = self._look(iid)
            found = Fleet.found_there(snap, s["job"]) if snap.get("ok") else ""
            started = s["steps"]["run"].get("started") or self.now()
            if not found and self.now() - started > self.DEADLINES["run"]:
                self._fail(sid, "The run did not start: the instance never reported it.", step="run")
                return
            self._note(sid, "waiting for the run to start" if found != "queued" else "waiting in the instance's queue",
                       waiting=True)
            return
        self._watch(s, touch=False)
        if not s["started_event"]:
            self._mut(sid, lambda x: x.update(started_event=True))
            self._event("send_started", send=sid, job=s["job"], instance=iid, run=rec["key"])
        self._mut(sid, lambda x: x.update(run=rec["key"]))
        if s.get("flow") and rec.get("download_to") != ALL_HERE:  # (an older program that queued it dropped the rule)
            self.fleet.update_run(rec["key"], lambda r: r.update(download_to=dict(ALL_HERE)))
        if not s.get("flow"):  # (a workflow's machine takes no other run of the queue: its hours are counted)
            self._release_reserved(s)
        state = rec.get("state")
        if state == "lost":
            snap = self._look(iid, fresh=True)  # lost is final only when no look shows the run (amendment 10)
            shown = snap.get("ok") and any(j.get("job") == rec["job"] and j.get("state") == "running"
                                           for j in snap.get("jobs") or [])
            if shown:
                state = "running"
        if state == "running":
            stage = str(rec.get("stage") or "")
            if stage.startswith("caching"):  # a caching stage counts its own pictures or prompts, not training steps
                what = "prompts" if "text" in stage or "prompt" in stage else "pictures"
                text = f"caching {what} {rec.get('step') or 0} of {rec.get('total') or '?'}"
                frac = None
            elif stage and not rec.get("step") and not stage.startswith("training"):
                # no step is counted yet: what the trainer does meanwhile, such as "Downloading x: 1.02 / 9.35 GB (11%)"
                text = clean(stage)
                done = re.search(r"\((\d{1,3})%\)$", text) or re.search(r": (\d+(?:\.\d+)?) / (\d+(?:\.\d+)?) [GM]B$", text)
                frac = None
                if done:
                    of = float(done.group(2)) if done.lastindex == 2 else 100.0
                    frac = min(1.0, float(done.group(1)) / of) if of else None
            else:
                text = f"step {rec.get('step') or 0} of {rec.get('total') or '?'}"
                frac = (rec.get("step") or 0) / rec["total"] if rec.get("total") else None
            self._note(sid, text, frac=frac, no_frac=frac is None)  # (caching: the training fraction is cleared)
            self._mut(sid, lambda x: x.update(state="running") if x["state"] in ("going", "waiting") else None)
            return
        word = {"done": "finished", "error": "failed", "ended": "ended early", "lost": "was lost"}.get(state, state)
        self._mut(sid, lambda x: x.update(state="going", result=f"The run {word}."))
        self._advance(sid, "run", f"the run {word}")

    def _do_download(self, s: dict) -> None:
        sid = s["id"]
        rec = self._run_of(s)
        if rec is None:
            self._advance(sid, "download", "")
            return
        if takes_all(s):
            self._ensure_downloads(rec)
            rec = self._run_of(s) or rec
        if rec.get("final_pull") or self.fleet.downloading(rec["key"]) or (
                takes_all(s) and self._states_due(rec, self.fleet.read()["settings"])):
            self._note(sid, "downloading the run's files", waiting=True)
            return
        if self._drive_due(rec):
            why = clean(rec["drive_error"]) if rec.get("drive_wait") and rec.get("drive_error") else ""
            self._note(sid, "saving the run's files to Google Drive" + (f" (waiting: {why})" if why else ""),
                       waiting=True)
            return
        if self.fleet.drive_stuck(rec):  # an hour is what Google gets, not one here and one more before a destroy
            self._mut(sid, lambda x: x.setdefault("drive_since", rec["drive_wait"]["since"]))
        if rec.get("pulled_final"):
            text = f"{rec.get('downloaded_files', 0)} file(s) here"
        elif rec.get("pull_error"):
            text = f"the download failed ({clean(rec['pull_error'])}); the files are still on the instance"
        else:
            text = "nothing to download"
        if rec.get("drive_files") or rec.get("drive_error"):
            text += f"; {len(rec.get('drive_files') or {})} file(s) in Google Drive"
            if rec.get("drive_error"):
                text += f", not all of them ({clean(rec['drive_error'])})"
        self._advance(sid, "download", text)

    def _drive_due(self, rec: dict) -> bool:
        """Whether a run's last files are still to be saved in Google Drive, and Google has not kept it waiting for an
        hour."""
        return bool(rec.get("drive_final")) and not self.fleet.drive_stuck(rec)

    def _states_due(self, rec: dict, settings: dict) -> bool:
        """Whether the newest training state is still to be saved, at any place the run's rules name."""
        here, drive = self.fleet.state_parts(rec, settings)
        return (here and rec.get("state_pull_fails", 0) < rulz_fleet.PULL_RETRIES) or (
            drive and rec.get("drive_state_fails", 0) < rulz_fleet.PULL_RETRIES and not self.fleet.drive_stuck(rec))

    def _states_failed(self, rec: dict, settings: dict) -> bool:
        """Whether the newest training state was given up. In Google Drive only: a copy fetched to this PC instead makes
        up for it."""
        to = rulz_fleet.destinations(rec, settings)["states"]
        if to == "drive" or (to == "pc" and rec.get("drive_states_final")):
            return (not rec.get("imported") and self.fleet.states_mode(rec, settings) != "off" and
                    not rec.get("states_final") and bool(rec.get("state_pull_unsupported") or (
                        not rec.get("drive_states_final")
                        and rec.get("drive_state_fails", 0) >= rulz_fleet.PULL_RETRIES)))
        return (not rec.get("imported") and self.fleet.states_mode(rec, settings) != "off" and
                not rec.get("states_final") and (rec.get("state_pull_unsupported") or
                rec.get("state_pull_fails", 0) >= rulz_fleet.PULL_RETRIES))

    def _ensure_downloads(self, rec: dict) -> None:
        """Destroy is chosen: every kind of file is downloaded at least at the end (once; a download that was off
        and is not now is asked for again)."""
        modes = {**self.fleet.read()["settings"]["download"], **(rec.get("download") or {})}
        raised = {k: "end" for k in rulz_fleet.DOWNLOAD_KINDS if k != "states" and modes.get(k, "off") == "off"}
        if not raised:
            return
        self.fleet.update_run(rec["key"], lambda r: r.update(download={**(r.get("download") or {}), **raised}))
        settings = self.fleet.read()["settings"]
        to = rulz_fleet.destinations(rec, settings)
        if rec.get("state") != "running" and (not rec.get("final_pull") or (
                not rec.get("drive_final") and any(to.get(k, "pc") != "pc" for k in raised))):
            self.fleet.update_run(rec["key"], lambda r: rulz_fleet.want_final(r, settings))

    # ---------------------------------------------------------------- after the run

    def _after_runs(self) -> None:
        """The after-run action, once per instance, when every send of it is over (see after_decision)."""
        sends = self._live()
        for s in [x for x in sends if x.get("flow") and x["step"] == "after" and x["state"] in ("going", "waiting")]:
            if s["flow"]["end"]:
                self._finish_after(s["id"])
            elif s["after"] == "hold":
                self._mut(s["id"], lambda x: x.update(result=(
                    x["result"] + " The machine is held for the workflow's next step.").strip()))
                self._advance(s["id"], "after", "held for the workflow")
            else:
                self._mut(s["id"], lambda x: x["flow"].update(end=self._new_end(x["flow"]["then"], "after")))
        sends = [x for x in self._live() if not x.get("flow") or x["step"] != "after"]
        for iid in sorted({s["instance"] for s in sends if s["instance"] is not None and s["step"] == "after"
                           and s["state"] in ("going", "waiting")}):
            group = [s for s in sends if s["instance"] == iid and s["step"] == "after" and s["state"] in ("going", "waiting")]
            others = [s for s in sends if s["instance"] == iid and s["state"] not in FINAL and s["step"] != "after"]
            action = mildest([s["after"] for s in group])
            ids = [s["id"] for s in group]
            if self._held(iid):  # a workflow has this machine, and ends it itself
                for s in group:
                    self._mut(s["id"], lambda x: x.update(countdown_at=None, action=None, result=(
                        x["result"] + " The machine belongs to a workflow, which ends it itself.").strip()))
                    self._advance(s["id"], "after", "held for the workflow")
                    self._release_reserved(s)
                continue
            if action == "leave":
                for s in group:
                    self._mut(s["id"], lambda x: x.update(countdown_at=None, action=None,
                                                          result=x["result"] + " The instance is left running."))
                    self._advance(s["id"], "after", "left running")
                    self._release_reserved(s)
                self._disarm_group(group)
                continue
            now = self.now()
            due = next((s["countdown_at"] for s in group if s.get("countdown_at")), None)
            if due and now < due:
                continue  # counting down
            if not due and now - max(s.get("after_at") or 0 for s in group) < LOOK_EVERY:
                continue
            for s in group:
                self._mut(s["id"], lambda x: x.update(after_at=now))
            if not due:
                facts = self._after_facts(iid, group, others, action, need=now - 3 * LOOK_EVERY)
                decision = after_decision(action, facts)
                if facts.get("check_pending"):
                    decision = {"go": False, "action": action, "wait": ["checking the run's files before the destroy"],
                                "downgrade": ""}
                decision = self._drive_decides(decision, facts)
                if not decision["go"]:
                    for s in group:
                        self._mut(s["id"], lambda x: x.update(countdown_at=None, action=action))
                        self._note(s["id"], "waiting: " + "; ".join(decision["wait"]), waiting=True)
                    continue
                for s in group:
                    self._mut(s["id"], lambda x, d=decision: x.update(countdown_at=now + COUNTDOWN, action=d["action"]))
                    self._note(s["id"], f"{decision['action']} in {int(COUNTDOWN // 60)} minutes"
                               + (f" (not destroy: {decision['downgrade']})" if decision["downgrade"] else ""))
                continue
            # the countdown is over: every condition is looked at again with a fresh snapshot
            now_action = mildest([s["after"] for s in self._peek() if s["id"] in ids])
            facts = self._after_facts(iid, group, [s for s in self._peek() if s["instance"] == iid
                                                   and s["state"] not in FINAL and s["step"] != "after"],
                                      now_action, need=due)
            if facts.get("check_pending"):
                continue  # the worker's fresh checks are not in yet: the countdown stays
            decision = self._drive_decides(after_decision(now_action, facts), facts)
            if not decision["go"]:
                for s in group:
                    self._mut(s["id"], lambda x: x.update(countdown_at=None))
                    self._note(s["id"], "waiting: " + "; ".join(decision["wait"]), waiting=True)
                continue
            self._execute(iid, group, decision)

    @staticmethod
    def _drive_decides(decision: dict, facts: dict) -> dict:
        """What a check of files in Google Drive adds: a destroy waits for a Google that cannot be asked, and one that
        became a stop says why."""
        if decision["go"] and facts.get("drive_waits") and all(
                facts.get(key) for key, _ in DESTROY_CONDITIONS if key != "tree_ok"):
            return dict(decision, go=False, wait=[facts["drive_waits"]], downgrade="")
        if decision["downgrade"] and facts.get("drive_why"):
            return dict(decision, downgrade=facts["drive_why"])
        return decision

    def _disarm_group(self, group: list[dict]) -> None:
        for s in group:
            if s["watch"].get("armed") or s["watch"].get("need_disarm") or self._timer_there(s):
                self._disarm(s)

    def _after_facts(self, iid: int, group: list[dict], others: list[dict], action: str, need: float = 0.0) -> dict:
        """The facts after_decision reads. For a destroy the slow checks (jobs --all, the tree listing and its download,
        output/_tests) come from a worker's persisted answer taken at or after `need`; without one the fact
        "check_pending" is set and the worker is started."""
        snap = self._look(iid, fresh=True)
        ok = bool(snap.get("ok"))
        st = self.fleet.read()
        inst = st["instances"].get(str(iid)) or {}
        runs = self.fleet.runs(instance=iid)
        facts = {"sends_over": not others, "reachable": ok, "no_job": ok and not snap.get("job_running"),
                 "queue_empty": ok and not (snap.get("queue") or {}).get("waiting"),
                 "no_tests": ok and not snap.get("tests_running"), "no_entries": not entries_on(st, iid),
                 "no_download": not self._downloading(iid) and (snap.get("drive_running") or 0) <= (
                     self._packs_left(iid) if snap.get("drive_running") else 0),
                 "finals_done": all(not r.get("final_pull") and r.get("state") != "running" and not self._drive_due(r) and
                                    (action != "destroy" or not self._states_due(r, st["settings"])) for r in runs),
                 "not_rebooting": not self.fleet._rebooting(inst), "not_updating": not self.fleet._updating(inst, snap)}
        if action != "destroy":
            return facts
        flow = any(x.get("flow") for x in self._peek() if x["instance"] == iid)  # (a workflow used it before)
        if flow:  # a proof is only good for a short while
            need = max(need, self.now() - PROOF_HOLDS)
        ids = {x["id"] for x in self._peek() if x["instance"] == iid}
        ours = [r for r in runs if r.get("send") in ids or r.get("entry") in ids]
        facts["runs_done"] = flow or (bool(ours) and all(r.get("state") == "done" for r in ours))
        facts["no_foreign"] = facts["tests_empty"] = facts["tree_ok"] = False
        if not ok or not (ours or flow):
            return facts
        drive = not flow and any(self.fleet.on_drive(r, st["settings"]) for r in ours)
        gids = [x["id"] for x in group]
        check = (self._raw(gids[0]) or {}).get("dcheck") or {}
        if check.get("state") == "going" and (
                self._proof_stuck(iid, check.get("started") or 0) if flow else
                self.now() - (check.get("started") or 0) > (DRIVE_DCHECK_LIMIT if drive else DCHECK_LIMIT)):
            check = {"state": "done", "no_foreign": False, "tests_empty": False, "tree_ok": False, "at": self.now()}
            for gid in gids:  # a check that never answered counts as failed: the destroy falls back to a stop
                self._mut(gid, lambda x: x.update(dcheck=check))
        again = check.get("state") == "going" and bool(check.get("again"))  # (a dropped connection: asked once more)
        if check.get("state") == "going" and not again:
            facts["check_pending"] = True
            return facts
        if check.get("state") != "done" or (check.get("at") or 0) < need or (
                not flow and "keys" in check and not {r["key"] for r in ours} <= set(check["keys"])):  # (a newer run)
            if drive and not all(facts[key] for key, _ in CONDITIONS):
                return facts  # (it waits anyway: a file still on its way to Google Drive is not fetched to this PC)
            started = check["started"] if again else self.now()  # (DCHECK_LIMIT counts over every try)
            for gid in gids:
                self._mut(gid, lambda x: x.update(dcheck={"state": "going", "at": None, "started": started}))
            keys = [r["key"] for r in ours]
            work = (lambda: self._flow_check(iid, gids)) if flow else (lambda: self._dcheck(iid, gids, keys))
            if self.executor(iid, ("dcheck", iid), work) is False:
                for gid in gids:
                    self._mut(gid, lambda x: x.update(dcheck=check if again else None))
            check = (self._raw(gids[0]) or {}).get("dcheck") or {}
            if check.get("state") != "done" or (check.get("at") or 0) < need:
                facts["check_pending"] = True
                return facts
        facts.update(no_foreign=check["no_foreign"], tests_empty=check["tests_empty"], tree_ok=check["tree_ok"],
                     drive_waits=check.get("drive_waits") or "", drive_why=check.get("drive_why") or "")
        if not flow and any(self._states_failed(r, st["settings"]) for r in ours):
            facts["tree_ok"] = False
        return facts

    def _missing(self, target, recs: list[dict]) -> list[str]:
        missing: list[str] = []
        for rec in recs:
            listing = target.agent_json("files", rec["job"], "--what", "tree")
            missing += tree_missing(listing, self.fleet.pull_folder(rec).parent)
        return missing

    def _dcheck(self, iid: int, ids: list[str], keys: list[str]) -> None:
        """The checks before a destroy, in a worker: no job there that this app did not start, output/_tests empty,
        and every file of every run's tree here (downloaded now when it is not), or proven to be in Google Drive (see
        _drive_check). An answer that is unclear counts as no."""
        result = {"state": "done", "no_foreign": False, "tests_empty": False, "tree_ok": False, "keys": list(keys)}
        drive, answered = [], False
        try:
            recs = [r for r in (self.fleet.load_run(k) for k in keys) if r]
            settings = self.fleet.read()["settings"]
            drive = [r for r in recs if self.fleet.on_drive(r, settings)]
            target = self.fleet.remote_for(self._fleet_inst(iid))
            names = {j.get("job") for j in target.agent_json("jobs", "--all")}
            result["no_foreign"] = names <= {r["job"] for r in recs}
            code = target.run('[ -z "$(ls -A output/_tests 2>/dev/null)" ]', timeout=60).returncode
            if code in (remote.SSH_FAILED, remote.TIMED_OUT):  # no answer is not "not empty"
                raise SystemExit("the instance did not answer")
            result["tests_empty"] = code == 0
            if drive:
                recs = [r for r in recs if r not in drive]
                keys = [r["key"] for r in recs]
            missing = self._missing(target, recs)
            if missing:
                for key in keys:
                    try:
                        self.fleet.pull_now(key, ["tree"])
                    except Refused:
                        pass
                missing = self._missing(target, recs)
            safe = [self._drive_check(target, r, settings, result) for r in drive]
            answered = bool(drive)
            result["tree_ok"] = not missing and all(safe)
        except rulz_drive.DriveError as e:
            result.update(self._google_away(ids, e) if e.waits else {"drive_why": clean(e.message)})
        except Exception:  # noqa: BLE001  (whatever went wrong, the answer is "not proven": a stop, not a destroy)
            pass
        except SystemExit:  # the instance refused or dropped a command (Remote.agent_json)
            if not drive:  # asked again at the next look, until DCHECK_LIMIT (DRIVE_DCHECK_LIMIT would be two hours)
                for sid in ids:
                    self._mut(sid, lambda x: x["dcheck"].update(again=True)
                              if (x.get("dcheck") or {}).get("state") == "going" else None)
                return
        result["at"] = self.now()

        def change(x):
            x["dcheck"] = result
            if answered:  # Google said what it has: the next time it is away has an hour of its own
                x.pop("drive_since", None)
        for sid in ids:
            self._mut(sid, change)

    def _google_away(self, ids: list[str], error) -> dict:
        """Google cannot be asked whether it has the files: the destroy waits, one hour at most over all of its checks
        (and the downloads before them), then the instance is stopped."""
        now = self.now()
        for sid in ids:
            self._mut(sid, lambda x: x.setdefault("drive_since", now))
        since = min((x.get("drive_since") or now for x in map(self._raw, ids) if x), default=now)
        if now - since < rulz_fleet.DRIVE_WAIT_LIMIT:
            return {"drive_waits": f"Google Drive cannot say yet whether it has the files ({clean(error.message)})"}
        return {"drive_why": f"Google Drive could not say for an hour whether it has the files ({clean(error.message)})"}

    def _drive_check(self, target, rec: dict, settings: dict, result: dict) -> bool:
        """Whether everything of a run whose files go to Google Drive is safe: each file here at its size, or proven to
        be in Google Drive just now (Fleet.drive_lacking). Only the files that are neither are fetched, once. Raises
        DriveError when Google cannot be asked."""
        fleet, key = self.fleet, rec["key"]
        dest = fleet.pull_folder(rec).parent

        def away() -> list[dict]:
            listing = target.agent_json("files", rec["job"], "--what", "tree")
            names = set(tree_missing(listing, dest))
            return [f for f in listing["files"] if f["path"] in names]
        self._say_alive(target)
        rows = away()
        lacking = fleet.drive_lacking(target, rec, rows)
        meant = sorted(fleet.drive_meant(target, rec, settings) & set(lacking)) if lacking else []
        state = self._drive_state_why(target, rec, settings)
        left = []
        if lacking:
            proven = {f["path"]: f["size"] for f in rows if f["path"] not in lacking}
            with suppress(Refused):
                fleet.pull_files(key, set(lacking))
            left = sorted(f["path"] for f in away() if proven.get(f["path"]) != f["size"])
        if left:
            result["drive_why"] = (f"{len(left)} file(s) of {rec['job']} are neither here nor proven to be in Google "
                                   f"Drive: {', '.join(left[:3])}")
        fetched = not state or self._state_here(rec)
        if not fetched:
            result["drive_why"] = f"the training state of {rec['job']} is neither here nor proven to be in Google Drive"
        if (rec.get("drive_missing") or rec.get("drive_error")) and not meant and not state and \
                fleet.drive_meant(target, rec, settings) <= {f["path"] for f in rows}:
            fleet.drive_proven(rec)  # (a file that is here says nothing of Google Drive)
        if meant or state:
            fleet.drive_fell_back(rec, meant + (["the newest training state"] if state else []),
                                  lacking[meant[0]] if meant else state, not left and fetched)
        return not left and fetched

    def _drive_state_why(self, target, rec: dict, settings: dict) -> str:
        """Why the newest training state is not safe, when Google Drive is the only place it went to; "" when it is, or
        when it is judged as any other run's (_states_due, _states_failed)."""
        to = rulz_fleet.destinations(rec, settings)["states"]
        if rec.get("imported") or self.fleet.states_mode(rec, settings) == "off" or rec.get("states_final") \
                or not (to == "drive" or (to == "pc" and rec.get("drive_states_final"))):
            return ""
        if rec.get("state_pull_unsupported"):
            return "the instance cannot list it"
        return self.fleet.drive_state_lacking(target, rec)

    def _state_here(self, rec: dict) -> bool:
        """Fetch the newest training state to this PC (its SHA-256 is compared there); whether that worked, and it is no
        older one than Google Drive has."""
        try:
            got = self.fleet.pull_now(rec["key"], ["states"])
        except Refused:
            return False
        step, known = got.get("step"), max((s["step"] for s in rec.get("drive_states") or []), default=-1)
        if got.get("error") or not isinstance(step, int) or step < known:
            return False
        self.fleet.update_run(rec["key"], lambda r: r.update(states_final=True))
        return True

    def _execute(self, iid: int, group: list[dict], decision: dict) -> None:
        action, ids = decision["action"], [s["id"] for s in group]
        with self._locked():  # the choices as they are now: Keep running wins, and a cancelled send takes no part
            live = [x for x in self._read()["sends"] if x["id"] in ids and x["state"] not in FINAL]
        now_action = mildest([x["after"] for x in live]) if live else "leave"
        if now_action == "leave":
            for x in live:
                self._mut(x["id"], lambda y: y.update(countdown_at=None))
            return
        if AFTER_RANK[now_action] < AFTER_RANK[action]:
            action = now_action
        group = [s for s in group if s["id"] in {x["id"] for x in live}]
        ids = [s["id"] for s in group]
        recs = [r for s in group for r in [self._run_of(s)] if r]
        settings = self.fleet.read()["settings"]
        lost_files = any((r.get("pull_error") and not r.get("pulled_final")) or
                         self._states_failed(r, settings)
                         for r in recs)
        reason = decision.get("downgrade") or ""
        check = (live[0].get("dcheck") or {})
        if action == "destroy" and any(x.get("flow") for x in self._peek() if x["instance"] == iid) and \
                not self._unchanged(iid, check.get("mark") or "", check.get("here") or ""):
            action, reason = "stop", "the files on it changed after they were checked"
        if action == "destroy":
            try:
                self.market.destroy(iid, require_rental=True)
            except MarketError as e:
                tries = 1 + max(s.get("destroy_tries") or 0 for s in group)
                if e.kind == "gone" and self._confirmed_gone(iid):
                    pass  # an earlier request did get through
                elif (e.kind == "gone" or not e.definite) and tries < DESTROY_TRIES:  # it may bill on: asked again after a fresh check
                    for sid in ids:
                        self._mut(sid, lambda x: x.update(destroy_tries=tries, countdown_at=self.now() + LOOK_EVERY))
                        self._note(sid, "vast.ai gave no clear answer to the destroy: asking again")
                    return
                else:
                    action, reason = "stop", f"destroy was refused: {e.message}"
        if action == "destroy":
            self._event("instance_destroyed_after_run", instance=iid, sends=ids)
            result = "The instance was destroyed after the run."
        else:
            outcome = self._request_stop(iid, ids, after_run=True)
            if outcome == "failed":
                result = "It could not be stopped: stop it on vast.ai, it still bills."
            else:
                result = "The instance was stopped after the run."
                if reason:
                    result += f" It was not destroyed: {clean(reason)}."
                if lost_files:
                    result += " The final download failed: the files are still on its disk."
        away = [text for r in recs if (text := self.fleet.not_on_drive(self.fleet.load_run(r["key"]) or r, settings))]
        if away:
            result += f" Not in Google Drive: {clean('; '.join(away))}"
            result += " (saved on this PC)." if action == "destroy" else "."
        for s in group:
            self._mut(s["id"], lambda x: x.update(countdown_at=None, action=action, result=(x["result"] + " " + result).strip()))
            self._advance(s["id"], "after", result)
            self._release_reserved(s)

    # ---------------------------------------------------------------- a workflow's send (contract section 15)

    def rent_and_send(self, job: str, config: dict, root, *, offer, limits: dict, then: str, on_asked=None,
                      idle_minutes: int = 60, choices: dict | None = None, update: bool = False,
                      links: dict | None = None) -> dict:
        """Rent `offer` within an approval and send a run to it: create() for a workflow. `limits`: Market's
        approval_limits(..., key=<the start key>); `offer`: Market.choose()'s. `then`: "hold", "stop" or "delete".
        on_asked(record) is called with the rental's record (rulz_market.rental_record, state "asked") right before the
        rent is sent, once; when it raises, nothing is rented and no send is left. Returns the send's view (its `flow`
        part has the key). Raises SendBusy while an older program runs the sends, else as create()."""
        if then not in FLOW_AFTER:
            raise SendError("After the step: hold, stop or delete.")
        if not isinstance(limits, dict) or not limits.get("key") or not limits.get("cap"):
            raise SendError("A workflow's rent needs its approval and its start key.")
        self._not_an_older_holder()
        flow = {"key": limits["key"], "then": then, "limits": dict(limits), "asked": None, "price_ok": False,
                "price_since": None, "cap_ok": False, "ends_at": None, "answered": False, "sent": False,
                "ends_seen": None, "ran_seen": None, "began": None, "left": None, "spent": False, "listed": False,
                "released": False, "over": False, "tests": [], "files": None, "end": None, "on_asked": on_asked}
        return self.create(job, config, root, rent={"offer": offer}, choices=choices, after=FLOW_AFTER[then],
                           idle_minutes=idle_minutes, update=update, links=links, flow=flow)

    def _not_an_older_holder(self) -> None:
        if self.holder is None and holder_state(self.home) == "old":
            raise SendBusy("Another program of an older version runs the sends. Update or close it, then try again.")

    def _asked(self, sid: str, record: dict, flow: dict) -> None:
        """Right before the PUT: raising here means nothing is rented. An ending that was asked for meanwhile wins."""
        def still_wanted(x) -> bool:
            return x["state"] not in FINAL and x["flow"]["end"] is None
        went = []

        def change(x):
            if still_wanted(x):
                x["flow"]["asked"], x["label"] = record, record["label"]
                went.append(True)
        self._mut(sid, change)
        if not went:
            raise SendError(ENDED_FIRST)
        if flow["on_asked"] is not None:
            flow["on_asked"](copy.deepcopy(record))
        now = self._raw(sid)  # (the caller saved its own state meanwhile, which takes time)
        if now is None or not still_wanted(now):
            raise SendError(ENDED_FIRST)

    def _not_rented(self, sid: str, flow: dict | None) -> None:
        """A definite no: nothing was rented, so the send goes. One that was asked to end stays, cancelled, to say so."""
        with self._edit() as data:
            x = next((x for x in data["sends"] if x["id"] == sid), None)
            if x is None or not flow or not x["flow"]["end"]:
                data["sends"] = [x for x in data["sends"] if x["id"] != sid]
                return
            if x["state"] not in FINAL:
                self._ended_by_workflow(x)
            x["renting_since"], x["flow"]["over"] = None, True
            x["flow"]["end"].update(state="done", text=NOT_RENTED, error=None, gone=True)

    def _flow_send(self, key: str) -> dict | None:
        """The send of a start key, as a copy the caller may change."""
        return copy.deepcopy(next((x for x in self._peek() if (x.get("flow") or {}).get("key") == key), None))

    def add_test(self, key: str, test_id: str) -> None:
        """Name a LoRA test the workflow starts on its machine, before it is started: its files are then the workflow's
        and have to be on this PC before a delete. A test nobody named blocks the delete."""
        if not isinstance(test_id, str) or not re.fullmatch(r"[a-z0-9-]+", test_id):
            raise SendError(f"Not a test id: {test_id!r}")
        s = self._flow_send(key)
        if s is None:
            raise SendError(f"No rental {key!r}.")
        if s["flow"].get("spent"):
            raise SendError(rulz_fleet.PAST_LIMIT.format(s["instance"]))
        self._mut(s["id"], lambda x: x["flow"].update(tests=sorted({*x["flow"]["tests"], test_id})))

    def _held(self, iid, but: str | None = None) -> bool:
        """Whether a workflow still has this machine (also after its send ended): then no other send stops it, destroys
        it or switches its guards off. A finished ending, or a start by hand, gives it back."""
        return iid is not None and any(x["instance"] == iid and x.get("flow") and x["id"] != but
                                       and not x["flow"]["over"] and not x["flow"]["released"] for x in self._peek())

    def _of_a_workflow(self, row: dict) -> str:
        """Before a send made by hand to a machine a workflow rented: refused while the workflow holds or ends it, and
        when its hour limit is used up. Else what to know about that limit ("" for any other machine)."""
        iid = row["id"]
        s = next((x for x in self._peek() if x["instance"] == iid and x.get("flow")), None)
        used_up = (f"Instance {iid} was rented by a workflow with an hour limit, and no time is left: after a start it "
                   f"runs for {rulz_boot.CAP_WINDOW} minutes, to save its files, and takes no run. Choose another "
                   "instance.")
        if s is None:
            if self._past_limit(iid):
                raise SendError(used_up)
            return ""
        f, end = s["flow"], s["flow"]["end"] or {}
        if not f["released"] or end.get("state") == "going" or end.get("gone"):
            raise SendError(f"Instance {iid} belongs to a workflow (its run {s['job']}), which still holds it or is "
                            "ending it. End it there first, or choose another instance.")
        resting, now, told = self._rests(row), self.now(), None
        if not resting:  # it says so itself; what is on record misses a stop nobody saw
            state = rulz_boot.timer_state(self._look(iid, fresh=True).get("boot_timer"))
            told = self._hours(state, now)
            self._mut(s["id"], lambda x: x["flow"].update(told))
            told = told.get("ends_at")
        if self._past_limit(iid):
            left = 0
        elif told is not None:
            left = told - now
        elif f.get("left") is not None:
            left = f["left"]
        elif not f["ends_at"]:
            left = 60 * f["limits"]["cap"]  # (no contact ever told how much of it is used)
        elif resting:  # nobody saw it stop: at most the time from the last moment it is known to have run
            left = f["ends_at"] - self._last_ran(iid, f)
        else:
            left = f["ends_at"] - now
        if resting or (told is None and f.get("left") is not None):
            left -= CAP_PER_START
        if left <= 0:
            raise SendError(used_up)
        minutes = max(1, int(left // 60))
        return (f"A workflow rented this machine with an hour limit: at most {minutes // 60} h {minutes % 60} min are "
                "left, then it stops itself, also in the middle of a run."
                + ("" if told is not None else " It may be less, or used up already: this app does not know of the time "
                                               "the machine ran while the app was closed."))

    def _last_ran(self, iid, flow: dict) -> float:
        """When a workflow's machine was last seen running, by this program or the one before it (0: never)."""
        return max(self._ran_seen.get(iid, 0), flow.get("ran_seen") or 0, flow.get("ends_seen") or 0)

    @staticmethod
    def _rests(row: dict | None) -> bool:
        """Whether vast.ai's list shows an instance that is stopped (rulz_market.at_rest). Not _rests() is no more than
        that: it can also wait for a GPU to start, or vast.ai does not say."""
        return row is not None and rulz_market.at_rest(row) is True

    @staticmethod
    def _up(row: dict) -> bool:
        """Whether it shows one that runs, or is on its way: it bills."""
        return bool(row["billing"]) or row["status"] == "running"

    def _waits(self, row: dict | None) -> bool:
        """Whether it shows one that does not run but is meant to (outbid): it starts again by itself."""
        return row is not None and not self._up(row) and rulz_market.at_rest(row) is False

    def _gone(self, s: dict) -> bool:
        """The machine of a workflow's send left vast.ai: not on two lists a while apart, and for one that no list ever
        showed not for ten minutes after the rent. Never after one look, whoever said it."""
        iid = s["instance"]
        return iid is not None and self._confirmed_gone(iid) and \
            (s["flow"]["listed"] or self.now() - s["created"] >= END_WAIT)

    def _flow_over(self, s: dict) -> bool:
        """The machine of a workflow's send is gone for good, or there never was one and none is on its way."""
        iid = s["instance"]
        if iid is not None:
            return (s["flow"]["over"] and iid not in self._rows()) or self._gone(s)
        return not self._renting(s) and not any(
            r.get("send") == s["id"] and not r.get("destroyed")
            for r in [*self.market.intents(), *self.market.rentals()])

    def _renting(self, s: dict) -> bool:
        """The rent of this send may still be sent: there is no intent of it yet, and no answer either."""
        return bool(s.get("renting_since")) and self.now() - s["renting_since"] < RENT_GRACE

    def _flow_view(self, s: dict) -> dict:
        f = s["flow"]
        return {"key": f["key"], "then": f["then"], "ends_at": f["ends_at"], "tests": list(f["tests"]),
                "files": copy.deepcopy(f["files"]), "end": copy.deepcopy(f["end"])}

    def rental(self, key: str) -> dict | None:
        """The rental of a start key as the job contract's record (None: this app knows no such key). timerEndsAt is
        there from the first contact on, so a machine is "starting" until then."""
        s = self._flow_send(key)
        if s is None:
            return None
        f, iid = s["flow"], s["instance"]
        intents, rentals = self.market.intents(), self.market.rentals()  # (in this order: see _do_rent)
        entry = next((r for r in rentals if r.get("send") == s["id"]), None)
        if entry is None:
            intent = next((i for i in intents if i.get("send") == s["id"]), None)
            if intent is not None:
                return rulz_market.rental_record(intent, "asked" if intent["state"] == "sending" else "unclear")
            return None if not f["asked"] else dict(f["asked"], state="asked" if self._renting(s) else "none")
        row = self._rows().get(entry["id"]) if entry.get("destroyed") else self._row(entry["id"])
        resting = self._rests(row)
        gone = row is None and (bool(entry.get("destroyed")) or (iid is not None and self._flow_over(s)))
        waits = row is not None and not self._up(row) and rulz_market.at_rest(row) is False
        state = ("deleted" if gone else "stopped" if resting else
                 "running" if f["cap_ok"] and f["ends_at"] and not waits else "starting")
        out = rulz_market.rental_record(entry, state)
        if f["ends_at"] and state in ("running", "stopped"):
            out["timerEndsAt"] = int(f["ends_at"] * 1000)
        out["held"] = (state == "running" and iid is not None and s["after"] == "hold" and s["state"] == "done"
                       and not f["released"] and not f["end"] and not f.get("spent"))
        return out

    # ---- before anything is sent there

    def _price_look(self, s: dict) -> bool:
        """The contract's price against the approval, before anything else happens there. True: not yet known, or the
        rental was ended for it."""
        sid = s["id"]
        verdict, why = self.market.read_price(s["instance"])
        if verdict == "ok":
            self._mut(sid, lambda x: x["flow"].update(price_ok=True))
            return False
        since = s["flow"].get("price_since")
        if verdict == "over":
            self._fail(sid, f"The machine does not fit the approval: {why}.")
        elif since is None:
            self._mut(sid, lambda x: x["flow"].update(price_since=self.now()))
        elif self.now() - since >= rulz_market.PRICE_WAIT:
            self._fail(sid, f"The machine's price could not be checked for 5 minutes: {why}.")
        else:
            self._note(sid, f"waiting for the machine's price: {why}", waiting=True)
        return True

    def _never_used(self, s: dict, resting: bool) -> str:
        """Whether nothing can be on a workflow's machine: "yes", "no" or "wait" (it answered before and does not now).
        This app sent nothing and knows of no run there, and the machine, looked at now, has nothing in output/ but
        the programs' notes: a run can be started there by hand. One that never answered this app has no look."""
        iid, f = s["instance"], s["flow"]
        if f["sent"] or any(x["instance"] == iid and x["id"] != s["id"] for x in self._peek()) or \
                self.fleet.runs(instance=iid):
            return "no"
        if resting:
            return "no" if f["answered"] else "yes"
        try:
            target = self.fleet.remote_for(self._fleet_inst(iid))
            done = target.run(output_line(target.folder), in_folder=False, timeout=30)
            code, text = done.returncode, (done.stdout or b"").decode("utf-8", "replace")
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError, ValueError):
            code, text = remote.SSH_FAILED, ""
        if code in (remote.SSH_FAILED, remote.TIMED_OUT):
            return "wait" if f["answered"] else "yes"
        if not f["answered"]:
            self._mut(s["id"], lambda x: x["flow"].update(answered=True))
        lines = text.splitlines()
        if "RULZ_OUT" not in lines or "RULZ_END" not in lines:
            return "no"  # (it answers, but does not say)
        names = lines[lines.index("RULZ_OUT") + 1:lines.index("RULZ_END")]
        return "no" if any(not rulz_proof.note_of(n.removeprefix("output/")) for n in names) else "yes"

    # ---- the proof before a delete

    def _prove(self, iid: int, every: bool = False) -> dict:
        """Everything in output/ on the machine against the files here, by SHA-256: rulz_proof.verdict() plus "error",
        "at", "mark" (rulz_proof.mark_of what was proven), "here" (the name under which _unchanged() finds the files of
        this PC) and "kept" (files of this PC that differed and now lie beside the machine's). What is missing here is
        fetched once, then everything is hashed again. Whatever goes wrong: not proven. `every`: the runs of sends made
        by hand there count as known too."""
        out = {"proven": False, "missing": [], "left_out": [], "foreign": [], "error": "", "mark": "", "here": "",
               "kept": []}
        seen: dict = {}
        self._proven.pop(iid, None)
        watch = self._proving[iid] = {"folders": [], "steps": 0, "seen": None, "at": self.now(), "told": self.now(),
                                      "over": False}
        try:
            recs, tests = self._started_there(iid, every)
            if self.fleet.pulls_missing() is not None:
                raise ValueError("the downloads folder was not found")
            if (self.fleet.move_state() or {}).get("active"):
                raise ValueError("the downloads folder is being moved")
            target = self.fleet.remote_for(self._fleet_inst(iid))

            def root(path):  # a run's files beside its other downloads, everything else below <downloads>/<instance>
                rec = recs.get(path.partition("/")[0])
                return self.fleet.pull_folder(rec).parent if rec else self.fleet.pulls / self.ids.path(iid)

            def place(path):
                self._proof_step(iid)
                return root(path) / path

            def ask():
                self._proof_step(iid)
                self._say_alive(target)
                done = target.agent("proof", timeout=PROOF_TIMEOUT)
                self._proof_step(iid)
                if done.returncode != 0:
                    raise ValueError((done.stderr or b"").decode("utf-8", "replace").strip()
                                     or "the machine did not answer")
                listing = json.loads(done.stdout)
                out["mark"] = rulz_proof.mark_of(listing)
                seen.clear()
                return listing, rulz_proof.verdict(self._sort_out(listing, recs, tests), place, seen)
            listing, found = ask()
            known = {e["path"]: e for e in listing["files"]}
            wanted: dict[Path, list[dict]] = {}
            for m in found["missing"]:
                if m["size"] is not None:  # (else the machine could not read it)
                    wanted.setdefault(root(m["path"]), []).append(known[m["path"]])
            if wanted:
                broken = []  # (every folder gets its turn, and each one's trouble is told)
                for dest, entries in wanted.items():
                    try:
                        self._fetch_missing(target, str(listing["base"]), entries, dest, iid, out["kept"])
                    except (Exception, SystemExit) as e:  # noqa: BLE001
                        broken.append(e)
                if broken:
                    raise ValueError("; ".join(str(e) or type(e).__name__ for e in broken))
                found = ask()[1]
            out.update(found)
            if out["proven"]:
                out["here"] = uuid.uuid4().hex
                self._proven[iid] = (out["here"], seen)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            out["proven"], out["error"] = False, clean(str(e) or type(e).__name__)
        out.update(missing_count=len(out["missing"]), missing=out["missing"][:KEPT_NAMES],
                   left_out=out["left_out"][:KEPT_NAMES], foreign=out["foreign"][:KEPT_NAMES],
                   kept=out["kept"][:KEPT_NAMES], at=self.now())
        watch["over"] = True
        return out

    def _started_there(self, iid: int, every: bool) -> tuple[dict, set]:
        """The runs ({job: record}) and the LoRA tests on a machine that this app's sends started."""
        sends = [x for x in self._peek() if x["instance"] == iid and (every or x.get("flow"))]
        ids = {x["id"] for x in sends}
        recs = {r["job"]: r for r in reversed(self.fleet.runs(instance=iid))  # (the newest of a name)
                if r.get("send") in ids or r.get("entry") in ids}
        return recs, {t for x in sends if x.get("flow") for t in x["flow"]["tests"]}

    @staticmethod
    def _sort_out(listing, recs: dict, tests: set) -> dict:
        return rulz_proof.sort_out(listing, recs, tests)

    def _fetch_missing(self, target, base: str, entries: list[dict], dest: Path, iid: int,
                       kept: list[str] | None = None) -> list[str]:
        """Fetch files into a folder of their own, and move those that are what the machine has to their places, also
        when the fetch broke off (which is raised after that). A file of this PC that differs is never written over: it
        stays beside (rulz_proof.put_in_place), and its name there is added to `kept`, which is returned. One that
        arrived whole and cannot be moved (its place is in use, or not writable) stays in that folder, which the error
        names, and the next proof tries again."""
        stage, errors, stay = dest / f".proof-{self.ids.path(iid)}", [], {}
        kept = [] if kept is None else kept

        def settle(todo):
            """Move what is whole; what is not is still missing."""
            left = []
            for e in todo:
                self._proof_step(iid)
                if rulz_proof.why_not(stage / e["path"], e["size"], e["sha256"]):
                    left.append(e)  # (it did not arrive whole: the next comparison names it)
                    continue
                try:
                    beside = rulz_proof.put_in_place(stage / e["path"], dest / e["path"])
                except OSError as problem:
                    stay[stage / e["path"]] = problem.strerror or type(problem).__name__
                    continue
                if beside:
                    kept.append(e["path"].rpartition("/")[0] + "/" + beside if "/" in e["path"] else beside)
            return left

        def tidy():
            if not stay:
                shutil.rmtree(stage, ignore_errors=True)
            for base, _, names in os.walk(stage, topdown=False):
                for path in {Path(base) / name for name in names} - stay.keys():
                    with suppress(OSError):
                        path.unlink()
                with suppress(OSError):  # (not empty)
                    os.rmdir(base)
        if stage.is_dir():  # left by an earlier proof: what arrived whole then is not fetched again
            entries = settle(entries)
            tidy()
        if entries:
            stage.mkdir(parents=True, exist_ok=True)
            self._proof_step(iid, stage)
            try:
                self.fleet.fetch(target, base, [e["path"] for e in entries], stage)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                errors.insert(0, e)
            settle(entries)
            tidy()
        if stay:
            text = f"{len(stay)} fetched {'files' if len(stay) > 1 else 'file'} could not be put in place " \
                   f"({next(iter(stay.values()))}) and {'are' if len(stay) > 1 else 'is'} in {stage}"
            raise ValueError("; ".join([text, *(str(e) or type(e).__name__ for e in errors)]))
        if errors:
            raise errors[0]
        return kept

    def _proof_step(self, iid: int, folder: Path | None = None) -> None:
        """The proof of a machine came one step further, and (with `folder`) is fetching into that folder now."""
        watch = self._proving.get(iid)
        if watch is not None:
            watch["steps"] += 1
            if folder is not None:
                watch["folders"].append(folder)

    @staticmethod
    def _say_alive(target) -> None:
        """Hashing and fetching use no GPU: the idle watchdog is told that somebody is there."""
        try:
            target.agent("watchdog", "alive", timeout=30)
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError):
            pass

    def _proof_stuck(self, iid: int, started: float) -> str:
        """One look at a proof that is going on: "" while it may go on, else why it is given up. It may take as long as
        it needs while it moves (a step of it, or bytes that arrive), but not into the machine's own hour limit."""
        now, watch = self.now(), self._proving.get(iid)
        moved = started
        if watch is not None:
            seen = (watch["steps"], sum(map(_bytes_below, list(watch["folders"]))))
            if seen != watch["seen"]:
                watch.update(seen=seen, at=now)
            moved = max(started, watch["at"])
            if now - watch["told"] >= ALIVE_EVERY:
                watch["told"] = now
                try:
                    self._say_alive(self.fleet.remote_for(self._fleet_inst(iid)))
                except (Exception, SystemExit):  # noqa: BLE001  (the proof itself says what is wrong)
                    pass
        if now - moved > PROOF_LIMIT:
            return f"checking its files took too long: nothing moved for {int(PROOF_LIMIT // 60)} minutes"
        ends = next((x["flow"]["ends_at"] for x in self._peek() if x["instance"] == iid and x.get("flow")), None)
        if ends and ends - now <= PROOF_RESERVE and now - started > PROOF_RESERVE:
            return "its hour limit came near while its files were compared with this PC"
        return ""

    def _unchanged(self, iid: int, mark: str, here: str) -> bool | None:
        """Whether a proof still holds, asked right before the delete: output/ on the machine is what it was made from,
        by names, sizes and times (None: it did not answer), and the files of this PC it read (`here`: its name) are
        the same ones. A run can start and end while a proof is still good, and files here can go."""
        same = self._unchanged_there(iid, mark)
        if not same:
            return same
        name, seen = self._proven.get(iid) or ("", {})
        return bool(here) and name == here and rulz_proof.still_here(seen)

    def _unchanged_there(self, iid: int, mark: str) -> bool | None:
        try:
            done = self.fleet.remote_for(self._fleet_inst(iid)).agent("proof", "--list", timeout=60)
        except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError, ValueError):
            return None
        if done.returncode in (remote.SSH_FAILED, remote.TIMED_OUT):
            return None
        try:
            return done.returncode == 0 and bool(mark) and rulz_proof.mark_of(json.loads(done.stdout)) == mark
        except ValueError:
            return False

    @staticmethod
    def _unproven(files: dict) -> str:
        """Why a machine is stopped and not deleted, with the first names."""
        text = rulz_proof.named(files["missing"], files["foreign"])
        more = files["missing_count"] - len(files["missing"])
        return clean("Not every file is proven to be on this PC: " + (files["error"] or text or "no reason was given")
                     + (f"; and {more} more" if more > 0 else ""))

    def _flow_check(self, iid: int, ids: list[str]) -> None:
        """_dcheck for a destroy chosen by hand on a machine a workflow used: the proof decides."""
        files = self._prove(iid, every=True)
        result = {"state": "done", "no_foreign": not files["foreign"], "tests_empty": True, "tree_ok": files["proven"],
                  "at": files["at"], "mark": files["mark"], "here": files["here"]}
        for sid in ids:
            if files["kept"]:
                self._warn(sid, "kept", "Files on this PC that differed from the machine's were kept beside them: "
                                        + ", ".join(files["kept"][:5])
                                        + (f" and {len(files['kept']) - 5} more" if len(files["kept"]) > 5 else ""))
            self._mut(sid, lambda x: x.update(dcheck=result))

    # ---- ending a rental

    def _new_end(self, then: str, auto: str | None = None) -> dict:
        """An ending as it is saved, before anything is done for it; _endings() carries it out. `auto`: who decided it
        when nobody asked: "failed" and "cancel" (the send ended early: a machine that nothing is on is deleted, any
        other is stopped) or "after" (the send's own `then`, when its run is over)."""
        return {"id": uuid.uuid4().hex[:8], "then": then, "auto": auto, "state": "going", "text": "", "error": None,
                "asked": self.now(), "next": 0, "stopping": False, "told": None, "ran": False, "wait_since": None,
                "tries": 0, "proofs": 0, "proof": None, "blocked": None, "doubt": None, "gone": False}

    def end_rental(self, key: str, then: str, confirm: int | None = None) -> dict:
        """End the machine of a start key: "stop" it; "delete" it, but only when every file in output/ is proven to be
        on this PC, else stop it and name what is missing; or "delete-anyway", with the files on it, for good (only from
        the user's own click: `confirm` is the instance id their question named). Saves the request and returns
        ending(key) at once; tick() of whichever process runs the sends does it. A send that was still going ends with
        it, and a rent that was not sent yet is not sent. The same request again changes nothing; another one takes its
        place. Raises SendBusy while an older program runs the sends, SendError for a key this app does not know."""
        if then not in ENDINGS:
            raise SendError("End a rental with stop, delete or delete-anyway.")
        self._not_an_older_holder()
        s = self._flow_send(key)
        if s is None:
            raise SendError(f"No rental {key!r}.")
        if then == "delete-anyway" and (s["instance"] is None or confirm != s["instance"]):
            raise SendError("Deleting a machine with files that are not here needs the user's yes for that machine.")

        def change(x):
            old = x["flow"]["end"]
            if old and old["then"] == then and old["state"] == "going" and not old["auto"]:
                return
            x["flow"]["end"] = self._new_end(then)
        self._mut(s["id"], change)
        return self.ending(key)

    def ending(self, key: str) -> dict | None:
        """How the ending of a rental stands: {"then", "state": "going" | "done" | "failed", "text", "error": None |
        "files-missing" | "not-deleted" | "unclear", "missing": [{"path", "size", "why"}], "missing_count", "left_out":
        [{"what", "why", "files", "size"}], "foreign", "kept", "rental": rental(key)}. "failed": the machine still
        exists although a delete was asked for, or nobody knows whether there is one. None: there is none, neither
        asked for with end_rental() nor begun by the send itself (its `then`, a failure, a cancel)."""
        s = self._flow_send(key)
        end = s and s["flow"]["end"]
        if not end:
            return None
        files = s["flow"]["files"] or {}
        return {**{k: end[k] for k in ("then", "state", "text", "error")}, "missing": files.get("missing") or [],
                "missing_count": files.get("missing_count") or 0, "left_out": files.get("left_out") or [],
                "foreign": files.get("foreign") or [], "kept": files.get("kept") or [], "rental": self.rental(key)}

    def _flow_watch(self) -> None:
        """What must be true of every workflow's send, whatever was cut short: one that ended early and has a machine
        has an ending, one whose machine turned up late too, "gone" is taken back when vast.ai lists the machine (an
        ending that said so begins again), and what follows an ending is done."""
        for s in copy.deepcopy([x for x in self._peek() if x.get("flow")]):
            with self._apart(s["id"]):
                self._flow_look(s)

    def _flow_look(self, s: dict) -> None:
        sid, iid = s["id"], s["instance"]
        if iid is None and s["state"] in FINAL:
            rental = next((r for r in self.market.rentals() if r.get("send") == sid and not r.get("destroyed")), None)
            if rental is not None:
                self._adopt_rental(sid, rental)
                s = self._raw(sid) or s
                iid = s["instance"]
        if iid is None:
            return
        row = self._rows().get(iid)
        if row is not None:
            s = self._flow_listed(s, row)
        elif s["flow"]["over"]:
            return self._settle_over(s)
        f = s["flow"]
        if not f["answered"] and (self.fleet.snapshots().get(str(iid)) or {}).get("ok"):
            self._mut(sid, lambda x: x["flow"].update(answered=True))
        if f["released"] and self._fleet_inst(iid).get("reserved") == sid:
            self._release_reserved(s)
        if s["state"] in FINAL and not f["over"] and self._gone(s):
            self._over(sid)
        elif s["state"] in ("failed", "cancelled") and not f["over"] and (
                not f["end"] or f["end"]["error"] == "unclear"):
            self._mut(sid, lambda x: x["flow"].update(end=self._new_end("stop", "failed"), released=False))

    def _flow_listed(self, s: dict, row: dict) -> dict:
        """vast.ai lists the machine of this send: it is not gone, whatever was said before. An ending that called it
        gone begins again, in the same write that takes that back, unless somebody used or started the machine since.
        The user's yes to a delete with the files on it was for what was there then: a machine that runs is proven. Also
        keeps when it was last seen running (once a minute), and how much of the hour limit is left while it rests."""
        sid, iid, now, f = s["id"], s["instance"], self.now(), s["flow"]
        self._settled.discard(sid)
        self.market.rental_back(iid)  # (on every look: the two files cannot be written in one go)
        end, resting, up, time_ = f["end"] or {}, self._rests(row), self._up(row), {}
        again = bool(end.get("gone")) and end["state"] != "going"
        # (vast.ai's start time is only compared with itself: its clock is not this PC's)
        began, was = row.get("started"), f.get("began")
        used = again and (any(x["instance"] == iid and x["id"] != sid and x["created"] > end["asked"]
                              for x in self._peek()) or
                          any((r.get("started") or 0) > end["asked"] for r in self.fleet.runs(instance=iid)) or
                          bool(began and was and abs(began - was) > 60) or
                          (self.market.started_at(iid) or 0) > end["asked"])
        notes = {"began": began} if began and began != was else {}
        if up:
            self._ran_seen[iid] = now
            if now - (f.get("ran_seen") or 0) >= 60:
                notes["ran_seen"] = now
        if f["ends_at"] and resting and f.get("left") is None:
            time_["left"] = 0.0 if f.get("spent") else max(0.0, f["ends_at"] - self._last_ran(iid, f))
        elif f["ends_at"] and up and f.get("left") is not None:  # (none left: the time to save files)
            left = f["left"] - CAP_PER_START
            time_.update(ends_at=now + (left if left > 0 else 60.0 * rulz_boot.CAP_WINDOW), ends_seen=now, left=None)
        elif f["ends_at"] and up:  # the Fleet's looks go on when no send asks the machine any more
            snap = self.fleet.snapshots().get(str(iid)) or {}
            if snap.get("ok") and (snap.get("polled") or 0) > (f.get("ends_seen") or 0):
                said = self._hours(rulz_boot.timer_state(snap.get("boot_timer")), snap["polled"])
                if said and (abs(said["ends_at"] - f["ends_at"]) > 60 or said.get("spent", False) != bool(f.get("spent"))):
                    time_ = said
        if not (f["over"] or not f["listed"] or again or time_ or notes):
            return s
        if f["over"] and not f["released"]:
            self._ensure_reserved(s)  # (a machine that is held goes on being held)

        def change(x):
            flow = x["flow"]
            flow.update({**time_, **notes}, listed=True, over=False)
            if again and flow["end"] and flow["end"]["id"] == end["id"]:
                if used:
                    flow["end"]["gone"] = False
                else:
                    then = "delete" if end["then"] == "delete-anyway" and not resting else end["then"]
                    flow["end"] = self._new_end(then, end["auto"])
        return self._mut(sid, change) or s

    @contextmanager
    def _apart(self, sid: str):
        """One send's trouble (vast.ai or a file did not answer, a bug) must not keep another one's machine running: it
        is noted, and the next look tries again."""
        try:
            yield
        except (Exception, SystemExit) as e:  # noqa: BLE001
            if not isinstance(e, MarketError):
                self.errors.append(f"{sid}: {e!r}")
            try:
                s = self._raw(sid)
                if s is not None and s["flow"]["end"]:
                    self._end_set(s, text=clean(getattr(e, "message", "") or f"Internal error: {type(e).__name__}"),
                                  next=self.now() + LOOK_EVERY)
            except SendError:
                pass

    def _over(self, sid: str) -> None:
        """The machine is gone for good (_gone)."""
        s = self._mut(sid, lambda x: x["flow"].update(over=True))
        if s is not None:
            self._settle_over(s)

    def _settle_over(self, s: dict) -> None:
        """What follows from `over`, once per process: a program that was closed in between left some of it."""
        if s["instance"] is not None and s["id"] not in self._settled:
            self.market.rental_gone(s["instance"])
            self._release_reserved(s)
            self._settled.add(s["id"])

    def _endings(self) -> None:
        self._flow_watch()
        going = [x for x in self._peek() if ((x.get("flow") or {}).get("end") or {}).get("state") == "going"]
        for s in copy.deepcopy(going):
            if self.now() >= s["flow"]["end"]["next"]:
                with self._apart(s["id"]):
                    self._end_look(s)

    def _end_set(self, s: dict, **fields) -> bool:
        """Change the ending `s` was read with. False when it is over or another one was asked for meanwhile."""
        went = []

        def change(x):
            end = x["flow"]["end"] or {}
            if end.get("state") == "going" and end["id"] == s["flow"]["end"]["id"]:
                end.update(fields)
                went.append(True)
        self._mut(s["id"], change)
        return bool(went)

    def _end_finish(self, s: dict, text: str, error: str | None = None, over: bool = False) -> None:
        """The ending is over. The machine, if it still exists, is no longer the workflow's: the queue and sends made by
        hand may use it. (end_rental() can still be asked again.) All of that is one write; what follows from it is done
        again by _flow_look() and _after_runs() when this program ends in between."""
        sid, went = s["id"], []

        def change(x):
            end = x["flow"]["end"] or {}
            if end.get("state") == "going" and end["id"] == s["flow"]["end"]["id"]:
                end.update(state="failed" if error else "done", text=clean(text), error=error, gone=over)
                x["flow"].update(released=True, over=over)
                went.append(True)
        self._mut(sid, change)
        if not went:
            return
        if over:
            self._settle_over(s)
        self._release_reserved(s)
        self._finish_after(sid)

    def _finish_after(self, sid: str) -> None:
        """A send whose own `then` was carried out is done."""
        s = self._raw(sid)
        end = s and s["flow"]["end"]
        if not end or end["state"] == "going" or s["state"] in FINAL or s["step"] != "after":
            return
        if end["error"]:
            self._warn(sid, "ending", end["text"])
        self._mut(sid, lambda x: None if end["text"] in x["result"] else x.update(
            result=(x["result"] + " " + end["text"]).strip()))
        self._advance(sid, "after", end["text"])

    def _end_look(self, s: dict) -> None:
        """One step of an ending."""
        sid, iid, end, now = s["id"], s["instance"], s["flow"]["end"], self.now()
        if s["state"] not in FINAL and end["auto"] != "after":
            self._end_send(sid)
        if iid is None:
            return self._end_unrented(s)
        row = self._row(iid)
        if row is None:
            if self._gone(s):
                if end["told"]:
                    self._event("instance_destroyed_after_run", instance=iid, sends=[sid])
                return self._end_finish(s, "The machine was deleted." if end["told"] else
                                        "The machine is no longer on your vast.ai account.", over=True)
            return self._end_set(s, next=now + LOOK_EVERY, **({} if end["told"] else {
                "text": "vast.ai does not list the machine just now"}))
        if s["flow"]["released"] and iid not in self._rows():  # (the Fleet calls its runs lost: a user's may go on there)
            return self._end_set(s, next=now + LOOK_EVERY, text="vast.ai does not list the machine just now")
        resting = self._rests(row)
        if end["told"] and self._up(row) and self._rows_ok and self._seen_at(iid) > end["told"]:  # (read since then)
            if not end.get("ran") and not self._end_set(s, ran=True):
                return None
            end["ran"] = True
        if end["told"] and now - end["told"] < END_AGAIN:
            return self._end_set(s, next=now + LOOK_EVERY)
        if resting and not self._rows_ok:  # the list could not be read: the old one may be from before its start
            return self._end_set(s, next=now + LOOK_EVERY)
        if end["stopping"]:
            if resting:
                return self._end_finish(s, end["text"], end["error"])
            if not self._stopping(iid):  # (a stop on record is followed and asked again by _follow_stops)
                self._request_stop(iid, [sid], after_run=False)
                self._end_set(s, next=now + END_AGAIN)
            return None
        others = [x for x in self._peek() if x["instance"] == iid and x["state"] not in FINAL and x["id"] != sid]
        if s["flow"]["released"] and (others or any(r.get("state") == "running"
                                                    for r in self.fleet.runs(instance=iid))):
            return self._end_finish(s, "The machine is in use by a run that is not this workflow's, so it was left "
                                       "alone.", "not-deleted")
        if end["then"] == "delete-anyway" or (end["told"] and resting and self._still_proven(s)):
            return self._end_destroy(s)
        if end["then"] == "stop" and not end["auto"]:
            return self._end_stop(s, STOPPED, None)
        if (end["proof"] or {}).get("state") == "going" and not resting:
            return self._end_proof(s)  # (a machine that sends its files may answer nothing else for a while)
        if end.get("blocked") and not resting and not (self._proving.get(iid) or {"over": True})["over"]:
            return self._end_behind(s)  # (nor while it does so for an ending that this one replaced)
        unused = "no" if end["auto"] == "after" else self._never_used(s, resting)
        if unused == "yes":
            return self._end_destroy(s)
        delete = end["then"] == "delete"
        if resting:
            if not delete:
                return self._end_finish(s, STOPPED)
            return self._end_finish(s, "The machine is stopped, so its files cannot be compared with this PC, and it is "
                                       "not started for that. Only its disk still bills.", "files-missing")
        if end["auto"] == "cancel" and unused == "no":
            return self._end_stop(s, STOPPED, None)
        facts = self._after_facts(iid, [s], others, "stop")
        wait = [text for name, text in CONDITIONS if not facts.get(name)]
        if unused == "wait" and not wait:
            wait = ["the machine does not answer"]
        if wait:
            since = end["wait_since"] or now
            # what somebody asked for waits ten minutes. What nobody asked for waits for whatever is going on there (the
            # machine's own hour limit ends that), but not for ever for a machine that does not answer
            patience = END_WAIT if end["auto"] in (None, "failed", "cancel") else AFTER_WAIT
            if now - since >= patience and not (end["auto"] and facts["reachable"]):
                text = "; ".join(wait)
                return self._end_stop(s, f"The machine was stopped, not deleted: {text}." if delete else
                                      f"{STOPPED} It was not waited for any longer: {text}.",
                                      "not-deleted" if delete else None)
            if end["auto"] and facts["reachable"]:
                since = None
            return self._end_set(s, wait_since=since, text="waiting: " + "; ".join(wait), next=now + LOOK_EVERY)
        if not delete:
            state = rulz_boot.timer_state(self._look(iid).get("boot_timer"))
            if end["auto"] == "failed" and rulz_boot.cap_window(state) and not state["stop_failed"]:
                if state["proof"] == rulz_boot.PROOF_OK:
                    return self._end_finish(s, "The machine used up its hour limit and was started again, to save its "
                                               "files. It stops itself.")
                doubt = end.get("doubt") or now  # (vast.ai refuses a good key now and then)
                if state["proof"] != rulz_boot.PROOF_NEVER and now - doubt < END_WAIT:
                    return self._end_set(s, doubt=doubt, next=now + LOOK_EVERY, text="waiting: the machine could not "
                                         "reach vast.ai with its own key yet, so it could not stop itself")
            return self._end_stop(s, STOPPED, None)
        return self._end_proof(s)

    def _still_proven(self, s: dict) -> bool:
        """Whether a delete that vast.ai took and did not do may be asked again for a machine that rests now, where
        nothing can be compared any more: right after the first one, when nobody saw it run since, and with the files of
        this PC as the proof read them. After a restart nobody knows, also for a machine that was never used and so
        had no proof."""
        iid, end = s["instance"], s["flow"]["end"]
        if end.get("ran") or self.now() - end["told"] > PROOF_HOLDS:
            return False
        if not end["proof"]:
            return end["id"] in self._deletes
        name, seen = self._proven.get(iid) or ("", {})
        return bool(name) and name == (s["flow"]["files"] or {}).get("here") and rulz_proof.still_here(seen)

    def _end_behind(self, s: dict) -> None:
        """The proof of an ending that this one replaced still goes on, and there is one at a time: this one waits for
        it, but no longer than for its own."""
        iid, end, now = s["instance"], s["flow"]["end"], self.now()
        blocked = end.get("blocked") or now
        if not self._end_set(s, proof=None, proofs=end["proofs"], blocked=blocked, next=now + LOOK_EVERY,
                             text="waiting for an earlier comparison of its files to end"):
            return
        stuck = self._proof_stuck(iid, blocked)
        if stuck:
            self._end_stop(s, f"The machine was stopped, not deleted: {stuck}.", "files-missing")

    def _end_proof(self, s: dict) -> None:
        """The last part of a delete, on a machine where nothing goes on: the proof, then the delete."""
        sid, iid, end, now = s["id"], s["instance"], s["flow"]["end"], self.now()
        proof = end["proof"] or {}
        if proof.get("state") == "going":
            stuck = self._proof_stuck(iid, proof["started"])
            if stuck:
                return self._end_stop(s, f"The machine was stopped, not deleted: {stuck}.", "files-missing")
            return self._end_set(s, next=now + LOOK_EVERY)
        if proof.get("state") == "done" and not proof["proven"]:
            return self._end_stop(s, "The machine was stopped, not deleted. " + self._unproven(s["flow"]["files"]),
                                  "files-missing")
        if proof.get("state") == "done" and now - proof["at"] <= PROOF_HOLDS:
            same = self._unchanged(iid, s["flow"]["files"]["mark"], s["flow"]["files"].get("here") or "")
            if same:
                return self._end_destroy(s)
            if same is None:
                return self._end_set(s, next=now + LOOK_EVERY)
        if end["proofs"] >= END_TRIES:
            return self._end_stop(s, "The machine was stopped, not deleted: its files kept changing while they were "
                                     "compared with this PC.", "files-missing")
        self._end_set(s, proof={"state": "going", "started": now}, proofs=end["proofs"] + 1, wait_since=None,
                      text="comparing the files on the machine with this PC")

        def work():
            files = self._prove(iid)

            def change(x):
                if x["flow"]["end"] and (x["flow"]["end"]["proof"] or {}).get("started") == now:
                    files["kept"] = [*((x["flow"]["files"] or {}).get("kept") or []), *files["kept"]][:KEPT_NAMES]
                    x["flow"]["files"] = files
                    x["flow"]["end"]["proof"] = {"state": "done", "proven": files["proven"], "at": files["at"]}
            self._mut(sid, change)
        if self.executor(iid, ("proof", iid), work) is False:
            self._end_behind(s)
        elif end.get("blocked"):
            self._end_set(s, blocked=None)
        return None

    def _end_send(self, sid: str) -> None:
        """A send that is still going ends when its machine does."""
        with self._guard:
            self._cancel.setdefault(sid, threading.Event()).set()
        self._mut(sid, self._ended_by_workflow)
        self._unqueue(sid)

    def _ended_by_workflow(self, x: dict) -> None:
        x["state"], x["error"], x["countdown_at"] = "cancelled", "Ended by its workflow.", None
        row = x["steps"].get(x["step"])
        if row is not None and row["state"] == "going":
            row.update(state="failed", ended=self.now(), text="Ended by its workflow.")

    def _end_unrented(self, s: dict) -> None:
        """An ending for a rent that was not sent yet (_asked refuses it then) or whose answer never came: a machine
        that turns up under its label is ended too."""
        sid = s["id"]
        renting = self._renting(s)  # (looked at first, and the intent before the rentals: see _do_rent)
        intent = next((i for i in self.market.intents() if i.get("send") == sid), None)
        rental = next((r for r in self.market.rentals() if r.get("send") == sid), None)
        if rental is not None:
            self._adopt_rental(sid, rental)
            return
        if intent is None and renting:
            self._end_set(s, text="the rent is being called off", next=self.now() + LOOK_EVERY)
        elif intent is None:
            self._end_finish(s, NOT_RENTED, over=True)
        elif intent["state"] == "unresolved" and not self.market.check_intent(intent["label"])["found"]:
            self._end_finish(s, f"It is not known whether a machine was rented: vast.ai lists none labelled "
                                f"{intent['label']}.", "unclear")
        else:
            self._end_set(s, text="checking your vast.ai account for the rent", next=self.now() + LOOK_EVERY)

    def _end_stop(self, s: dict, text: str, error: str | None) -> None:
        """Stop the machine. It counts as stopped when vast.ai's list says so (_end_look)."""
        if not self._end_set(s, stopping=True, told=None, text=clean(text), error=error):
            return
        self._request_stop(s["instance"], [s["id"]], after_run=s["flow"]["end"]["auto"] == "after")

    def _end_destroy(self, s: dict) -> None:
        """Ask vast.ai to delete the machine. It counts as deleted when the list no longer has it (_end_look); while it
        does, it is asked again."""
        end, now = s["flow"]["end"], self.now()
        if end["tries"] >= END_TRIES:
            return self._end_stop(s, end["refused"] if end.get("refused") else
                                  "The machine was stopped, not deleted: vast.ai took the request but still lists it.",
                                  "not-deleted")
        if not self._end_set(s, tries=end["tries"] + 1):
            return None
        try:
            self.market.destroy(s["instance"], require_rental=True)
        except MarketError as e:
            if e.kind == "gone":  # (its own page and the list say so: the next looks at the list decide)
                return self._end_set(s, tries=end["tries"], next=now + LOOK_EVERY)
            text = clean(f"The machine was stopped, not deleted: {e.message}")
            if e.definite:
                return self._end_stop(s, text, "not-deleted")
            return self._end_set(s, refused=text, next=now + LOOK_EVERY,
                                 text=clean(f"vast.ai did not delete it yet: {e.message}"))
        self._deletes.add(end["id"])
        self._pages.pop(s["instance"], None)  # (what its page said before this says nothing about the delete)
        self._end_set(s, told=now, ran=False, text="vast.ai was told to delete the machine", next=now + LOOK_EVERY)
        return None

    # ---------------------------------------------------------------- stops

    def _request_stop(self, iid: int, send_ids: list[str], after_run: bool) -> str:
        """Stop an instance and follow the stop (non-blocking: tick() looks again every 2 minutes). "requested",
        "already" (vast.ai says it is stopped and stays so) or "failed" (kept: tick() asks again every 2 minutes)."""
        iid = self.ids.parse(iid)
        row = self._rows(fresh=True).get(iid)
        if self._rows_ok and self._rests(row):
            return "already"  # (a list that could not be read now may still show it at rest from before its start)
        now = self.now()

        def keep(failed: bool, alerted: bool) -> None:
            with self._edit() as data:
                self._mark_stop(data, iid)
                known = next((x for x in data["stops"] if x["instance"] == iid), None)
                if known is None:
                    data["stops"].append({"instance": iid, "requested": now, "next": now + STOP_EVERY,
                                          "alerted": alerted, "after_run": after_run, "sends": list(send_ids),
                                          "sent_at": None if failed else now, "failed": failed,
                                          "waited": failed and self._waits(row)})
                else:
                    known["after_run"] = known["after_run"] or after_run
                    known["failed"] = failed and known.get("failed", True)
                    known["alerted"] = known["alerted"] or alerted
                    if not failed:
                        known.update(sent_at=now, waited=False, taken=now)
        try:
            self.market.stop(iid)
        except MarketError as e:
            if e.kind == "gone" and self._rows_ok and iid not in self._rows(fresh=True):
                if self._confirmed_gone(iid):
                    return "already"
                keep(True, False)  # (one answer is no proof: asked again until it is clear)
                return "requested"
            text = f"Stopping instance {iid} failed: {e.message} It still bills: stop it on vast.ai now."
            for sid in send_ids:
                self._warn(sid, "stop", text)
            self._event("send_alert", instance=iid, error=clean(text))
            keep(True, True)
            return "failed"
        keep(False, False)
        return "requested"

    def _follow_stops(self) -> None:
        """Every stop on record: a failed request is sent again every 2 minutes; an accepted one is looked at every 2
        minutes until vast.ai reports the instance as stopped, sent again every 10 minutes while it says something else,
        and alerted once. While vast.ai says nothing about its state it is only looked at."""
        now = self.now()
        for stop in [x for x in self._read_stops() if x["next"] <= now]:
            iid = stop["instance"]
            row = self._row(iid)
            waited = self._waited(stop, row)
            if self._stale_stop(stop, row):
                with self._edit() as data:
                    data["stops"] = [x for x in data["stops"] if x["instance"] != iid]
                continue

            def update(**fields):
                with self._edit() as data:
                    for x in data["stops"]:
                        if x["instance"] == iid:
                            x.update(fields)
            if not any(x["instance"] == iid and x["requested"] == stop["requested"] for x in self._read_stops()):
                continue  # started on purpose while this looked (clear_stop)
            if stop.get("failed"):
                try:
                    self.market.stop(iid)
                except MarketError as e:
                    if e.kind == "gone" and self._confirmed_gone(iid):
                        with self._edit() as data:
                            data["stops"] = [x for x in data["stops"] if x["instance"] != iid]
                    else:
                        update(next=now + STOP_EVERY, waited=waited)
                    continue
                update(failed=False, sent_at=now, next=now + STOP_EVERY, waited=False, taken=now)
                continue
            row = self._row(iid, fresh=True)
            alert = not stop["alerted"] and now - stop["requested"] >= STOP_LIMIT
            if row is None and not self._confirmed_gone(iid):  # not listed: unclear, not proof
                alert = alert and not stop.get("unclear")  # (said once; that it still runs is said all the same)
                update(next=now + STOP_EVERY, unclear=bool(stop.get("unclear") or alert))
                if alert:
                    self._stop_alert(stop, f"Instance {iid} was told to stop but vast.ai does not say whether it has, "
                                           f"{int(STOP_LIMIT // 60)} minutes later. It may still bill: look at it on "
                                           "vast.ai.")
                continue
            if self._rests(row) and not self._rows_ok:
                update(next=now + STOP_EVERY)  # the list could not be read: the old one may be from before its start
                continue
            if row is None or self._rests(row):
                with self._edit() as data:
                    data["stops"] = [x for x in data["stops"] if x["instance"] != iid]
                for sid in stop["sends"]:
                    self._warn(sid, "stop", None)
                if stop["after_run"]:
                    self._event("instance_stopped_after_run", instance=iid, sends=stop["sends"])
                continue
            if not any(x["instance"] == iid and x["requested"] == stop["requested"] for x in self._read_stops()):
                continue  # started on purpose while this looked (clear_stop)
            unclear = rulz_market.at_rest(row) is None and not self._up(row)
            resend = not unclear and now - (stop.get("sent_at") or stop["requested"]) >= STOP_LIMIT
            if resend:
                try:
                    self.market.stop(iid)
                except MarketError:
                    pass
            update(next=now + STOP_EVERY, alerted=stop["alerted"] or alert, **({"sent_at": now} if resend else {}))
            if alert:
                self._stop_alert(stop, (
                    f"Instance {iid} was told to stop but vast.ai still reports it "
                    f"{'running' if self._up(row) else 'as ' + row['status']} after {int(STOP_LIMIT // 60)} minutes. "
                    + ("It is still billing: stop it on vast.ai now." if self._up(row) else
                       "It may bill again: look at it on vast.ai.")))

    def _stop_alert(self, stop: dict, text: str) -> None:
        for sid in stop["sends"]:
            self._warn(sid, "stop", text)
        self._event("send_alert", instance=stop["instance"], error=text)

    def _read_stops(self) -> list[dict]:
        with self._locked():
            return copy.deepcopy(self._shared()["stops"])


def main(argv=None) -> int:
    """A read-only look: the sends on record."""
    manager = SendManager()
    print(json.dumps(manager.sends(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
