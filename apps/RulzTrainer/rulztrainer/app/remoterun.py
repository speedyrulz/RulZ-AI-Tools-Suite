"""Phase 6, slice S1: runs on vast.ai instances in the new UI (the relay; docs/new-ui-contract-p6-relay.md).

A `fleet:<key>` run (runs.FleetRun) answers its status, log tail, pictures, saved LoRAs and single files through a
Relay, one per mounted UI. The Relay never opens an ssh path of its own and never polls on a timer:
- the run's numbers come from what Fleet's ticker already writes (the run's record, snapshots.json);
- the capability of an instance comes from that snapshot's Trainer version (no call);
- richer data (the full status.json, the log tail, the LoRA listing, one picture or LoRA) is asked for only while a
  page looks, as a job on the instance's Fleet lane (Fleet.submit(iid, "io", ...)) through Fleet.remote_for and
  Fleet.fetch, so it shares the instance's one route and waits behind a running download rather than beside it;
- a request is answered at once from what is kept, with the connection state (live, stale, unreachable,
  instance_gone) and stale_since; a file not kept yet answers "pending" and comes in the background.

Everything the instance sends is hostile: every lane job checks the trainer's run id before and after (a job folder
used again by another run never serves that run's data), names and sizes are checked before anything is written,
files go to a bounded cache (size, count and age limits) under the Fleet's own folder, which is checked to lie
outside every downloads root (the cache is off when it does not), and eviction only deletes the cache's own opaque
names. Error texts pass through testroutes.redact (a vast.ai error can carry a request address with the key).

Nothing here changes a run but Stop run (Fleet.stop_run, bound to a server re-read of the run), Save now and Sample now
(one file the trainer takes after its current step) and Download now (Fleet.pull_now into the Fleet downloads folder, in
the background)."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .. import livereq
from ..history import cloud_of
from .answers import JSONResponse
from .common import num as _num
from .runs import FLEET_STATES, Run, RunFile, is_inside, safe_parts, split_id
from .security import ApiError

# ---------------------------------------------------------------- limits

RELAY_MIN_VERSION = (4, 0, 0)  # an instance's Trainer older than this (or of no known version): the summary only
LANE = "io"  # the Fleet lane of an instance the relay's jobs go to (its downloads' lane: one ssh path at a time)
REFRESH_EVERY = 10.0  # a viewed running run's full status and log are asked for again after this long
FINAL_EVERY = 300.0  # an ended run's (its files no longer change)
LORAS_EVERY = 30.0  # the LoRA listing of a running run
STALE_AFTER = 60.0  # data (or the Fleet's look) older than this is stale
BACKOFF_MAX = 300.0
UNREACHABLE_FAILS = 2  # relay jobs failed in a row before the run counts as unreachable
FILE_RETRY = 30.0  # a file whose fetch failed is asked for again after this long at the earliest
REFUSED_RETRY = 45.0  # a file refused (not listed, too large, cache off) is asked about again after this long
MISMATCH_RETRY = 60.0  # a run whose folder held another run id (or none yet) is checked again after this long
RUNS_KEPT = 64  # runs whose relay data is kept at once
PENDING_MAX = 64  # file fetches queued at once (all runs)
STATUS_MAX_BYTES = 16 * 2**20  # a full status.json from the instance
LOG_MAX_BYTES = 2 * 2**20
LISTING_MAX_BYTES = 8 * 2**20
LISTING_MAX_FILES = 20000
LIST_MAX = 5000  # items of one status list kept (the trainer caps its own lists at 2000)
NEST_DEPTH = 6  # status.json: deeper values are dropped
NEST_ITEMS = 500  # items of a list or keys of a dict below the top level
NEST_STRING = 4000  # characters of one string
NEST_TOTAL = 400_000  # values (strings, numbers, items) of one status kept in all
LOG_LINES, LINE_MAX = 2000, 4000
IMAGE_MAX_BYTES = 64 * 2**20
VIDEO_MAX_BYTES = 512 * 2**20
LORA_MAX_BYTES = 4 * 2**30
CACHE_MAX_BYTES = 8 * 2**30
CACHE_MAX_FILES = 4000
CACHE_MAX_AGE = 7 * 24 * 3600.0
DOWNLOAD_KINDS = ("logs", "probes", "samples", "maps", "best", "loras", "states")  # rulz_fleet.DOWNLOAD_KINDS
DOWNLOAD_DEFAULT = ["logs", "probes", "samples", "best"]
DRIVE_KINDS = ("samples", "maps", "best", "loras", "states")  # rulz_fleet.DRIVE_KINDS: the others stay on this PC
DESTINATIONS = ("pc", "drive", "both")  # rulz_fleet.DESTINATIONS
OLD_NOTE = "Update the Trainer on this instance to see everything: only the Fleet's summary of this run is shown."
UNKNOWN_NOTE = "Waiting for the Fleet's first look at this instance."
MISMATCH_NOTE = "This run's folder on the instance now holds another run: nothing of it is shown from there."
NO_ID_NOTE = ("This run's record has no run id, so its files on the instance cannot be told from another run's: only "
              "the Fleet's summary is shown.")
GONE_NOTE = "The instance is gone: only what was kept or downloaded on this PC is shown."
REMOTE_NOTE = "Not available for a run on a vast.ai instance."
# what a remote file may be (its type, its size cap, inline or a download); nothing else is fetched or served
REMOTE_TYPES = {".png": ("image/png", IMAGE_MAX_BYTES, True), ".jpg": ("image/jpeg", IMAGE_MAX_BYTES, True),
                ".jpeg": ("image/jpeg", IMAGE_MAX_BYTES, True), ".webp": ("image/webp", IMAGE_MAX_BYTES, True),
                ".mp4": ("video/mp4", VIDEO_MAX_BYTES, True), ".webm": ("video/webm", VIDEO_MAX_BYTES, True),
                ".safetensors": ("application/octet-stream", LORA_MAX_BYTES, False)}
PICTURE_FOLDERS = ("samples", "probes")
_OPAQUE = re.compile(r"^[0-9a-f]{40}\.[a-z0-9]{1,12}$")
_VERSION = re.compile(r"^\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?")


class RelayError(Exception):
    """A relay job that could not get its answer (its text is redacted before anybody sees it)."""


class Mismatch(Exception):
    """The run id in the job folder is not the record's: another run holds it now."""


_TOKEN = re.compile(r"(?<![A-Za-z0-9_-])(?=[A-Za-z0-9]*[0-9])(?=[A-Za-z0-9]*[a-z])(?=[A-Za-z0-9]*[A-Z])"
                    r"[A-Za-z0-9]{32,}(?![A-Za-z0-9_-])")  # (a long mixed-case key, as vastmodel._TOKEN)


def redact(text, limit: int = 300) -> str | None:
    """testroutes.redact (addresses, key=value secrets, long hex, paths, user@host, IPv4) plus long mixed-case
    letter-and-digit strings. None stays None."""
    from .testroutes import redact as _redact

    if text is None:
        return None
    out = _redact(text, limit * 2)
    return _TOKEN.sub("[hidden]", out or "")[:limit]


AGENT_TIMEOUT = 120.0  # rulz_remote.SHORT_CALL_TIMEOUT: a relay read never waits longer on a hung ssh
STDERR_MAX = 64 * 1024
NO_ANSWER_CODES = (255, 124)  # ssh's exit status when the connection dropped, and capped_agent's after its timeout


def _is_remote(target) -> bool:
    """Is this rulz_remote.Remote (a real ssh route)? Fakes in tests and the demo answer from their agent()."""
    return any(c.__name__ == "Remote" and c.__module__ == "rulz_remote" for c in type(target).__mro__)


def capped_agent(target, args: tuple, cap: int, *, retry: bool = True, timeout: float = AGENT_TIMEOUT):
    """rulz_agent on the instance with its output capped while it is read: on a real route (rulz_remote.Remote) the
    same ssh command Remote.agent runs, through Popen, the answer read in pieces and the process killed as soon as
    more than `cap` bytes came (or after `timeout`); never retried (a stop may have been delivered). A fake target
    answers from its agent(). Returns an object with stdout, stderr, returncode; raises RelayError past the cap."""
    def checked(done):
        if len(done.stdout or b"") > cap:
            raise RelayError(f"the instance sent more than {max(1, cap // 2**20)} MB for {args[0]}")
        return done

    if not _is_remote(target):
        return checked(target.agent(*args, retry=retry))
    rr = sys.modules[next(c.__module__ for c in type(target).__mro__ if c.__name__ == "Remote")]
    if rr.is_salad((getattr(target, "conn", None) or {}).get("id")):  # (its ssh has another inside, which could hold a pipe)
        return checked(target.agent(*args, retry=retry, timeout=timeout))
    cmd = target.command(f"{rr.PYTHON} - {shlex.join(args)}")
    program = rr.agent_program(None)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err = bytearray()
    timed_out = []

    def expire():
        timed_out.append(True)
        proc.kill()

    timer = threading.Timer(timeout, expire)
    timer.daemon = True

    def feed():
        try:
            proc.stdin.write(program)
            proc.stdin.close()
        except OSError:
            pass

    def drain_err():
        try:
            for chunk in iter(lambda: proc.stderr.read(8192), b""):
                if len(err) < STDERR_MAX:
                    err.extend(chunk[:STDERR_MAX - len(err)])
        except (OSError, ValueError):
            pass

    threading.Thread(target=feed, daemon=True).start()
    reader = threading.Thread(target=drain_err, daemon=True)
    reader.start()
    timer.start()
    out = bytearray()
    over = False
    try:
        while True:
            chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(65536)
            if not chunk:
                break
            if len(out) + len(chunk) > cap:
                over = True
                proc.kill()
                break
            out.extend(chunk)
    finally:
        timer.cancel()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        for f in (proc.stdout, proc.stderr):
            try:
                f.close()
            except OSError:
                pass
        reader.join(timeout=2)
    if over:
        raise RelayError(f"the instance sent more than {max(1, cap // 2**20)} MB for {args[0]}")
    if timed_out:
        return subprocess.CompletedProcess(cmd, 124, bytes(out), f"ssh gave no answer within {timeout:g} s".encode())
    return subprocess.CompletedProcess(cmd, proc.returncode if proc.returncode is not None else 124, bytes(out),
                                       bytes(err))


def pull_outcome(result, to: str) -> tuple[str | None, dict]:
    """(error or None, what it moved) of Fleet.pull_now's answer for that destination: {"fetched", "mb"} to this PC,
    {"to": "drive", "sent", "mb"} to Google Drive, and for both the PC's numbers with "to": "both" and "drive": {"sent",
    "mb"}."""
    r = result if isinstance(result, dict) else {}
    part = r.get("drive") if to == "both" and isinstance(r.get("drive"), dict) else None
    errors = []
    if r.get("error"):
        errors.append(f"This PC: {r['error']}" if to == "both" else str(r["error"]))
    if part and part.get("error"):
        errors.append(f"Google Drive: {part['error']}")
    if to == "drive":
        moved = {"to": "drive", "sent": _num(r.get("sent")), "mb": r.get("mb")}
    else:
        moved = {"fetched": r.get("fetched"), "mb": r.get("mb")}
    if part is not None:
        moved.update(to="both", drive={"sent": _num(part.get("sent")), "mb": _num(part.get("mb"))})
    return (" ".join(errors) or None), moved


def parse_version(text) -> tuple | None:
    m = _VERSION.match(str(text or ""))
    if not m:
        return None
    return tuple(int(x or 0) for x in m.groups())


def capability(snap: dict | None) -> str:
    """"full" (the relay may ask the instance), "old" (a Trainer before RELAY_MIN_VERSION or of no known version: the
    summary only) or "unknown" (no look at the instance yet)."""
    if not isinstance(snap, dict) or not snap:
        return "unknown"
    trainer = snap.get("trainer") if isinstance(snap.get("trainer"), dict) else {}
    version = parse_version(trainer.get("version"))
    if version is None:
        return "old"
    return "full" if version >= RELAY_MIN_VERSION else "old"


def _int(v) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):  # (OverflowError: Infinity)
        return None


def fleet_id(key: str) -> str:
    return f"fleet:{key}"


def remote_rel_ok(rel) -> str | None:
    """The kind of file a remote relative path names ("samples", "probes", "loras"), or None when the relay never
    fetches it: samples/<picture or clip>, probes/<picture>, <name>.safetensors at the top of the job folder."""
    parts = safe_parts(rel)
    if parts is None:
        return None
    suffix = os.path.splitext(parts[-1])[1].lower()
    if suffix not in REMOTE_TYPES:
        return None
    if len(parts) == 1:
        return "loras" if suffix == ".safetensors" else None
    if len(parts) == 2 and parts[0] in PICTURE_FOLDERS and suffix != ".safetensors":
        if parts[0] == "probes" and REMOTE_TYPES[suffix][0].startswith("video/"):
            return None
        return parts[0]
    return None


def remote_rel_of(value, job: str) -> str | None:
    """A path the trainer on the instance wrote (status.json), as a path in its job folder: samples/<name>,
    probes/<name>, a top-level file or folder (a LoRA, a state_* folder). None when it is none of these."""
    text = str(value or "")
    if not text or "\x00" in text or len(text) > 2048:
        return None
    parts = [p for p in re.split(r"[\\/]+", text) if p]
    if not parts:
        return None
    if len(parts) >= 2 and parts[-2] in PICTURE_FOLDERS:
        rel = "/".join(parts[-2:])
    elif len(parts) >= 2 and parts[-2] != job and parts[-2] not in ("output",):
        return None
    else:
        rel = parts[-1]
    return rel if safe_parts(rel) is not None else None


def _cap_lists(status: dict) -> dict:
    """An instance's status.json, bounded when it is read: top-level lists keep their last LIST_MAX items, nested
    lists and dicts their first NEST_ITEMS (the adapted rates' rows, lr_pools: all the trainer keeps), strings
    NEST_STRING characters, depth NEST_DEPTH, and NEST_TOTAL values in all (what is past a bound is left out), so a
    hostile status cannot make the kept copy or each clean() of it big."""
    budget = [NEST_TOTAL]

    def cap(v, depth: int, most: int = NEST_ITEMS):
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        if isinstance(v, str):
            return v[:NEST_STRING]
        if isinstance(v, list):
            if depth >= NEST_DEPTH:
                return []
            items = v[-LIST_MAX:] if depth == 1 else v[:most]
            out = []
            for i in items:
                c = cap(i, depth + 1)
                if budget[0] <= 0 and c is None:
                    break
                out.append(c)
            return out
        if isinstance(v, dict):
            if depth >= NEST_DEPTH:
                return {}
            out = {}
            for k, x in list(v.items())[:NEST_ITEMS]:
                c = cap(x, depth + 1, most)
                if budget[0] <= 0 and c is None:
                    break
                out[str(k)[:200]] = c
            return out
        return v

    out = {}
    for k, v in list(status.items())[:NEST_ITEMS]:
        out[str(k)[:200]] = cap(v, 1, LIST_MAX if k == "lr_pools" else NEST_ITEMS)
        if budget[0] <= 0:
            break
    return out


# ---------------------------------------------------------------- the relay


class Relay:
    """The relay of one mounted UI. fleet: a callable giving rulz_fleet.Fleet (webui.fleet; None: no relay)."""

    # what another cloud has instead (saladruns.py)
    PLACE = "vast.ai"
    DOWNLOADS = True  # whether the page may ask for a run's files
    ident = staticmethod(_int)  # an instance's id as the page gets it

    def __init__(self, fleet: Callable[[], Any] | None, *, clock: Callable[[], float] | None = None,
                 cache_root: Path | None = None, lane: str = LANE, spawn: Callable | None = None):
        self.fleet_getter = fleet
        self._clock = clock
        self._cache_root = Path(cache_root) if cache_root is not None else None
        self.lane = lane
        self.spawn = spawn or (lambda fn: threading.Thread(target=fn, daemon=True, name="rulz-relay").start())
        self.refresh_every, self.final_every, self.loras_every = REFRESH_EVERY, FINAL_EVERY, LORAS_EVERY
        self.stale_after, self.backoff_max = STALE_AFTER, BACKOFF_MAX
        self.cache_max_bytes, self.cache_max_files, self.cache_max_age = CACHE_MAX_BYTES, CACHE_MAX_FILES, \
            CACHE_MAX_AGE
        self.file_caps: dict[str, int] = {}  # suffix -> a lower cap (tests)
        self._lock = threading.Lock()
        self._runs: OrderedDict[str, dict] = OrderedDict()
        self._files: OrderedDict[tuple, dict] = OrderedDict()  # (key, rel) -> {"path", "size", "at", "used"}
        self._fetch: dict[tuple, dict] = {}  # (key, rel) -> {"state", "error", "at"}
        self._stops: set[str] = set()  # runs whose stop is on its way (the duplicate guard)
        self._stop_state: dict[str, dict] = {}  # key -> the last Stop run's outcome (status answer: remote.stop)
        self._ask_state: dict[str, dict] = {}  # key -> the last Save now / Sample now's (status answer: remote.ask)
        self._downloads: dict[tuple[str, str], dict] = {}  # (run, "pc" or "drive"): this page's last press for it
        self._read: tuple = (-1e18, None, None)  # (when, state, snapshots)
        self._view: tuple = (None, -1e18, None)
        self._swept = False
        self.calls = 0  # relay jobs handed to a lane (tests)

    # -- basics

    def fleet(self):
        if self.fleet_getter is None:
            return None
        try:
            return self.fleet_getter()
        except Exception:  # noqa: BLE001  (no fleet module: no relay)
            return None

    def now(self) -> float:
        if self._clock is not None:
            return self._clock()
        fl = self.fleet()
        clock = getattr(fl, "now", None)
        return float(clock()) if callable(clock) else time.time()

    def record(self, key: str) -> dict | None:
        fl = self.fleet()
        if fl is None:
            return None
        try:
            rec = fl.load_run(key)
        except Exception:  # noqa: BLE001
            return None
        return rec if isinstance(rec, dict) and rec.get("key") == key else None

    def fleet_state(self) -> tuple[dict, dict]:
        """(state.json, snapshots.json) of the Fleet, read at most once a second (no ssh: the ticker writes them)."""
        fl = self.fleet()
        if fl is None:
            return {}, {}
        mono = time.monotonic()
        with self._lock:
            when, st, snaps = self._read
        if st is not None and mono - when < 1.0:
            return st, snaps
        try:
            st = fl.read() if hasattr(fl, "read") else {}
        except Exception:  # noqa: BLE001
            st = {}
        try:
            snaps = fl.snapshots() if hasattr(fl, "snapshots") else {}
        except Exception:  # noqa: BLE001
            snaps = {}
        st = st if isinstance(st, dict) else {}
        snaps = snaps if isinstance(snaps, dict) else {}
        with self._lock:
            self._read = (mono, st, snaps)
        return st, snaps

    def forget_read(self) -> None:
        with self._lock:
            self._read = (-1e18, None, None)
            self._view = (None, -1e18, None)

    def instance_of(self, rec: dict) -> tuple[dict | None, dict | None]:
        st, snaps = self.fleet_state()
        iid = str(rec.get("instance"))
        inst = (st.get("instances") or {}).get(iid)
        snap = snaps.get(iid)
        return (inst if isinstance(inst, dict) else None), (snap if isinstance(snap, dict) and snap else None)

    @staticmethod
    def _blank() -> dict:
        return {"status": None, "status_at": None, "log": [], "loras": None, "loras_at": None, "identity": None,
                "error": None, "fails": 0, "next_at": 0.0, "last_try": None, "queued": False, "log_error": None,
                "cleaned": None}

    def _entry(self, key: str) -> dict:
        """The run's relay data, made when missing (the lock is held)."""
        e = self._runs.get(key)
        if e is None:
            while len(self._runs) >= RUNS_KEPT:
                old = next((k for k, v in self._runs.items() if not v["queued"]), None)
                if old is None:
                    break
                del self._runs[old]
            e = self._runs[key] = self._blank()
        else:
            self._runs.move_to_end(key)
        return e

    def entry(self, key: str) -> dict:
        """A copy of the run's relay data (a blank one when there is none; nothing is made: the list's rows ask for
        every run and must not push out the ones a page looks at)."""
        with self._lock:
            e = self._runs.get(key)
            return dict(e) if e is not None else self._blank()

    # -- the state of a run's connection

    def view(self, rec: dict, kick: bool = True) -> dict:
        """What the relay knows of a fleet run, with the relay's next look asked for when one is due (never waited
        for): {"instance", "label", "gpu", "trainer", "capability", "connection", "stale_since", "checked_at",
        "error", "identity", "note", "queued"}."""
        key = str(rec.get("key"))
        inst, snap = self.instance_of(rec)
        cap = capability(snap)
        now = self.now()
        if kick:
            self.kick(rec, inst, snap)
        e = self.entry(key)
        if not rec.get("run_id"):
            identity = "unknown"  # (no run id on record: nothing from the instance can be told apart; summary only)
        elif e["identity"] in ("ok", "mismatch"):
            identity = e["identity"]
        else:
            identity = "pending"  # (not asked yet)
        snap_ok = isinstance(snap, dict) and snap.get("ok") is not False and not (inst or {}).get("down")
        polled = _num((snap or {}).get("polled"))
        running = rec.get("state") == "running"
        if inst is None or inst.get("gone"):
            conn = "instance_gone"
        elif snap is None:
            conn = "stale"
        elif cap != "full" or identity in ("unknown", "mismatch"):
            conn = "unreachable" if not snap_ok else "stale" if polled is None or now - polled > self.stale_after \
                else "live"
        elif e["fails"] >= UNREACHABLE_FAILS or not snap_ok:
            conn = "unreachable"
        elif e["status_at"] is None or (running and now - e["status_at"] > self.stale_after):
            conn = "stale"
        else:
            conn = "live"
        since = None
        if conn != "live":
            since = e["status_at"] if cap == "full" and e["status_at"] is not None else self.fleet_looks(snap)[0]
        note = None
        if conn == "instance_gone":
            note = GONE_NOTE
        elif cap == "old":
            note = OLD_NOTE
        elif cap == "unknown":
            note = UNKNOWN_NOTE
        elif identity == "mismatch":
            note = MISMATCH_NOTE
        elif identity == "unknown":
            note = NO_ID_NOTE
        trainer = (snap or {}).get("trainer") if isinstance((snap or {}).get("trainer"), dict) else {}
        return {"instance": self.ident(rec.get("instance")), "label": str((inst or {}).get("label") or "") or None,
                "gpu": str(rec.get("gpu") or (inst or {}).get("gpu") or "") or None,
                "trainer": str(trainer.get("version") or "") or None, "capability": cap, "connection": conn,
                "stale_since": since, "checked_at": e["status_at"], "error": e["error"],
                "identity": identity, "note": note, "queued": e["queued"],
                "waiting_for_download": bool(e["queued"]) and self._lane_busy(rec)}

    def usable(self, rec: dict, inst: dict | None, snap: dict | None) -> bool:
        """May the relay ask the instance about this run now?"""
        return (self.fleet() is not None and inst is not None and not inst.get("gone") and capability(snap) == "full"
                and bool(rec.get("run_id")) and isinstance(snap, dict) and snap.get("ok") is not False
                and not inst.get("down"))

    def _lane_busy(self, rec: dict) -> bool:
        """A download of a run of this instance is going on its lane (a relay job waits behind it)."""
        fl = self.fleet()
        prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{rec.get('instance')}-")  # (as in rulz_fleet.run_key)
        try:
            with fl.guard:
                busy = list(fl.busy)
        except Exception:  # noqa: BLE001
            return False
        return any(isinstance(m, tuple) and len(m) >= 2 and m[0] in ("pull", "pull_states")
                   and str(m[1]).startswith(prefix) for m in busy)

    def kick(self, rec: dict, inst: dict | None = None, snap: dict | None = None) -> bool:
        """Hand the run's next look to its instance's lane when one is due; True when it was handed over."""
        if inst is None and snap is None:
            inst, snap = self.instance_of(rec)
        if not self.usable(rec, inst, snap):
            return False
        key = str(rec["key"])
        with self._lock:
            e = self._entry(key)
            if e["queued"] or self.now() < e["next_at"]:  # (a mismatch is checked again after MISMATCH_RETRY)
                return False
            e["queued"] = True
        fl = self.fleet()
        try:
            ok = bool(fl.submit(str(rec.get("instance")), self.lane, ("relay", key), lambda: self._refresh(key)))
        except Exception:  # noqa: BLE001
            ok = False
        with self._lock:
            if not ok:
                self._entry(key)["queued"] = False
            else:
                self.calls += 1
        return ok

    # -- the lane jobs (each catches everything: a lane must outlive one job, and SystemExit is no Exception)

    def _target(self, rec: dict):
        fl = self.fleet()
        st = fl.read()
        inst = (st.get("instances") or {}).get(str(rec.get("instance")))
        if not isinstance(inst, dict) or inst.get("gone"):
            raise RelayError(GONE_NOTE)
        return fl.remote_for(dict(inst))

    @staticmethod
    def _agent(target, *args, cap: int) -> bytes:
        done = capped_agent(target, args, cap)
        if done.returncode != 0:
            text = (done.stderr or b"").decode("utf-8", "replace").strip()[-300:]
            raise RelayError(text or f"{args[0]} ended with {done.returncode}")
        return done.stdout or b""

    def _agent_json(self, target, *args, cap: int):
        try:
            return json.loads(self._agent(target, *args, cap=cap).decode("utf-8", "replace"))
        except ValueError as e:
            raise RelayError(f"the instance's answer to {args[0]} is not JSON") from e

    def _check_id(self, target, rec: dict) -> None:
        brief = self._agent_json(target, "job", str(rec["job"]), cap=STATUS_MAX_BYTES)
        if not isinstance(brief, dict) or brief.get("run_id") != rec.get("run_id"):
            raise Mismatch()

    def _refresh(self, key: str) -> None:
        try:
            rec = self.record(key)
            if rec is None or not rec.get("run_id"):
                return
            job = str(rec["job"])
            with self._lock:
                e = self._entry(key)
                e["last_try"] = self.now()
                want_loras = e["loras_at"] is None or self.now() - e["loras_at"] >= self.loras_every
            target = self._target(rec)
            status = self._agent_json(target, "job", job, "--full", cap=STATUS_MAX_BYTES)
            if not isinstance(status, dict):
                raise RelayError("the instance sent a status this page cannot read")
            if status.get("run_id") != rec.get("run_id"):
                raise Mismatch()
            status = _cap_lists({k: v for k, v in status.items() if k not in ("folder", "files", "job")})
            log, log_error = self._log(target, job)
            loras = self._loras(target, job) if want_loras else None
            self._check_id(target, rec)  # (after: the log and the listing were this run's too)
            now = self.now()
            with self._lock:
                e = self._entry(key)
                e.update(status=status, status_at=now, log=log, log_error=log_error, identity="ok", error=None,
                         fails=0, cleaned=None,
                         next_at=now + (self.refresh_every if rec.get("state") == "running" else self.final_every))
                if loras is not None:
                    e.update(loras=loras, loras_at=now)
            if loras is not None:
                self.forget_changed(key, loras)
        except Mismatch:
            now = self.now()
            with self._lock:
                self._entry(key).update(status=None, log=[], loras=None, identity="mismatch", error=None, fails=0,
                                        cleaned=None, next_at=now + MISMATCH_RETRY)
        except (Exception, SystemExit) as ex:  # noqa: BLE001
            now = self.now()
            with self._lock:
                e = self._entry(key)
                e["fails"] += 1
                e.update(error=redact(str(ex) or type(ex).__name__),
                         next_at=now + min(self.backoff_max, self.refresh_every * (2 ** min(e["fails"], 6))))
        finally:
            with self._lock:
                self._entry(key)["queued"] = False

    def _log(self, target, job: str) -> tuple[list[str], str | None]:
        """(lines, note): the note says why there are none (no train.log yet, a log too big to relay, ...); a failed
        log read does not fail the look (the status still counts)."""
        try:
            out = self._agent(target, "log", job, "-n", str(LOG_LINES), cap=LOG_MAX_BYTES)
        except RelayError as e:
            return [], redact(str(e), 300) or "The log could not be read from the instance."
        lines = out.decode("utf-8", "replace").splitlines()[-LOG_LINES:]
        return [redact(line[:LINE_MAX], LINE_MAX) or "" for line in lines], None

    def cleaned(self, key: str, job: str) -> dict | None:
        """clean() of the run's kept status, made once per look (status_at) and handed out as a copy (callers
        change what they get)."""
        with self._lock:
            e = self._runs.get(key)
            if e is None or e["status"] is None:
                return None
            raw, at, hit = e["status"], e["status_at"], e["cleaned"]
        if hit is not None and hit[0] == (at, job):
            return copy.deepcopy(hit[1])
        out = clean(raw, job)
        with self._lock:
            e = self._runs.get(key)
            if e is not None and e["status_at"] == at:
                e["cleaned"] = ((at, job), out)
        return copy.deepcopy(out)

    def forget_changed(self, key: str, listed: list[dict]) -> int:
        """Cached files of this run that a fresh listing shows with another size or change time are forgotten (the
        next ask fetches them again: a `<job>_best.safetensors` written over on the instance). Returns how many."""
        fresh = {f["rel"]: (f["size"], f.get("mtime")) for f in listed}
        gone = []
        with self._lock:
            for (k, rel), v in list(self._files.items()):
                if k != key or rel not in fresh:
                    continue
                size, mtime = fresh[rel]
                if size != v.get("remote_size", v["size"]) or (mtime is not None and v.get("mtime") is not None
                                                               and mtime != v["mtime"]):
                    gone.append(self._files.pop((k, rel)))
        dirs = self.cache_dirs()
        for v in gone:  # (the file goes too: an entry out of the index is never evicted)
            if dirs is not None:
                _drop(Path(v["path"]), dirs[0])
        return len(gone)

    @staticmethod
    def _listing(data, job: str, kind: str) -> tuple[str, list[dict]]:
        """(base, [{"path", "rel", "size", "mtime"}]) of a `files` answer: every entry checked (a plain name of the job
        folder of a kind the relay serves, a whole-number size); refused whole when one is not."""
        if not isinstance(data, dict) or not isinstance(data.get("files"), list) or not isinstance(data.get("base"),
                                                                                                    str):
            raise RelayError("the instance sent a file list this page cannot read")
        files = data["files"]
        if len(files) > LISTING_MAX_FILES:
            raise RelayError("the instance listed too many files")
        out = []
        for f in files:
            path = f.get("path") if isinstance(f, dict) else None
            size = f.get("size") if isinstance(f, dict) else None
            if not isinstance(path, str) or not path.startswith(job + "/") or any(c in path for c in "\r\n\x00\\"):
                raise RelayError(f"the instance named an unsafe file: {redact(str(path)[:120])}")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise RelayError(f"the instance sent a file list this page cannot read ({redact(path[:120])})")
            rel = path[len(job) + 1:]
            got = remote_rel_ok(rel)
            if got is None or (kind == "loras") != (got == "loras"):
                continue  # (a kind the relay does not serve: left out)
            out.append({"path": path, "rel": rel, "size": size, "mtime": _num(f.get("mtime"))})
        return data["base"], out

    def _loras(self, target, job: str) -> list[dict]:
        data = self._agent_json(target, "files", job, "--what", "loras", cap=LISTING_MAX_BYTES)
        return self._listing(data, job, "loras")[1][:500]

    # -- files

    def cache_root(self) -> Path | None:
        if self._cache_root is not None:
            return self._cache_root
        fl = self.fleet()
        home = getattr(fl, "home", None)
        return Path(home) / "relay_cache" if home is not None else None

    def cache_dirs(self) -> tuple[Path, Path] | None:
        """(files, incoming) of the cache, or None when the cache is off: no Fleet folder, or the cache lies inside a
        downloads root or holds one (the downloads folder can be chosen freely: eviction must never reach it)."""
        root = self.cache_root()
        fl = self.fleet()
        if root is None or fl is None:
            return None
        try:
            real = Path(os.path.abspath(root))
            roots = [Path(os.path.abspath(r)) for r in (fl.pull_roots() if hasattr(fl, "pull_roots") else [])]
        except (OSError, ValueError):
            return None
        for r in roots:
            if os.path.normcase(str(r)) == os.path.normcase(str(real)) or is_inside(real, r) or is_inside(r, real):
                return None
        try:
            for d in (real, real / "files", real / "incoming"):
                if d.is_symlink():
                    return None
            return real / "files", real / "incoming"
        except OSError:
            return None

    def _sweep(self, dirs) -> None:
        """Once: what an earlier process left in the cache (its index is in memory only) goes."""
        if self._swept:
            return
        self._swept = True
        files, incoming = dirs
        for name in _safe_listdir(files):
            if _OPAQUE.match(name):
                _drop(files / name, files)
        shutil.rmtree(incoming, ignore_errors=True)

    def file_cap(self, rel: str) -> int:
        suffix = os.path.splitext(rel)[1].lower()
        cap = REMOTE_TYPES[suffix][1]
        return min(cap, self.file_caps.get(suffix, cap), self.cache_max_bytes)

    @staticmethod
    def opaque(key: str, rel: str) -> str:
        return hashlib.sha256(f"{key}\x00{rel}".encode("utf-8", "replace")).hexdigest()[:40] + \
            os.path.splitext(rel)[1].lower()

    def cached(self, key: str, rel: str) -> RunFile | None:
        dirs = self.cache_dirs()
        with self._lock:
            hit = self._files.get((key, rel))
        if hit is None or dirs is None:
            return None
        path = hit["path"]
        try:
            st = os.lstat(path)
        except OSError:
            st = None
        if st is None or not os.path.isfile(path) or os.path.islink(path) or st.st_size != hit["size"] \
                or path.parent != dirs[0]:
            with self._lock:
                self._files.pop((key, rel), None)
            return None
        with self._lock:
            hit["used"] = self.now()
            self._files.move_to_end((key, rel))
        return RunFile(name=Path(rel).name, size=hit["size"], path=path)

    def cached_rels(self, key: str) -> set[str]:
        with self._lock:
            return {rel for (k, rel) in self._files if k == key}

    def request_file(self, rec: dict, rel: str) -> tuple[str, Any]:
        """("cached", RunFile) | ("pending", {"queued", "waiting_for_download"}) | ("refused", text) | ("failed",
        text). Never waits on the instance."""
        key = str(rec["key"])
        kind = remote_rel_ok(rel)
        if kind is None:
            return "refused", "No such file in this run."
        hit = self.cached(key, rel)
        if hit is not None:
            return "cached", hit
        inst, snap = self.instance_of(rec)
        e = self.entry(key)
        if inst is None or inst.get("gone"):
            return "refused", GONE_NOTE
        if capability(snap) != "full":
            return "refused", OLD_NOTE if capability(snap) == "old" else UNKNOWN_NOTE
        if not rec.get("run_id"):
            return "refused", NO_ID_NOTE
        if e["identity"] == "mismatch":
            return "refused", MISMATCH_NOTE
        if self.cache_dirs() is None:
            return "refused", "Files from instances cannot be kept here (the Fleet folder overlaps the downloads " \
                              "folder): download the run instead."
        now = self.now()
        with self._lock:
            f = self._fetch.get((key, rel))
            if f is not None and f["state"] in ("queued", "fetching"):
                return "pending", {"queued": True, "waiting_for_download": self._lane_busy(rec)}
            if f is not None and f["state"] == "refused" and now - f["at"] < REFUSED_RETRY:
                return "refused", f["error"]
            if f is not None and f["state"] == "failed" and now - f["at"] < FILE_RETRY:
                return "failed", f["error"]
            if sum(1 for v in self._fetch.values() if v["state"] in ("queued", "fetching")) >= PENDING_MAX:
                return "failed", "Too many files are being fetched from instances: try again in a moment."
            if not self.usable(rec, inst, snap):
                return "failed", "The instance cannot be reached now."
            self._fetch[(key, rel)] = {"state": "queued", "error": None, "at": now}
        fl = self.fleet()
        try:
            ok = bool(fl.submit(str(rec.get("instance")), self.lane, ("relay_file", key, rel),
                                lambda: self._fetch_file(key, rel)))
        except Exception:  # noqa: BLE001
            ok = False
        with self._lock:
            if not ok:
                self._fetch.pop((key, rel), None)
                return "failed", "The instance's lane did not take the request: try again."
            self.calls += 1
        return "pending", {"queued": True, "waiting_for_download": self._lane_busy(rec)}

    def _fetch_state(self, key: str, rel: str, state: str, error: str | None = None) -> None:
        with self._lock:
            if state == "done":
                self._fetch.pop((key, rel), None)
            else:
                self._fetch[(key, rel)] = {"state": state, "error": error, "at": self.now()}
            while len(self._fetch) > 4 * PENDING_MAX:  # (old answers go; queued ones stay)
                old = next((k for k, v in self._fetch.items() if v["state"] not in ("queued", "fetching")), None)
                if old is None:
                    break
                del self._fetch[old]

    def _fetch_file(self, key: str, rel: str) -> None:
        tmp = None
        try:
            self._fetch_state(key, rel, "fetching")
            rec = self.record(key)
            if rec is None or not rec.get("run_id"):
                raise RelayError("No such run on record.")
            dirs = self.cache_dirs()
            if dirs is None:
                raise PermissionError("the cache is off")
            files_dir, incoming = dirs
            files_dir.mkdir(parents=True, exist_ok=True)
            incoming.mkdir(parents=True, exist_ok=True)
            self._sweep(dirs)
            job = str(rec["job"])
            kind = remote_rel_ok(rel)
            target = self._target(rec)
            self._check_id(target, rec)
            what = "loras" if kind == "loras" else kind
            base, listed = self._listing(self._agent_json(target, "files", job, "--what", what,
                                                          cap=LISTING_MAX_BYTES), job, what)
            self.forget_changed(key, listed)
            entry = next((f for f in listed if f["rel"] == rel), None)
            if entry is None:
                raise FileNotFoundError("That file is not on the instance.")
            cap = self.file_cap(rel)
            if entry["size"] > cap:
                raise PermissionError(f"That file is larger than {cap // 2**20} MB: download the run instead.")
            tmp = incoming / secrets.token_hex(8)
            tmp.mkdir(parents=True)
            got = [0]

            def progress(byte_count, file_count=0):
                got[0] += int(byte_count or 0)
                if got[0] > cap + 65536:  # (a tar header or two over the file itself)
                    raise RelayError("the instance sent more than it listed")

            fl = self.fleet()
            args = (target, base, [entry["path"]], tmp)
            try:
                inspect.signature(fl.fetch).bind(*args, progress=progress)
            except (TypeError, ValueError):
                fl.fetch(*args)
            else:
                fl.fetch(*args, progress=progress)
            self._check_id(target, rec)  # (after: the file was this run's)
            found = tmp.joinpath(*entry["path"].split("/"))
            st = os.lstat(found)
            if not os.path.isfile(found) or os.path.islink(found) or not is_inside(found, tmp) or st.st_size > cap:
                raise RelayError("the instance sent something else than the file it listed")
            dest = files_dir / self.opaque(key, rel)
            os.replace(found, dest)
            now = self.now()
            with self._lock:
                self._files[(key, rel)] = {"path": dest, "size": st.st_size, "at": now, "used": now,
                                           "remote_size": entry["size"], "mtime": entry["mtime"]}
                self._files.move_to_end((key, rel))
            self.evict()
            self._fetch_state(key, rel, "done")
        except Mismatch:
            with self._lock:
                self._entry(key).update(status=None, log=[], loras=None, identity="mismatch", cleaned=None,
                                        next_at=self.now() + MISMATCH_RETRY)
            self._fetch_state(key, rel, "failed", MISMATCH_NOTE)  # (asked again after FILE_RETRY)
        except (FileNotFoundError, PermissionError) as ex:
            self._fetch_state(key, rel, "refused", redact(str(ex)) or "That file cannot be fetched.")
        except (Exception, SystemExit) as ex:  # noqa: BLE001
            self._fetch_state(key, rel, "failed", redact(str(ex) or type(ex).__name__))
        finally:
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)

    def evict(self) -> int:
        """Cache entries past the age limit go, then the least recently used until the size and count limits hold.
        Only files of the cache's own folder with its opaque names are ever deleted; with the cache off (it overlaps a
        downloads root) nothing is deleted and the index is forgotten. Returns how many files went."""
        dirs = self.cache_dirs()
        if dirs is None:
            with self._lock:
                self._files.clear()
            return 0
        now = self.now()
        gone = []
        with self._lock:
            for k, v in list(self._files.items()):
                if now - v["at"] > self.cache_max_age:
                    gone.append(self._files.pop(k))
            total = sum(v["size"] for v in self._files.values())
            while self._files and (total > self.cache_max_bytes or len(self._files) > self.cache_max_files):
                _, v = self._files.popitem(last=False)
                total -= v["size"]
                gone.append(v)
        n = 0
        for v in gone:
            n += _drop(Path(v["path"]), dirs[0])
        return n

    def cache_usage(self) -> dict:
        with self._lock:
            return {"files": len(self._files), "bytes": sum(v["size"] for v in self._files.values())}

    # -- actions

    def stop(self, rec_seen: dict, body) -> dict:
        """Stop run: the confirm ({"confirm": true, "job", "instance"}) is checked against a fresh read of the run's
        record and the Fleet's state; exactly one running run of that job name, this one; never tried twice."""
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        key = str(rec_seen["key"])
        fl = self.fleet()
        if fl is None:
            raise ApiError(503, "unavailable", "The Fleet is not available here.")
        rec = self.record(key)
        if rec is None:
            raise ApiError(404, "run", "No such run.")
        self.forget_read()
        st, _ = self.fleet_state()
        iid = str(rec.get("instance"))
        inst = (st.get("instances") or {}).get(iid)
        job = str(rec.get("job") or "")
        fresh = {"job": job, "instance": self.ident(rec.get("instance")), "label": (inst or {}).get("label")}
        if body.get("confirm") is not True or body.get("job") != job or str(body.get("instance")) != iid:
            raise ApiError(409, "confirm", f"Stop {job} on instance {iid}? Confirm with this run's job and instance.")
        self._one_running(fl, st, rec, inst, "stop it from the classic Fleet tab.")
        with self._lock:
            if key in self._stops:
                raise ApiError(409, "busy", "A stop of this run is already on its way.")
            self._stops.add(key)
            self._stop_state[key] = {"state": "sending", "error": None, "at": self.now(), "job": job,
                                     "instance": self.ident(iid)}
        target_inst = dict(inst)

        def work():
            # sent to the confirmed instance itself, with that job name (the agent refuses when another job runs
            # there): never looked up again by name, never retried (a stop may have been delivered)
            try:
                done = capped_agent(fl.remote_for(target_inst), ("stop", "--job", job), 2**20, retry=False)
                if done.returncode != 0:
                    raise RelayError((done.stderr or b"").decode("utf-8", "replace").strip() or "stop failed")
                try:
                    reply = json.loads(done.stdout or b"{}")
                except ValueError:
                    reply = {}
                if hasattr(fl, "update_run"):
                    fl.update_run(key, lambda r: r.update(stopped_by_user=True))
                outcome = {"state": "sent", "error": None,
                           "reply": str((reply if isinstance(reply, dict) else {}).get("state") or "") or None}
            except (Exception, SystemExit) as ex:  # noqa: BLE001
                outcome = {"state": "refused", "error": redact(str(ex) or type(ex).__name__)
                           or "The stop did not reach the instance.", "reply": None}
            with self._lock:
                self._stop_state[key] = {**self._stop_state.get(key, {}), **outcome, "at": self.now()}
                self._stops.discard(key)

        try:
            self.spawn(work)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self._stops.discard(key)
                self._stop_state.pop(key, None)
            raise ApiError(503, "unavailable", "The stop could not be started.") from e
        return {"ok": True, "started": True, "message": f"Stopping {job}: the trainer saves the LoRA after the "
                                                        "current step, then ends.", "run": fresh}

    def _one_running(self, fl, st: dict, rec: dict, inst, instead: str) -> None:
        """Refuse unless this run is running on an instance that is there, the only running run of its job name."""
        key, job = str(rec.get("key")), str(rec.get("job") or "")
        if rec.get("state") != "running":
            raise ApiError(409, "state", "This run is not running now.")
        if not isinstance(inst, dict) or inst.get("gone"):
            raise ApiError(409, "state", GONE_NOTE)
        if job in (st.get("instances") or {}):
            raise ApiError(409, "state", f"This run's job name is also an instance number: {instead}")
        try:
            same = [r for r in fl.runs(state="running") if str(r.get("job") or "") == job]
            matched = list(fl.runs(state="running", job=job))
        except Exception as e:  # noqa: BLE001
            raise ApiError(503, "unavailable", redact(str(e)) or "The Fleet's runs could not be read.") from e
        if len(same) != 1 or len(matched) != 1 or same[0].get("key") != key or matched[0].get("key") != key:
            raise ApiError(409, "state", f"Another running run has this job name: {instead}")

    def ask(self, rec_seen: dict, body) -> dict:
        """Save now or Sample now ({"what": "save" | "sample"}): the run is checked as for Stop run (no confirm: nothing
        is lost by it), and the instance's own status decides there whether the trainer takes it (rulz_agent ask)."""
        what = body.get("what") if isinstance(body, dict) else None
        if not isinstance(what, str) or what not in livereq.FILES:
            raise ApiError(400, "bad_request", 'what: "save" or "sample".')
        key = str(rec_seen["key"])
        fl = self.fleet()
        if fl is None:
            raise ApiError(503, "unavailable", "The Fleet is not available here.")
        rec = self.record(key)
        if rec is None:
            raise ApiError(404, "run", "No such run.")
        self.forget_read()
        st, _ = self.fleet_state()
        inst = (st.get("instances") or {}).get(str(rec.get("instance")))
        self._one_running(fl, st, rec, inst, "ask for it from the classic Fleet tab.")
        job = str(rec.get("job") or "")
        with self._lock:
            if key in self._stops:
                raise ApiError(409, "state", livereq.STOPPING)
            if (self._ask_state.get(key) or {}).get("state") == "sending":
                raise ApiError(409, "busy", "The last one is still on its way to the instance.")
            self._ask_state[key] = {"what": what, "state": "sending", "note": None, "error": None, "at": self.now()}
        target_inst = dict(inst)

        def work():
            state, note, error = self._ask_instance(fl, target_inst, what, job)
            with self._lock:
                self._ask_state[key] = {"what": what, "state": state, "note": note, "error": error, "at": self.now()}

        try:
            self.spawn(work)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self._ask_state.pop(key, None)
            raise ApiError(503, "unavailable", "It could not be sent.") from e
        # (when it is done is the instance's to say, in ask_view's note: a full fine-tune saves much later)
        return {"ok": True, "started": True, "message": f"{what.capitalize()} now: asking the instance."}

    def _ask_instance(self, fl, inst: dict, what: str, job: str) -> tuple[str, str | None, str | None]:
        """One `rulz_agent ask` over ssh, never tried twice (one that came through would save or render again):
        ask_view's (state, note, error)."""
        try:
            target = fl.remote_for(inst)
        except (Exception, SystemExit) as ex:  # noqa: BLE001  (no way in: nothing was sent)
            return "refused", None, redact(str(ex) or type(ex).__name__) or "It did not reach the instance."
        try:
            done = capped_agent(target, ("ask", what, "--job", job), 2**20, retry=False)
        except (Exception, SystemExit) as ex:  # noqa: BLE001
            return "unknown", livereq.NO_ANSWER, redact(str(ex) or type(ex).__name__)
        why = redact((done.stderr or b"").decode("utf-8", "replace").strip()) or None
        if done.returncode in NO_ANSWER_CODES:
            return "unknown", livereq.NO_ANSWER, why
        if done.returncode != 0:
            return "refused", None, why
        try:
            note = json.loads(done.stdout).get("note")
        except (ValueError, AttributeError):
            note = None
        return "sent", redact(note, 300) if isinstance(note, str) and note else livereq.ASKED[what], None

    def ask_view(self, key: str) -> dict | None:
        """The last Save now / Sample now of this run from this page: {"what", "state": "sending" | "sent" | "refused" |
        "unknown" (the answer was lost), "note": when it is done, or what to do about a lost answer, "error", "at"}, or
        None."""
        with self._lock:
            got = self._ask_state.get(key)
            return dict(got) if got else None

    def stop_view(self, key: str) -> dict | None:
        """The last Stop run of this run from this page: {"state": "sending" | "sent" | "refused", "error", "reply",
        "at"}, or None."""
        with self._lock:
            got = self._stop_state.get(key)
            return {k: got.get(k) for k in ("state", "error", "reply", "at")} if got else None

    def download(self, rec_seen: dict, body) -> dict:
        """Download now: Fleet.pull_now in the background; its progress is the status answer's remote.download."""
        if body is not None and not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        kinds = (body or {}).get("kinds", DOWNLOAD_DEFAULT)
        if not isinstance(kinds, list) or not kinds or not all(isinstance(k, str) and k in DOWNLOAD_KINDS
                                                               for k in kinds):
            raise ApiError(400, "bad_request", f"kinds: some of {', '.join(DOWNLOAD_KINDS)}.")
        kinds = list(dict.fromkeys(kinds))
        if "states" in kinds and len(kinds) != 1:
            raise ApiError(400, "bad_request", "Download the training state on its own.")
        to = (body or {}).get("to", "pc")
        if not isinstance(to, str) or to not in DESTINATIONS:
            raise ApiError(400, "bad_request", f"to: one of {', '.join(DESTINATIONS)}.")
        if to != "pc" and any(k not in DRIVE_KINDS for k in kinds):
            raise ApiError(400, "bad_request", "Logs and probe images always stay on this PC.")
        key = str(rec_seen["key"])
        fl = self.fleet()
        if fl is None:
            raise ApiError(503, "unavailable", "The Fleet is not available here.")
        rec = self.record(key)
        if rec is None:
            raise ApiError(404, "run", "No such run.")
        self.forget_read()
        inst, _ = self.instance_of(rec)
        if inst is None or inst.get("gone"):
            raise ApiError(409, "state", "The instance is gone: its files can no longer be downloaded.")
        try:
            going = bool(fl.downloading(key))
            if going and to != "both":  # a copy to this PC and an upload to Google Drive do not hold each other up
                rows = [e for e in fl.downloads() if e.get("state") == "going" and key in (e.get("run"), e.get("of"))]
                going = not rows or any((e.get("to") == "drive") == (to == "drive") for e in rows)
        except Exception:  # noqa: BLE001
            going = False
        slots = [(key, place) for place in ("pc", "drive") if to in (place, "both")]

        def keep(**fields) -> None:  # (under self._lock)
            row = {"error": None, "at": self.now(), "kinds": kinds, "to": to, "result": None, **fields}
            for slot in slots:  # (put at the end: the newest press is the last)
                self._downloads.pop(slot, None)
                self._downloads[slot] = row
        with self._lock:
            if going or any((self._downloads.get(slot) or {}).get("state") in ("starting", "running") for slot in slots):
                raise ApiError(409, "busy", "A download of this run is already going; it finishes on its own.")
            keep(state="starting")

        def work():
            with self._lock:
                keep(state="running")
            try:
                result = fl.pull_now(key, kinds) if to == "pc" else fl.pull_now(key, kinds, to=to)
                err, moved = pull_outcome(result, to)
                state = "failed" if err else "done"
            except (Exception, SystemExit) as ex:  # noqa: BLE001
                result, moved, err, state = None, None, str(ex) or type(ex).__name__, "refused"
            with self._lock:
                keep(state=state, error=redact(err), result=moved if isinstance(result, dict) else None)

        try:
            self.spawn(work)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                for slot in slots:
                    self._downloads.pop(slot, None)
            raise ApiError(503, "unavailable", "The download could not be started.") from e
        return {"ok": True, "started": True, "kinds": kinds, "to": to}

    def download_view(self, key: str) -> dict | None:
        """The run's download: Fleet's own entry while it goes (any program's), else what the last Download now of
        this page ended with."""
        fl = self.fleet()
        entry = None
        try:
            # (an upload to Google Drive is its own entry, "<run>#drive", that names the run under "of")
            rows = [e for e in fl.downloads() if isinstance(e, dict) and key in (e.get("run"), e.get("of"))] \
                if fl is not None else []
            # of two (this PC and Drive): the one going, else one that failed, else the newest
            entry = next((e for want in ("going", "failed") for e in rows if e.get("state") == want),
                         max(rows, key=lambda e: _num(e.get("updated")) or 0) if rows else None)
        except Exception:  # noqa: BLE001
            entry = None
        with self._lock:
            rows = [r for (run, _), r in reversed(self._downloads.items()) if run == key]
            mine = dict(max(rows, key=lambda r: (r["state"] in ("starting", "running"), r["at"]))) if rows else None
        fresher = mine is None or (mine["state"] not in ("starting", "running")
                                   and (_num(entry.get("updated")) or 0) >= mine["at"]) if isinstance(entry, dict) \
            else False
        if isinstance(entry, dict) and (entry.get("state") == "going" or fresher):
            return {"state": {"going": "running"}.get(entry.get("state"), entry.get("state")),
                    "files_done": _int(entry.get("files_done")), "files_total": _int(entry.get("files_total")),
                    "bytes_done": _int(entry.get("bytes_done")), "bytes_total": _int(entry.get("bytes_total")),
                    "kinds": [k for k in entry.get("kinds") or [] if k in DOWNLOAD_KINDS],
                    "error": redact(entry.get("error")), "manual": bool(entry.get("manual")),
                    "to": "drive" if entry.get("to") == "drive" else "pc"}
        if mine is not None:
            return {"state": mine["state"], "files_done": None, "files_total": None, "bytes_done": None,
                    "bytes_total": None, "kinds": mine["kinds"], "error": mine["error"], "manual": True,
                    "to": mine.get("to", "pc")}
        return None

    # -- what the list and the topics show

    def _settled(self, fl, records: list[dict]) -> list[dict]:
        """`records` once the Fleet closed the runs on record as running whose instance is not in the Fleet any more,
        or is marked gone (Fleet.settle_orphans: nothing looks at such a run, so it would stay "Running" with no way
        to forget it).
        The Fleet decides from its own state file; this only asks when a record looks like one, so a list read
        normally writes nothing."""
        if not hasattr(fl, "settle_orphans"):
            return records
        try:
            known = {str(i) for i, inst in (self.fleet_state()[0].get("instances") or {}).items()
                     if isinstance(inst, dict) and not inst.get("gone")}
            if any(r.get("state") == "running" and str(r.get("instance")) not in known for r in records) \
                    and fl.settle_orphans():
                return [r for r in fl.runs() if isinstance(r, dict)]
        except Exception:  # noqa: BLE001  (a state file that cannot be read: the records as they are)
            pass
        return records

    def overview(self) -> dict:
        """The Fleet's runs and instances for the Runs list and the `fleet` topic: {"records": [run records, newest
        first], "instances": {iid: {...}}, "looked"}; the run records are read again only when their files changed."""
        fl = self.fleet()
        if fl is None:
            return {"records": [], "instances": {}, "looked": None, "looking": False}
        try:
            sig = fl.runs_signature() if hasattr(fl, "runs_signature") else None
        except Exception:  # noqa: BLE001
            sig = None
        mono = time.monotonic()
        with self._lock:
            old_sig, when, kept = self._view
        if kept is not None and sig is not None and sig == old_sig and mono - when < 30.0:
            records = kept
        else:
            try:
                records = [r for r in fl.runs() if isinstance(r, dict)] if hasattr(fl, "runs") else []
            except Exception:  # noqa: BLE001
                records = []
            records = self._settled(fl, records)
            with self._lock:
                self._view = (sig, mono, records)
        st, snaps = self.fleet_state()
        now = self.now()
        instances = {}
        for iid, inst in (st.get("instances") or {}).items():
            if not isinstance(inst, dict):
                continue
            snap = snaps.get(iid) if isinstance(snaps.get(iid), dict) else None
            polled = _num((snap or {}).get("polled"))
            trainer = (snap or {}).get("trainer") if isinstance((snap or {}).get("trainer"), dict) else {}
            job = (snap or {}).get("job") if isinstance((snap or {}).get("job"), dict) else {}
            if inst.get("gone"):
                state = "gone"
            elif not inst.get("enabled", True):
                state = "off"
            elif snap is None:
                state = "new"
            elif inst.get("down") or snap.get("ok") is False:
                state = "unreachable"
            elif polled is not None and now - polled > self.stale_after:
                state = "stale"
            elif snap.get("job_running"):
                state = "running"
            else:
                state = "idle"
            instances[str(iid)] = {"id": self.ident(iid), "label": str(inst.get("label") or "") or None,
                                   "gpu": str(inst.get("gpu") or "") or None, "dph": _num(inst.get("dph")),
                                   "state": state, "trainer": str(trainer.get("version") or "") or None,
                                   "capability": capability(snap),
                                   "age": round(now - polled) if polled is not None else None,
                                   "job": str(job.get("job") or "") or None if snap and snap.get("job_running") else
                                   None, "error": redact(inst.get("error")) if state == "unreachable" else None,
                                   "queue_stopped": self.queue_stopped(snap) if state in ("running", "idle") else None}
        ticked = _num(st.get("ticked"))
        try:
            looking = bool(fl.someone_looks()) if hasattr(fl, "someone_looks") else False
        except Exception:  # noqa: BLE001
            looking = False
        return {"records": records, "instances": instances, "looking": looking,
                "looked": round(now - ticked) if ticked is not None else None}

    @staticmethod
    def queue_stopped(snap: dict) -> dict | None:
        """The run that could not start and paused the instance's own queue (rulz_fleet.queue_stopped)."""
        from rulztrainer.train_queue import file_names, start_errors

        queue = snap.get("queue") if isinstance(snap.get("queue"), dict) else {}
        for entry_id, error in start_errors(queue).items():
            job = next(e.get("job") for e in queue["waiting"] if isinstance(e, dict) and str(e.get("id")) == entry_id)
            return {"job": redact(job, 160) or "", "error": redact(file_names(error), 600)}
        return None

    @staticmethod
    def fleet_looks(snap: dict | None) -> tuple[float | None, float | None]:
        """(last good look, last look) of the Fleet's snapshot of an instance. A failed look keeps the last good one
        with `ok: false` and `failed` (rulz_fleet.Fleet.tick), and then `polled` is that good look's time; but when no
        look ever worked the snapshot is the failure itself (`polled` is the failed try), so a good look is told by
        what only a good look has: the agent's own fields beyond ok / error / instance / polled / failed."""
        if not isinstance(snap, dict) or not snap:
            return None, None
        polled = _num(snap.get("polled"))
        last = max((t for t in (polled, _num(snap.get("failed"))) if t is not None), default=None)
        good = polled if snap.get("ok") is not False or set(snap) - _FAILED_SNAP_KEYS else None
        return good, last

    def fleet_connection(self, inst: dict | None, snap: dict | None) -> tuple[str, float | None]:
        """(connection, stale_since) from the Fleet's own looks at the instance (its ticker polls every instance
        whether or not a page is open): live while its last look worked and is at most stale_after old; stale when
        that look is older or there is none; unreachable when the last look failed. stale_since is the last good
        look's time, None when no look ever worked."""
        if inst is None or inst.get("gone"):
            return "instance_gone", None
        if not isinstance(snap, dict) or not snap:
            return "stale", None
        good, _last = self.fleet_looks(snap)
        if snap.get("ok") is False or inst.get("down"):
            return "unreachable", good
        if good is None or self.now() - good > self.stale_after:
            return "stale", good
        return "live", None

    def row_remote(self, rec: dict, instances: dict) -> dict:
        """The `remote` block of a fleet row and of the `fleet` topic (no ssh, no kick: the list asks every 2 s). Its
        connection is the Fleet's own (fleet_connection): the relay's looks happen only while a run page is open, so
        they say nothing about a run nobody views. A relay look that failed (unreachable, gone) after the Fleet's
        last look, good or not, wins until the Fleet looks again, whatever that look's age."""
        v = self.view(rec, kick=False)
        inst_, snap = self.instance_of(rec)
        conn, since = self.fleet_connection(inst_, snap)
        if conn != "instance_gone" and v["connection"] in ("unreachable", "instance_gone"):
            e = self.entry(str(rec.get("key")))
            good, last = self.fleet_looks(snap)
            if e["last_try"] is not None and (last is None or e["last_try"] > last):
                conn = v["connection"]
                since = max((t for t in (good, e["status_at"]) if t is not None), default=None) \
                    if conn == "unreachable" else None
        inst = instances.get(str(rec.get("instance"))) or {}
        return {"instance": v["instance"], "label": inst.get("label"), "connection": conn,
                "capability": v["capability"], "stale_since": since}


_FAILED_SNAP_KEYS = frozenset(("ok", "error", "instance", "polled", "failed"))


def fleet_topic(relay: Relay | None, salad: Relay | None = None) -> dict:
    """The live topic `fleet`: the instances and the running fleet runs' progress (the Runs list's rev leaves those
    out), with a rev of what changed. {"available": false} without a Fleet (an instance). salad: SaladCloud's relay, whose
    runs are here too; its machines are not, because this list is where a vast.ai instance is chosen from."""
    if relay is None or relay.fleet() is None:
        return {"available": False}
    try:
        ov = relay.overview()
    except Exception as e:  # noqa: BLE001
        return {"available": True, "error": redact(str(e)) or "The Fleet could not be read.", "instances": [],
                "runs": {}, "looking": False, "looked": None, "rev": None}
    runs = {}
    shown = [(relay, rec, ov) for rec in ov["records"]]
    if salad is not None:
        try:
            other = salad.overview()
            shown += [(salad, rec, other) for rec in other["records"]]
        except Exception:  # noqa: BLE001  (vast.ai's are shown all the same)
            pass
    for of, rec, seen in shown:
        key = str(rec.get("key") or "")
        if rec.get("state") != "running" or split_id(fleet_id(key)) is None:
            continue
        try:
            r = of.row_remote(rec, seen["instances"])
        except Exception:  # noqa: BLE001
            if of is relay:
                raise
            continue  # (SaladCloud's trouble hides no run of vast.ai)
        runs[fleet_id(key)] = {"state": "running", "step": _int(rec.get("step")), "total": _int(rec.get("total")) or
                               None, "loss": _num(rec.get("loss")), "eta": _num(rec.get("eta")),
                               "stage": str(rec.get("stage") or "") or None, **r}
    instances = sorted(ov["instances"].values(), key=lambda i: i["id"] or 0)
    rev = hashlib.sha1(json.dumps([[{k: v for k, v in i.items() if k != "age"} for i in instances],
                                   {k: {kk: vv for kk, vv in v.items() if kk not in ("stale_since",)}
                                    for k, v in runs.items()}], sort_keys=True, default=str).encode()).hexdigest()[:12]
    return {"available": True, "instances": instances, "runs": runs, "looking": ov["looking"], "looked": ov["looked"],
            "rev": rev}


# ---------------------------------------------------------------- files on disk


def _safe_listdir(d: Path) -> list[str]:
    try:
        return os.listdir(d)
    except OSError:
        return []


def _drop(path: Path, folder: Path) -> int:
    """Delete one cache file: only a plain file (not a link) directly in the cache's files folder with an opaque
    name."""
    try:
        if path.parent != folder or not _OPAQUE.match(path.name) or os.path.islink(path) or not os.path.isfile(path):
            return 0
        os.unlink(path)
        return 1
    except OSError:
        return 0


# ---------------------------------------------------------------- the answers (runview's, for a fleet run)


def _relay_of(run: Run) -> Relay | None:
    getter = getattr(run, "relay", None)
    return getter() if callable(getter) else None


def _summary(rec: dict) -> dict:
    """The Fleet's own numbers of a run (what an old instance's run, or one out of reach, shows)."""
    last = rec.get("last_probe") if isinstance(rec.get("last_probe"), dict) else {}
    keep = {k: _num(v) for k, v in last.items() if k in ("face", "body", "combined", "face_ema", "body_ema",
                                                          "combined_ema", "face_clarity", "body_clarity")}

    def pairs(v):
        out = []
        for p in v if isinstance(v, list) else []:
            if isinstance(p, (list, tuple)) and len(p) == 2 and _num(p[0]) is not None and _num(p[1]) is not None:
                out.append([p[0], p[1]])
        return out[-LIST_MAX:]

    probes = []
    for p in rec.get("probes") if isinstance(rec.get("probes"), list) else []:
        if isinstance(p, dict):
            probes.append({k: _num(v) if k != "stage" else str(v) for k, v in p.items()
                           if k in ("step", "face", "body", "combined", "face_ema", "body_ema", "combined_ema",
                                    "best", "best_step", "stage", "face_clarity", "body_clarity")})
    return {"step": _int(rec.get("step")), "total": _int(rec.get("total")) or None, "loss": _num(rec.get("loss")),
            "avg_loss": _num(rec.get("avg_loss")), "lr": _num(rec.get("lr")), "eta": _num(rec.get("eta")),
            "elapsed": _num(rec.get("elapsed")), "stage": str(rec.get("stage") or "") or None,
            "cost": _num(rec.get("cost")), "best": _num(rec.get("best")), "best_step": _int(rec.get("best_step")),
            "last_probe": keep or None, "losses": pairs(rec.get("losses")), "probes": probes[-LIST_MAX:],
            "error": redact(rec.get("error"))}


# the types the page's code expects of a status.json's keys; a key of another type from an instance is left out
_STATUS_TYPES = {"samples": list, "saved": list, "states": list, "probes": list, "face_scores": list, "losses": list,
                 "grad_norms": list, "step_times": list, "race": dict, "peak_mem": dict, "stage": str, "error": str,
                 "side_job_error": str, "training_notice": str,
                 "run_id": str, "step": (int, float), "total": (int, float), "done": bool, "clock": dict,
                 "clock_racers": dict, "clock_of": str, "lr_pools": dict, "requests": dict}
_ITEM_TYPES = {"samples": str, "saved": str, "states": str, "probes": dict, "face_scores": dict}


# the status.json keys the page reads (web/src/runTypes.ts RunStatusData and runview's answers); others are left out
_STATUS_KEYS = frozenset((
    "stage", "stage_since", "stage_frac", "resolution", "res_stage", "res_stages", "step", "total", "loss",
    "avg_loss", "lr", "lr_pools", "lr_working", "braked_share", "eta", "elapsed", "error", "done", "resume_notice",
    "likeness_notice", "side_job_error", "training_notice",
    "merge_notice", "slowdown", "losses", "id_losses", "grad_norm", "grad_norms", "grad_clip",
    "step_times", "probes", "likeness", "race", "race_step", "run_id", "samples", "saved", "states",
    "face_scores", "region_watch", "loss_watch",
    "near_duplicates", "second_gpu", "peak_mem", "peak_ram", "gpu_total_gb", "optimizer",
    "clock", "clock_racers", "clock_of",  # (the training time: the charts' Time axis)
    "requests"))  # (what Save now and Sample now find: livereq.py)


def _clock(v) -> dict | None:
    """A clock of an instance's status read back as the trainer writes it (trainclock.Clock); None when it is not one."""
    from ..trainclock import Clock

    c = Clock.from_dict(v)
    return c.to_dict() if c is not None else None


def _lr_pools(v: dict) -> dict | None:
    """The adapted rates of an instance's status (trainer.RateHistory) with rows of plain numbers, one per label; None
    when there are none to draw."""
    labels = [str(x)[:80] for x in v.get("labels")[:16]] if isinstance(v.get("labels"), list) else []
    shares = [_num(x) for x in v.get("shares")] if isinstance(v.get("shares"), list) else []
    rows = [[_num(x) for x in r] for r in (v.get("rows") if isinstance(v.get("rows"), list) else [])[-LIST_MAX:]
            if isinstance(r, list) and len(r) == len(labels) + 1]
    rows = [r for r in rows if None not in r]
    return {"labels": labels, "shares": shares, "rows": rows} if labels and rows else None


def _redact_strings(v, pathy: bool = False):
    if isinstance(v, str):
        return v if pathy else (redact(v, 2000) or "")
    if isinstance(v, list):
        return [_redact_strings(i, pathy) for i in v]
    if isinstance(v, dict):
        return {str(k)[:200]: _redact_strings(x, k in ("samples", "saved", "states", "images", "image"))
                for k, x in v.items()}
    return v


def clean(raw: dict | None, job: str) -> dict | None:
    """An instance's status.json for the page: paths job-relative (runview.clean_status with remote_rel_of), keys of
    an unexpected type left out, list items of an unexpected type dropped (a probe's `images` too)."""
    if not isinstance(raw, dict):
        return None
    from .runview import clean_status

    out = {}
    for k, v in raw.items():
        if k not in _STATUS_KEYS:
            continue
        want = _STATUS_TYPES.get(k)
        if want is not None and (not isinstance(v, want) or (want is not bool and isinstance(v, bool))):
            continue
        if k in _ITEM_TYPES:
            v = [i for i in v if isinstance(i, _ITEM_TYPES[k])]
        if k == "clock" and (v := _clock(v)) is None:
            continue
        if k == "lr_pools" and (v := _lr_pools(v)) is None:
            continue
        if k == "requests":
            v = {what: str(v[what] or "")[:200] for what in livereq.FILES if what in v}
        if k == "clock_racers":
            v = {str(n): c for n, c in ((n, _clock(x)) for n, x in v.items()) if c is not None}
        if k == "probes":
            v = [{**p, "images": [i for i in p.get("images") if isinstance(i, str)]
                  if isinstance(p.get("images"), list) else []} for p in v]
        out[k] = v
    # (paths: job-relative names, checked by safe_parts; every other string: redacted)
    return _redact_strings(clean_status(out, None, rel_of=lambda v: remote_rel_of(v, job)))


def status_answer(run: Run, hooks) -> dict:
    """GET /runs/{fleet id}/status: the status answer's usual fields, `status` from the instance's status.json while
    the relay has it (never another run's), and `remote`."""
    rec = run.fleet_record()
    relay = _relay_of(run)
    key = str(rec.get("key"))
    job = str(rec.get("job") or "")
    state = FLEET_STATES.get(str(rec.get("state") or ""), "stopped")
    view = relay.view(rec) if relay is not None else None
    raw = None
    if relay is not None and view["capability"] == "full" and view["identity"] == "ok":
        raw = relay.cleaned(key, job)
    status = raw
    inst_ok = view is not None and view["connection"] != "instance_gone"
    place = relay.PLACE if relay is not None else cloud_of(rec)
    remote = {**(view or {"instance": _int(rec.get("instance")), "capability": "unknown",
                          "connection": "instance_gone", "note": GONE_NOTE}),
              "summary": _summary(rec), "history": getattr(run, "history_id", None),
              "download": relay.download_view(key) if relay is not None else None,
              "stop": relay.stop_view(key) if relay is not None else None,
              "ask": relay.ask_view(key) if relay is not None and state == "running" else None,  # (about its next step)
              "actions": {"stop": state == "running" and inst_ok and view["connection"] != "moving",
                          "download": inst_ok and relay.DOWNLOADS}}
    return {"id": run.id, "canonical": run.canonical, "kind": "fleet", "state": state, "interrupted": False,
            "where": {"place": place, "detail": str(rec.get("gpu") or "")}, "files": status is not None,
            "status": status, "record": None, "activity": None, "notes": _notes(hooks, status),
            "remote": remote}


def _notes(hooks, status):
    from .runview import notes_of

    try:
        return notes_of(hooks, status, False)
    except Exception:  # noqa: BLE001  (an odd status from an instance: no notes rather than no answer)
        return notes_of(hooks, None, False)


def log_answer(run: Run, lines: int) -> dict:
    rec = run.fleet_record()
    relay = _relay_of(run)
    out = {"lines": [], "size": 0, "url": None, "console": None}
    if relay is None:
        return out
    view = relay.view(rec)
    if view["capability"] == "full" and view["identity"] == "ok":
        e = relay.entry(str(rec["key"]))
        out["lines"] = e["log"][-max(1, int(lines)):]
        log_error = e["log_error"]
    else:
        log_error = None
    out["remote"] = {"connection": view["connection"], "stale_since": view["stale_since"], "note": view["note"],
                     "log_error": log_error}
    return out


def _url(key: str, rel: str) -> str:
    from urllib.parse import quote

    return f"/api/v1/runs/{quote(fleet_id(key), safe=':')}/files/{quote(rel)}"


def pictures_answer(run: Run, hooks) -> dict:
    """The run's probe and sample pictures as the run page draws them (the classic grouping, hooks.probe_steps and
    sample_steps), each with `cached` (here already; the others come when asked for). Built from the relay's copy
    of status.json only; nothing of the instance's folder is listed."""
    from rulztrainer import history as H

    from rulztrainer import clarity

    from .runview import _PROBE_IMAGE, _SAMPLE_IMAGE, NEWEST_LIMIT, _hash, _probe_scores, _round, _sample_score

    rec = run.fleet_record()
    relay = _relay_of(run)
    key = str(rec.get("key"))
    empty = {"source": "none", "probes": [], "samples": [], "newest": []}
    status = None
    if relay is not None:
        view = relay.view(rec)
        if view["capability"] == "full" and view["identity"] == "ok":
            status = relay.cleaned(key, str(rec.get("job") or ""))
    if status is None:
        empty["rev"] = _hash(empty)
        return empty
    here = relay.cached_rels(key)
    names = H.race_names(status)
    probes = [p for p in status.get("probes") or [] if isinstance(p, dict)]
    for p in probes:
        p["images"] = [i for i in p.get("images") or [] if isinstance(i, str) and remote_rel_ok(i) == "probes"]
    samples = [s for s in status.get("samples") or [] if isinstance(s, str) and remote_rel_ok(s) == "samples"]
    scores = [s for s in status.get("face_scores") or [] if isinstance(s, dict) and isinstance(s.get("image"), str)]
    by_image = {Path(img).name: p for p in probes for img in p.get("images") or []}
    out_probes = []
    if hooks.probe_steps is not None:
        for step, (summary, items) in sorted(hooks.probe_steps(probes, names).items()):
            images = []
            for group, path, title, _scores in items:
                name = Path(path).name
                m = _PROBE_IMAGE.search(name)
                img: dict[str, Any] = {"url": _url(key, path), "kind": m["kind"] if m else None,
                                       "seed": int(m["seed"]) if m else None, "cached": path in here}
                if m and m["person"]:
                    img["person"] = m["person"]
                if names:
                    img["racer"] = title
                if not m:
                    img["prompt"] = group or title
                img.update(_probe_scores(by_image.get(name), m["person"] if m and m["person"] else ""))
                if m:
                    sharp = clarity.picture_of(by_image.get(name), name, m["person"] or "")
                    if sharp is not None:  # clarity.py: this picture's index (and the area it was measured at)
                        img["clarity"] = _round(sharp[0])
                        if sharp[1]:
                            img["clarity_area"] = sharp[1]
                images.append(img)
            out_probes.append({"step": int(step), "summary": summary, "images": images})
    by_name = {Path(sc["image"]).name: sc for sc in scores}
    out_samples = []
    if hooks.sample_steps is not None:
        for step, (summary, items) in sorted(hooks.sample_steps(samples, scores, names).items()):
            images = []
            for _group, path, title, _scores in items:
                m = _SAMPLE_IMAGE.search(Path(path).name)
                img = {"url": _url(key, path), "media": "image", "cached": path in here}
                if m:
                    img["prompt_index"] = int(m.group(2))
                if names:
                    img["racer"] = title
                score = _sample_score(by_name.get(Path(path).name))
                if score is not None:
                    img["score"] = score
                images.append(img)
            out_samples.append({"step": int(step), "summary": summary, "images": images})
    newest = []
    for rel in samples[:NEWEST_LIMIT]:
        item = {"url": _url(key, rel), "media": "image", "name": Path(rel).name, "modified": None,
                "cached": rel in here}
        score = _sample_score(by_name.get(Path(rel).name))
        if score is not None:
            item["score"] = score
        newest.append(item)
    out = {"source": "remote", "probes": out_probes, "samples": out_samples, "newest": newest}
    out["rev"] = _hash(out)
    return out


def saved_answer(run: Run) -> dict:
    """The run's LoRA files on the instance (the relay's listing), each with `cached` and its url (fetched into this
    PC's cache on the first ask; for keeps, Download now puts them in the Fleet downloads folder)."""
    from rulztrainer import ckptnames

    rec = run.fleet_record()
    relay = _relay_of(run)
    key = str(rec.get("key"))
    out = {"groups": [], "states": [], "zips": {"loras": None, "logs": None, "probes": None, "samples": None},
           "comfyui": False, "remote": True}
    if relay is None:
        return out
    view = relay.view(rec)
    if view["capability"] != "full" or view["identity"] != "ok":
        return out
    loras = relay.entry(key)["loras"] or []
    here = relay.cached_rels(key)
    # the files are on the instance, so their headers are not read: the likeness of a step comes from the run's probe
    # records, and the best file's step and score from the newest record (the trainer rewrites it at each new best)
    from .runview import _round, _saved_probe_scores
    from .subruns import owners

    st = relay.cleaned(key, str(rec.get("job") or "")) or {}
    probe_of, file_of = owners(st, str(rec.get("job") or ""))
    scores = _saved_probe_scores(st, probe_of)
    newest = {probe_of(p): p for p in st.get("probes") or [] if isinstance(p, dict)}  # (each configuration's last)
    newest.pop(None, None)
    for f in loras:
        c = ckptnames.parse(f["rel"], job=str(rec.get("job") or "") or None)  # (a job named x_switch1_y)
        kind = c.kind if c else "other"
        step = c.step if c else None
        owner = file_of(f["rel"])
        last = newest.get(owner, {})
        likeness = scores.get((owner, step)) if step is not None and kind != "switch" else None
        if kind == "best" and isinstance(last.get("best_step"), int) and not isinstance(last.get("best_step"), bool):
            step, likeness = last["best_step"], _round(last.get("best"))
        out["groups"].append({"title": f["rel"], "files": [{
            "name": f["rel"], "url": _url(key, f["rel"]), "size": f["size"], "modified": f["mtime"],
            "step": step, "kind": kind, "likeness": likeness, "likeness_of": None,
            "best": kind in ("best", "best_face", "best_body", "holdout_best"), "cached": f["rel"] in here}]})
    return out


def images_rev(run: Run) -> str:
    from .runview import _hash

    rec = run.fleet_record()
    relay = _relay_of(run)
    if relay is None:
        return _hash([run.id, "none"])
    key = str(rec.get("key"))
    view = relay.view(rec)
    e = relay.entry(key)
    st = relay.cleaned(key, str(rec.get("job") or "")) or {}
    return _hash([run.id, view["capability"], view["identity"], len(st.get("probes") or []),
                  len(st.get("samples") or []), sorted(relay.cached_rels(key)),
                  [(f["rel"], f["size"]) for f in e["loras"] or []]])


def config_answer(run: Run) -> dict | None:
    rec = run.fleet_record()
    cfg = rec.get("config") if isinstance(rec.get("config"), dict) else None
    if not cfg:
        return None
    from .draft import json_safe
    from .runview import default_config

    defaults = default_config()
    return {"config": json_safe(cfg), "missing": [], "changed": sorted(k for k, v in cfg.items() if k in defaults
                                                                    and defaults[k] != v)}


def fleet_row(lister, rec: dict, instances: dict, relay: Relay, costs: dict) -> dict | None:
    """A live Fleet run as a row of the Runs list (the record row's fields, kind "fleet", plus `remote`)."""
    from .runlist import model_label

    key = str(rec.get("key") or "")
    rid = fleet_id(key)
    if split_id(rid) is None:
        return None
    cfg = rec.get("config") if isinstance(rec.get("config"), dict) else {}
    state = FLEET_STATES.get(str(rec.get("state") or ""), "stopped")
    started = _num(rec.get("started")) or _num(rec.get("first_seen"))
    job = str(rec.get("job") or "")
    when = datetime.fromtimestamp(started).strftime("%b %d %H:%M") if started else ""
    parts = [str(rec["gpu"])] if rec.get("gpu") else []
    if costs.get(key):
        parts.append(str(costs[key]))
    elif _num(rec.get("cost")) is not None:
        parts.append(f"${float(rec['cost']):.2f} (estimate)")
    last = rec.get("last_probe") if isinstance(rec.get("last_probe"), dict) else {}
    best = _num(rec.get("best"))
    exp, arm = str(cfg.get("experiment") or ""), str(cfg.get("experiment_arm") or "")
    model, adapter = lister.fleet_texts(key, rec, cfg)
    return {"id": rid, "kind": "fleet", "job": job, "label": "", "name": f"{job} {when}".strip(), "state": state,
            "interrupted": False, "step": _int(rec.get("step")), "total": _int(rec.get("total")) or None,
            "where": {"place": relay.PLACE, "detail": " · ".join(parts)}, "adapter": adapter,
            "lr": _num(cfg.get("learning_rate")), "model": model or model_label(""),
            "best": {"score": best, "step": _int(rec.get("best_step"))} if best is not None else None,
            "last": {"face": _num(last.get("face")), "body": _num(last.get("body")),
                     "combined": _num(last.get("combined"))},
            "started": started, "updated": _num(rec.get("ended")) or _num(rec.get("modified")) or started,
            "error": redact(rec.get("error")) if state == "failed" else None,
            "experiment": {"name": exp, "arm": arm} if exp or arm else None, "files": False,
            "race": bool(cfg.get("race")),
            "actions": {"again": False, "continue": lister._can_continue(key), "queue_again": False},
            "remote": relay.row_remote(rec, instances)}


# ---------------------------------------------------------------- the routes


def register(api, ui, *, json_body, no_store: dict) -> None:
    """POST /runs/{id}/fleet/stop, /runs/{id}/fleet/ask and /runs/{id}/fleet/download (api.mount calls this on a PC
    only: an instance has no Fleet). All are allowed from other devices (the owner's phone), behind the page's token;
    Stop needs its confirm."""

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def fleet_run(run_id: str):
        run = ui.resolver.resolve(run_id)
        if run is None or run.kind != "fleet" or run.relay() is None:
            raise ApiError(404, "run", "No such run on a vast.ai instance.")
        return run

    @api.post("/runs/{run_id}/fleet/stop")
    def api_fleet_stop(run_id: str, body=Depends(json_body)) -> Response:
        """{"confirm": true, "job", "instance"}: the run's job and instance as the page showed them, checked against a
        fresh read on the server. 409 `confirm` (with nothing done) when they do not match. 202: the stop goes to the
        instance in the background; its outcome is GET /runs/{id}/status's remote.stop."""
        run = fleet_run(run_id)  # first: a 404 before the relay is touched
        return reply(run.relay().stop(run.fleet_record(), body), 202)

    @api.post("/runs/{run_id}/fleet/ask")
    def api_fleet_ask(run_id: str, body=Depends(json_body)) -> Response:
        """{"what": "save" | "sample"}: Save now or Sample now on the instance. 202; its outcome is GET
        /runs/{id}/status's remote.ask."""
        run = fleet_run(run_id)  # first: a 404 before the relay is touched
        return reply(run.relay().ask(run.fleet_record(), body), 202)

    @api.post("/runs/{run_id}/fleet/download")
    def api_fleet_download(run_id: str, body=Depends(json_body)) -> Response:
        """{"kinds": [...]} (default logs, probes, samples, best): Fleet's Download into the Fleet downloads folder, in
        the background. 202; its progress is GET /runs/{id}/status's remote.download."""
        run = fleet_run(run_id)  # first: a 404 before the relay is touched
        return reply(run.relay().download(run.fleet_record(), body), 202)


def file_response(ui, run: Run, path: str, request: Request, send_file, error) -> Response:
    """GET /runs/{fleet id}/files/{path}: a kept copy (always with Content-Disposition and nosniff; pictures and clips
    inline, a LoRA as a download), else 202 {"error": "pending"} while it comes, 404 when the relay never serves it."""
    relay = _relay_of(run)
    if relay is None:
        return error(404, "run", "No such file in this run.")
    state, got = relay.request_file(run.fleet_record(), path)
    if state == "cached":
        media, _cap, inline = REMOTE_TYPES[os.path.splitext(got.name)[1].lower()]
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                   "Content-Security-Policy": "sandbox"}
        return send_file(got.path, request, media, headers, download=not inline, filename=got.name)
    if state == "pending":
        return JSONResponse({"error": "pending", "message": "The file is on its way from the instance.",
                             "retry_after": 2, **got}, status_code=202,
                            headers={"Cache-Control": "no-store", "Retry-After": "2"})
    if state == "failed":
        return JSONResponse({"error": "failed", "message": got, "retry_after": int(FILE_RETRY)}, status_code=503,
                            headers={"Cache-Control": "no-store", "Retry-After": str(int(FILE_RETRY))})
    return error(404, "run", got or "No such file in this run.")
