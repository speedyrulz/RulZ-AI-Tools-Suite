"""Run addresses (docs/new-ui-contract.md, "Run address").

A run id names one run wherever it is, and resolves to an object with operations (summary, status, log tail, list,
open a file), never to a folder path, so phase 6 can add a remote resolver (a relay over the fleet's ssh) that answers
the same calls.

- ``local:<token>``: a job folder on this computer. <token> is the first 24 hex digits of the SHA-256 of the folder's
  resolved path (os.path.normcase: one folder, one token, on Windows whatever the case). URL-safe, holds no path,
  the same after a restart. It resolves for the current job's folder and for the folders that local Previous Runs
  records name.
- ``history:<id>``: a Previous Runs record (rulztrainer/history.py, its "id").
- ``fleet:<key>``: a run on a vast.ai instance (scripts/vast/rulz_fleet.py, its "key"): the summary from the fleet's
  record; phase 6's relay (remoterun.Relay, through FleetRun.relay()) answers its status, log, pictures and files for
  the routes that opt in (api.REMOTE_ROUTES). Its disk_folder() is always None, and its Run file operations stay
  empty: a route that does not ask the relay explicitly gets nothing from the instance.

One id per run (canonical): a `local:` folder with a record goes by `history:`; a `fleet:` run goes by `fleet:<key>`
while the Fleet's record says it runs (the live relay answers), and by the Previous Runs record imported from it
(`history:<id>`, source {"kind": "vast", "key"}) once it has ended and such a record exists that says so too (imports
happen in the classic History tab only, so a record imported while the run ran can still say "running": then the
`fleet:` id stays canonical); that record's own id answers with `fleet:<key>` as canonical meanwhile.
"""
from __future__ import annotations

import copy
import hashlib
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import jobs
from .jobs import JOB, JobState

KINDS = ("local", "history", "fleet", "queue")
SAVED_SALAD = "vast-salad_"  # its id as a saved run: history.VAST_PREFIX before the key
SALAD_KEY = "salad_"  # a run on SaladCloud: rulz_fleet.run_key of `salad:<group>`; a vast.ai run's begins with a number
TOKEN_HEX = 24
ID_PART = re.compile(r"^[A-Za-z0-9._-]{1,255}$")  # history ids and fleet keys are made of these (and local tokens)
LOG_NAME = "train.log"
LIST_LIMIT = 2000  # entries listed per folder at most
# Windows device names: "<root>/NUL" or "<root>/con.txt" opens the device, not a file in the folder
RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$",
            *(f"{d}{n}" for d in ("COM", "LPT") for n in [*"0123456789", chr(0xB9), chr(0xB2), chr(0xB3)])}


_DRIVE_PATH = re.compile(r"[A-Za-z]:[\\/]")


def network_path(value) -> bool:
    """True for a folder or file a record names that is not a plain local path, so it is never resolved, stat'ed or
    read here: on Windows anything but a drive path ("C:\\..."): UNC (\\\\host\\share, //host/share), device and NT
    forms (\\\\?\\, \\\\.\\, \\??\\), rooted (\\x) or relative text; elsewhere anything not absolute or starting with
    two slashes. Told by the text alone: on Windows a lookup of such a path can reach a host over SMB and hand it the
    person's credentials (the 4d rule, scoreroutes.record_network_path)."""
    text = os.fspath(value) if isinstance(value, os.PathLike) else value
    text = text.strip() if isinstance(text, str) else ""
    if not text or "\x00" in text:
        return True
    if os.name == "nt":
        return not _DRIVE_PATH.match(text)
    return not text.startswith("/") or text.startswith("//")


def record_folder_unsafe(rec: dict) -> bool:
    """A record whose job folder must not be looked for: a `job_dir` that is a network path (network_path), or none
    and a job name that is not a plain folder name (the folder would be <root>/output/<job>, and an absolute job name
    replaces the root)."""
    d = rec.get("job_dir")
    if d:
        return network_path(d)
    job = rec.get("job")
    return job is not None and (not isinstance(job, str) or any(c in job for c in "/\\:\x00"))


# ---------------------------------------------------------------- ids


def local_token(folder) -> str:
    key = os.path.normcase(str(Path(folder).resolve()))
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:TOKEN_HEX]


def local_id(folder) -> str:
    return "local:" + local_token(folder)


def split_id(run_id) -> tuple[str, str] | None:
    """(kind, rest) of a well-formed run id, else None. A fleet key becomes a file name (<key>.json), so a Windows
    device name ("CON", "nul.x") is refused too."""
    kind, sep, rest = str(run_id or "").partition(":")
    if not sep or kind not in KINDS or not ID_PART.match(rest) or not rest.strip("."):
        return None
    if rest.split(".")[0].upper() in RESERVED:
        return None
    return kind, rest


def place_text(rec: dict) -> str:
    """Where a Fleet's run is or was: "vast.ai 123", "SaladCloud rulz-trainer-1a2b"."""
    from rulztrainer.history import cloud_of

    inst = rec.get("instance")
    return cloud_of(rec) if inst is None else f"{cloud_of(rec)} {str(inst).removeprefix('salad:')}"


def state_of(status: dict | None, running: bool) -> str:
    """The run strip's rule: a running process is running; else status.json's error is failed, done is finished, any
    other status is stopped; no status is idle."""
    if running:
        return "running"
    if not status:
        return "idle"
    if status.get("error"):
        return "failed"
    return "finished" if status.get("done") else "stopped"


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


# ---------------------------------------------------------------- files inside a run's folder


def safe_parts(rel) -> list[str] | None:
    """The parts of a path relative to a run's folder, or None when it could leave the folder or names something
    other than a plain file there: empty, absolute, a drive (C:), a backslash, a colon (drives, NTFS streams), `.` or
    `..`, an empty part, control characters, a Windows device name (NUL, con.txt) or a part ending in a dot or space
    (Windows drops those, so "x." opens "x")."""
    if not isinstance(rel, str) or not rel or len(rel) > 1024:
        return None
    if rel.startswith("/") or any(c in rel for c in ("\\", ":", "\x00")):
        return None
    parts = rel.split("/")
    for part in parts:
        if part in ("", ".", "..") or any(ord(c) < 32 for c in part) or part != part.rstrip(" ."):
            return None
        if part.split(".")[0].strip().upper() in RESERVED:
            return None
    return parts


def is_inside(path: Path, root: Path) -> bool:
    p, r = os.path.normcase(str(path)), os.path.normcase(str(root))
    return p != r and p.startswith(r.rstrip("\\/") + os.sep)


def contained(root, rel: str, want_dir: bool = False) -> Path | None:
    """The real path of `rel` inside `root` when, with every link and junction followed, it is still inside root and
    is a file (or a folder with want_dir; "" is root itself then). None otherwise."""
    try:
        base = Path(root).resolve(strict=True)
        if want_dir and rel == "":
            return base if base.is_dir() else None
        parts = safe_parts(rel)
        if parts is None:
            return None
        target = base.joinpath(*parts).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if not is_inside(target, base):
        return None
    return target if (target.is_dir() if want_dir else target.is_file()) else None


def tail_lines(path: Path, n: int, chunk: int = 65536) -> list[str]:
    """The last n lines of a text file, read from its end."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            data = b""
            while pos > 0 and data.count(b"\n") <= n:
                size = min(chunk, pos)
                pos -= size
                f.seek(pos)
                data = f.read(size) + data
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    if pos > 0:
        lines = lines[1:]
    return lines[-n:] if n > 0 else []


@dataclass
class RunFile:
    """A file of a run, to be sent: a local one has its path (the API streams it from disk); phase 6's remote resolver
    gives another kind."""
    name: str
    size: int
    path: Path


# ---------------------------------------------------------------- runs


class Run:
    """The operations a run id answers. A run without files here (a fleet run in release 1) answers None / []."""
    kind = ""

    def __init__(self, run_id: str):
        self.id = run_id
        self.canonical = run_id  # the one id the run goes by everywhere (a `local:` run with a record: `history:`)
        self.record: dict | None = None  # the Previous Runs record, when there is one

    def summary(self) -> dict:
        raise NotImplementedError

    def disk_folder(self) -> Path | None:
        """The job folder on this computer, for the modules of rulztrainer/app that work on files (never sent out)."""
        return None

    def kept_folder(self) -> Path | None:
        """The folder a Previous Runs record keeps its pictures and maps in (<history>/<id>/), when there is one."""
        return None

    def open_kept(self, rel: str) -> RunFile | None:
        return None

    def live(self) -> bool:
        """True while this run's process runs (the job this WebUI looks after, in this run's folder)."""
        return False

    def status(self) -> dict | None:
        return None

    def log_tail(self, n: int = 80) -> list[str]:
        return []

    def list_files(self, rel: str = "") -> list[dict] | None:
        return None

    def open_file(self, rel: str) -> RunFile | None:
        return None


def clean_shape(st: dict) -> dict:
    """A status whose `race` and `probes` have the types their readers expect: a status.json copied from elsewhere or
    damaged can hold anything there. The same object when nothing is wrong (these can be large); never changed in
    place (jobs.read_status may share it)."""
    fixed = {}
    race, probes = st.get("race"), st.get("probes")
    if race is not None and not isinstance(race, dict):
        fixed["race"] = {}
    elif race and race.get("names") is not None and not isinstance(race["names"], list):
        fixed["race"] = {k: v for k, v in race.items() if k != "names"}
    if probes is not None and not isinstance(probes, list):
        fixed["probes"] = []
    elif probes and not all(isinstance(p, dict) for p in probes):
        fixed["probes"] = [p for p in probes if isinstance(p, dict)]
    return {**st, **fixed} if fixed else st


class FolderRun(Run):
    """A run whose files are in a folder on this computer. The folder stays inside this object."""

    def __init__(self, run_id: str, folder: Path | None, job: JobState | None = None, kept: Path | None = None):
        super().__init__(run_id)
        self._folder = folder
        self._job = job
        self._kept = kept

    def disk_folder(self) -> Path | None:
        return self._folder

    def kept_folder(self) -> Path | None:
        return self._kept

    def open_kept(self, rel: str) -> RunFile | None:
        f = contained(self._kept, rel) if self._kept is not None else None
        if f is None:
            return None
        try:
            return RunFile(name=f.name, size=f.stat().st_size, path=f)
        except OSError:
            return None

    def live(self) -> bool:
        if self._folder is None or self._job is None:
            return False
        current, alive = jobs.current(self._job)
        return bool(alive and current is not None and local_token(current) == local_token(self._folder))

    def status(self) -> dict | None:
        st = jobs.read_status(self._folder) if self._folder is not None else None
        return clean_shape(st) if isinstance(st, dict) else None

    def log_tail(self, n: int = 80) -> list[str]:
        f = contained(self._folder, LOG_NAME) if self._folder is not None else None
        return tail_lines(f, n) if f is not None else []

    def list_files(self, rel: str = "") -> list[dict] | None:
        d = contained(self._folder, rel, want_dir=True) if self._folder is not None else None
        if d is None:
            return None
        out = []
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)[:LIST_LIMIT]
        except OSError:
            return None
        for e in entries:
            name = (rel + "/" if rel else "") + e.name
            kind_dir = contained(self._folder, name, want_dir=True) is not None
            if not kind_dir and contained(self._folder, name) is None:
                continue  # a link out of the folder, a device name ...: not listed
            try:
                st = e.stat()
            except OSError:
                continue
            out.append({"name": e.name, "dir": kind_dir, "size": None if kind_dir else st.st_size,
                        "modified": st.st_mtime})
        return out

    def open_file(self, rel: str) -> RunFile | None:
        f = contained(self._folder, rel) if self._folder is not None else None
        if f is None:
            return None
        try:
            size = f.stat().st_size
        except OSError:
            return None
        return RunFile(name=f.name, size=size, path=f)


class LocalRun(FolderRun):
    kind = "local"

    def __init__(self, run_id: str, folder: Path, job: JobState, where: str, record: dict | None = None):
        super().__init__(run_id, folder, job)
        self._where = where
        self.record = record
        if record is not None:
            self.canonical = f"history:{record['id']}"

    def summary(self) -> dict:
        live = self.live()
        st = self.status()
        state = state_of(st, live)
        st = st or {}
        return {"id": self.id, "kind": self.kind, "job": self._folder.name, "state": state,
                "step": _int(st.get("step")) if state != "idle" else None,
                "total": (_int(st.get("total")) or None) if state != "idle" else None, "where": self._where}


HISTORY_STATES = {"running": "running", "finished": "finished", "done": "finished", "error": "failed",
                  "failed": "failed", "stopped": "stopped", "ended": "stopped"}


class HistoryRun(FolderRun):
    """A Previous Runs record. Its files: the job folder while it still holds this run (webui.history_job_dir)."""
    kind = "history"

    def __init__(self, run_id: str, record: dict, folder: Path | None, where: str, job: JobState | None = None,
                 kept: Path | None = None):
        super().__init__(run_id, folder, job, kept)
        self._rec, self._where = record, where
        self.record = record

    def summary(self) -> dict:
        rec = self._rec
        src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
        where = place_text(src) if src.get("kind") == "vast" and src.get("instance") else self._where
        return {"id": self.id, "kind": self.kind, "job": str(rec.get("job") or ""),
                "state": HISTORY_STATES.get(str(rec.get("state") or ""), "stopped"), "step": _int(rec.get("step")),
                "total": _int(rec.get("total")) or None, "where": where}


FLEET_STATES = {"running": "running", "done": "finished", "finished": "finished", "error": "failed",
                "failed": "failed", "ended": "stopped", "lost": "stopped", "stopped": "stopped"}


class FleetRun(Run):
    """A run on a vast.ai instance, from the fleet's record. Its Run operations stay empty (no disk folder, no files):
    what comes from the instance comes only through relay(), which the routes that opt in ask explicitly."""
    kind = "fleet"

    def __init__(self, run_id: str, record: dict, relay=None):
        super().__init__(run_id)
        self._rec = record
        self._relay = relay
        self.history_id: str | None = None  # `history:<id>` of the record imported from this run, when there is one

    def fleet_record(self) -> dict:
        """The fleet's record of this run (scripts/vast/rulz_fleet.py: its config, states_pulled, ...)."""
        return self._rec

    def relay(self):
        """The relay (remoterun.Relay) of the UI that resolved this run, or None (no Fleet here)."""
        return self._relay

    def summary(self) -> dict:
        rec = self._rec
        return {"id": self.id, "kind": self.kind, "job": str(rec.get("job") or ""),
                "state": FLEET_STATES.get(str(rec.get("state") or ""), "stopped"), "step": _int(rec.get("step")),
                "total": _int(rec.get("total")) or None, "where": place_text(rec)}


class QueueRun(Run):
    """A run waiting in this PC's queue (its entry id): a summary and its settings, no files."""
    kind = "queue"

    def __init__(self, run_id: str, entry: dict, where: str):
        super().__init__(run_id)
        self._entry, self._where = entry, where

    def entry(self) -> dict:
        return self._entry

    def summary(self) -> dict:
        cfg = self._entry.get("config") if isinstance(self._entry.get("config"), dict) else {}
        return {"id": self.id, "kind": self.kind, "job": str(self._entry.get("job") or ""), "state": "queued",
                "step": 0, "total": _int(cfg.get("steps")) or None, "where": self._where}


# ---------------------------------------------------------------- the resolver

SCAN_SECONDS = 2.0  # the runs folders are looked through again after this long


class HistoryIndex:
    """The Previous Runs records and what is worked out from them, for one state of the folder."""

    def __init__(self, records: list[dict], folders: dict[str, Path], by_token: dict[str, list[dict]]):
        self.records, self.folders, self.by_token = records, folders, by_token
        self.by_id = {r.get("id"): r for r in records}
        self.by_vast_key = vast_keys(records)  # Fleet run key -> the Previous Runs record imported from it


def fleet_settled(fleet_rec: dict, record: dict) -> bool:
    """Does the Previous Runs record imported from a Fleet run stand for it (the canonical id rule, at the top of this
    file)? Yes once the Fleet run has ended and the record no longer says running (it was imported after the end)."""
    return fleet_rec.get("state") != "running" and record.get("state") != "running"


def vast_keys(records: list[dict]) -> dict[str, dict]:
    """{Fleet run key: record} of the records imported from vast.ai runs (source {"kind": "vast", "key"})."""
    out: dict[str, dict] = {}
    for r in records:
        src = r.get("source") if isinstance(r, dict) else None
        if isinstance(src, dict) and src.get("kind") == "vast" and src.get("key") and r.get("id"):
            out.setdefault(str(src["key"]), r)
    return out


# Job folders whose run_id is kept at once. Far above any real runs list: the list asks for every folder in the same
# order at each look, so with fewer places than folders every look would read every status.json again.
STATUS_IDS_KEEP = 20000
_status_ids: OrderedDict[str, tuple] = OrderedDict()  # status.json path -> (stamp, ok, run_id), least recent first
_status_ids_lock = threading.Lock()


def status_run_id(folder) -> tuple[bool, str | None]:
    """(status.json could be read as a JSON object, its run_id or None), read again only when the file changed. The
    stamp is (mtime_ns, size, file id): the trainer replaces status.json atomically at every write, which gives it a new
    file id even when a clock tick and the size are the same; only an in-place rewrite of the same size within one tick
    could be missed. A file that cannot be read now (locked, torn) is not kept."""
    if folder is None:
        return False, None
    path = os.path.join(os.fspath(folder), "status.json")
    try:
        st = os.stat(path)
    except OSError:
        with _status_ids_lock:
            _status_ids.pop(path, None)
        return False, None
    stamp = (st.st_mtime_ns, st.st_size, st.st_ino)  # (taken before the read: a rewrite meanwhile is seen next time)
    with _status_ids_lock:
        kept = _status_ids.get(path)
        if kept is not None and kept[0] == stamp:
            _status_ids.move_to_end(path)
            return kept[1], _copy_id(kept[2])
    status = jobs.read_status(folder)
    if status is None:
        return False, None
    ok = isinstance(status, dict)
    rid = status.get("run_id") if ok else None
    with _status_ids_lock:
        _status_ids[path] = (stamp, ok, rid)
        _status_ids.move_to_end(path)
        while len(_status_ids) > STATUS_IDS_KEEP:
            _status_ids.popitem(last=False)
    return ok, _copy_id(rid)


def _copy_id(rid):
    """A kept run_id for a caller: what status.json holds is a string; any other JSON value is copied, so a caller
    that changes it cannot change what is kept."""
    return copy.deepcopy(rid) if isinstance(rid, (list, dict)) else rid


class Resolver:
    """Run id -> Run. history_root: a callable giving the Previous Runs folder (rulztrainer.history.history_dir);
    history_job_dir(record, records): the record's folder while it holds that run (webui.history_job_dir); fleet(): the
    Fleet (None on a vast.ai instance, which has none); runs_folders(): the folders whose sub-folders are job folders
    (output and the saved output_dir); queue_waiting(): the waiting queue entries. `relay` (set by api.NewUI after
    construction): the remoterun.Relay a `fleet:` run is handed. `salad` (set there too): the same for SaladCloud's runs
    (saladruns.SaladRelay), or None where it is off."""

    relay = None
    salad = None
    def __init__(self, job: JobState = JOB, history_root: Callable[[], Path] | None = None,
                 history_job_dir: Callable[[dict, list], Path | None] | None = None,
                 fleet: Callable[[], object] | None = None, where: str = "this PC",
                 runs_folders: Callable[[], list] | None = None,
                 queue_waiting: Callable[[], list] | None = None):
        self.job = job
        self.history_root = history_root
        self.history_job_dir = history_job_dir
        self.fleet = fleet
        self.where = where
        self.runs_folders = runs_folders
        self.queue_waiting = queue_waiting
        self._lock = threading.Lock()
        self._history: tuple = (None, None)  # (signature, HistoryIndex)
        self._scan: tuple = (0.0, {})  # (when, token -> folder)
        self._ids: dict[str, str] = {}  # str(folder) -> local id (a resolve() per call would stat the whole path)

    # -- ids

    def local_id(self, folder, index: HistoryIndex | None = None) -> str | None:
        """The id a job folder goes by: `history:<id>` when a record holds it, else `local:<token>` (the pill). index:
        the history_index() of a caller that asks for many folders."""
        if folder is None:
            return None
        plain = self.plain_local_id(folder)
        try:
            rec = self.holder(folder, index)
        except Exception:  # noqa: BLE001  (an odd record: the plain id still names the run)
            rec = None
        return f"history:{rec['id']}" if rec is not None else plain

    def plain_local_id(self, folder) -> str:
        key = str(folder)
        with self._lock:
            known = self._ids.get(key)
        if known is None:
            known = local_id(folder)
            with self._lock:
                if len(self._ids) > 256:
                    self._ids.clear()
                self._ids[key] = known
        return known

    # -- the history, read again only when its files changed

    def history_index(self) -> HistoryIndex:
        if self.history_root is None:
            return HistoryIndex([], {}, {})
        from rulztrainer import history as H

        try:
            root = self.history_root()
            sig = (str(root), H.signature(root))
        except OSError:
            return HistoryIndex([], {}, {})
        with self._lock:
            if self._history[0] == sig:
                return self._history[1]
        records = H.list_runs(root)
        folders: dict[str, Path] = {}
        by_token: dict[str, list[dict]] = {}
        for rec in records:
            d = rec.get("job_dir")
            src = rec.get("source")
            src = src if isinstance(src, dict) else {}
            # a `local:` id is a run of this PC; a downloaded vast.ai run keeps its files under its `history:` id
            if d and src.get("kind") in (None, "local"):
                if network_path(d):  # never resolved: a network job_dir is no folder of this PC
                    continue
                try:
                    tok = local_token(d)
                except (OSError, RuntimeError, ValueError):
                    continue
                folders.setdefault(tok, Path(d))
                by_token.setdefault(tok, []).append(rec)
        index = HistoryIndex(records, folders, by_token)
        with self._lock:
            self._history = (sig, index)
        return index

    def history(self) -> tuple[list[dict], dict[str, Path]]:
        index = self.history_index()
        return index.records, index.folders

    def holder(self, folder, index: HistoryIndex | None = None) -> dict | None:
        """The record that holds this job folder (its status.json's run_id, else webui's history_job_dir rule), or
        None: a folder with no record. index: the history_index() of a caller that asks for many folders (one look at
        the history files for all of them)."""
        index = self.history_index() if index is None else index
        if not index.records:
            return None
        rid = status_run_id(folder)[1]
        if rid:
            rec = index.by_id.get(rid)
            src = rec.get("source") if rec else None
            return rec if rec is not None and not (isinstance(src, dict) and src.get("kind") == "vast") else None
        if self.history_job_dir is None:
            return None
        tok = local_token(folder)
        for rec in sorted(index.by_token.get(tok, []), key=lambda r: r.get("started") or 0, reverse=True):
            try:
                found = self.history_job_dir(rec, index.records)
            except Exception:  # noqa: BLE001
                found = None
            if found and local_token(found) == tok:
                return rec
        return None

    # -- job folders in the runs folders

    def scan(self) -> dict[str, Path]:
        """token -> folder of the job folders (a status.json directly inside) under the runs folders. Names starting
        with an underscore (_history, _crops ...) are not jobs."""
        import time

        with self._lock:
            when, found = self._scan
        if self.runs_folders is None or time.monotonic() - when < SCAN_SECONDS and when:
            return found
        out: dict[str, Path] = {}
        try:
            roots = list(self.runs_folders() or [])
        except Exception:  # noqa: BLE001
            roots = []
        for root in roots:
            try:
                entries = sorted(os.scandir(root), key=lambda e: e.name)
            except OSError:
                continue
            for e in entries:
                if e.name.startswith("_") or not e.is_dir():
                    continue
                p = Path(e.path)
                try:
                    if not (p / "status.json").is_file():
                        continue
                    out.setdefault(local_token(p), p)
                except (OSError, RuntimeError, ValueError):
                    continue
        with self._lock:
            self._scan = (time.monotonic(), out)
        return out

    # -- resolve

    def resolve(self, run_id, allow_subrun: bool = False) -> Run | None:
        """The run an id names, or None. A race configuration's id (`<race id>~<name>`, subruns.py) resolves only
        with allow_subrun=True: every other caller gets None (fail closed), and a route that wants to say why asks
        refuses(run_id) (409 `race_config`)."""
        parts = split_id(run_id)
        if parts is None:
            if not allow_subrun or "~" not in str(run_id or ""):
                return None
            from .subruns import resolve_subrun

            return resolve_subrun(self, run_id)
        kind, rest = parts
        try:
            if kind == "local":
                return self._local(f"local:{rest}", rest)
            if kind == "history":
                return self._history_run(f"history:{rest}", rest)
            if kind == "queue":
                return self._queue_run(f"queue:{rest}", rest)
            return self._fleet_run(f"fleet:{rest}", rest)
        except (OSError, RuntimeError, ValueError):
            return None

    def resolve_any(self, run_id) -> Run | None:
        """resolve() for a route that takes a race configuration too (only an id with `~` asks for one, so a plain id
        goes through resolve(run_id) exactly as before)."""
        if "~" in str(run_id or ""):
            return self.resolve(run_id, allow_subrun=True)
        return self.resolve(run_id)

    def refuses(self, run_id) -> bool:
        """Is this the id of a real race configuration (that a route which has not opted in refuses with 409
        `race_config`, rather than 404)?"""
        return "~" in str(run_id or "") and self.resolve(run_id, allow_subrun=True) is not None

    def get(self, run_id, allow_subrun: bool = False) -> Run:
        """resolve() for a route: ApiError 404 `run` for no run, 409 `race_config` for a race configuration on a
        route that does not take one."""
        from .security import ApiError
        from .subruns import REFUSAL

        run = self.resolve_any(run_id) if allow_subrun else self.resolve(run_id)
        if run is None:
            if not allow_subrun and self.refuses(run_id):
                raise ApiError(409, "race_config", REFUSAL)
            raise ApiError(404, "run", "No such run.")
        return run

    def _local(self, run_id: str, token: str) -> Run | None:
        current = self.job.job_dir
        folder = None
        if current is not None and self.plain_local_id(current) == run_id:
            folder = Path(current)
        else:
            folder = self.history()[1].get(token) or self.scan().get(token)
        if folder is None or not Path(folder).is_dir():
            return None
        rec = None
        try:
            rec = self.holder(folder)
        except Exception:  # noqa: BLE001
            rec = None
        return LocalRun(run_id, Path(folder), self.job, self.where, rec)

    def kept_of(self, rid: str) -> Path | None:
        if self.history_root is None:
            return None
        try:
            d = Path(self.history_root()) / rid
        except OSError:
            return None
        return d if d.is_dir() and d.parent == Path(self.history_root()) else None

    def _history_run(self, run_id: str, rid: str) -> Run | None:
        index = self.history_index()
        rec = index.by_id.get(rid)
        if rec is None:
            # Saved when it had ended, and then it went on on another machine: the run there is saved later, or was.
            key = rid.removeprefix(SAVED_SALAD)
            live = self._fleet_record(SALAD_KEY + key)[0] if key != rid else None
            return self._fleet_run(f"fleet:{live['key']}", live["key"]) if live and live["key"] != SALAD_KEY + key else None
        folder = None
        if self.history_job_dir is not None and not record_folder_unsafe(rec):  # (a network job_dir: never looked up)
            try:
                folder = self.history_job_dir(rec, index.records)
            except Exception:  # noqa: BLE001  (an odd record: no files, the summary still answers)
                folder = None
        run = HistoryRun(run_id, rec, Path(folder) if folder else None, self.where, self.job, self.kept_of(rid))
        src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
        key = str(src.get("key") or "")
        if src.get("kind") == "vast" and key and split_id(f"fleet:{key}") is not None:
            live = self._fleet_record(key)[0]  # (None: the record stays canonical)
            if isinstance(live, dict) and live.get("key") == key and not fleet_settled(live, rec):
                run.canonical = f"fleet:{key}"  # (the canonical id rule, at the top of this file)
        return run

    def _queue_run(self, run_id: str, entry_id: str) -> Run | None:
        if self.queue_waiting is None:
            return None
        try:
            waiting = self.queue_waiting() or []
        except Exception:  # noqa: BLE001
            return None
        entry = next((e for e in waiting if isinstance(e, dict) and e.get("id") == entry_id), None)
        return QueueRun(run_id, entry, self.where) if entry is not None else None

    def _fleet_record(self, key: str) -> tuple[dict | None, object]:
        """(the record, the relay) of a Fleet run, from the Fleet of its cloud. SaladCloud: the record of the machine that has the
        run now, when the one of `key` was taken away."""
        if key.startswith(SALAD_KEY):
            rec = self.salad.newest(key) if self.salad is not None else None
            return rec, self.salad
        relay = self.relay
        try:
            return self.fleet().load_run(key) if self.fleet is not None else None, relay
        except Exception:  # noqa: BLE001  (no fleet module, an unreadable record)
            return None, relay

    def _fleet_run(self, run_id: str, key: str) -> Run | None:
        rec, relay = self._fleet_record(key)
        if key.startswith(SALAD_KEY) and isinstance(rec, dict):
            key = rec["key"]
        if not isinstance(rec, dict) or rec.get("key") != key:
            return None
        run = FleetRun(run_id, rec, relay)
        run.canonical = f"fleet:{key}"
        held = self.history_index().by_vast_key.get(key)
        if held is not None:
            run.history_id = f"history:{held['id']}"
            if fleet_settled(rec, held):
                run.canonical = run.history_id  # (the canonical id rule, at the top of this file)
        return run
