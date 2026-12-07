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
  record only; its files are not served in release 1 (the relay is phase 6).
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import jobs
from .jobs import JOB, JobState

KINDS = ("local", "history", "fleet")
TOKEN_HEX = 24
ID_PART = re.compile(r"^[A-Za-z0-9._-]{1,255}$")  # history ids and fleet keys are made of these (and local tokens)
LOG_NAME = "train.log"
LIST_LIMIT = 2000  # entries listed per folder at most
# Windows device names: "<root>/NUL" or "<root>/con.txt" opens the device, not a file in the folder
RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$",
            *(f"{d}{n}" for d in ("COM", "LPT") for n in [*"0123456789", chr(0xB9), chr(0xB2), chr(0xB3)])}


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
    except (TypeError, ValueError):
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

    def summary(self) -> dict:
        raise NotImplementedError

    def status(self) -> dict | None:
        return None

    def log_tail(self, n: int = 80) -> list[str]:
        return []

    def list_files(self, rel: str = "") -> list[dict] | None:
        return None

    def open_file(self, rel: str) -> RunFile | None:
        return None


class FolderRun(Run):
    """A run whose files are in a folder on this computer. The folder stays inside this object."""

    def __init__(self, run_id: str, folder: Path | None):
        super().__init__(run_id)
        self._folder = folder

    def status(self) -> dict | None:
        st = jobs.read_status(self._folder) if self._folder is not None else None
        return st if isinstance(st, dict) else None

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

    def __init__(self, run_id: str, folder: Path, job: JobState, where: str):
        super().__init__(run_id, folder)
        self._job, self._where = job, where

    def summary(self) -> dict:
        current = self._job.job_dir
        live = current is not None and local_token(current) == self.id.partition(":")[2] and jobs.running(self._job)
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

    def __init__(self, run_id: str, record: dict, folder: Path | None, where: str):
        super().__init__(run_id, folder)
        self._rec, self._where = record, where

    def summary(self) -> dict:
        rec = self._rec
        src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
        where = f"vast.ai {src.get('instance')}" if src.get("kind") == "vast" and src.get("instance") else self._where
        return {"id": self.id, "kind": self.kind, "job": str(rec.get("job") or ""),
                "state": HISTORY_STATES.get(str(rec.get("state") or ""), "stopped"), "step": _int(rec.get("step")),
                "total": _int(rec.get("total")) or None, "where": where}


FLEET_STATES = {"running": "running", "done": "finished", "finished": "finished", "error": "failed",
                "failed": "failed", "ended": "stopped", "lost": "stopped", "stopped": "stopped"}


class FleetRun(Run):
    """A run on a vast.ai instance, from the fleet's record (no files in release 1)."""
    kind = "fleet"

    def __init__(self, run_id: str, record: dict):
        super().__init__(run_id)
        self._rec = record

    def summary(self) -> dict:
        rec = self._rec
        inst = rec.get("instance")
        return {"id": self.id, "kind": self.kind, "job": str(rec.get("job") or ""),
                "state": FLEET_STATES.get(str(rec.get("state") or ""), "stopped"), "step": _int(rec.get("step")),
                "total": _int(rec.get("total")) or None, "where": f"vast.ai {inst}" if inst is not None else "vast.ai"}


# ---------------------------------------------------------------- the resolver


class Resolver:
    """Run id -> Run. history_root: a callable giving the Previous Runs folder (rulztrainer.history.history_dir);
    history_job_dir(record, records): the record's folder while it holds that run (webui.history_job_dir); fleet(): the
    Fleet (None on a vast.ai instance, which has none)."""

    def __init__(self, job: JobState = JOB, history_root: Callable[[], Path] | None = None,
                 history_job_dir: Callable[[dict, list], Path | None] | None = None,
                 fleet: Callable[[], object] | None = None, where: str = "this PC"):
        self.job = job
        self.history_root = history_root
        self.history_job_dir = history_job_dir
        self.fleet = fleet
        self.where = where
        self._lock = threading.Lock()
        self._history: tuple = (None, [], {})  # (signature, records, local token -> folder)
        self._ids: dict[str, str] = {}  # str(folder) -> local id (a resolve() per call would stat the whole path)

    # -- ids

    def local_id(self, folder) -> str | None:
        if folder is None:
            return None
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

    def history(self) -> tuple[list[dict], dict[str, Path]]:
        if self.history_root is None:
            return [], {}
        from rulztrainer import history as H

        try:
            root = self.history_root()
            sig = (str(root), H.signature(root))
        except OSError:
            return [], {}
        with self._lock:
            if self._history[0] == sig:
                return self._history[1], self._history[2]
        records = H.list_runs(root)
        folders: dict[str, Path] = {}
        for rec in records:
            d = rec.get("job_dir")
            src = rec.get("source")
            src = src if isinstance(src, dict) else {}
            # a `local:` id is a run of this PC; a downloaded vast.ai run keeps its files under its `history:` id
            if d and src.get("kind") in (None, "local"):
                try:
                    folders.setdefault(local_token(d), Path(d))
                except (OSError, RuntimeError, ValueError):
                    continue
        with self._lock:
            self._history = (sig, records, folders)
        return records, folders

    # -- resolve

    def resolve(self, run_id) -> Run | None:
        parts = split_id(run_id)
        if parts is None:
            return None
        kind, rest = parts
        try:
            if kind == "local":
                return self._local(f"local:{rest}", rest)
            if kind == "history":
                return self._history_run(f"history:{rest}", rest)
            return self._fleet_run(f"fleet:{rest}", rest)
        except (OSError, RuntimeError, ValueError):
            return None

    def _local(self, run_id: str, token: str) -> Run | None:
        current = self.job.job_dir
        folder = None
        if current is not None and self.local_id(current) == run_id:
            folder = Path(current)
        else:
            folder = self.history()[1].get(token)
        if folder is None or not Path(folder).is_dir():
            return None
        return LocalRun(run_id, Path(folder), self.job, self.where)

    def _history_run(self, run_id: str, rid: str) -> Run | None:
        records, _ = self.history()
        rec = next((r for r in records if r.get("id") == rid), None)
        if rec is None:
            return None
        folder = None
        if self.history_job_dir is not None:
            try:
                folder = self.history_job_dir(rec, records)
            except Exception:  # noqa: BLE001  (an odd record: no files, the summary still answers)
                folder = None
        return HistoryRun(run_id, rec, Path(folder) if folder else None, self.where)

    def _fleet_run(self, run_id: str, key: str) -> Run | None:
        if self.fleet is None:
            return None
        try:
            rec = self.fleet().load_run(key)
        except Exception:  # noqa: BLE001  (no fleet module, an unreadable record)
            return None
        if not isinstance(rec, dict) or rec.get("key") != key:
            return None
        return FleetRun(run_id, rec)
