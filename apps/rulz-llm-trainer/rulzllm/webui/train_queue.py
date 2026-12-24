"""The run queue: new runs that wait for the cards and start one after another. No NiceGUI in here.

    TrainQueue    the queue file, edited by the pages and by the runner
    QueueRunner   one thread per install that follows the run under way and starts the next one

Files, in the app folder: `.webui_queue.json` (the queue), `.webui_queue.lock` (held for milliseconds around each
change), `.webui_queue_runner.lock` (held for as long as a process runs the queue: with two copies of the app, one
does) and `.webui_queue_cards.json` (the memory each card had free at the last training start of the app, by hand too).

    {"version": 1, "paused": null | {"by", "at", "text"}, "fails": 0, "go_on": null | "<run folder>",
     "resumed": <when Continue was pressed last, or 0>,
     "entries": [{"id", "name", "output_root", "added", "config", "files", "state": "waiting" | "held" | "starting" |
                  "running", "held": null | {"why", "text", "at"}, "anyway": false,
                  "started": null | {"at", "record_started", "pid", "create_time"}}],
     "recent": [{"id", "name", "job_dir", "result": "done" | "failed" | "stopped" | "killed", "text", "at"}]}

A run must never start twice, and never take the cards from the user:
* "starting" is on disk before the process exists. After a crash nothing returns from there to "waiting" unless the run
  folder is still free (its config.yaml is written before the process is made); what cannot be told is held.
* The next run starts when the process of the one before is gone, not when its status says done: the exports run inside.
* Every start of the app pauses the queue, and so does a stop nobody explained or a run that vanished. Each end pauses
  it once: after Continue the queue goes on, and what ended before the app started is no news.
* Before a start: no job of this app, no trainer started elsewhere (a process scan and the run locks), the data files
  as they were queued, and the memory free at two looks in a row. What cannot be told means wait.

Nothing slow (hashing, nvidia-smi, a start) happens while the queue's lock is held. The pages call every method that
changes the queue through run.io_bound; `peek`, `reserved_names` and `QueueRunner.view` are for their event loop.
"""
from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from rulzllm import config as rcfg

from .. import keep, keepawake, starting
from ..runlock import HELD_ERRNOS, is_held
from . import jobs as jobs_mod
from . import runconfig, settings
from .jobs import (ACTIVE_STATES, CONSOLE_FILE, JobBusy, JobTaken, job_name_error, job_taken, list_runs, process_alive,
                   read_status, suggest_free_name, tail_lines)

try:  # a requirement of the app; without it nothing can be told about other runs, and the queue waits
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

QUEUE_FILE = ".webui_queue.json"
QUEUE_LOCK = ".webui_queue.lock"
RUNNER_LOCK = ".webui_queue_runner.lock"
CARDS_FILE = ".webui_queue_cards.json"
VERSION = 1
STATES = ("waiting", "held", "starting", "running")
MAX_FAILS = 3  # queued runs that fail in a row before the queue pauses
RECENT = 10
LOCK_SECONDS = 3.0  # how long a change waits for another one

ROOM_SECONDS = 15.0  # between two looks at the free memory
CARD_FRACTION = 0.9  # never ask for more than this part of a card: an estimate that is too high must not wait for ever
FREE_MARGIN = 0.5  # GiB less than at the last start still counts as "as free as it was then"
DESKTOP_FRACTION = 0.75  # a card with less of it free at a start has another model on it, not just a desktop
NOTE_START_SECONDS = 3.0  # a reading that came later than this after a start may show the trainer's own memory
MODEL_RETRY_SECONDS = 600.0  # a model whose config.json could not be read is tried again after this
OWNER_SECONDS = 10.0  # between two tries at the runner lock
NOTE_SECONDS = 60.0  # between two cheap looks at the waiting runs' files
EXIT_SECONDS = 5.0  # how long to wait for the exit code of a process that is gone
AWAKE_AFTER_START = 120.0  # the trainer asks for itself once it is up
AWAKE_WAITING = 3600.0  # a card that never gets free must not keep the PC on for days

PAUSE_TEXTS = {
    "user": "Paused. The run under way goes on; no other run starts.",
    "restart": "Paused because the app was restarted. Press Continue to go on.",
    "stop": "Paused because you stopped {name}.",
    "killed": "Paused because {name} ended without a message (closed from outside, or a crash).",
    "failures": "Paused: three runs in a row failed. Look at them before you continue.",
    "error": "Paused: {name} could not be started: {text}",
    "damaged": "The queue file was damaged. It was kept as {text}; the queue is empty.",
}
UNCLEAR_TEXT = "The app closed while this run was starting. Look at its folder before you queue it again."
OTHER_COPY_TEXT = "Another copy of this app runs the queue."


class QueueError(Exception):
    """Something the queue cannot do; the text is for the user."""


class FilesMissing(QueueError):
    """A data file is not there or cannot be read."""


class FilesBusy(QueueError):
    """A data file is being written this moment."""


class _Damaged(Exception):
    """The queue file is there and readable, and it is not a queue."""


def _pause(by: str, name: str = "", text: str = "") -> dict:
    return {"by": by, "at": time.time(), "text": PAUSE_TEXTS[by].format(name=name or "a run", text=text)}


def _empty() -> dict:
    return {"version": VERSION, "paused": None, "fails": 0, "go_on": None, "resumed": 0.0, "entries": [], "recent": []}


def _checked(data: Any) -> dict:
    """The file's content as a queue with every key, or _Damaged."""
    if not isinstance(data, dict) or data.get("version") != VERSION or not isinstance(data.get("entries"), list):
        raise _Damaged
    out = {**_empty(), **data}
    if out["paused"] is not None and not isinstance(out["paused"], dict):
        out["paused"] = _pause("user")  # (paused, whatever it says: never read as "go")
    out["fails"] = out["fails"] if isinstance(out["fails"], int) else 0
    out["go_on"] = out["go_on"] if isinstance(out["go_on"], str) else None
    out["resumed"] = out["resumed"] if isinstance(out["resumed"], (int, float)) else 0.0
    out["recent"] = [r for r in out["recent"] if isinstance(r, dict)] if isinstance(out["recent"], list) else []
    entries = []
    for e in out["entries"]:
        if not (isinstance(e, dict) and all(isinstance(e.get(k), str) and e[k] for k in ("id", "name", "output_root"))
                and isinstance(e.get("config"), dict) and e.get("state") in STATES):
            raise _Damaged
        entries.append({"added": 0.0, "files": [], "held": None, "anyway": False, "started": None, **e})
    out["entries"] = entries
    return out


def _folder(entry: dict) -> Path:
    return Path(entry["output_root"]) / entry["name"]


def _stop_asked(folder: Path) -> float | None:
    """When STOP was written for a run (the file stays until the run is started again), or None."""
    try:
        return (folder / jobs_mod.STOP_FILE).stat().st_mtime
    except OSError:
        return None


def _path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _same(a: str | Path | None, b: str | Path | None) -> bool:
    return bool(a) and bool(b) and _path_key(a) == _path_key(b)


def waiting_count(data: dict) -> int:
    return sum(e["state"] == "waiting" for e in data["entries"])


def runs_text(n: int) -> str:
    return f"{n} run{'' if n == 1 else 's'} waiting"


# ----------------------------------------------------------------------------------------------------------------
# The queue file
# ----------------------------------------------------------------------------------------------------------------

class TrainQueue:
    """The queue file. The constructor touches nothing; `folder` None is the app folder, looked up at each use."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder
        self._threads = threading.Lock()
        self._seen: tuple[tuple, dict] | None = None  # (path, inode, time, size) -> the parsed file

    def _file(self, name: str) -> Path:
        return (self.folder or settings.app_dir()) / name

    @property
    def path(self) -> Path:
        return self._file(QUEUE_FILE)

    # ---- reading and writing
    def _load(self) -> dict:
        """The file as it is now; no file is an empty queue. _Damaged, or QueueError when it cannot be read now."""
        for attempt in range(8):
            try:
                raw = self.path.read_bytes()
                break
            except FileNotFoundError:
                return _empty()
            except OSError as e:  # on Windows the file is briefly locked while it is replaced: look again
                if attempt == 7:
                    raise QueueError(f"The queue file cannot be read ({e}).") from e
                time.sleep(0.01)
        try:
            data = json.loads(raw.decode("utf-8-sig"))
        except (ValueError, RecursionError):
            raise _Damaged from None
        return _checked(data)

    def _key(self) -> tuple | None:
        path = self.path
        try:
            info = path.stat()
        except OSError:
            return None
        return (str(path), info.st_ino, info.st_mtime_ns, info.st_size)

    def peek(self) -> dict:
        """The queue as it is now, for reading only (do not change it). Never raises and takes no lock; parsed again
        only when the file changed. Two keys are not in the file: `error` (why it cannot be read now, else "") and
        `damaged` (True until the runner has put a damaged file aside)."""
        key, hit = self._key(), self._seen
        if key is None:
            self._seen = None
        elif hit is not None and hit[0] == key:
            return hit[1]
        try:
            data = {**self._load(), "error": "", "damaged": False}
        except _Damaged:
            return {**_empty(), "paused": {"by": "damaged", "at": time.time(), "text": "The queue file is damaged."},
                    "error": "", "damaged": True}
        except QueueError as e:
            return {**_empty(), "error": str(e), "damaged": False}
        if key is not None:
            self._seen = (key, data)
        return data

    def seen(self) -> dict | None:
        """What was read or written last, from memory alone."""
        hit = self._seen
        return hit[1] if hit else None

    @contextmanager
    def _edit(self) -> Iterator[dict]:
        """Read the queue, change it and write it back as one step, for all threads and all copies of the app. Only for
        milliseconds: nothing slow inside. An error inside writes nothing."""
        end = time.monotonic() + LOCK_SECONDS
        if not self._threads.acquire(timeout=LOCK_SECONDS):
            raise QueueError("The queue is busy. Try again.")
        try:
            lock = jobs_mod._OsLock(self._file(QUEUE_LOCK))  # noqa: SLF001
            while True:
                try:
                    lock.path.parent.mkdir(parents=True, exist_ok=True)
                    lock.acquire()
                    break
                except OSError as e:
                    if e.errno not in HELD_ERRNOS:
                        raise QueueError(f"The queue cannot be changed ({e}).") from e
                    if time.monotonic() >= end:
                        raise QueueError("The queue is busy. Try again.") from None
                    time.sleep(0.05)
            try:
                try:
                    data = self._load()
                    before = json.dumps(data)
                except _Damaged:
                    kept = settings._move_aside(self.path)  # noqa: SLF001
                    if kept is None:  # never written over
                        raise QueueError("The queue file is damaged and could not be moved aside. Close what holds "
                                         f"{self.path}, or delete it.") from None
                    data, before = {**_empty(), "paused": _pause("damaged", text=kept.name)}, ""
                yield data
                after = json.dumps(data)
                if after != before:
                    try:
                        jobs_mod._write_record(self.path, data)  # noqa: SLF001
                    except OSError as e:
                        raise QueueError(f"The queue could not be saved ({e}).") from e
                    key = self._key()  # (under the lock: nobody replaced the file since)
                    self._seen = (key, {**json.loads(after), "error": "", "damaged": False}) if key else None
            finally:
                lock.release()
        finally:
            self._threads.release()

    @staticmethod
    def _find(data: dict, id: str, *states: str) -> dict:
        for e in data["entries"]:
            if e["id"] == id:
                if e["state"] in states:
                    return e
                if e["state"] in ("starting", "running"):
                    raise QueueError(f"{e['name']} is running. Use Stop to end it.")
                raise QueueError(f"{e['name']} is not in that state any more.")
        raise QueueError("That run is not in the queue any more.")

    @staticmethod
    def _names(data: dict, output_root: str | Path, but: str = "") -> set[str]:
        return {e["name"].casefold() for e in data["entries"]
                if e["id"] != but and _same(e["output_root"], output_root)}

    def _refuse_name(self, data: dict, output_root: str | Path, name: str, but: str = "") -> None:
        error = job_name_error(name)
        if error:
            raise QueueError(error)
        names = self._names(data, output_root, but)
        if name.casefold() in names or job_taken(output_root, name):
            raise QueueError(f"The name {name} is already used. The next free name is "
                             f"{suggest_free_name(output_root, name, names)}.")

    # ---- the pages
    def add(self, raw: dict, name: str, output_root: str | Path, cwd: str | Path | None = None) -> dict:
        """Put a run at the end of the queue; returns its entry. `raw` is runconfig.build(...).raw, `cwd` the folder
        relative data paths belong to (JobManager.cwd). Hashes the data files first, which can take minutes.

        A run that continues from an earlier one (start.run) starts from the checkpoint that is chosen now, which gets
        an ordinary pin, so it stays until the user unpins it. The answer then has `pinned` {run, step} when it had
        none before (not stored)."""
        config = json.loads(json.dumps(raw))
        try:
            cfg = rcfg.from_dict(config)
        except rcfg.ConfigError as e:
            raise QueueError(f"The settings are not accepted: {e}") from e
        self._refuse_name(self._load_or_empty(), output_root, name)
        if cfg.start.run:
            cfg = _fix_start(config, Path(output_root) / name, cwd)
        # pinned before the hashing, which can take minutes: the earlier run may still be training and deleting
        pinned = _pin_start(cfg) if cfg.start.run else None
        try:
            entry = {"id": uuid.uuid4().hex[:10], "name": name, "output_root": str(output_root), "added": time.time(),
                     "config": config, "files": files_of(cfg, cwd), "state": "waiting", "held": None, "anyway": False,
                     "started": None}
            with self._edit() as data:
                self._refuse_name(data, output_root, name)
                entry["added"] = time.time()
                data["entries"].append(entry)
        except BaseException:
            if pinned:  # nothing was queued: not left behind
                with contextlib.suppress(keep.PinError):
                    keep.set_pin(Path(cfg.start.run), cfg.start.step, False)
            raise
        out = json.loads(json.dumps(entry))
        return {**out, "pinned": pinned} if pinned else out

    def _load_or_empty(self) -> dict:
        try:
            return self._load()
        except _Damaged:
            return _empty()  # (the change that follows puts the file aside)

    def move(self, id: str, delta: int) -> bool:
        """Move a waiting or held run up (delta < 0) or down. False when nothing changed."""
        with self._edit() as data:
            fixed = [e for e in data["entries"] if e["state"] in ("starting", "running")]
            rest = [e for e in data["entries"] if e["state"] in ("waiting", "held")]
            at = next((i for i, e in enumerate(rest) if e["id"] == id), None)
            if at is None:
                return False
            to = max(0, min(len(rest) - 1, at + int(delta)))
            rest.insert(to, rest.pop(at))
            data["entries"] = fixed + rest
            return to != at

    def remove(self, id: str) -> bool:
        """Take a run out of the queue. False when it is not there; QueueError for the one under way."""
        with self._edit() as data:
            if not any(e["id"] == id for e in data["entries"]):
                return False
            self._find(data, id, "waiting", "held")
            data["entries"] = [e for e in data["entries"] if e["id"] != id]
            return True

    def pause(self, by: str = "user", text: str = "", name: str = "") -> None:
        """Start nothing more until `resume`. `by` is a key of PAUSE_TEXTS ("stop" with the run's name); `text` replaces
        its sentence. A queue that is paused already keeps its reason."""
        with self._edit() as data:
            if data["paused"] is None:
                data["paused"] = {**_pause(by, name), **({"text": text} if text else {})}

    def resume(self) -> None:
        """Continue. It also answers a stop that was asked for before it: a run that is still saving then does not pause
        the queue again when it ends (_after)."""
        with self._edit() as data:
            if data["paused"] is not None:
                data["resumed"] = time.time()
            data["paused"], data["fails"] = None, 0

    def start_anyway(self, id: str) -> None:
        """Do not wait for free memory for this run. Everything else is still checked."""
        with self._edit() as data:
            self._find(data, id, "waiting")["anyway"] = True

    def release(self, id: str) -> None:
        """A held run waits again; everything is checked again before it starts."""
        with self._edit() as data:
            e = self._find(data, id, "held", "waiting")
            e["state"], e["held"] = "waiting", None

    def accept_files(self, id: str, cwd: str | Path | None = None) -> None:
        """Use the run's data files as they are now. Hashes them first."""
        with self._edit() as data:
            config = json.loads(json.dumps(self._find(data, id, "held", "waiting")["config"]))
        try:
            files = files_of(rcfg.from_dict(config), cwd)
        except rcfg.ConfigError as e:
            raise QueueError(f"The settings are not accepted: {e}") from e
        with self._edit() as data:
            e = self._find(data, id, "held", "waiting")
            # the checkpoint a continued run starts from is the one chosen when it was queued, never a changed one
            if chosen := _start_files(e["files"]):
                files = [f for f in files if f["role"] != "start"] + chosen
            e["files"], e["state"], e["held"] = files, "waiting", None

    def rename(self, id: str, name: str) -> None:
        """Give a waiting or held run another name; a held one waits again."""
        with self._edit() as data:
            e = self._find(data, id, "held", "waiting")
            self._refuse_name(data, e["output_root"], name, but=id)
            e["name"], e["state"], e["held"] = name, "waiting", None
            e["config"].update(name=name, output_dir=str(_folder(e)))

    def mark_go_on(self, job_dir: str | Path) -> None:
        """Stop was pressed for this run with "start the next run": its stop does not pause the queue. Write it before
        STOP."""
        with self._edit() as data:
            data["go_on"] = str(job_dir)

    # ---- the memory that was free at the last start
    def note_start(self, started: float, cards: Callable[[], list[dict]]) -> None:
        """Keep what each card has free now, right after a training run was started at `started`: the trainer needs
        seconds before it touches a card. For a thread of its own (nvidia-smi can take 10 s); never raises, and a
        reading that failed or came too late changes nothing. Nor does a card with more in use than a desktop takes
        (DESKTOP_FRACTION): another program has a model on it (Start anyway, or a run on another card), and later runs
        must still wait for that."""
        try:
            rows = {str(c["index"]): {"gb": c["gb"], "free_gb": c["free_gb"]} for c in cards()
                    if c["free_gb"] >= DESKTOP_FRACTION * c["gb"]}
            earlier = (jobs_mod.read_json(self._file(CARDS_FILE)) or {}).get("cards")
            if rows and isinstance(earlier, dict):
                rows = {**earlier, **rows}
            if rows and time.time() - started <= NOTE_START_SECONDS:
                jobs_mod._write_record(self._file(CARDS_FILE), {"at": started, "cards": rows})  # noqa: SLF001
        except Exception as e:  # noqa: BLE001  (without it the other rules of room_needed decide)
            log.info("The free memory at this start could not be noted: %s", e)

    def last_free(self, cards: list[dict]) -> dict[int, float]:
        """GiB that each of `cards` had free when the last training run of the app was started, for those that are known
        and still the same card (by its size)."""
        noted = (jobs_mod.read_json(self._file(CARDS_FILE)) or {}).get("cards")
        out = {}
        for c in cards:
            row = noted.get(str(c["index"])) if isinstance(noted, dict) else None
            try:
                if abs(float(row["gb"]) - float(c["gb"])) < 0.1:
                    out[int(c["index"])] = float(row["free_gb"])
            except (KeyError, TypeError, ValueError):
                pass
        return out

    def reserved_names(self, output_root: str | Path) -> set[str]:
        """The names (casefolded) that queued runs of this output folder will use; for suggest_free_name and Start."""
        return self._names(self.peek(), output_root)

    # ---- the runner only
    def repair(self) -> None:
        """Put a damaged file aside; the queue is then empty and paused."""
        with self._edit():
            pass

    def take_over(self) -> None:
        """This process runs the queue from now on: whatever it held for the session before is void, and with runs in it
        the queue is paused, also when a run is still going. "starting" counts: that run may never have started."""
        with self._edit() as data:
            for e in data["entries"]:
                e["anyway"] = False
            data["go_on"] = None
            if data["paused"] is None and any(e["state"] != "running" for e in data["entries"]):
                data["paused"] = _pause("restart")

    @staticmethod
    def _as_seen(entry: dict, seen: dict | None) -> bool:
        return seen is None or all(entry[k] == seen[k] for k in ("name", "output_root", "config", "files"))

    def hold(self, id: str, why: str, text: str, seen: dict | None = None) -> None:
        """Set the run aside until the user decides; the ones behind it go on. Nothing when it was removed, or changed
        since `seen`, the entry that was checked."""
        with self._edit() as data:
            for e in data["entries"]:
                if e["id"] == id and e["state"] in ("waiting", "starting") and self._as_seen(e, seen):
                    e["state"], e["held"] = "held", {"why": why, "text": text, "at": time.time()}
                    e["started"] = None

    def begin(self, id: str, seen: dict | None = None) -> dict | None:
        """Mark the run as starting, on disk, before its process exists. None (and nothing changed) unless it is the
        next one: the queue not paused, nothing under way, first of the waiting ones, and, with `seen`, still the entry
        that was checked."""
        with self._edit() as data:
            if data["paused"] is not None or any(e["state"] in ("starting", "running") for e in data["entries"]):
                return None
            e = next((e for e in data["entries"] if e["state"] == "waiting"), None)
            if e is None or e["id"] != id or not self._as_seen(e, seen):
                return None
            e["state"], e["started"] = "starting", {"at": time.time()}
            return json.loads(json.dumps(e))

    def started(self, id: str, rec: dict) -> None:
        """The run's process is there (`rec`: its job record, or what is known of it)."""
        with self._edit() as data:
            for e in data["entries"]:
                if e["id"] == id and e["state"] in ("starting", "running"):
                    e["state"] = "running"
                    e["started"] = {**(e["started"] or {}), "record_started": rec.get("started"), "pid": rec.get("pid"),
                                    "create_time": rec.get("create_time")}

    def back(self, id: str, pause_text: str | None = None) -> None:
        """The run did not start: it keeps its place and waits again; with `pause_text` the queue is paused."""
        with self._edit() as data:
            for e in data["entries"]:
                if e["id"] == id and e["state"] == "starting":
                    e["state"], e["started"] = "waiting", None
                    if pause_text is not None and data["paused"] is None:
                        data["paused"] = _pause("error", e["name"], pause_text)

    def finish(self, id: str, result: str, text: str = "") -> None:
        """The run under way ended: into `recent`, and on or not (_after). Nothing when it is not in the queue."""
        asked = next((_stop_asked(_folder(e)) for e in self.peek()["entries"] if e["id"] == id), None)
        with self._edit() as data:
            e = next((e for e in data["entries"] if e["id"] == id and e["state"] in ("starting", "running")), None)
            if e is None:
                return
            data["entries"].remove(e)
            data["recent"] = [{"id": id, "name": e["name"], "job_dir": str(_folder(e)), "result": result, "text": text,
                               "at": time.time()}, *data["recent"]][:RECENT]
            if result == "done":
                data["fails"] = 0
            elif result == "failed":
                data["fails"] += 1
            self._after(data, _folder(e), result, asked, failures=data["fails"])

    def other_ended(self, job_dir: str | Path, result: str) -> None:
        """A training run that was not queued ended: a stop counts as for a queued one, a failure does not."""
        asked = _stop_asked(Path(job_dir))
        with self._edit() as data:
            self._after(data, Path(job_dir), result, asked)

    @staticmethod
    def _after(data: dict, folder: Path, result: str, asked: float | None, failures: int = 0) -> None:
        """Pause, or let the next run start. With nothing left to start there is nothing to pause: the next Add is the
        user's go. `asked`: when STOP was written; Continue pressed after it was the answer to this stop. (A second
        between them, as a file's time can lag the clock: when in doubt, pause.)"""
        go_on = _same(data["go_on"], folder)
        if go_on:
            data["go_on"] = None
        go_on = go_on or (asked is not None and data["resumed"] - asked > 1.0)
        by = None
        if result == "killed" or (result == "stopped" and not go_on):
            by = "killed" if result == "killed" else "stop"
        elif result == "failed" and failures >= MAX_FAILS:
            by = "failures"
        if by and data["paused"] is None and any(e["state"] in ("waiting", "held") for e in data["entries"]):
            data["paused"] = _pause(by, folder.name)


# ----------------------------------------------------------------------------------------------------------------
# A queued run that continues from an earlier one
# ----------------------------------------------------------------------------------------------------------------

def _fix_start(config: dict, folder: Path, cwd: str | Path | None):
    """Fix in `config` what a continued run starts from, now that it is queued: the earlier run's folder as an absolute
    path (as the trainer reads it) and the number of the checkpoint. Returns the RunConfig; QueueError when it cannot
    continue from there."""
    section = config["start"]
    parent = Path(section["run"])
    if not parent.is_absolute() and cwd is not None:
        parent = Path(cwd) / parent
    section["run"] = str(parent)
    cfg = rcfg.from_dict(config)
    if why := starting.problem(cfg, folder):
        raise QueueError(runconfig.plain_start(why))
    try:
        section["step"] = starting.pick(parent, cfg.start.step)
    except starting.StartRefused as e:
        raise QueueError(str(e)) from None
    return rcfg.from_dict(config)


def _pin_start(cfg) -> dict | None:
    """Pin the checkpoint a queued run starts from; {run, step} when it was not pinned before. The pin stays: it is the
    user's to remove."""
    parent, step = Path(cfg.start.run), cfg.start.step
    try:
        was = step in keep.read_pins(parent)
        keep.set_pin(parent, step, True)
    except keep.PinError as e:
        raise QueueError(f"Step {step} of {parent.name} could not be pinned, so the run was not queued: {e}.") from e
    return None if was else {"run": parent.name, "step": step}


def _start_problem(cfg, folder: Path) -> str | None:
    """Why a queued run cannot continue from its checkpoint any more, or None."""
    if not cfg.start.run:
        return None
    parent, step = Path(cfg.start.run), cfg.start.step
    if step is not None and step not in starting.complete_steps(parent):
        return f"Step {step} of {parent.name} is not there any more."
    why = starting.problem(cfg, folder)
    return runconfig.plain_start(why) if why else None


def _start_files(files: list[dict]) -> list[dict]:
    return [f for f in files if f.get("role") == "start"]


# ----------------------------------------------------------------------------------------------------------------
# The data files of a queued run
# ----------------------------------------------------------------------------------------------------------------

def _configured(cfg, cwd: str | Path | None) -> list[tuple[str, str, Path]]:
    """(role, configured kind, path) of every file or folder of data the trainer reads, and the LoRA a continued run
    starts from (role "start"). A relative path belongs to the trainer's working folder."""
    def at(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() or cwd is None else Path(cwd) / p

    out = [("data", s.kind, at(s.path)) for s in cfg.data.sources]
    if str(cfg.eval.probes or "").strip():
        out.append(("probes", "", at(cfg.eval.probes)))
    out += [("pairs", "", at(p)) for p in cfg.eval.pairs]
    if cfg.start.run and cfg.start.step is not None:
        out.append(("start", "", at(cfg.start.run) / "checkpoints" / f"step-{cfg.start.step}" / "lora.safetensors"))
    return out


def _stamps(role: str, kind: str, path: Path) -> list[list]:
    """[path, size, time] of every file a source may read, one that is not there as [path, -1, -1]: a file that appears
    (pairs.jsonl beside the data, train.jsonl in a folder of texts) changes the list too."""
    from rulzllm.data.cache import SIDECARS
    from rulzllm.data.formats import text_files

    if role != "data":
        found = [path]
    elif not path.is_dir():
        found = [path, *(path.parent / n for n in SIDECARS)]
    elif kind != "text" and (path / "train.jsonl").is_file():
        found = [path / "train.jsonl", *(path / n for n in SIDECARS)]
    else:
        found = [path / "train.jsonl", *text_files(path)]
    out = []
    for p in found:
        try:
            info = p.stat()
            out.append([str(p), info.st_size, info.st_mtime_ns])
        except OSError:
            out.append([str(p), -1, -1])
    return out


def files_of(cfg, cwd: str | Path | None = None) -> list[dict]:
    """What the trainer would read for this config now, by sha256: [{"role", "read" (the resolved path), "files":
    [[name, sha256], ...], "path" and "kind" (as configured), "stamp"}]. FilesMissing, or FilesBusy when a file changed
    while it was read. Without torch; can take minutes."""
    from rulzllm.data.cache import _sha256_file, source_files

    out = []
    for role, kind, path in _configured(cfg, cwd):
        before = _stamps(role, kind, path)
        try:
            if not path.exists():
                raise FilesMissing(f"{path.name or path} is not there.")
            if role == "data":
                found = source_files(path, kind)  # (its own guess of the kind plays no part)
                row = {"read": found["read"], "files": [list(f) for f in found["files"]]}
            else:
                row = {"read": str(path.resolve()), "files": [[path.name, _sha256_file(path)]]}
            error = None
        except FilesMissing:
            raise
        except (OSError, ValueError) as e:  # (DataError is a ValueError)
            row, error = {}, e
        if _stamps(role, kind, path) != before:
            raise FilesBusy(f"{path.name} is still being written.")
        if error is not None:
            raise FilesMissing(f"{path.name} cannot be read: {error}")
        out.append({"role": role, **row, "path": str(path), "kind": kind, "stamp": before})
    return out


def looks_changed(files: list[dict]) -> bool:
    """Whether a file has another size or date than when it was hashed, or one came or went. Reads no content, so it is
    only a hint: a file that was copied back looks changed and is not."""
    try:
        return any(_stamps(f["role"], f["kind"], Path(f["path"])) != f["stamp"] for f in files)
    except (OSError, KeyError, TypeError):
        return True


def _identity(files: list[dict]) -> list:
    return [[f.get("role"), f.get("read"), [list(x) for x in f.get("files") or []]] for f in files]


def same_files(a: list[dict], b: list[dict]) -> bool:
    """Whether two answers of files_of name the same files with the same content."""
    return _identity(a) == _identity(b)


def changed_names(old: list[dict], new: list[dict]) -> list[str]:
    """The files that differ between two answers of files_of, for the user."""
    def rows(files: list[dict]) -> set[tuple]:
        return {(role, read, *x) for role, read, found in _identity(files) for x in found}

    names: dict[str, None] = {}
    for row in sorted(rows(old) ^ rows(new), key=str):
        names[str(row[2])] = None
    return list(names)


# ----------------------------------------------------------------------------------------------------------------
# Runs started outside this app
# ----------------------------------------------------------------------------------------------------------------

SCANNED = ("rulzllm.train", "rulzllm.helper", "rulzllm.export", "rulzllm.taskscores")


def _module_of(cmdline: list[str]) -> tuple[str, list[str]]:
    """("rulzllm.train", its arguments) of a `python -m rulzllm.train ...` command line; ("", []) for anything else."""
    i = 1
    while i < len(cmdline):
        arg = cmdline[i]
        if re.fullmatch(r"-[bBdEhiIOPqRsSuv]*m", arg):
            return (cmdline[i + 1], cmdline[i + 2:]) if i + 1 < len(cmdline) else ("", [])
        if arg in ("-X", "-W", "--check-hash-based-pycs"):
            i += 1  # its value
        elif arg == "-c" or not arg.startswith("-"):  # code or a script: what follows is its own
            return "", []
        i += 1
    return "", []


def _scan() -> Iterator[tuple[Any, str, list[str]]]:
    """(process, module, arguments) of every process that runs one of SCANNED and works on a card."""
    if psutil is None:
        raise QueueError("psutil is not installed")
    for proc in psutil.process_iter(["pid", "name"]):
        if not str(proc.info.get("name") or "").lower().startswith("python"):
            continue
        try:
            module, args = _module_of(proc.cmdline())
        except psutil.Error:  # gone, or another user's: the free memory has to tell
            continue
        if module in SCANNED and not (module == "rulzllm.train" and "--check" in args):
            yield proc, module, args


def _option(args: list[str], name: str) -> str | None:
    for i, arg in enumerate(args):
        if arg == name and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(name + "="):
            return arg[len(name) + 1:]
    return None


def find_trainer(job_dir: str | Path) -> dict | None:
    """{"pid", "create_time"} of the trainer working in this run folder, from the process list. It is there as soon as
    the process is, before the trainer takes the folder's lock."""
    for proc, module, args in _scan():
        if module == "rulzllm.train" and "--fit-check" not in args and _same(_option(args, "--job-dir"), job_dir):
            try:
                return {"pid": proc.pid, "create_time": proc.create_time()}
            except psutil.Error:  # it ended just now
                continue
    return None


def outside_run(roots: Iterable[str | Path]) -> str | None:
    """What uses the cards without this app's job records knowing it, as a short name ("run-x"), or None. A process of
    any install counts; `roots` are output folders whose run locks are looked at too. Raises when it cannot be told."""
    for _proc, module, args in _scan():
        name = Path(args[0]).name if args else ""
        if module == "rulzllm.train":
            if "--fit-check" in args:
                return "a fit check"
            job_dir = _option(args, "--job-dir")
            return Path(job_dir).name if job_dir else (name or "a run")
        kind = {"rulzllm.helper": "helper", "rulzllm.export": "export", "rulzllm.taskscores": "Task scores"}[module]
        return f"{kind} of {name}" if name else kind
    for root in {_path_key(r): r for r in roots}.values():
        for row in list_runs(root):
            if row["state"] in ACTIVE_STATES and is_held(row["path"]):
                return row["name"]
    return None


# ----------------------------------------------------------------------------------------------------------------
# Room on the cards
# ----------------------------------------------------------------------------------------------------------------

_models: dict[tuple[str, str], tuple[float, Any]] = {}  # (path, revision) -> (when, read_model's answer or None)


def _model_of(cfg, cwd: str | Path | None) -> Any:
    """fitplan.read_model's answer, read once (a Hugging Face model needs the network); one that failed is tried again
    after MODEL_RETRY_SECONDS. None: no estimate can be made."""
    from dataclasses import replace

    from rulzllm import fitplan

    model, local = cfg.model, Path(cwd or ".") / str(cfg.model.path)
    if cwd is not None and local.is_dir():  # a relative folder belongs to the trainer's working folder
        model = replace(model, path=str(local))
    key, now = (str(model.path), str(model.revision or "")), time.monotonic()
    hit = _models.get(key)
    if hit is None or (hit[1] is None and now - hit[0] >= MODEL_RETRY_SECONDS):
        try:
            answer = fitplan.read_model(model)
        except Exception as e:  # noqa: BLE001
            log.info("No memory estimate for %s: %s", model.path, e)
            answer = None
        hit = _models[key] = (now, answer)
    return hit[1]


def room_needed(cfg, cards: list[dict], cwd: str | Path | None = None,
                last: dict[int, float] | None = None) -> dict[int, float]:
    """GiB that must be free on each card of the run that is there (`cards` as state.detect_gpus gives them): the
    smallest of the fit plan's estimate, the run's own memory limit plus the CUDA context, CARD_FRACTION of the card,
    and, with `last` (TrainQueue.last_free), what was free at the last start less FREE_MARGIN: the trainer fits itself
    to the free memory, so a desktop that was open then must not hold the queue all night. Not the plan's `fits`: a run
    whose estimate is too high still starts on an idle card, as with Start."""
    from rulzllm import fitplan

    there = {c["index"]: c for c in cards}
    estimate: dict[int, float] = {}
    model = _model_of(cfg, cwd)
    if model is not None:
        idle = [{"index": c["index"], "name": c.get("name", ""), "total_gb": c["gb"], "used_gb": 0.0,
                 "free_gb": c["gb"]} for c in cards]
        try:
            rows = fitplan.estimate(cfg, cards=idle, model=model)["per_card"]
            estimate = {int(r["index"]): float(r["card_gb_estimate"]) for r in rows}
        except Exception as e:  # noqa: BLE001  (a model it does not know: the other two decide)
            log.info("No memory estimate for %s: %s", cfg.model.path, e)
    limit = cfg.memory.vram_limit_gb
    out = {}
    for index in cfg.gpus.devices:
        if index in there:
            least = [CARD_FRACTION * there[index]["gb"]]
            if index in estimate:
                least.append(estimate[index])
            if limit is not None:
                least.append(float(limit) + fitplan.CONTEXT_GB)
            if last and index in last:
                least.append(max(0.0, last[index] - FREE_MARGIN))
            out[int(index)] = min(least)
    return out


def room_problem(cfg, cards: list[dict], needed: dict[int, float]) -> str | None:
    """Why the run has to wait for its cards, or None when each has the memory."""
    there = {c["index"]: c for c in cards}
    for index in cfg.gpus.devices:
        if index not in there or index not in needed:
            return f"Waiting: nvidia-smi does not show GPU {index}."
        free = float(there[index]["free_gb"])
        if free < needed[index]:
            return (f"Waiting for memory on GPU {index}: {free:.1f} GiB free, about {needed[index]:.1f} GiB needed. "
                    "Another program is using it.")
    return None


# ----------------------------------------------------------------------------------------------------------------
# The runner
# ----------------------------------------------------------------------------------------------------------------

def outcome(folder: Path, rec: dict | None = None) -> tuple[str, str]:
    """(result, text) of a run whose process is gone: "done", "failed", "stopped" or "killed" (it ended without a
    message). `rec`: its job record, when that still describes it."""
    rec = rec or {}
    if rec.get("forced"):
        return "stopped", ""
    status, code = read_status(folder), rec.get("exit_code")
    if status and rec.get("mode") == "resume" and (status.get("updated") or 0) < (rec.get("started") or 0):
        status = None  # the resume was refused: this is the end of the run before it
    state = str((status or {}).get("state") or "")
    if state in ("done", "stopped"):
        return state, ""
    if state == "failed":
        return "failed", str(status.get("error") or "")[:500]
    if state in ACTIVE_STATES and is_held(folder):
        return "stopped", ""  # resumed by hand already, so it had been stopped
    # refused before it wrote a status: the console says why. No exit code: the app was closed when it ended
    if not state and (code is None or (isinstance(code, int) and code > 0)):
        lines = [ln for ln in tail_lines(folder / CONSOLE_FILE).splitlines() if ln.strip()]
        other = "It ended before it started to train." if code is None else f"It ended with exit code {code}."
        return "failed", (lines[-1].strip() if lines else other)[:500]
    return "killed", ""


def _rec_key(rec: dict | None) -> tuple | None:
    return (rec.get("pid"), rec.get("create_time"), rec.get("started")) if rec else None


class QueueRunner:
    """Runs the queue: one daemon thread, and every slow call happens in it. `tick` is one look; the tests call it
    without the thread. Of several copies of the app on one install, the one that holds the runner lock does the work.

    `view` is a new dict after every change, for the pages: "owner" (this process runs the queue), "waiting_for" (one
    sentence, "" when there is nothing to say), "room" (it waits for memory or for nvidia-smi: Start anyway helps),
    "next_id", "looks_changed" (ids of waiting runs whose files have another date or size)."""

    def __init__(self, st, queue: TrainQueue, *, cards: Callable[[], list[dict]] | None = None,
                 scan: Callable[[Iterable], str | None] = outside_run, clock: Callable[[], float] = time.time,
                 interval: float = 3.0) -> None:
        self.st, self.queue, self.scan, self.clock, self.interval = st, queue, scan, clock, interval
        self.cards = cards or _detect_gpus
        self.view: dict[str, Any] = {"owner": False, "waiting_for": "", "room": False, "next_id": None,
                                     "looks_changed": set()}
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock: Any = None  # the runner lock while this process holds it
        self._tried: float | None = None  # the last try at it
        self._ready = False  # take_over is done
        self._first = True  # the first look since take_over is not done
        # The job record whose end is dealt with: it keeps naming a run that ended until the next start. In memory only,
        # as take_over puts every end before this session aside.
        self._handled: tuple | None = None
        self._gone: tuple | None = None  # (a record's or an entry's key, when its process was first seen gone)
        self._refused: tuple[str, str] | None = None  # (id, why) of a start that failed, until the queue file says so
        self._verified: dict | None = None  # {"id", "entry" (its files as queued), "now" (as hashed)}
        self._look: tuple[str, float, str] | None = None  # (id, when, the problem or "") of the last look at the cards
        self._noted: float | None = None  # the last cheap look at the files
        self._idle: float | None = None  # since when the queue has been waiting with nothing in the way but room
        self._begun: float | None = None  # the last start
        self._awake: Any = None  # keepawake.hold(), entered
        self._logged = ""

    # ---- the thread
    def start(self) -> None:
        if self._thread is None and not self._closing.is_set():
            self._thread = threading.Thread(target=self._loop, name="run-queue", daemon=True)
            self._thread.start()

    def close(self) -> None:
        """Start nothing more. Waits at most 3 s: a thread in the middle of hashing ends with the process."""
        self._closing.set()
        thread = self._thread
        if thread is None:
            self._leave()
        elif thread is not threading.current_thread():
            thread.join(3.0)

    def _loop(self) -> None:
        try:
            while True:
                self.tick()
                if self._closing.wait(self.interval):
                    return
        finally:
            self._leave()

    def _leave(self) -> None:
        self._keep_awake(False)
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.release()
        self._show(owner=False, waiting_for="", next_id=None)

    def _show(self, **changes) -> None:
        if "waiting_for" in changes:
            changes.setdefault("room", False)
        self.view = {**self.view, **changes}

    def busy_text(self) -> str:
        """What the tray says when it is asked to quit, "" when the queue would start nothing by itself. From memory
        only, never raises."""
        try:
            data = self.queue.seen()
            if self._lock is None or self._closing.is_set() or not data or data["paused"] is not None:
                return ""
            n = waiting_count(data)
            return f"The run queue ({runs_text(n)})" if n else ""
        except Exception:  # noqa: BLE001
            return ""

    # ---- one look
    def tick(self) -> None:
        if self._closing.is_set():
            return
        try:
            self._tick()
            self._logged = ""
        except Exception as e:  # noqa: BLE001  (shown, logged once, and tried again at the next look)
            text = str(e) or type(e).__name__
            self._show(waiting_for=text if isinstance(e, QueueError) else f"The queue had a problem: {text}")
            if text != self._logged:
                self._logged = text
                log.warning("The run queue had a problem: %s", text, exc_info=not isinstance(e, QueueError))

    def _tick(self) -> None:
        now = self.clock()
        if not self._own(now):
            return
        data = self.queue.peek()
        if data["damaged"]:
            self.queue.repair()
            data = self.queue.peek()
        if data["error"]:
            self._keep_awake(False)
            raise QueueError(data["error"])
        self._note_changes(data, now)
        for e in data["entries"]:
            if e["state"] == "starting":
                self._settle(e)
        running = None
        for e in self.queue.peek()["entries"]:
            if e["state"] == "running" and self._follow(e, now):
                running = e
        settled = self._other_run(now)
        self._first = False
        data = self.queue.peek()
        nxt = next((e for e in data["entries"] if e["state"] == "waiting"), None)
        if data["paused"] is not None or data["error"] or nxt is None:
            self._idle = self._look = None
            self._keep_awake(data["paused"] is None and self._fresh(now))
            self._show(waiting_for="", next_id=nxt["id"] if nxt else None)
            return
        self._show(next_id=nxt["id"])
        training = running is not None or self.st.jobs.is_running()
        self._stay_awake(training, now)
        if running is not None:
            self._wait(f"Waiting for the training run {running['name']} to end.")
        elif not settled:
            self._wait("Waiting for the last training run to end.")
        elif blocked := self._blocked(nxt):
            self._wait(blocked)
        else:
            self._next(nxt)

    def _wait(self, text: str) -> None:
        """Something runs: the free memory is looked at afresh once it has ended."""
        self._look = None
        self._show(waiting_for=text)

    # ---- who runs the queue
    def _own(self, now: float) -> bool:
        if self._lock is None:
            if self._tried is not None and 0 <= now - self._tried < OWNER_SECONDS:
                return False
            self._tried = now
            lock = jobs_mod._OsLock(self.queue._file(RUNNER_LOCK))  # noqa: SLF001
            lock.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                lock.acquire()
            except OSError as e:
                if e.errno not in HELD_ERRNOS:
                    raise
                self._show(owner=False, waiting_for=OTHER_COPY_TEXT, next_id=None)
                return False
            self._lock = lock
        if not self._ready:  # tried again until it is saved: nothing starts before that
            self.queue.take_over()
            if not self.st.jobs.is_running():
                self._handled = _rec_key(self.st.jobs.record())  # what ended before this session is no news
            self._ready = self._first = True
            self._show(owner=True, waiting_for="")
        return True

    # ---- the run under way
    def _settle(self, entry: dict) -> None:
        """What became of a run marked "starting" whose start was not seen through: the app died in it, or the queue
        file could not be written after it. Raises when it cannot be told now (the mark stays, and nothing starts)."""
        folder, id = _folder(entry), entry["id"]
        since = float((entry["started"] or {}).get("at") or 0.0)
        why = self._refused[1] if self._refused and self._refused[0] == id else None
        rec = self.st.jobs.record()
        # (a clock set back between the mark and the start: the folder was free then, so the record is this start's)
        if rec and rec.get("pid") and _same(rec["job_dir"], folder) and (rec.get("started") or 0) >= since - 5.0:
            self.queue.started(id, rec)
        elif found := find_trainer(folder):
            self.queue.started(id, found)
        elif is_held(folder) or float((read_status(folder) or {}).get("started") or 0) >= max(since - 5.0, 1.0):
            self.queue.started(id, {})  # it runs, or it ran: _follow takes it from here
        elif not job_taken(folder.parent, folder.name):
            self.queue.back(id, why)
        else:
            self.queue.hold(id, "unclear", UNCLEAR_TEXT)
            if why is not None:
                self.queue.pause("error", PAUSE_TEXTS["error"].format(name=entry["name"], text=why))
        self._refused = None

    def _follow(self, entry: dict, now: float) -> bool:
        """Whether the queued run's process is still there. When it is gone the run is finished in the queue."""
        folder, known = _folder(entry), entry["started"] or {}
        rec = self.st.jobs.record()
        if not (rec and _same(rec["job_dir"], folder) and known.get("record_started")
                and rec.get("started") == known["record_started"]):
            rec = None  # another job by now, or a start whose record was never finished
        if not (rec and "exit_code" in rec):
            if known.get("pid") and known.get("create_time"):
                alive = process_alive(known["pid"], known["create_time"])
            else:
                found = find_trainer(folder)
                if found:
                    self.queue.started(entry["id"], {"started": known.get("record_started"), **found})
                alive = bool(found) or is_held(folder)
            if alive:
                self._gone = None
                return True
            # (gone at the first look: the app that would have noted its exit code is gone too. Settled at once, so its
            # stop cannot pause what the user adds or continues now)
            if not self._first and self._exit_pending(("entry", entry["id"]), now):
                return True
        self.queue.finish(entry["id"], *outcome(folder, rec))
        if rec:
            self._handled = _rec_key(rec)
        return False

    def _exit_pending(self, key: tuple, now: float) -> bool:
        """The process is gone and its exit code not noted yet: give the job manager's watcher a moment."""
        if self._gone is None or self._gone[0] != key:
            self._gone = (key, now)
        return 0 <= now - self._gone[1] < EXIT_SECONDS

    def _other_run(self, now: float) -> bool:
        """A training run of this app that was not queued: when it was stopped, or vanished, the user may want the card,
        so the queue pauses as for a queued one. False while the end of such a run is not clear yet."""
        jobs = self.st.jobs
        rec = jobs.record()
        key = _rec_key(rec)
        if not rec or not rec.get("pid") or key == self._handled or jobs.is_running():
            return True
        if any(e["state"] in ("starting", "running") and _same(_folder(e), rec["job_dir"])
               for e in self.queue.peek()["entries"]):
            return True  # _follow deals with it
        rec = jobs.record() or rec  # (read again: the exit code may have come since)
        if _rec_key(rec) != key or ("exit_code" not in rec and self._exit_pending(("record", *key), now)):
            return False
        self.queue.other_ended(rec["job_dir"], outcome(Path(rec["job_dir"]), rec)[0])
        self._handled = key
        return True

    # ---- the next run
    def _blocked(self, entry: dict) -> str:
        """What is in the way of any start, "" when nothing is. A run that will end restarts the time the PC is kept
        awake for."""
        st = self.st
        if st.jobs.is_running():
            job = st.jobs.current_job_dir()
            return f"Waiting for the training run {job.name if job else ''} to end."
        for job, name in ((st.fit, "the fit check"), (st.export, "the export"), (st.taskscores, "Task scores")):
            if job.is_running():
                self._idle = None
                return f"Waiting for {name} to end."
        try:
            who = self.scan([entry["output_root"], st.output_root()])
        except Exception as e:  # noqa: BLE001
            return f"Waiting: it cannot be told whether a run started outside this app uses the cards ({e})."
        if who:
            self._idle = None
            return f"Waiting for a run started outside this app ({who})."
        return ""

    def _next(self, entry: dict) -> None:
        """Check the next run, then its cards, then start it. One reason not to: it is held, or it waits."""
        id, name, folder = entry["id"], entry["name"], _folder(entry)
        try:
            cfg = rcfg.from_dict(entry["config"])
        except rcfg.ConfigError as e:
            return self._hold(entry, "config", f"The settings are not accepted: {e}")
        if job_taken(folder.parent, folder.name):
            return self._hold(entry, "name_taken", f"The folder {name} already holds a run.")
        if why := _start_problem(cfg, folder):
            return self._hold(entry, "start", why)
        try:
            if not self._files_checked(entry):
                self._show(waiting_for=f"Checking the data files of {name}.")
                now = files_of(cfg, self.st.jobs.cwd)
                if not same_files(entry["files"], now):
                    if not same_files(_start_files(entry["files"]), _start_files(now)):
                        parent = Path(cfg.start.run).name
                        return self._hold(entry, "start",
                                          f"Step {cfg.start.step} of {parent} changed since you queued this run.")
                    names = changed_names(entry["files"], now)
                    return self._hold(entry, "files_changed", "A data file changed since you queued this run: "
                                      + ", ".join(names[:3]) + (", ..." if len(names) > 3 else "") + ".")
                self._verified = {"id": id, "entry": entry["files"], "now": now}
        except FilesMissing as e:
            return self._hold(entry, "files_missing", str(e))
        except FilesBusy as e:
            return self._wait(f"Waiting: {e}")
        if not entry["anyway"] and not self._room(entry, cfg):
            return None
        # time has passed since the first look (hashing, nvidia-smi): once more, right before the start
        if blocked := self._blocked(entry):
            return self._wait(blocked)
        if self._files_checked(entry):
            self._start(entry)

    def _hold(self, entry: dict, why: str, text: str) -> None:
        self.queue.hold(entry["id"], why, text, entry)
        self._show(waiting_for="")

    def _files_checked(self, entry: dict) -> bool:
        """The files were hashed in this session, were those of the entry, and look untouched since."""
        v = self._verified
        return v is not None and v["id"] == entry["id"] and v["entry"] == entry["files"] and not looks_changed(v["now"])

    def _room(self, entry: dict, cfg) -> bool:
        """Whether the cards had the memory at two looks in a row, ROOM_SECONDS apart: a gap while another program swaps
        its model is no room."""
        now, last = self.clock(), self._look
        if last is not None and last[0] != entry["id"]:
            last = None
        if last is not None and 0 <= now - last[1] < ROOM_SECONDS:
            return False
        cards = self.cards()
        needed = room_needed(cfg, cards, self.st.jobs.cwd, self.queue.last_free(cards))
        problem = room_problem(cfg, cards, needed) or ""
        self._look = (entry["id"], now, problem)
        if not problem and last is not None and not last[2]:
            return True
        self._show(waiting_for=problem or "Checking the free memory of the cards.", room=bool(problem))
        return False

    def _start(self, checked: dict) -> None:
        st = self.st
        id = checked["id"]
        self._look = None
        before = st.jobs.current_job_dir()
        try:
            with st.taskscores.reserved():  # Task scores has a lock of its own: it cannot start in between
                if self._closing.is_set():
                    return
                entry = self.queue.begin(id, checked)
                if entry is None:  # paused, moved, renamed or removed meanwhile
                    return
                folder = _folder(entry)
                try:
                    rec = st.jobs.start(folder, runconfig.to_yaml(entry["config"]))
                except JobBusy:  # someone was faster: wait
                    self.queue.back(id)
                    return
                except JobTaken:
                    self.queue.hold(id, "name_taken", f"The folder {entry['name']} already holds a run.")
                    return
                except Exception as e:  # noqa: BLE001  (disk, rights: the next run would fail the same way)
                    log.warning("The queued run %s could not be started: %s", entry["name"], e)
                    self._refused = (id, str(e) or type(e).__name__)
                    self._settle(entry)  # back to waiting when the folder is free, as after any refused start
                    return
                self._begun, self._idle = self.clock(), None
                if not st.monitor_job or _same(st.monitor_job, before):  # the Monitor follows, unless the user went
                    st.monitor_job = str(folder)                         # to look at another run
                self._show(waiting_for="", next_id=None)
                self.queue.started(id, rec)
        except JobBusy:
            self._show(waiting_for="Waiting for Task scores to end.")

    def _note_changes(self, data: dict, now: float) -> None:
        if self._noted is not None and 0 <= now - self._noted < NOTE_SECONDS:
            return
        self._noted = now
        self._show(looks_changed={e["id"] for e in data["entries"] if e["state"] == "waiting"
                                  and looks_changed(e["files"]) and not self._files_checked(e)})

    # ---- keeping the PC awake between two runs (the request belongs to this thread; see keepawake.py)
    def _stay_awake(self, training: bool, now: float) -> None:
        if training:
            self._idle = None
        elif self._idle is None:
            self._idle = now
        self._keep_awake(self._fresh(now) or (self._idle is not None and now - self._idle < AWAKE_WAITING))

    def _fresh(self, now: float) -> bool:
        return self._begun is not None and 0 <= now - self._begun < AWAKE_AFTER_START

    def _keep_awake(self, on: bool) -> None:
        on = on and self.st.settings.keep_awake != "off"
        if on and self._awake is None:
            self._awake = keepawake.hold()
            self._awake.__enter__()
        elif not on and self._awake is not None:
            held, self._awake = self._awake, None
            held.__exit__(None, None, None)


def _detect_gpus() -> list[dict]:
    from . import state  # (it imports this module)

    return state.detect_gpus()


__all__ = ["FilesBusy", "FilesMissing", "QueueError", "QueueRunner", "TrainQueue", "changed_names", "files_of",
           "find_trainer", "looks_changed", "outcome", "outside_run", "room_needed", "room_problem", "runs_text",
           "same_files", "waiting_count"]
