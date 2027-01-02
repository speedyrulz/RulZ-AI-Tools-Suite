"""The WebUI's training queue: runs waiting for the current one to finish, started one after another.

The queue lives in output/_queue.json (the waiting configs in full, a paused flag and the last few started or failed
runs), so it survives a reload or a restarted WebUI. The WebUI advances it: when no job runs and the queue is not
paused, the first waiting run starts. A WebUI that starts with runs waiting and nothing running pauses the queue
(on_startup) instead of starting one by surprise; Resume goes on. Kill pauses it too (stopping everything is what a
kill usually means); Stop and a failed run go on to the next.

Other processes edit the queue too (scripts/vast/rulz_agent.py adds runs over ssh), so a lock file beside it guards the
file across processes: advance holds the queue while a run starts, and a run added in that moment would otherwise be
written over and lost without a word."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
QUEUE_FILE = ROOT / "output" / "_queue.json"
DONE_KEPT = 10  # started / failed runs kept for the queue's "recently" list
REPLACE_TRIES = 6  # on Windows a reader (a virus scan, the search indexer) can briefly hold the queue file open


def read_object(path: Path) -> dict:
    """The JSON object in a file; {} when there is no file. A PermissionError (another program holds the file) is tried
    again a few times, then raised like any other OSError. ValueError when the text is not a JSON object."""
    for attempt in range(REPLACE_TRIES):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))  # (some editors save a BOM)
            break
        except FileNotFoundError:
            return {}
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} does not hold a JSON object")
    return data


def read_for_write(path: Path) -> tuple[dict, Path | None]:
    """(read_object, None) for a caller that writes the file back. A file whose text cannot be used is renamed to
    <name>.unreadable-<time>.json first, so it is never written over: ({}, its new path). Raises OSError when the file
    cannot be read or renamed: write nothing then. Callers hold the file's lock."""
    try:
        return read_object(path), None
    except ValueError as e:
        why = e
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target, n = path.with_name(f"{path.stem}.unreadable-{stamp}{path.suffix}"), 1
    while target.exists():
        n += 1
        target = path.with_name(f"{path.stem}.unreadable-{stamp}-{n}{path.suffix}")
    replace_file(path, target)
    log.warning("%s could not be read (%s). It is kept as %s and a new one is started.", path.name,
                type(why).__name__, target.name)
    return {}, target


def replace_file(src: Path, dst: Path) -> None:
    """os.replace, tried again a few times: on Windows a reader holding the file briefly makes it fail."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


class DuplicateJob(ValueError):
    """A run of that job name is already waiting in the queue."""


class StartDeferred(Exception):
    """Raised by advance's start(): not now, but not a failure either (models are being deleted on a rental). The run
    stays first in the queue, the queue is not paused, and the next tick tries again."""


def _lock_file(f) -> None:
    """Wait for the OS lock on an open file. The OS drops it if the holder dies, so a crash can't leave it stuck."""
    if sys.platform == "win32":
        import msvcrt

        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)  # gives up after 10 s
                return
            except OSError:
                continue
    else:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX)


class QueueLock:
    """Re-entrant across this process's threads and exclusive across processes. A run started while it is held does
    not inherit it: Python's files aren't passed on to child processes."""

    def __init__(self, path: Path, strict: bool = False):
        """strict: __enter__ raises OSError when the cross-process lock was not really taken (the queue's default
        proceeds without it; the votes file does not)."""
        self.path = path
        self.strict = strict
        self.threads = threading.RLock()
        self.depth = 0
        self.file = None

    def __enter__(self):
        self.threads.acquire()
        self.depth += 1
        if self.depth == 1:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.file = open(self.path, "a+b")  # noqa: SIM115
                _lock_file(self.file)
            except OSError:  # a read-only folder and the like: the queue's own writes will say so
                if self.file is not None:
                    try:
                        self.file.close()
                    except OSError:
                        pass
                self.file = None
                if self.strict:
                    self.depth -= 1
                    self.threads.release()
                    raise
        return self

    def __exit__(self, *exc):
        self.depth -= 1
        if self.depth == 0 and self.file is not None:
            self.file.close()  # releases the lock
            self.file = None
        self.threads.release()


def write_whole(path: Path, data: dict) -> None:
    """A JSON file written whole (callers hold its QueueLock, so one temporary name is enough). replace_file stands in
    for atomic._replace: atomic loads PyTorch, and rulz_fleet.py imports this module for QueueLock without it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        replace_file(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


_FOLDERS = re.compile(r"""(?<![\w:/.~-])/(?:[^\s/;,"'()]+/)+(?=[^\s/;,"'():])""")


def file_names(text) -> str:
    """The text with each absolute Linux path cut to its last part. The PC's pages hide whole paths of an instance
    ("<path>"), and a reason such as "turbo_lora: /workspace/x.safetensors is a krea2 file" must still name the file."""
    return _FOLDERS.sub("", str(text or ""))


def start_errors(snap) -> dict[str, str]:
    """{entry id: why} of the waiting runs whose last try to start failed, in the queue's order; {} while the queue is
    not paused (a resumed queue tries them again). snap: TrainQueue.snapshot(), or the same lists from an instance's
    rulz_agent.py: its lines may hold anything."""
    if not isinstance(snap, dict) or not snap.get("paused"):
        return {}
    last: dict[str, str] = {}
    for line in snap.get("recent") or []:  # (newest first)
        if isinstance(line, dict) and line.get("id"):
            last.setdefault(str(line["id"]), str(line.get("error") or ""))
    waiting = [str(e.get("id")) for e in snap.get("waiting") or [] if isinstance(e, dict)]
    return {i: last[i] for i in waiting if last.get(i)}


class TrainQueue:
    def __init__(self, path: Path = QUEUE_FILE):
        self.path = Path(path)
        self.lock = QueueLock(self.path.with_suffix(".lock"))
        self.moved_aside: Path | None = None  # where the last unreadable queue file went (this process)
        self._started: dict[str, dict] = {}  # runs that started, until the file without them is written: {id: its line}

    # ---- storage
    def _read(self) -> dict:
        """The queue for a method that writes it back: a file that cannot be read now raises OSError, one that cannot
        be used is moved aside (read_for_write), so the waiting runs are never written over."""
        data, moved = read_for_write(self.path)
        self.moved_aside = moved or self.moved_aside
        return self._shaped(data)

    def _shaped(self, data: dict) -> dict:
        for key in ("waiting", "recent"):
            rows = data.get(key)
            data[key] = [e for e in rows if isinstance(e, dict)] if isinstance(rows, list) else []
        data.setdefault("paused", False)
        for entry in [e for e in data["waiting"] if e.get("id") in self._started]:  # started, but the write failed
            data["waiting"].remove(entry)
            data["recent"] = ([self._started[entry.get("id")]] + data["recent"])[:DONE_KEPT]
        return data

    def problem(self) -> str:
        """What is wrong with the queue's file, for the pages ("" when nothing is): it cannot be read, or an earlier one
        was damaged and is kept beside it (until someone moves or deletes that file)."""
        name = self.path.name
        try:
            self.snapshot(strict=True)
        except OSError as e:
            return (f"The queue file {name} cannot be read now ({e.strerror or type(e).__name__}), so its waiting runs "
                    "are not shown and do not start. Close the program that holds it.")
        except ValueError:
            return (f"The queue file {name} is damaged, so the runs that wait in it are not shown and cannot start. It "
                    "is kept under another name when the queue starts a new file.")
        try:
            kept = sorted(self.path.parent.glob(f"{self.path.stem}.unreadable-*{self.path.suffix}"))
        except OSError:
            kept = []
        if not kept:
            return ""
        return (f"The queue file was damaged, so a new queue was started. The runs that waited in it are kept in "
                f"{kept[-1].name} in the folder {self.path.parent.name}. Add them again, then move or delete that file.")

    def _write(self, data: dict) -> None:
        write_whole(self.path, data)

    def snapshot(self, strict: bool = False) -> dict:
        """{"waiting": [entry], "paused": bool, "recent": [entry with "started" or "error"]}. Never changes the file. A
        file that cannot be read shows as an empty queue; strict=True raises (OSError, ValueError) instead, for a
        caller that acts on an empty queue."""
        with self.lock:
            try:
                data = read_object(self.path)
            except (OSError, ValueError):
                if strict:
                    raise
                data = {}
            return self._shaped(data)

    # ---- editing
    def add(self, config: dict, label: str = "", refuse_duplicate: bool = False) -> dict:
        """Queue a run (its config as TrainConfig.to_dict()). Returns the entry. refuse_duplicate=True raises
        DuplicateJob when a waiting run has the same job name (as folders go on this system); the check is made under
        the queue's own lock, so two adds that overlap cannot both pass it (the WebUI's callers leave it off)."""
        entry = {"id": uuid.uuid4().hex[:10], "job": config.get("job_name", ""), "label": label,
                 "added": time.time(), "config": config}
        with self.lock:
            data = self._read()
            if refuse_duplicate:
                from . import runplan  # here: runplan is not needed by the rest of this module

                if runplan.name_in(entry["job"], [e.get("job", "") for e in data["waiting"]]):
                    raise DuplicateJob(f"Job name {entry['job']!r} is already queued.")
            data["waiting"].append(entry)
            self._write(data)
        return entry

    def add_many(self, runs: list[tuple[dict, str]], front: bool = False) -> list[dict]:
        """Queue several runs in one locked write ([(config, label)], in order: the new UI's run sets). front: they go
        before the runs already waiting (still in the order given), else after them. Returns the entries, in order;
        nothing is written when the write fails (it raises)."""
        entries = [{"id": uuid.uuid4().hex[:10], "job": config.get("job_name", ""), "label": label,
                    "added": time.time(), "config": config} for config, label in runs]
        if not entries:
            return []
        with self.lock:
            data = self._read()
            data["waiting"] = entries + data["waiting"] if front else data["waiting"] + entries
            self._write(data)
        return entries

    def remove_many(self, entry_ids) -> int:
        """Take these entries out of the waiting runs in one locked write; how many were there."""
        ids = set(entry_ids)
        with self.lock:
            data = self._read()
            keep = [e for e in data["waiting"] if e["id"] not in ids]
            gone = len(data["waiting"]) - len(keep)
            if gone:
                data["waiting"] = keep
                self._write(data)
            return gone

    def remove(self, entry_id: str) -> bool:
        with self.lock:
            data = self._read()
            keep = [e for e in data["waiting"] if e["id"] != entry_id]
            if len(keep) == len(data["waiting"]):
                return False
            data["waiting"] = keep
            self._write(data)
            return True

    def move(self, entry_id: str, delta: int) -> bool:
        """Move a waiting run up (delta < 0) or down the queue."""
        with self.lock:
            data = self._read()
            ids = [e["id"] for e in data["waiting"]]
            if entry_id not in ids:
                return False
            i = ids.index(entry_id)
            j = max(0, min(len(ids) - 1, i + delta))
            if i == j:
                return False
            data["waiting"].insert(j, data["waiting"].pop(i))
            self._write(data)
            return True

    def move_to(self, entry_id: str, position: int) -> bool:
        """Move a waiting run to a position (0 first; past the end means last). False when nothing changed."""
        with self.lock:
            data = self._read()
            ids = [e["id"] for e in data["waiting"]]
            if entry_id not in ids:
                return False
            i = ids.index(entry_id)
            j = max(0, min(len(ids) - 1, int(position)))
            if i == j:
                return False
            data["waiting"].insert(j, data["waiting"].pop(i))
            self._write(data)
            return True

    def clear(self) -> None:
        with self.lock:
            data = self._read()
            data["waiting"] = []
            self._write(data)

    def set_paused(self, paused: bool) -> None:
        """Pause or resume (the next run then starts as soon as nothing runs)."""
        with self.lock:
            data = self._read()
            data["paused"] = bool(paused)
            self._write(data)

    def on_startup(self, running: bool) -> bool:
        """A WebUI starting with runs waiting and no job running pauses the queue (the user resumes it). True when
        it paused."""
        with self.lock:
            data = self._read()
            if running or data["paused"] or not data["waiting"]:
                return False
            data["paused"] = True
            self._write(data)
            return True

    # ---- advancing
    def advance(self, running: bool, start) -> dict | None:
        """One tick of the queue. running: whether a job runs now; start(config dict) starts one and returns
        (ok, message). Starts the first waiting run when nothing runs and the queue is not paused.
        A run that fails to start is set aside in "recent" with its message and the queue pauses (the next run would
        likely fail the same way). Returns the entry it started or failed to start, else None."""
        with self.lock:
            if self._started:  # (the file still lists a run that started: a restarted WebUI would start it again)
                self._save_started()
            if running:
                return None
            data = self._read()
            if data["paused"] or not data["waiting"]:
                return None
            entry = data["waiting"][0]
            try:
                ok, message = start(entry["config"])
            except StartDeferred:
                return None  # the queue file is left as it was: the run waits first in line
            data["waiting"].pop(0)
            done = {k: v for k, v in entry.items() if k != "config"}
            if ok:
                done["started"] = time.time()
                self._started[entry.get("id")] = done  # it must not start twice when the write below fails
            else:
                done["error"] = message
                data["waiting"].insert(0, entry)  # it stays first, to fix and resume
                data["paused"] = True
            done["message"] = message
            data["recent"] = ([done] + data["recent"])[:DONE_KEPT]
            self._write(data)
            self._started.clear()
            return done

    def _save_started(self) -> None:
        """Write the file without the runs in _started (the write at their start failed)."""
        self._write(self._read())
        self._started.clear()
