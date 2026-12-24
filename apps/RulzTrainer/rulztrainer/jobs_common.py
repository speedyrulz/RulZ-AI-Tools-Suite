"""What the Trainer's job commands share (rulztrainer/jobs.py; docs/workflow-steps.md in the suite repository, "Train"
and "Test"): the app's folder and its files, and the wait for the user's own work before a step takes the card.

A step never goes before the user's own work: it waits while `.webui_job.json` names a live run, a LoRA test or a Score
sample folders run holds a GPU, or runs wait in a queue that is not paused. An open WebUI looks at its queue every 3
seconds, so when nothing runs and nothing starts for QUIET seconds none is open, and the waiting runs are no reason to
wait any more. Then the queue's own lock is taken (one QueueLock object, strict: the WebUI's queue holds the same lock
while it starts a run), everything is looked at again, and the step starts what it starts under that lock.

Light: the standard library and the app's light modules only, no torch."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from . import rulz_job as rj

ROOT = Path(__file__).resolve().parents[1]  # the app's folder, webui.py's ROOT (read at every call: a test moves it)
QUIET = 60.0  # seconds without anything running or starting: no WebUI is open
LOOK = 3.0  # seconds between two looks while waiting
CLEAR = 1.0  # seconds between the two clear looks a start needs
LOCK_TRIES = 20  # times in a row the queue's lock may be refused before the step fails


def output() -> Path:
    return ROOT / "output"


def job_file() -> Path:
    return ROOT / ".webui_job.json"


def tests_root() -> Path:
    return output() / "_tests"


def write_json(path: Path, data) -> None:
    """Whole or not at all: a temporary file beside it, then a rename (tried again while a reader holds it)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    try:
        rj._steady(lambda: os.replace(tmp, path))
    finally:
        if tmp.exists():
            tmp.unlink()


UNREADABLE = object()  # look_json: the file is there and cannot be opened or read (locked, no access)
TORN = object()  # look_json: the file was read and holds no whole JSON (cut off by a writer, or too large)


def look_json(path: Path, most: int = 16 * 1024 * 1024, tries: int = 5):
    """A JSON object from a file; None when the file is missing or holds no object; UNREADABLE or TORN when it is there
    and still cannot be read after `tries` looks a moment apart (on Windows a file is briefly locked while a writer
    replaces it, and a writer that is not atomic leaves it torn for a moment)."""
    got = UNREADABLE
    for n in range(tries):
        try:
            if Path(path).stat().st_size > most:
                return TORN
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except OSError:
            got = UNREADABLE
        except ValueError:
            got = TORN
        if n < tries - 1:
            time.sleep(0.1)
    return got


def in_use(path: Path, data, now: float | None = None) -> bool:
    """For a file that is there and not read whole (UNREADABLE or TORN from look_json): does it count as a run or test
    that goes on? One that cannot be opened (locked while a writer replaces it, an OSError other than "not found")
    does, whatever its age. A torn one does while it changed less than QUEUED_START_GAP seconds ago; older, it was
    left by a killed writer, and the WebUI reads it as none too."""
    if data is not TORN:
        return True
    try:
        return (time.time() if now is None else now) - Path(path).stat().st_mtime <= QUEUED_START_GAP
    except FileNotFoundError:
        return False
    except OSError:
        return True


def read_json(path: Path, most: int = 16 * 1024 * 1024):
    """A JSON object from a file, or None (missing, too large, torn or locked after a few looks, not an object)."""
    data = look_json(path, most)
    return None if data is UNREADABLE or data is TORN else data


def read_yaml(path: Path) -> dict | None:
    """A config.yaml as a plain mapping, or None."""
    import yaml

    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


# ---- the user's own work ------------------------------------------------------------------------------------------


def webui_run() -> dict | None:
    """What `.webui_job.json` names while that run still goes ({"pid", "create_time", "job_dir"}), else None. The pid
    counts only with its start time, as webui.reattach_job has it. A record that is there and cannot be read counts as
    a run ({"unreadable": True}): it is not known that none goes."""
    data = look_json(job_file())
    if data is UNREADABLE or data is TORN:
        return {"unreadable": True} if in_use(job_file(), data) else None
    if data is None:
        return None
    try:
        pid, created = int(data.get("pid") or 0), data.get("create_time")
        if pid <= 0 or isinstance(created, bool) or not isinstance(created, (int, float)):
            return None
        p = rj.program(pid)
    except (TypeError, ValueError, rj.JobError):
        return None
    return data if p is not None and abs(p.started_at / 1000 - float(created)) <= 1.0 else None


def record_run(p: rj.Program, run_dir: Path) -> None:
    """`.webui_job.json` for a run this command started, as webui.record_job writes it, so an open or a later WebUI picks
    the run up and starts nothing beside it. Read back: raises JobError when it did not land."""
    data = {"pid": p.pid, "create_time": p.started_at / 1000, "job_dir": str(Path(run_dir).resolve())}
    try:
        write_json(job_file(), data)
    except OSError:
        pass
    if read_json(job_file()) != data:
        raise rj.JobError("failed", "The Trainer's record of the running training could not be written.")


# loratest.pid_alive and loratest.effective_state, copied (loratest imports torch through atomic); a test compares them
FINAL_STATES = ("refused", "done", "stopped", "failed")
QUEUED_START_GAP = 120.0


def pid_alive(pid, created=None) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        if isinstance(created, (int, float)) and not isinstance(created, bool):
            try:
                return abs(psutil.Process(pid).create_time() - float(created)) <= 1.0
            except psutil.Error:
                return False
        return True
    except ImportError:
        return True  # (Windows: os.kill(pid, 0) would end the process; it cannot be told)


def state_of_test(status: dict, age: float | None = None) -> str:
    state = status.get("state") or "queued"
    if state in FINAL_STATES:
        return state
    if state == "queued" and status.get("pid") is None:
        return "failed" if age is not None and age > QUEUED_START_GAP else state
    if not pid_alive(status.get("pid"), status.get("pid_created")):
        return "failed"
    return state


def live_test(root: Path | None = None, now: float | None = None, mine: str | None = None) -> str | None:
    """webui.lt_live_test, copied: the id of a LoRA test that runs (or was just made), else None. `mine`: the test of
    this step, made by an earlier start of it, is none of the user's."""
    root = Path(root) if root is not None else tests_root()
    now = time.time() if now is None else now
    try:
        dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True)[:40]
    except OSError:
        return None
    for d in dirs:
        if d.name == mine:
            continue
        st = look_json(d / "status.json")
        if st is UNREADABLE or st is TORN:  # (there, and not known to have ended)
            if in_use(d / "status.json", st, now):
                return d.name
            continue
        if st is None:
            continue
        try:
            age = now - (d / "status.json").stat().st_mtime
        except OSError:
            continue
        if state_of_test(st, age) not in FINAL_STATES:
            return d.name
    return None


def scoring() -> bool:
    """A Score sample folders run holds a GPU (webui.sf_holder_text)."""
    from . import scoreruns

    try:
        return bool(scoreruns.holder_text(output() / "_compare"))
    except OSError:
        return False


# ---- the wait -----------------------------------------------------------------------------------------------------


def queue():
    """The Trainer's queue with one strict lock (re-entrant only within one object: read it with _read under it)."""
    from .train_queue import QueueLock, TrainQueue

    q = TrainQueue(output() / "_queue.json")
    q.lock = QueueLock(q.path.with_suffix(".lock"), strict=True)
    return q


class Waiting:
    """What the step waits for now (a sentence for a `waiting` note), or None. Keeps the time since which nothing ran
    or started, for the queue."""

    def __init__(self, q, mine: str | None = None):
        self.q, self.mine = q, mine
        self.calm_since = time.monotonic()
        self.seen = None

    def reason(self) -> str | None:
        if webui_run() is not None:
            self.calm_since = time.monotonic()
            return "Waiting for the training run that goes in the Trainer to end."
        if live_test(mine=self.mine) is not None:
            self.calm_since = time.monotonic()
            return "Waiting for the LoRA test that runs in the Trainer to end."
        if scoring():
            self.calm_since = time.monotonic()
            return "Waiting for the Score sample folders run in the Trainer to end."
        try:
            data = self.q.snapshot(strict=True)  # (only looks: a damaged file is moved aside by who writes it)
        except ValueError:
            data = self.q.snapshot()
        waiting = [e.get("id") for e in data["waiting"] if isinstance(e, dict)]
        recent = data["recent"] if isinstance(data["recent"], list) else []
        seen = (tuple(waiting), len(recent), json.dumps(recent[:1] + recent[-1:], sort_keys=True, default=str))
        if seen != self.seen:  # a run was added or started: a WebUI may be at work
            self.seen, self.calm_since = seen, time.monotonic()
        if waiting and not data["paused"] and time.monotonic() - self.calm_since < QUIET:
            return "Waiting for the runs in the Trainer's queue, which come first."
        return None


def take_card(job: rj.Job, start, mine: str | None = None):
    """Waits (with a `waiting` note) while the user's own work runs or comes first, then takes the queue's lock, looks
    again and calls start() under it. Answers what start() answers. Raises Stopped while it waits."""
    q = queue()
    w = Waiting(q, mine)
    said, refused, unread, clear = None, 0, 0, False
    while True:
        try:
            q.lock.__enter__()
        except OSError:  # (held for long by another program, or a folder it cannot write in)
            refused += 1
            if refused >= LOCK_TRIES:
                raise rj.JobError("failed", "The Trainer's queue cannot be locked, so nothing was started.",
                                  retry=True) from None
            job.wait(LOOK)
            continue
        refused = 0
        try:
            try:
                why, unread = w.reason(), 0
            except OSError:  # (the queue's file is held)
                why, unread = None, unread + 1
            if unread >= LOCK_TRIES:
                raise rj.JobError("failed", "The Trainer's queue cannot be read, so nothing was started.", retry=True)
            if why is None and clear and not unread:  # the second clear look in a row
                job.check_stop()  # (a STOP that came while it looked: nothing is started)
                return start(q)
        finally:
            q.lock.__exit__(None, None, None)
        if unread:  # (runs may wait in it: this was no clear look)
            clear = False
            job.wait(LOOK)
            continue
        clear = why is None
        if clear:
            job.wait(CLEAR)
            continue
        if why != said:
            job.note(why, "waiting")
            said = why
        job.wait(LOOK)


def python() -> str:
    return sys.executable
