"""Job notes (docs/job-notes-contract.md of the suite): when a run ends, leave one small file for the launcher, which
shows a Windows notification. Two sources: a run on this PC (webui.py's queue tick) and a vast.ai run the Fleet followed
(FleetNotes, polled by the WebUI's fleet loop and by `rulz_fleet.py daemon`).

Everything here is best effort: nothing raises, nothing waits, and a note never carries an error text, a path or a
prompt (the title is the run's folder name; rulz_events.py strips any folder from it anyway).
Standard library only (scripts/vast/ imports this too)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from rulztrainer.notify import FleetEventReader

APP = "rulz-trainer"  # the launcher's catalog id
CURSOR_NAME = "jobnote_cursor.json"  # the job notes' own place in events.jsonl: never the channels' notify_cursor.json
LOCK_NAME = "jobnote.lock"
LOCAL_RESULTS = {"run_finished": "done", "run_failed": "failed"}  # run_end_event's kinds; "run_stopped" writes nothing
FLEET_RESULTS = {"run_done": "done", "run_failed": "failed", "run_lost": "failed"}  # run_ended (unknown): nothing
CONTINUES_AT_MOST = 3  # rulz_fleet.auto_continue's limits (continues and tries)


def _writer():
    """The rulz_events module (the app folder holds it), or None when it cannot be imported."""
    try:
        import rulz_events
    except ImportError:
        return None
    return rulz_events


def events_folder_exists() -> bool:
    """True when this process writes notes at all: the launcher made the folder (rulz_events.events_dir)."""
    try:
        writer = _writer()
        folder = writer.events_dir() if writer is not None else None
        return folder is not None and folder.is_dir()
    except Exception:  # noqa: BLE001
        return False


def post_note(result: str, title: str, key: str, *, where: str = "pc", at: float | None = None,
              seconds: float | None = None) -> bool:
    """rulz_events.post_job_note for this app. Never raises."""
    try:
        writer = _writer()
        if writer is None:
            return False
        return bool(writer.post_job_note(APP, result, title, key, where=where, at=at, seconds=seconds))
    except Exception:  # noqa: BLE001  (a note must never touch the run it is about)
        return False


def local_key(job_dir, created=None, pid=None) -> str:
    """The key of one run's end on this PC: its folder and when its process started (or, with no start time, its
    process id), so two WebUIs watching the same run give the same key and a resume of the folder another one."""
    try:
        folder = str(Path(job_dir).resolve())
    except OSError:
        folder = str(job_dir)
    when = str(int(created)) if isinstance(created, (int, float)) and created > 0 else f"pid{pid}"
    return _writer_key(APP, folder, when)


def _writer_key(*parts) -> str:
    writer = _writer()
    if writer is None:
        raise ImportError("rulz_events")
    return writer.job_key(*parts)


def post_local_end(event: dict | None, job_dir, created=None, pid=None, status: dict | None = None,
                   now: float | None = None) -> bool:
    """A run of this PC ended (`event` is notify.run_end_event's): finished is "done", failed is "failed", stopped
    nothing. `seconds` from the process's start time when known, else the run's own elapsed. Never raises."""
    try:
        result = LOCAL_RESULTS.get(str((event or {}).get("kind") or ""))
        if result is None or job_dir is None or not events_folder_exists():
            return False
        now = time.time() if now is None else now
        seconds = None
        if isinstance(created, (int, float)) and created > 0:
            seconds = now - created
        elif isinstance((status or {}).get("elapsed"), (int, float)):
            seconds = status["elapsed"]
        return post_note(result, Path(job_dir).name, local_key(job_dir, created, pid), at=now, seconds=seconds)
    except Exception:  # noqa: BLE001
        return False


class FleetNotes:
    """Job notes for the vast.ai runs of the Fleet at `home`, from its events.jsonl through a reader of their own (the
    channels' reader moves its cursor only when a channel is set up, and must keep sending to ntfy and Discord as it
    does). The first poll never replays old events (the reader starts at the last one)."""

    def __init__(self, home):
        self.home = Path(home)
        self.reader = None

    def poll(self) -> int:
        """Look at the events written since the last poll and leave a note for each run that ended; how many notes
        were written. Does nothing (and touches no file) when no launcher folder exists or the Fleet never ran.
        Never raises."""
        try:
            if not events_folder_exists() or not (self.home / "events.jsonl").is_file():
                return 0
            if self.reader is None:
                self.reader = FleetEventReader(self.home, CURSOR_NAME, LOCK_NAME)
            events = self.reader.poll()
            return self.notes_for(events) if events else 0
        except Exception:  # noqa: BLE001
            return 0

    def notes_for(self, events: list[dict]) -> int:
        continued = {str(e.get("from") or e.get("run")) for e in events if e.get("kind") == "run_continued"}
        written = 0
        for event in events:
            try:
                result = FLEET_RESULTS.get(str(event.get("kind") or ""))
                run = event.get("run")
                if result is None or not run:
                    continue
                rec = self._record(run)
                if event["kind"] == "run_lost" and (str(run) in continued or self._will_continue(rec)):
                    continue  # the Fleet carries this run on: its end is reported when the continuation ends
                seconds = rec.get("elapsed") if isinstance(rec.get("elapsed"), (int, float)) else None
                at = event.get("time") if isinstance(event.get("time"), (int, float)) else None
                key = _writer_key(APP, "vast", event.get("instance"), run)
                written += post_note(result, str(event.get("job") or ""), key, where="vast", at=at, seconds=seconds)
            except Exception:  # noqa: BLE001
                continue
        return written

    def _record(self, run) -> dict:
        try:
            data = json.loads((self.home / "runs" / f"{Path(str(run)).name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _will_continue(self, rec: dict) -> bool:
        """Does the Fleet carry a lost run on (rulz_fleet.auto_continue's rules, read from the run's record)? Then
        `run_lost` is not the end of it. An unknown record says no: the loss is told."""
        if not rec:
            return False
        if rec.get("auto_continued_at") is not None:
            return True
        config = rec.get("config") or {}
        if (rec.get("lost_intended") != "running" or rec.get("stopped_by_user") or not config or config.get("race")
                or config.get("finetune") or rec.get("continues", 0) >= CONTINUES_AT_MOST
                or rec.get("auto_continue_tries", 0) >= CONTINUES_AT_MOST):
            return False
        auto = rec.get("auto_continue")
        return bool(auto) if auto is not None else self._rented_as_bid(rec.get("instance"))

    def _rented_as_bid(self, instance) -> bool:
        """rulz_fleet.interruptible: the instance was rented as an interruptible (bid) one."""
        try:
            rentals = json.loads((self.home.parent / "rentals.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        for rental in rentals.get("rentals", []) if isinstance(rentals, dict) else []:
            if isinstance(rental, dict) and str(rental.get("id")) == str(instance):
                return rental.get("type") == "bid"
        return False
