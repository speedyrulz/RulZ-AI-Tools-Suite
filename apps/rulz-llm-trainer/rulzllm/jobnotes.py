"""Job notes (docs/job-notes-contract.md of the suite): when a training run of this app ends, leave one small file for the
launcher, which shows a Windows notification. Called by `JobManager._watch` (webui/jobs.py) once the trainer's process has
ended while this WebUI was watching it. A run that ends after the WebUI was restarted has no watcher and leaves no note.

Best effort: nothing raises, nothing waits, and a note never carries an error text, a path or a prompt (the title is the
run folder's name; rulz_events.py strips any folder from it anyway). Standard library only."""
from __future__ import annotations

import time
from pathlib import Path

APP = "llm-trainer"  # the launcher's catalog id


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


def outcome(status: dict | None, exit_code: int | None, forced: bool, started: float | None) -> str | None:
    """"done", "failed" or None (nothing to tell) for a training process that ended. The run's status.json says first
    (done, failed; stopped is nothing); one left over from an earlier process (not updated since this one started) or
    missing, or an active state with no process behind it, is told by the exit code: a non-zero one is a failure, zero is
    nothing. A run you stopped by force is never told."""
    if forced:
        return None
    status = status if isinstance(status, dict) else {}
    state = str(status.get("state") or "")
    stale = False
    try:
        stale = started is not None and float(status.get("updated") or 0.0) < float(started)
    except (TypeError, ValueError):
        pass
    if state in ("done", "failed", "stopped") and not stale:
        return None if state == "stopped" else state
    return "failed" if isinstance(exit_code, int) and exit_code != 0 else None


def post_training_end(job_dir, rec: dict, exit_code: int | None, status: dict | None, forced: bool = False,
                      now: float | None = None) -> bool:
    """A training process of this WebUI ended (`rec` is its record: pid, started). True when a note was written."""
    try:
        if job_dir is None or not events_folder_exists():
            return False
        started = rec.get("started") if isinstance(rec.get("started"), (int, float)) else None
        result = outcome(status, exit_code, forced, started)
        if result is None:
            return False
        writer = _writer()
        now = time.time() if now is None else now
        try:
            resolved = str(Path(job_dir).resolve())
        except OSError:
            resolved = str(job_dir)
        key = writer.job_key(APP, resolved, started, rec.get("pid"))
        seconds = now - started if started is not None else None
        return bool(writer.post_job_note(APP, result, Path(job_dir).name, key, at=now, seconds=seconds))
    except Exception:  # noqa: BLE001  (a note must never touch the job it is about)
        return False
