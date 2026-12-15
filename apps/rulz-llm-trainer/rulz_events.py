"""Job notes for the RulZ AI Tools Suite launcher: one small file when a long job ends (docs/job-notes-contract.md).

Standard library only. The same file is in RulZ AI Trainer, RulZ Music Trainer, RulZ LLM Trainer and Training
Captioner: change all copies together (the launcher's tests compare them). Nothing here raises or waits."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path

MIN_SECONDS = 60  # a shorter job writes no note: you are still looking at it
KEEP_MS = 7 * 24 * 3600 * 1000
MAX_FILES = 500
TITLE_LIMIT = 120
_NAME = re.compile(r"^(\d{13})-([a-z0-9][a-z0-9-]{0,63})-[0-9a-f]{8}\.json(\.tmp)?$")


def events_dir() -> Path | None:
    """The folder for notes, or None when this process writes none. It may not exist: only the launcher makes it."""
    override = os.environ.get("RULZ_EVENTS_DIR")
    if override is not None:
        return Path(override) if override.strip() else None
    base = os.environ.get("APPDATA")
    if sys.platform != "win32" or not base:
        return None
    return Path(base) / "RulZ AI Tools Suite" / "events"


def job_key(*parts) -> str:
    """An opaque key for one job end, from what makes it unique (its folder and start time, say)."""
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8", "replace")).hexdigest()[:32]


def _title(text) -> str:
    """One line, without folders: a name is wanted, never a path."""
    line = " ".join(re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", str(text or "")).split())
    return re.split(r"[\\/]", line.rstrip("\\/ "))[-1].strip()[:TITLE_LIMIT].strip()


def _count(value) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1e9 else None


def _tidy(folder: Path, app: str, now_ms: int) -> int:
    """Delete this app's own notes older than 7 days; how many files are left."""
    left = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            m = _NAME.match(entry.name)
            if m and m.group(2) == app and now_ms - int(m.group(1)) > KEEP_MS:
                with contextlib.suppress(OSError):
                    os.unlink(entry.path)
                    continue
            left += 1
    return left


def post_job_note(app: str, result: str, title: str, key: str, *, where: str = "pc", at: float | None = None,
                  seconds: float | None = None, done: int | None = None, failed: int | None = None) -> bool:
    """Leave a note that a job ended. `result` is "done" or "failed"; `at` is when it ended (seconds since 1970, now by
    default). True when the note was written. Never raises."""
    tmp = None
    try:
        folder = events_dir()
        if folder is None or not folder.is_dir() or result not in ("done", "failed"):
            return False
        if _count(seconds) is not None and seconds < MIN_SECONDS:
            return False
        now_ms = int(time.time() * 1000)
        at_ms = min(int(at * 1000), now_ms) if at else now_ms
        if now_ms - at_ms > KEEP_MS or at_ms < 10 ** 12 or _tidy(folder, app, now_ms) >= MAX_FILES:
            return False
        note = {"version": 1, "app": app, "key": key, "result": result, "title": _title(title),
                "where": "vast" if where == "vast" else "pc", "at": at_ms}
        for name, value in (("seconds", seconds), ("done", done), ("failed", failed)):
            if _count(value) is not None:
                note[name] = _count(value)
        target = folder / f"{at_ms}-{app}-{secrets.token_hex(4)}.json"
        if not _NAME.match(target.name):
            return False
        tmp = folder / f"{target.name}.tmp"
        tmp.write_text(json.dumps(note), encoding="utf-8")
        os.replace(tmp, target)
        return True
    except Exception:  # noqa: BLE001  (a note must never touch the job it is about)
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink()
        return False
