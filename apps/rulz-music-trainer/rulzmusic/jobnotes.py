"""Job notes (docs/job-notes-contract.md of the suite): when a training or a race ends, leave one small file for the
launcher, which shows a Windows notification. Two sources: a job of this PC (webui/watchers.py's `_local_events`) and the
vast.ai runs and races the Fleet followed (FleetNotes, polled by the watcher thread).

A race is one job: its note carries how many of its runs ended done and how many failed. Everything here is best effort:
nothing raises, nothing waits, and a note never carries an error text, a path or a prompt (the title is the folder's or
the race's name; rulz_events.py strips any folder from it anyway). Standard library only."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .notify import FleetEventReader

APP = "music-trainer"  # the launcher's catalog id
CURSOR_NAME = "jobnote_cursor.json"  # the job notes' own place in events.jsonl: never the channels' notify_cursor.json
LOCK_NAME = "jobnote.lock"
LOCAL_RESULTS = {"run_finished": "done", "run_failed": "failed"}  # watchers._run_event's kinds; "run_stopped": nothing
RUN_RESULTS = {"run_done": "done", "run_failed": "failed", "run_lost": "failed"}  # run_ended (unknown): nothing
RACE_RESULTS = {"done": "done", "error": "failed", "lost": "failed", "failed": "failed"}  # "ended": see race_result
STATE_WAIT = 2.0  # seconds a race's note waits for the Fleet to write the state its event belongs to
RUN_DONE = ("done", "finished")
RUN_FAILED = ("error", "failed", "lost")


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


def make_key(*parts) -> str:
    writer = _writer()
    if writer is None:
        raise ImportError("rulz_events")
    return writer.job_key(APP, *parts)


def post_note(result: str, title: str, key: str, *, where: str = "pc", at: float | None = None,
              seconds: float | None = None, done: int | None = None, failed: int | None = None) -> bool:
    """rulz_events.post_job_note for this app. Never raises."""
    try:
        writer = _writer()
        if writer is None:
            return False
        return bool(writer.post_job_note(APP, result, title, key, where=where, at=at, seconds=seconds, done=done,
                                         failed=failed))
    except Exception:  # noqa: BLE001  (a note must never touch the job it is about)
        return False


def race_result(state: str, done: int | None, failed: int | None) -> str | None:
    """The note's result for a race that ended in `state` (the Fleet's or the runner's words), or None for nothing:
    done and failed are as they say; an "ended" race (stopped, cut off, or done with a run that did not finish) is a
    failure only when a run failed; a race you stopped or removed writes nothing."""
    if state in RACE_RESULTS:
        return RACE_RESULTS[state]
    if state == "ended" and failed:
        return "failed"
    return None


def count_runs(runs) -> tuple[int | None, int | None]:
    """(done, failed) among a race's runs ({"state": ...} rows); (None, None) when there are none to count."""
    rows = [r for r in runs if isinstance(r, dict)] if isinstance(runs, list) else []
    if not rows:
        return None, None
    states = [str(r.get("state") or r.get("result") or "") for r in rows]
    return sum(s in RUN_DONE for s in states), sum(s in RUN_FAILED for s in states)


def post_local_end(name: str, kind: str, folder, started, runs=None, now: float | None = None) -> bool:
    """A job of this PC ended: `name` is "jobs" (a training) or "race", `kind` is watchers._run_event's kind and `runs`
    a race's rows ({"state"/"result"}). Finished is "done", failed is "failed", stopped nothing; a race that
    finished with failed runs is "done" with its counts. `seconds` from the record's start. Never raises."""
    try:
        result = LOCAL_RESULTS.get(kind)
        if result is None or folder is None or not events_folder_exists():
            return False
        now = time.time() if now is None else now
        seconds = now - float(started) if isinstance(started, (int, float)) and started > 0 else None
        done = failed = None
        if name == "race":
            done, failed = count_runs(runs)
        try:
            resolved = str(Path(folder).resolve())
        except OSError:
            resolved = str(folder)
        return post_note(result, Path(folder).name, make_key(name, resolved, started), at=now, seconds=seconds,
                         done=done, failed=failed)
    except Exception:  # noqa: BLE001
        return False


class FleetNotes:
    """Job notes for the vast.ai runs and races of the Fleet at `home`, from its events.jsonl through a reader of their
    own (the channels' reader moves its cursor only when a channel is set up, and must keep sending to ntfy and Discord
    as it does). The first poll never replays old events (the reader starts at the last one)."""

    def __init__(self, home):
        self.home = Path(home)
        self.reader = None

    def poll(self) -> int:
        """Look at the events written since the last poll and leave a note for each run or race that ended; how many
        notes were written. Does nothing (and touches no file) when no launcher folder exists or the Fleet never ran.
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
        races = None  # state.json's races, read once and only when an event needs them
        seq = max((e["seq"] for e in events if isinstance(e.get("seq"), int)), default=0)
        written = 0
        for event in events:
            try:
                kind = str(event.get("kind") or "")
                at = event.get("time") if isinstance(event.get("time"), (int, float)) else None
                if kind == "race_ended":
                    races = self._races(seq) if races is None else races
                    written += self._race_note(event, races.get(str(event.get("race"))) or {}, at)
                elif kind in RUN_RESULTS and event.get("run"):
                    rec = self._record(event["run"])
                    races = self._races(seq) if races is None else races
                    if rec.get("race") or str(rec.get("group") or "") in races:
                        continue  # a run of a race: the race's note tells it
                    seconds = rec.get("elapsed") if isinstance(rec.get("elapsed"), (int, float)) else None
                    # a lost run can still end (its instance came back): news of its own, so the kind is in the key
                    key = make_key("vast", event.get("instance"), event["run"], kind)
                    written += post_note(RUN_RESULTS[kind], str(event.get("job") or ""), key, where="vast", at=at,
                                         seconds=seconds)
            except Exception:  # noqa: BLE001
                continue
        return written

    def _race_note(self, event: dict, race: dict, at) -> int:
        done, failed = count_runs(race.get("runs"))
        result = race_result(str(event.get("state") or ""), done, failed)
        name = str(event.get("race") or "")
        if result is None or not name:
            return 0
        began, ended = race.get("dispatched"), race.get("ended")
        seconds = ended - began if isinstance(began, (int, float)) and isinstance(ended, (int, float)) else None
        key = make_key("vast-race", name, race.get("entry") or began or "")
        return int(post_note(result, name, key, where="vast", at=at, seconds=seconds, done=done, failed=failed))

    def _record(self, run) -> dict:
        try:
            data = json.loads((self.home / "runs" / f"{Path(str(run)).name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _races(self, seq: int = 0) -> dict:
        """state.json's races. The Fleet appends an event before it writes the state it belongs to: while the file's own
        event number is below `seq`, it is read again for up to STATE_WAIT seconds."""
        end = time.monotonic() + STATE_WAIT
        while True:
            try:
                data = json.loads((self.home / "state.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {}
            except (OSError, ValueError):  # Windows refuses a read while the Fleet replaces the file
                if time.monotonic() >= end:
                    return {}
                time.sleep(0.05)
                continue
            at = data.get("seq") if isinstance(data, dict) else None
            if not isinstance(at, int) or at >= seq or time.monotonic() >= end:
                break
            time.sleep(0.05)
        races = data.get("races") if isinstance(data, dict) else None
        return {k: v for k, v in races.items() if isinstance(v, dict)} if isinstance(races, dict) else {}
