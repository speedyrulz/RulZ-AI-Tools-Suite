"""The flaws the user ticked per run, and whether they looked at the run: flaws.json in the app's config folder.

Keyed like the user's marks (marks.py): the trainer's run_id, else the run of the folder. Each entry is
{"ticked": [symptom ids], "reviewed": bool, "job", "folder", "time"}, and when reviewed "seen": {"step", "finished"}, how
far the run was then. An entry with nothing ticked and not reviewed is
removed. Ids this version's knowledge does not know are kept. Saves run one after another in the order they were asked
for (change_later), so fast clicks never leave an older state in the file. Each save is only the change that was made.
"""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from . import jsonstore, settings

FLAWS_NAME = 'flaws.json'

_queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rulz-flaws')


def flaws_path() -> Path:
    return settings.config_dir() / FLAWS_NAME


def _entry(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    ticked = value.get('ticked')
    ticked = list(dict.fromkeys(s for s in ticked if isinstance(s, str) and s)) if isinstance(ticked, list) else []
    reviewed = value.get('reviewed') is True
    if not ticked and not reviewed:
        return None
    texts = {name: value[name] if isinstance(value.get(name), str) else '' for name in ('job', 'folder', 'time')}
    entry = {'ticked': ticked, 'reviewed': reviewed, **texts}
    if reviewed and isinstance(value.get('seen'), dict):
        entry['seen'] = value['seen']
    return entry


def _step(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def seen_state(run) -> dict:
    """How far the run is, to keep with "I have looked at this run"."""
    return {'step': _step((run.status or {}).get('step')), 'finished': bool(run.finished)}


def looked_at(entry, run) -> bool:
    """The entry says the run was looked at, and the run has not finished or trained further since."""
    if not isinstance(entry, dict) or entry.get('reviewed') is not True:
        return False
    seen = entry.get('seen')
    if not isinstance(seen, dict):
        return True
    now, then = seen_state(run), _step(seen.get('step'))
    if now['finished'] and seen.get('finished') is not True:
        return False
    return now['step'] is None or then is None or now['step'] <= then


_store = jsonstore.Store(flaws_path, _entry)


def get(key: str) -> dict | None:
    """The run's entry, None when there is none. A missing or damaged file has no entries (a damaged one is moved aside
    by the next save). Raises OSError when the file is there but cannot be read: that is not the same as no ticks."""
    for attempt in range(jsonstore.READ_TRIES):
        try:
            text = flaws_path().read_text(encoding='utf-8')
            return _store._parse(text).get(str(key))
        except (FileNotFoundError, ValueError, RecursionError):
            return None
        except PermissionError:  # on Windows a virus scanner can hold the file for a moment
            if attempt == jsonstore.READ_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def change(key: str, ticks: dict[str, bool] | None = None, reviewed: bool | None = None, job: str = '',
           folder='', seen: dict | None = None) -> None:
    """Change the run's stored entry: tick (True) or untick (False) the ids in `ticks`, and set the "looked at" flag
    unless None (seen: seen_state of the run, kept with it). Everything else stays as stored, so a page with old data removes nothing it did not change. Raises
    ValueError for an empty key, OSError when the file cannot be read or written."""
    key = str(key or '').strip()
    if not key:
        raise ValueError('Ticks need a run.')

    def edit(data: dict) -> None:
        stored = data.get(key) or {}
        ticked = [s for s in stored.get('ticked', []) if (ticks or {}).get(s, True)]
        ticked += [s for s, on in (ticks or {}).items() if on]
        entry = _entry({'ticked': ticked, 'reviewed': stored.get('reviewed') is True if reviewed is None else reviewed,
                        'seen': stored.get('seen') if reviewed is None else seen, 'job': str(job or ''), 'folder': str(folder or ''),
                        'time': datetime.now().replace(microsecond=0).isoformat()})
        if entry is None:
            data.pop(key, None)
        else:
            data[key] = entry

    _store.change(edit)


def change_later(key: str, ticks: dict[str, bool] | None = None, reviewed: bool | None = None, job: str = '',
                 folder='', seen: dict | None = None) -> Future:
    """change() in the background, after every change asked for before it."""
    return _queue.submit(change, key, dict(ticks or {}), reviewed, job, folder, seen)


def after_saves(fn: Callable[..., Any], *args: Any) -> Any:
    """fn(*args) once the saves asked for so far are done, so it reads what the user last ticked. Blocking."""
    return _queue.submit(fn, *args).result()
