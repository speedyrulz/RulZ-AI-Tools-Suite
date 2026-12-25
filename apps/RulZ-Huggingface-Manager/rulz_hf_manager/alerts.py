"""The last "a job ended" alerts. The tray program reads them from /_rulz/status and shows them as Windows
notifications, so they arrive with every browser tab closed. Kept in memory only."""

from __future__ import annotations

import logging
import re
import threading
from collections import deque
from typing import Any

from . import config

log = logging.getLogger('rulz_hf_manager')

KEEP = 20
QUICK_SECONDS = 30  # a success faster than this gets no alert: the user is most likely still looking
TITLE_LIMIT, TEXT_LIMIT, NAME_LIMIT = 63, 255, 120

_TOKEN_RE = re.compile(r'hf_[A-Za-z0-9]{10,}')
_lock = threading.Lock()
_alerts: deque[dict] = deque(maxlen=KEEP)
_next_id = 1
_started_by_tray = False


def mark_started_by_tray() -> None:
    """main.py says so when the tray's token was in the environment (here, so that pages need not import main)."""
    global _started_by_tray
    _started_by_tray = True


def started_by_tray() -> bool:
    """Only then does anything show the alerts: a console start, WSL and Linux have no tray icon."""
    return _started_by_tray


def without_tokens(text: str) -> str:
    return _TOKEN_RE.sub('hf_...', text)


def _clean(text: str, limit: int) -> str:
    """One short line without tokens. A file name can hold bytes that are no valid text: they would break the JSON of
    the status answer, which Quit depends on."""
    text = str(text).encode('utf-8', 'replace').decode('utf-8').replace('\0', ' ')
    text = without_tokens(' '.join(text.split()))  # before the cut, which could leave half a token
    return text if len(text) <= limit else text[:limit - 3] + '...'


def add(kind: str, title: str, text: str) -> None:
    global _next_id
    with _lock:
        _alerts.append({'id': _next_id, 'kind': kind, 'title': _clean(title, TITLE_LIMIT),
                        'text': _clean(text, TEXT_LIMIT)})
        _next_id += 1


def recent() -> list[dict]:
    with _lock:
        return [dict(a) for a in _alerts]


def job_finished(job: Any, error: BaseException | None = None) -> None:
    """Called once when a job ends. Never raises: an alert must not harm the job. A cancelled one gets no alert."""
    try:
        if not config.get().alerts:
            return
        report = getattr(job, 'report', None)  # of a job that transfers nothing: see bulk.py and purge.py
        failed = ('Transfer failed' if report is None else 'Not everything was done' if report.action != 'purge' else
                  'Old files: look at the result')
        if job.status == 'error':
            from .vast import TransferCancelled  # here: vast imports jobs, which imports this module

            if isinstance(error, TransferCancelled):
                return
            add('error', failed, f'{_clean(job.title, NAME_LIMIT)}: {job.error}')
        elif job.status == 'done' and getattr(job, 'warning', ''):
            # Also after a quick one: a user who is away may end the rental on the strength of this alert.
            add('warning', 'Some files were NOT saved',
                f'{_clean(job.title, NAME_LIMIT)}: finished, but {job.warning}')
        elif job.status == 'done' and job.elapsed >= QUICK_SECONDS:
            add('ok', 'Transfer finished' if report is None else 'Finished', job.title)
    except Exception:  # noqa: BLE001
        log.debug('Alert failed', exc_info=True)
