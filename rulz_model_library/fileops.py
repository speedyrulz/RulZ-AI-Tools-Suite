"""Running file operations on either side with the same result dicts: Windows-side operations run fsops in this
process, WSL-side ones run the agent's `fileop` command (which runs the same fsops inside the distro).

Both raise OpFailed(code, message). Only copies take a cancel event: killing the agent in the middle of a hold or a
restore would leave a holding entry half moved."""
from __future__ import annotations

import json
import logging
import threading
from typing import Callable

from . import fsops, wsl

log = logging.getLogger(__name__)

WSL_IDLE_TIMEOUT = 120.0  # the agent prints a heartbeat every 0.5 s during a copy; other ops answer at once
WSL_STALL_TIMEOUT = 900.0  # a copy's bytes must keep growing; covers the fsync of a large file


class OpFailed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code or 'os'
        self.message = message


def run_win(req: dict, progress: Callable[[int, str], None] | None = None,
            cancel: threading.Event | None = None) -> dict:
    """A Windows-side operation, in this process."""
    req = dict(req, side='win')
    try:
        return fsops.run_op(req, progress=progress, cancel=cancel)
    except fsops.OpError as e:
        raise OpFailed(e.code, e.message)
    except OSError as e:
        raise OpFailed('os', str(e))


def run_wsl(distro: str, req: dict, progress: Callable[[int, int, str], None] | None = None,
            cancel: threading.Event | None = None) -> dict:
    """A WSL-side operation through the agent. progress(done, total, phase) gets the agent's progress lines."""
    if not distro:
        raise OpFailed('unsupported', 'WSL is not available.')
    req = dict(req, side='wsl')
    result: dict = {}
    errors: list[dict] = []
    notes: list[str] = []

    def on_line(line: dict) -> None:
        t = line.get('type')
        if t == 'progress':
            if progress:
                try:
                    progress(int(line.get('done') or 0), int(line.get('total') or 0), str(line.get('phase') or ''))
                except (TypeError, ValueError):
                    pass
        elif t == 'result':
            result.update(line)
        elif t == 'error':
            errors.append(line)
        elif t == 'stderr':
            notes.append('exit %s: %s' % (line.get('code'), line.get('message') or ''))

    rc = wsl.run_agent(distro, ['fileop', json.dumps(req)], on_line, cancel, idle_timeout=WSL_IDLE_TIMEOUT,
                       stall_timeout=WSL_STALL_TIMEOUT)
    if cancel is not None and cancel.is_set() and not result:
        raise OpFailed('cancelled', 'Cancelled.')
    if result:
        result.pop('type', None)
        return result
    if errors:
        e = errors[-1]
        raise OpFailed(e.get('code') or 'os', e.get('message') or 'error')
    raise OpFailed('os', 'The WSL helper gave no result (%s).' % (notes[-1] if notes else 'exit %s' % rc))
