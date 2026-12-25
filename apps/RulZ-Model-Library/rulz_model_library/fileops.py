"""Running file operations on either side with the same result dicts: Windows-side operations run fsops in this
process, WSL-side ones run the agent's `fileop` command (which runs the same fsops inside the distro).

Both raise OpFailed(code, message). Only copies (and a repair's repair-stage, 0.17.0) take a cancel event, and on WSL a
cancel first closes the agent's stdin (it stops by itself, cleaning up its own partials) and kills it only after
CANCEL_GRACE seconds. Every agent operation prints a heartbeat, so the idle timeout only ends a helper that is really
gone."""
from __future__ import annotations

import json
import logging
import threading
from typing import Callable

from . import fsops, wsl

log = logging.getLogger(__name__)

COPIES = ('copy', 'repair-stage')  # long, cancellable, and they take their own partial copies away again

WSL_IDLE_TIMEOUT = 120.0  # the agent prints a heartbeat every 0.5 s during a copy; other ops answer at once
WSL_STALL_TIMEOUT = 900.0  # a copy's bytes must keep growing; covers the fsync of a large file
CANCEL_GRACE = 30.0  # how long a cancelled WSL copy may take to stop by itself before it is killed
NOTICES = ('partial-created', 'partial-removed', 'dir-created', 'dir-removed')


class OpFailed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code or 'os'
        self.message = message


def run_win(req: dict, progress: Callable[[int, str], None] | None = None,
            cancel: threading.Event | None = None, notify: Callable[..., None] | None = None) -> dict:
    """A Windows-side operation, in this process."""
    req = dict(req, side='win')
    try:
        return fsops.run_op(req, progress=progress, cancel=cancel, notify=notify)
    except fsops.OpError as e:
        raise OpFailed(e.code, e.message)
    except OSError as e:
        raise OpFailed('os', str(e))


def run_wsl(distro: str, req: dict, progress: Callable[[int, int, str], None] | None = None,
            cancel: threading.Event | None = None, notify: Callable[..., None] | None = None) -> dict:
    """A WSL-side operation through the agent. progress(done, total, phase) gets the agent's progress lines,
    notify(kind, path, ident) its partial and folder notices (ident: a partial's (st_dev, st_ino, gen), else None)."""
    if not distro:
        raise OpFailed('unsupported', 'WSL is not available.')
    graceful = cancel is not None and req.get('op') in COPIES and not req.get('dry_run')
    req = dict(req, side='wsl', cancel_on_eof=graceful)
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
        elif t in NOTICES:
            if notify and isinstance(line.get('path'), str):
                # a partial's (st_dev, st_ino, gen): gen None when absent (no generation on that file system); no
                # identity at all without int dev and ino, or with a gen that is there but not an int (like
                # fsops.run_op's cleanup-partial: a line that cannot be trusted never lets device and inode decide)
                dev, ino, gen = line.get('dev'), line.get('ino'), line.get('gen')
                ok = [isinstance(x, int) and not isinstance(x, bool) for x in (dev, ino, gen)]
                good = ok[0] and ok[1] and ('gen' not in line or ok[2])
                notify(t, line['path'], (dev, ino, gen if 'gen' in line else None) if good else None)
        elif t == 'result':
            result.update(line)
        elif t == 'error':
            errors.append(line)
        elif t == 'stderr':
            notes.append('exit %s: %s' % (line.get('code'), line.get('message') or ''))

    if req.get('op') == 'hold-plan':
        # 0.9.0: a list of hold dry runs can be far longer than wsl.exe's command line: it goes on stdin
        rc = wsl.run_agent(distro, ['fileop', '-'], on_line, cancel, idle_timeout=WSL_IDLE_TIMEOUT,
                           stall_timeout=WSL_STALL_TIMEOUT, input_data=json.dumps(req).encode('utf-8'))
    else:
        rc = wsl.run_agent(distro, ['fileop', json.dumps(req)], on_line, cancel, idle_timeout=WSL_IDLE_TIMEOUT,
                           stall_timeout=WSL_STALL_TIMEOUT, cancel_grace=CANCEL_GRACE if graceful else 0.0)
    if cancel is not None and cancel.is_set() and not result:
        raise OpFailed('cancelled', 'Cancelled.')
    if result:
        result.pop('type', None)
        return result
    if errors:
        e = errors[-1]
        msg = e.get('message') or 'error'
        stopped_here = not e.get('code')  # run_agent's own error lines (timeouts) carry no code
        read_only = req.get('op') in COPIES + ('held-list', 'stat', 'free', 'keeper-look')
        if stopped_here and not read_only and not req.get('dry_run'):
            msg += ' The step may still have finished inside WSL: check the file and the Holding tab, then rescan.'
        raise OpFailed(e.get('code') or 'os', msg)
    raise OpFailed('os', 'The WSL helper gave no result (%s).' % (notes[-1] if notes else 'exit %s' % rc))
