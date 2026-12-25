"""Uploads, downloads and copies that can be cancelled one at a time.

huggingface_hub cannot stop one transfer of a process (all Xet transfers share a session, and its only abort ends all of
them), so each one runs in a Python process of its own: ``transfer_child``. A worker thread waits for it here.

A transfer is described by a *spec*, plain JSON without secrets (see ``make``). The child's stdin gets three things, a
line each: the token, the work, and later perhaps "cancel". The end of its stdin means cancel too, so a child never
outlives the app. Its stdout carries events (JSON, a line each), its stderr goes to the app's log.

This module is also loaded by the child: it must not import NiceGUI (``jobs`` does)."""

from __future__ import annotations

import io
import json
import logging
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import alerts, hub, repo_guard
from .platform_utils import IS_WINDOWS

if TYPE_CHECKING:
    from .jobs import Job

log = logging.getLogger('rulz_hf_manager')

VERSION = 1
START_LIMIT = 120.0  # seconds for a child to load the library (a virus scanner can make the first time slow)
STOP_GRACE = 2.0  # how long a child may take to end by itself, once asked or once it is done
KILL_LIMIT = 5.0  # and to be gone after it was killed
CREATE_NO_WINDOW = 0x08000000

# --------------------------------------------------------------------------------------------------
# What to do: the spec
# --------------------------------------------------------------------------------------------------

_ARGS = {
    'download': {'entries', 'target'},
    'browser_zip': {'entries'},
    'upload': {'pairs', 'message', 'create_pr'},
    'push': {'local_dir', 'dest', 'message', 'mirror', 'create_pr'},
    'sync_up': {'plan_file'},
    'copy_to': {'entries', 'dest_kind', 'dest_id', 'dest_folder', 'dest_revision'},
}
_ENTRY = ('path', 'is_dir', 'size', 'xet_hash', 'lfs', 'sha256', 'blob_id')


def make(op: str, kind: str, repo_id: str, revision: str | None, **args: Any) -> dict:
    """The spec of a transfer: ``{v, op, kind, repo_id, revision, args}``. Only what is named here goes in."""
    if set(args) != _ARGS[op]:
        raise TypeError(f'{op} takes {sorted(_ARGS[op])}, not {sorted(args)}')
    if 'entries' in args:  # (raw is no more than a mark: None is a folder the Hub does not have yet)
        args['entries'] = [{**{k: getattr(e, k) for k in _ENTRY}, 'raw': e.raw is not None} for e in args['entries']]
    # Never made a full path here: '' would become the app's own folder, and a Mirror push of that deletes repo files.
    if 'local_dir' in args and not Path(args['local_dir']).is_absolute():
        raise ValueError(f'Push needs the full path of a local folder, not "{args["local_dir"]}".')
    if 'pairs' in args:
        args['pairs'] = [[str(Path(src).absolute()), dest] for src, dest in args['pairs']]
    for name in {'target', 'local_dir', 'plan_file'} & set(args):  # the child runs in another folder
        args[name] = str(args[name] if name == 'local_dir' else Path(args[name]).absolute())
    return {'v': VERSION, 'op': op, 'kind': kind, 'repo_id': repo_id, 'revision': revision, 'args': args}


def _entries(a: dict) -> list[hub.Entry]:
    return [hub.Entry(**{**e, 'raw': True if e['raw'] else None}) for e in a['entries']]


def perform(spec: dict, job: Any, tmp: Path | None = None) -> Any:
    """Do it, in this process. ``job``: a Job, or the child's stand-in for one."""
    fs = hub.open_fs(spec['kind'], spec['repo_id'], spec['revision'])
    op, a = spec['op'], spec['args']
    folder = {'tmp': tmp} if tmp else {}
    if op == 'download':
        fs.download(_entries(a), Path(a['target']), job)
    elif op == 'browser_zip':
        return fs.download_to_temp(_entries(a), job, **folder)
    elif op == 'upload':
        fs.upload([(Path(src), dest) for src, dest in a['pairs']], a['message'], a['create_pr'])
    elif op == 'push':
        fs.upload_folder(Path(a['local_dir']), a['dest'], a['message'], a['mirror'], a['create_pr'])
    elif op == 'sync_up':
        fs.sync('', '', 'up', False, None, None, apply_file=a['plan_file'])
    elif op == 'copy_to':
        fs.copy_to(_entries(a), a['dest_kind'], a['dest_id'], a['dest_folder'], a['dest_revision'], job=job, **folder)
    else:
        raise ValueError(f'Unknown transfer "{op}".')
    return None


def writes_to(spec: dict) -> tuple[str, str] | None:
    """(kind, id) of the repo or bucket on the Hub that this transfer changes, None for a download."""
    if spec['op'] == 'copy_to':
        return spec['args']['dest_kind'], spec['args']['dest_id']
    return None if spec['op'] in ('download', 'browser_zip') else (spec['kind'], spec['repo_id'])


def cancelled_text(spec: dict, saving: bool, files_done: int) -> str:
    """What is true after a cancel. ``saving``: the child had begun something that the Hub may have finished."""
    if saving:
        kind = spec['args'].get('dest_kind', spec['kind'])
        return ('Cancelled. The Hub may already have saved part of it: check the '
                f'{"bucket" if kind == "bucket" else "repo"}.')
    if spec['op'] == 'download' and files_done:
        return 'Cancelled. Files already finished stay in the folder.'
    return 'Cancelled.'


# --------------------------------------------------------------------------------------------------
# Running it
# --------------------------------------------------------------------------------------------------

def run(spec: dict, job: Job | None) -> Any:
    """In a job's worker thread: do what ``spec`` says and wait for it. For a browser download the result is
    (path, filename), else None. Submit the job with ``stoppable``."""
    tmp = None  # made and removed here: a killed child cannot clear up after itself
    if spec['op'] == 'browser_zip':
        tmp = Path(tempfile.mkdtemp(prefix=hub.DOWNLOAD_PREFIX))
    elif spec['op'] == 'copy_to' and spec['kind'] == 'bucket' and spec['args']['dest_kind'] != 'bucket':
        tmp = Path(tempfile.mkdtemp(prefix=hub.TEMP_PREFIX))
    keep = False
    target = writes_to(spec)
    try:
        with repo_guard.writing(*target) if target else nullcontext():
            result = execute(spec, job, tmp)
        keep = spec['op'] == 'browser_zip'
        return result
    finally:
        if tmp and not keep:
            shutil.rmtree(tmp, ignore_errors=True)


def in_child(spec: dict, job: Job, tmp: Path | None = None) -> Any:
    from .jobs import JobCancelled

    folder = Path(spec['args']['target']) if spec['op'] == 'download' else None
    if folder:
        _enter(folder)
    clean = True
    child = None
    try:
        def go_on() -> None:
            with _lock:
                if _closing or job.cancelling:
                    raise JobCancelled(changed=False)
        go_on()
        token = hub.current_token()
        try:
            job.runs_as(token)  # raises when a Retry was allowed for another account: nothing was done yet
        finally:
            go_on()  # it may have asked the Hub for the account, which takes a while
        clean = False
        child = _Child(spec, job, tmp, token)
        with _lock:
            _children.add(child)
            if _closing:  # the app began to close while this one started
                child.cancel()
        result = child.wait()
        clean = True
        return result
    except BaseException as e:
        if clean:  # it never began
            e.clear_no = True
        raise
    finally:
        with _lock:
            _children.discard(child)
        if folder:
            _leave(folder, job.unfinished, None if clean else job.started or time.time())


execute: Callable[[dict, Any, Path | None], Any] = in_child  # tests put ``perform`` here


# ---------------------------------------------------------------- what a killed download leaves behind

_folders_lock = threading.Lock()
_folders: dict[str, int] = {}  # download folder -> how many transfers write into it now
_leftovers: dict[str, float] = {}  # download folder -> when the first transfer that was cut off there began


def _enter(folder: Path) -> None:
    with _folders_lock:
        _folders[str(folder)] = _folders.get(str(folder), 0) + 1


def _leave(folder: Path, unfinished: list[str], cut_off_since: float | None) -> None:
    """A download ended. When it was cut off or failed, remove its unfinished files. For a bucket the child said which
    they are (behind a link they are in another folder). The library's own (in .cache/huggingface) do not say whose they
    are: the last download in the folder removes them, and only those written since the cut-off one began, as another
    program could have some there."""
    if cut_off_since is not None:
        for path in unfinished:
            _unlink(path)
    with _folders_lock:  # held while files go: a new download into the folder waits
        key = str(folder)
        _folders[key] -= 1
        if cut_off_since is not None:
            _leftovers[key] = min(cut_off_since, _leftovers.get(key, cut_off_since))
        if _folders[key]:
            return
        del _folders[key]
        since = _leftovers.pop(key, None)
        if since is not None:
            _clear_library(folder, since)


def _clear_library(folder: Path, since: float, until: float = math.inf) -> None:
    notes = folder / '.cache' / 'huggingface' / 'download'
    for root, _dirs, files in os.walk(hub.long_path(notes, 0)):  # (it may hold longer paths than its own)
        for name in files:
            if name.endswith('.incomplete'):
                _unlink(os.path.join(root, name), since - 60, until)


def _unlink(path: str, since: float = 0.0, until: float = math.inf) -> bool:
    """Remove an unfinished file last written between the two times. False when that failed."""
    try:
        if since <= os.stat(path).st_mtime <= until:
            os.unlink(path)
    except FileNotFoundError:
        pass  # in its place already, or never begun
    except OSError as e:
        log.info('Unfinished file not removed: %s', e)
        return False
    return True


_app_started = time.time()


def clear_after_crash(job: Job) -> None:
    """Remove what a job of an earlier run left unfinished when the app was killed: a bucket download's files by the
    list it had made, the library's as ``_leave`` does. A folder that is not there now (a drive that is off) stays on
    the list, for the next start or the Retry. Reads the disk."""
    if job.status != 'interrupted':  # the others were cleared when they ended
        return
    left: dict[str, list[str]] = {}
    ending = hub.part_suffix(job.mark)
    for folder, names in job.parts.items():
        if not os.path.isdir(hub.long_path(folder)):
            left[folder] = names
        elif stay := [n for n in names if not _unlink(hub.long_path(os.path.join(folder, n + ending)))]:
            left[folder] = stay
    if left != job.parts:
        job.parts = left
        job.save(parts=left)
    redo = job.redo
    if redo and redo['op'] == 'download' and redo['kind'] != 'bucket' and job.started:
        folder = Path(redo['target'])
        with _folders_lock:
            if _folders.get(str(folder)):  # a download runs there: the last one to end clears it
                _leftovers[str(folder)] = min(job.started, _leftovers.get(str(folder), job.started))
            else:  # nothing newer than this run of the app: that would be another program's
                _clear_library(folder, job.started, _app_started)


# ---------------------------------------------------------------- the child process, seen from here

_lock = threading.Lock()
_children: set[_Child] = set()
_closing = False


def _is_secret(token: str | None) -> bool:
    """Whether to look for ``token`` in other texts. One typed wrong in Settings ("hf_", "x") is in half of them."""
    return token is not None and len(token) >= 16


def _environment(token: str | None) -> dict[str, str]:
    """This process's own, without any token: the child works with the one on its stdin or with none."""
    private = {'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_OIDC_RESOURCE', 'HF_OIDC_ID_TOKEN', 'VAST_API_KEY',
               'RULZ_TRAY_TOKEN'}
    env = {k: v for k, v in os.environ.items() if k.upper() not in private and not (_is_secret(token) and token in v)}
    return {**env, 'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'PYTHONIOENCODING': 'utf-8:backslashreplace'}


def _kill(proc: subprocess.Popen) -> None:
    """The child and everything it started: a venv's python.exe on Windows only starts the real one."""
    if IS_WINDOWS:
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=KILL_LIMIT,
                           creationflags=CREATE_NO_WINDOW)
    else:
        with suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)  # its own session, so its own group (see _Child)
    with suppress(OSError):
        proc.kill()


class _Child:
    """One transfer's process. ``wait`` belongs to the job's worker thread; ``cancel`` can be called by any."""

    def __init__(self, spec: dict, job: Job, tmp: Path | None, token: str | None) -> None:
        self.spec, self.job, self.token = spec, job, token
        self.inbox: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.last_words = ''
        self.proc = subprocess.Popen(
            [sys.executable, '-m', f'{__package__}.transfer_child'], cwd=Path(__file__).resolve().parents[1],
            env=_environment(token), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            # No console window, and Ctrl+C in the app's console is the app's to handle.
            creationflags=CREATE_NO_WINDOW if IS_WINDOWS else 0, start_new_session=not IS_WINDOWS)
        work = {'spec': spec, 'mark': job.mark, 'tmp': str(tmp) if tmp else None}
        lines = [json.dumps(x).encode() + b'\n' for x in ({'token': token}, work)]
        self.feeder = self._thread(self._feed, b''.join(lines))
        self._thread(self._read_events)
        self.logger = self._thread(self._read_log)
        job.cancel_fn = self.cancel
        if job.cancelling:  # pressed while the process started
            self.cancel()

    def _thread(self, target: Callable, *args: Any) -> threading.Thread:
        thread = threading.Thread(target=target, args=args, name=f'transfer-{self.job.id}', daemon=True)
        thread.start()
        return thread

    def cancel(self) -> None:
        self.inbox.put(('cancel', None))

    def _feed(self, data: bytes) -> None:  # a thread of its own: a long list waits until the child reads it
        rest = memoryview(data)
        with suppress(OSError, ValueError):
            while rest:
                rest = rest[self.proc.stdin.write(rest):]

    def _read_events(self) -> None:
        with suppress(OSError, ValueError):
            for line in io.BufferedReader(self.proc.stdout):
                try:
                    event = json.loads(line)
                    self.inbox.put((event['event'], event))
                except (ValueError, TypeError, KeyError):  # something a library printed
                    self._say(line.decode('utf-8', 'replace'))
        self.inbox.put(('eof', None))

    def _read_log(self) -> None:
        with suppress(OSError, ValueError):
            for line in io.BufferedReader(self.proc.stderr):
                self._say(line.decode('utf-8', 'replace'))

    def _say(self, line: str) -> None:
        text = self._safe(re.split(r'\r', line.rstrip())[-1])  # (a console progress bar redraws its line)
        if text.strip():
            self.last_words = text.strip()
            log.info('Transfer %s: %s', self.job.id, text)

    def _safe(self, text: str) -> str:
        return alerts.without_tokens(text.replace(self.token, 'hf_...') if _is_secret(self.token) else text)

    def wait(self) -> Any:
        from .jobs import JobCancelled

        ready = asked = killed = saving = late = whole = False
        final = None
        deadline: float | None = time.monotonic() + START_LIMIT
        while True:
            try:
                left = None if deadline is None else max(0.0, deadline - time.monotonic())
                kind, event = self.inbox.get(timeout=left)
            except queue.Empty:
                if killed:
                    log.warning('Transfer %s: its process did not end', self.job.id)
                    break
                late = not asked and final is None
                kind = 'kill'
            if kind == 'cancel' and not asked and final is None:
                asked = True
                deadline = time.monotonic() + STOP_GRACE
                if ready:
                    with suppress(OSError, ValueError):
                        self.proc.stdin.write(b'cancel\n')
                else:  # nothing was done yet
                    kind = 'kill'
            if kind == 'kill':
                killed = True
                _kill(self.proc)
                deadline = time.monotonic() + KILL_LIMIT
            elif kind == 'ready':
                ready = True
                if not asked:
                    deadline = None
            elif kind == 'state':
                self._apply(event)
            elif kind == 'writing':
                self.job.writing(event['paths'])
            elif kind == 'parts':
                self.job.will_write(event['parts'])
            elif kind == 'saving':
                saving = event['saving']
            elif kind in ('done', 'error'):
                final = event
                deadline = time.monotonic() + STOP_GRACE
            elif kind == 'eof':
                whole = True
                break
        self._end(killed)
        if final and final['event'] == 'done':
            result = final['result']
            return (Path(result[0]), result[1]) if result else None
        if asked:
            error = JobCancelled(cancelled_text(self.spec, saving, self.job.files_done),
                                 changed=bool(saving or self.job.files_done))
        elif final:
            error = hub.FriendlyError(self._safe(final['text']))
        elif late:
            error = hub.FriendlyError('The transfer did not start in time. Try again.')
        else:
            words = f' Its last message: {self.last_words[:300]}' if self.last_words else ''
            error = hub.FriendlyError(f'The transfer ended unexpectedly (code {self.proc.returncode}).{words}')
        # It says "saving" before it asks the Hub to save something, so nothing was asked for when all it said was read
        # and that was not in it. Else only its own word counts.
        error.clear_no = whole and not saving or bool(final and final.get('clear_no') is True)
        raise error

    def _end(self, killed: bool) -> None:
        """Its files are free only when the process is gone."""
        try:
            self.proc.wait(STOP_GRACE)
        except subprocess.TimeoutExpired:
            if not killed:
                _kill(self.proc)
            with suppress(subprocess.TimeoutExpired):
                self.proc.wait(KILL_LIMIT)
        self.logger.join(1)
        self.feeder.join(1)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            with suppress(OSError, ValueError):
                pipe.close()

    def _apply(self, state: dict) -> None:
        self.job.written_bytes, self.job.files_done = state['written_bytes'], state['files_done']
        self.job.set(state['progress'], state['message'], state['detail'])


def stop_all(limit: float) -> None:
    """At app shutdown (see ``JobManager.close``): no transfer starts any more, and those running end. Blocks."""
    global _closing
    with _lock:
        _closing = True
        running = list(_children)
    for child in running:
        child.cancel()
    end = time.monotonic() + limit
    while time.monotonic() < end:
        with _lock:
            if not _children:
                return
        time.sleep(0.05)
    with _lock:
        running = list(_children)
    for child in running:  # no time left for taskkill; what stays ends with the pipe to its stdin
        with suppress(OSError):
            child.proc.kill()
