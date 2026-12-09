"""Runs inside WSL (python3, standard library only, Python 3.8+): scans folders, hashes files and runs the app's
file actions (rename, move, verified copy, holding folder) there.

    python3 wsl_agent.py ping
    python3 wsl_agent.py scan [kind=]<root>...        kind is comfyui, trainer, llm, hf_cache or custom
    python3 wsl_agent.py hash <path>
    python3 wsl_agent.py find-comfyui
    python3 wsl_agent.py find-hf-cache
    python3 wsl_agent.py fileop '<json>'

One JSON object per line on stdout, flushed after each. scan, hash and the find commands only read. fileop changes
files, always through fsops.py (the same code the app runs on Windows): {"op": ..., ...} as one argument, answered by
progress lines (copies only), then one {"type": "result", ...} or {"type": "error", "message", "code"}. Errors about a
file or folder are lines; the exit code is 0 unless the command itself is malformed.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import threading

sys.dont_write_bytecode = True  # nothing is written next to the code (it may sit in the Windows install folder)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fsops  # noqa: E402
import headers  # noqa: E402

KINDS = ('comfyui', 'trainer', 'llm', 'hf_cache', 'custom')
CHUNK = 8 * 1024 * 1024
PROGRESS_EVERY = 0.5


_EMIT_LOCK = threading.Lock()


def emit(obj) -> None:
    with _EMIT_LOCK:
        sys.stdout.write(json.dumps(obj) + '\n')
        sys.stdout.flush()


class Heartbeat:
    """Prints a progress line every PROGRESS_EVERY seconds from its own thread, so a long read still shows signs of
    life to the app, and a closed pipe (the app killed us) is noticed within that time: then the process exits."""

    def __init__(self, make_line) -> None:
        self._make_line = make_line
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='heartbeat', daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(2)

    def _run(self) -> None:
        while not self._stop.wait(PROGRESS_EVERY):
            try:
                emit(self._make_line())
            except (OSError, ValueError):  # BrokenPipeError is an OSError: nobody is listening any more
                os._exit(0)


def cmd_ping(_args) -> int:
    emit({'ok': True, 'python': '%d.%d.%d' % sys.version_info[:3], 'home': os.path.expanduser('~')})
    return 0


def _split_root(arg: str):
    kind, sep, rest = arg.partition('=')
    if sep and kind in KINDS:
        return kind, rest
    return 'custom', arg


def cmd_scan(args) -> int:
    if not args:
        sys.stderr.write('scan needs at least one folder\n')
        return 2
    state = {'count': 0}
    with Heartbeat(lambda: {'type': 'progress', 'files': state['count']}):
        for arg in args:
            kind, root = _split_root(arg)
            if not os.path.isdir(root):
                emit({'type': 'error', 'path': root, 'message': 'folder not found'})
                continue
            for item in headers.iter_model_files(
                    root, kind, on_error=lambda p, m: emit({'type': 'error', 'path': p, 'message': m})):
                if item['error']:  # a broken link: there is nothing to read
                    header, error = None, item['error']
                else:
                    header, error = headers.inspect_file(item['path'], item['fmt'], item['size'])
                emit({'type': 'file', 'root': root, 'path': item['path'], 'size': item['size'],
                      'mtime': item['mtime'], 'is_link': item['is_link'], 'real_path': item['real_path'],
                      'format': item['fmt'], 'header': header, 'error': error})
                state['count'] += 1
    emit({'type': 'done', 'count': state['count']})
    return 0


def cmd_hash(args) -> int:
    if len(args) != 1:
        sys.stderr.write('hash needs exactly one path\n')
        return 2
    path = args[0]
    try:
        st = os.stat(path)
        total = st.st_size
        h = hashlib.sha256()
        state = {'done': 0}
        with Heartbeat(lambda: {'type': 'progress', 'done': state['done'], 'total': total}):
            with open(path, 'rb') as f:
                while True:
                    block = f.read(CHUNK)
                    if not block:
                        break
                    h.update(block)
                    state['done'] += len(block)
        st2 = os.stat(path)
        if st2.st_size != st.st_size or st2.st_mtime != st.st_mtime:
            emit({'type': 'error', 'path': path, 'message': 'the file changed while it was hashed'})
            return 0
        emit({'type': 'hash', 'sha256': h.hexdigest(), 'size': st.st_size, 'mtime': st.st_mtime})
    except OSError as e:
        emit({'type': 'error', 'path': path, 'message': str(e)})
    return 0


def cmd_find_comfyui(_args) -> int:
    seen = set()
    candidates = [os.path.expanduser('~/ComfyUI')] + sorted(glob.glob('/home/*/ComfyUI'))
    for c in candidates:
        if os.path.isdir(os.path.join(c, 'models')):
            real = os.path.realpath(c)
            if real not in seen:
                seen.add(real)
                emit({'type': 'comfyui', 'path': c})
    return 0


def cmd_find_hf_cache(_args) -> int:
    seen = set()
    candidates = []
    for var in ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE'):
        if os.environ.get(var):
            candidates.append(os.environ[var])
    if os.environ.get('HF_HOME'):
        candidates.append(os.path.join(os.environ['HF_HOME'], 'hub'))
    candidates.append(os.path.expanduser('~/.cache/huggingface/hub'))
    for c in candidates:
        if os.path.isdir(c):
            real = os.path.realpath(c)
            if real not in seen:
                seen.add(real)
                emit({'type': 'hf_cache', 'path': c})
    return 0


def cmd_fileop(args) -> int:
    """One file operation (fsops.run_op) given as one JSON argument.

    Every operation prints a heartbeat (a progress line each 0.5 s), so the app can tell a slow step from a dead
    helper. A closed pipe never ends the process half way (no os._exit here): it only sets the cancel event, which a
    copy obeys before its commit (and cleans up its own partials); every other operation runs to its end. With
    "cancel_on_eof": true the app keeps stdin open and closes it to cancel a copy cleanly. Lines
    {"type": "partial-created" | "partial-removed" | "dir-created" | "dir-removed", "path"} report what a copy made
    and took away, so the app cleans up only what this run made."""
    if len(args) != 1:
        sys.stderr.write('fileop needs exactly one JSON argument\n')
        return 2
    try:
        req = json.loads(args[0])
    except ValueError:
        sys.stderr.write('fileop: the argument is not JSON\n')
        return 2
    if not isinstance(req, dict):
        sys.stderr.write('fileop: the argument is not a JSON object\n')
        return 2
    req['side'] = 'wsl'
    cancel = threading.Event()
    alive = {'out': True}

    def safe_emit(obj) -> None:
        if not alive['out']:
            return
        try:
            emit(obj)
        except (OSError, ValueError):  # nobody is listening any more: stop what can be stopped, finish the rest
            alive['out'] = False
            cancel.set()

    if req.get('cancel_on_eof'):
        def watch_stdin() -> None:
            try:
                while sys.stdin.buffer.read(4096):
                    pass
            except (OSError, ValueError):
                pass
            cancel.set()

        threading.Thread(target=watch_stdin, name='stdin-cancel', daemon=True).start()

    state = {'done': 0, 'total': 0, 'phase': str(req.get('op') or '')}
    if req.get('op') == 'copy' and not req.get('dry_run'):
        try:
            plan = fsops.run_op(dict(req, dry_run=True))
            sizes = sum(int(f.get('size') or 0) for f in plan['files'])
            side_sizes = sum(int(f.get('size') or 0) for f in plan['files'] if not f.get('model'))
            state['total'] = 2 * sizes + side_sizes
        except Exception:  # only for the progress total: the real run reports any problem properly
            pass

    def progress(n, phase) -> None:
        state['done'] += n
        state['phase'] = phase

    def notify(kind, path, ident=None) -> None:
        line = {'type': kind, 'path': path}
        if ident:  # (st_dev, st_ino, gen) of a partial this run created: cleanup removes only that very file
            line.update(dev=ident[0], ino=ident[1])
            gen = ident[2] if len(ident) > 2 else None
            if isinstance(gen, int) and not isinstance(gen, bool):  # None: the file system keeps no generation
                line['gen'] = gen
        safe_emit(line)

    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(PROGRESS_EVERY):
            safe_emit({'type': 'progress', 'done': state['done'], 'total': state['total'], 'phase': state['phase']})

    beater = threading.Thread(target=beat, name='heartbeat', daemon=True)
    beater.start()
    try:
        result = fsops.run_op(req, progress=progress, cancel=cancel, notify=notify)
        out = dict(result, type='result')
    except fsops.OpError as e:
        out = {'type': 'error', 'path': '', 'message': e.message, 'code': e.code}
    except OSError as e:
        out = {'type': 'error', 'path': getattr(e, 'filename', '') or '', 'message': str(e), 'code': 'os'}
    except (TypeError, ValueError, AttributeError) as e:
        out = {'type': 'error', 'path': '', 'message': 'bad request: %s' % e, 'code': 'invalid'}
    finally:
        stop.set()
        beater.join(2)
    safe_emit(out)
    if req.get('cancel_on_eof'):
        # all work is done and the last line is flushed: leave without waiting for the stdin reader thread, which
        # is blocked in a read (an interpreter shutdown under it crashes on Windows)
        try:
            sys.stdout.flush()
        except (OSError, ValueError):
            pass
        os._exit(0)
    return 0


COMMANDS = {'ping': cmd_ping, 'scan': cmd_scan, 'hash': cmd_hash, 'find-comfyui': cmd_find_comfyui,
            'find-hf-cache': cmd_find_hf_cache, 'fileop': cmd_fileop}


def main(argv) -> int:
    if not argv or argv[0] not in COMMANDS:
        sys.stderr.write('usage: wsl_agent.py %s\n' % ' | '.join(COMMANDS))
        return 2
    try:
        return COMMANDS[argv[0]](argv[1:])
    except (BrokenPipeError, KeyboardInterrupt):
        return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
