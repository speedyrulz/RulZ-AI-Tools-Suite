"""Runs inside WSL (python3, standard library only, Python 3.8+): scans folders, hashes files and runs the app's
file actions (rename, move, verified copy, holding folder) there.

    python3 wsl_agent.py ping
    python3 wsl_agent.py scan [kind=]<root>...        kind is comfyui, trainer, llm, hf_cache or custom
    python3 wsl_agent.py scan-list [kind=]<root>...   the same walk and lines, without reading any header
    python3 wsl_agent.py scan-headers                 stdin: one JSON line per file {"root": ..., "path": ...}
    python3 wsl_agent.py hash [--nocache] <path>
    python3 wsl_agent.py stat <path>
    python3 wsl_agent.py find-comfyui
    python3 wsl_agent.py find-hf-cache
    python3 wsl_agent.py workflows <folder>...        stdin: one JSON line per file already known {"path", "size", "mtime"}
    python3 wsl_agent.py fileop '<json>'
    python3 wsl_agent.py fileop -                     stdin: the JSON (hold-plan only: a list of hold dry runs)

One JSON object per line on stdout, flushed after each. scan, hash and the find commands only read. fileop changes
files, always through fsops.py (the same code the app runs on Windows): {"op": ..., ...} as one argument, answered by
progress lines (copies only), then one {"type": "result", ...} or {"type": "error", "message", "code"}. Errors about a
file or folder are lines; the exit code is 0 unless the command itself is malformed.

A rescan is two passes: scan-list lists every file (size, mtime, link, format; no header), the app keeps the rows whose
size and mtime did not change, and scan-headers reads the headers of the others only. scan-headers reads ALL of its
standard input (paths are never on the command line: its length is limited on Windows) before it prints anything, and
looks at each file fresh: the lines carry that moment's size, mtime and header, and a file that is gone prints nothing.
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import importlib
import json
import os
import stat
import sys
import threading

sys.dont_write_bytecode = True  # nothing is written next to the code (it may sit in the Windows install folder)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blocks  # noqa: E402


def __getattr__(name):
    """fsops and headers are imported by the commands that use them: a process is started for every file that is
    hashed, and without saved bytecode (above) it would compile both each time. As attributes they are found here."""
    if name in ('fsops', 'headers'):
        return importlib.import_module(name)
    raise AttributeError(name)


KINDS = ('comfyui', 'trainer', 'llm', 'hf_cache', 'custom')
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


def _file_line(root: str, item: dict, with_header: bool) -> dict:
    line = {'type': 'file', 'root': root, 'path': item['path'], 'size': item['size'], 'mtime': item['mtime'],
            'is_link': item['is_link'], 'real_path': item['real_path'], 'format': item['fmt'],
            'error': item['error']}
    if with_header:
        if item['error']:  # a broken link: there is nothing to read
            line['header'] = None
        else:
            import headers
            line['header'], line['error'] = headers.inspect_file(item['path'], item['fmt'], item['size'])
    return line


def _walk(args, with_header: bool) -> int:
    if not args:
        sys.stderr.write('scan needs at least one folder\n')
        return 2
    import headers
    state = {'count': 0}
    with Heartbeat(lambda: {'type': 'progress', 'files': state['count']}):
        for arg in args:
            kind, root = _split_root(arg)
            if not os.path.isdir(root):
                emit({'type': 'error', 'path': root, 'message': 'folder not found'})
                continue
            for item in headers.iter_model_files(
                    root, kind, on_error=lambda p, m: emit({'type': 'error', 'path': p, 'message': m})):
                emit(_file_line(root, item, with_header))
                state['count'] += 1
    emit({'type': 'done', 'count': state['count']})
    return 0


def cmd_scan(args) -> int:
    return _walk(args, True)


def cmd_scan_list(args) -> int:
    """The walk of `scan` without the header reads: the same files in the same order, each line with what is known
    from the directory alone (no "header" key; "error" is only the broken-link message)."""
    return _walk(args, False)


def _fresh_item(path: str, on_error, real_dir=None):
    """What iter_model_files would have yielded for this path right now, or None when it would not list it (gone, not
    a model format, a small .bin/.pt): the walker's own per-file rules (headers.model_file_item); a file that is gone
    is silent, as a scan now would not list it."""
    import headers
    return headers.model_file_item(path, on_error, missing_ok=True, real_dir=real_dir)


def _through_folder_link(root: str, path: str) -> bool:
    """A folder between root and the file is a link now (or the file is not under root): the walker (os.walk,
    followlinks=False) would not reach the file, so scan-headers does not list it either. No root: no check."""
    if not root:
        return False
    root = os.path.normpath(root)
    d = os.path.dirname(os.path.normpath(path))
    while len(d) > len(root):
        if os.path.islink(d):
            return True
        d = os.path.dirname(d)
    return d != root


def cmd_scan_headers(args) -> int:
    """Reads the headers of the files given on standard input, one JSON object {"root", "path"} per line (a JSON
    string is a path with no root; one per line because file names can contain newlines). Everything is read from
    standard input before the first line is printed, so a long list can never block against a full output pipe."""
    if args:
        sys.stderr.write('scan-headers takes its paths on standard input\n')
        return 2
    import headers
    state = {'count': 0}
    with Heartbeat(lambda: {'type': 'progress', 'files': state['count']}):
        raw = sys.stdin.buffer.read()
        wanted = []
        for text in raw.decode('utf-8', errors='replace').split('\n'):
            text = text.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                emit({'type': 'error', 'path': '', 'message': 'scan-headers: a line is not JSON'})
                continue
            if isinstance(obj, str):
                obj = {'path': obj}
            if not isinstance(obj, dict) or not isinstance(obj.get('path'), str):
                emit({'type': 'error', 'path': '', 'message': 'scan-headers: a line has no path'})
                continue
            wanted.append((str(obj.get('root') or ''), obj['path']))
        on_error = lambda p, m: emit({'type': 'error', 'path': p, 'message': m})  # noqa: E731
        real_dirs = {}  # folder -> its realpath, resolved once per folder
        linked = {}  # (root, folder) -> is a folder link in between, looked at once per folder
        for root, path in wanted:
            where = (root, os.path.dirname(os.path.normpath(path)))
            if where not in linked:
                linked[where] = _through_folder_link(root, path)
            if linked[where]:
                continue
            folder = os.path.dirname(path)
            if folder not in real_dirs:
                real_dirs[folder] = headers._real_dir(folder or '.')
            item = _fresh_item(path, on_error, real_dirs[folder])
            if item is None:
                continue
            emit(_file_line(root, item, True))
            state['count'] += 1
    emit({'type': 'done', 'count': state['count']})
    return 0


def cmd_hash(args) -> int:
    # --nocache (the disk health re-check): ask the kernel to drop the file's cached pages before reading, so the bytes
    # come from the disk (best effort). Without the flag nothing differs from before.
    nocache = bool(args) and args[0] == '--nocache'
    if nocache:
        args = args[1:]
    if len(args) != 1:
        sys.stderr.write('hash needs exactly one path\n')
        return 2
    path = args[0]
    changed = {'type': 'error', 'path': path, 'message': 'the file changed while it was hashed'}
    try:
        h = hashlib.sha256()
        state = {'done': 0}
        # The checks use the OPENED file (fstat of the handle) and then confirm that the path still names that very
        # file (same device and inode): a rename over the path during the read leaves the old bytes under a new name.
        # O_NONBLOCK: opening a FIFO named like a model file must not wait for a writer (no effect on a regular file).
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0))
        try:
            st = os.fstat(fd)
            regular = stat.S_ISREG(st.st_mode)
            if regular:
                f = open(fd, 'rb')  # takes over the descriptor: it is closed with the file
        except BaseException:
            os.close(fd)
            raise
        if not regular:
            os.close(fd)  # closed once, before the emit (a broken pipe there must not close it again)
            emit({'type': 'error', 'path': path, 'message': 'not a regular file'})
            return 0
        with f:
            if not os.path.samestat(st, os.stat(path)):  # replaced between the open and now
                emit(changed)
                return 0
            if nocache:
                import fsops
                fsops._drop_cache(fd)
            total = st.st_size
            with Heartbeat(lambda: {'type': 'progress', 'done': state['done'], 'total': total}):
                with contextlib.closing(blocks.read_blocks(f, total)) as data:
                    for block in data:
                        h.update(block)
                        state['done'] += len(block)
            st2 = os.fstat(fd)
            if st2.st_size != st.st_size or st2.st_mtime != st.st_mtime:
                emit(changed)
                return 0
            st3 = os.stat(path)
            if not os.path.samestat(st, st3) or st3.st_size != st.st_size or st3.st_mtime != st.st_mtime:
                emit(changed)
                return 0
        emit({'type': 'hash', 'sha256': h.hexdigest(), 'size': st.st_size, 'mtime': st.st_mtime})
    except OSError as e:
        emit({'type': 'error', 'path': path, 'message': str(e)})
    return 0


def cmd_stat(args) -> int:
    """One line with the size and mtime of one path ({"type": "stat", "size", "mtime"}), or an error line."""
    if len(args) != 1:
        sys.stderr.write('stat needs exactly one path\n')
        return 2
    try:
        st = os.stat(args[0])
    except OSError as e:
        emit({'type': 'error', 'path': args[0], 'message': str(e)})
        return 0
    if not stat.S_ISREG(st.st_mode):
        emit({'type': 'error', 'path': args[0], 'message': 'not a regular file'})
        return 0
    emit({'type': 'stat', 'size': st.st_size, 'mtime': st.st_mtime})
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


def cmd_workflows(args) -> int:
    """Walks ComfyUI workflow folders (*.json, links not followed) and reads what the changed files name. Read only.
    Standard input: one JSON line {"path", "size", "mtime"} per file the app already has; such a file whose size and
    mtime are unchanged is answered with {"type": "same", "path"} and not parsed again. Output: {"type": "workflow",
    "folder", "path", "size", "mtime", "kind", "refs", "error"} per parsed file, error lines, and {"type": "done",
    "count"} at the end. Everything on standard input is read before anything is printed."""
    if not args:
        sys.stderr.write('workflows needs at least one folder\n')
        return 2
    import workflows  # here, not at the top: the other commands run without workflows.py next to the agent
    known = {}
    raw = b''
    try:
        if not sys.stdin.isatty():
            raw = sys.stdin.buffer.read()
    except (OSError, ValueError, AttributeError):
        raw = b''
    for text in raw.decode('utf-8', errors='replace').split('\n'):
        text = text.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get('path'), str):
            known[obj['path']] = (obj.get('size'), obj.get('mtime'))
    state = {'count': 0}
    on_error = lambda p, m: emit({'type': 'error', 'path': p, 'message': m})  # noqa: E731
    with Heartbeat(lambda: {'type': 'progress', 'files': state['count']}):
        for folder in args:
            if not os.path.isdir(folder):
                emit({'type': 'error', 'path': folder, 'message': 'folder not found'})
                continue

            def on_row(row, folder=folder) -> None:
                emit({'type': 'workflow', 'folder': folder, 'path': row['path'], 'size': row['size'],
                      'mtime': row['mtime'], 'kind': row['kind'], 'refs': row['refs'], 'error': row['error']})
                state['count'] += 1

            def on_same(path, size, mtime) -> None:
                emit({'type': 'same', 'path': path})
                state['count'] += 1

            workflows.scan_folder(folder, known, on_row, on_same, on_error)
    emit({'type': 'done', 'count': state['count']})
    return 0


def cmd_fileop(args) -> int:
    """One file operation (fsops.run_op) given as one JSON argument.

    Every operation prints a heartbeat (a progress line each 0.5 s), so the app can tell a slow step from a dead
    helper. A closed pipe never ends the process half way (no os._exit here): it only sets the cancel event, which a
    copy obeys before its commit (and cleans up its own partials); every other operation runs to its end. With
    "cancel_on_eof": true the app keeps stdin open and closes it to cancel a copy cleanly. Lines
    {"type": "partial-created" | "partial-removed" | "dir-created" | "dir-removed", "path"} report what a copy made
    and took away, so the app cleans up only what this run made.

    The argument "-" (0.9.0): the JSON object is read from standard input instead (all of it, UTF-8), for a request
    too long for wsl.exe's command line (the batch's hold-plan). Only for an operation that never changes a file:
    hold-plan; and never with "cancel_on_eof", which needs the standard input for itself."""
    import fsops
    if len(args) != 1:
        sys.stderr.write('fileop needs exactly one JSON argument\n')
        return 2
    from_stdin = args[0] == '-'
    try:
        raw = sys.stdin.buffer.read().decode('utf-8') if from_stdin else args[0]
        req = json.loads(raw)
    except (ValueError, OSError):
        sys.stderr.write('fileop: the argument is not JSON\n')
        return 2
    if not isinstance(req, dict):
        sys.stderr.write('fileop: the argument is not a JSON object\n')
        return 2
    if from_stdin and (req.get('op') != 'hold-plan' or req.get('cancel_on_eof')):
        sys.stderr.write('fileop: only hold-plan is read from standard input\n')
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

    def progress(n, phase) -> None:
        state['done'] += n
        state['phase'] = phase

    def notify(kind, path, ident=None) -> None:
        line = {'type': kind, 'path': path}
        if ident:  # (st_dev, st_ino, gen) of a partial this run created: cleanup removes only that very file
            gen = ident[2] if len(ident) > 2 else None
            is_int = isinstance(gen, int) and not isinstance(gen, bool)
            if gen is None or is_int:  # anything else: no identity at all (the partial is never removed by it)
                line.update(dev=ident[0], ino=ident[1])
                if is_int:  # None: the file system keeps no generation
                    line['gen'] = gen
        safe_emit(line)

    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(PROGRESS_EVERY):
            safe_emit({'type': 'progress', 'done': state['done'], 'total': state['total'], 'phase': state['phase']})

    beater = threading.Thread(target=beat, name='heartbeat', daemon=True)
    beater.start()  # before the dry-run below: a plan over a big tree can take a while
    try:
        if req.get('op') == 'copy' and not req.get('dry_run'):
            try:
                plan = fsops.run_op(dict(req, dry_run=True))
                sizes = sum(int(f.get('size') or 0) for f in plan['files'])
                side_sizes = sum(int(f.get('size') or 0) for f in plan['files'] if not f.get('model'))
                state['total'] = 2 * sizes + side_sizes
            except Exception:  # only for the progress total: the real run reports any problem properly
                pass
        elif req.get('op') == 'repair-stage' and not req.get('dry_run'):  # read, copy, read back (0.17.0)
            size = (req.get('ident') or {}).get('size') if isinstance(req.get('ident'), dict) else None
            state['total'] = 3 * size if isinstance(size, int) else 0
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


COMMANDS = {'ping': cmd_ping, 'scan': cmd_scan, 'scan-list': cmd_scan_list, 'scan-headers': cmd_scan_headers,
            'hash': cmd_hash, 'stat': cmd_stat, 'find-comfyui': cmd_find_comfyui, 'find-hf-cache': cmd_find_hf_cache,
            'workflows': cmd_workflows, 'fileop': cmd_fileop}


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
