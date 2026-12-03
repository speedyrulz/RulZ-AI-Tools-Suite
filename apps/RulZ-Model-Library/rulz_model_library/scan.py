"""Walking the roots: Windows folders directly, WSL folders through wsl_agent.py. Read only."""
from __future__ import annotations

import logging
import ntpath
import os
import posixpath
import re
import threading
from typing import Callable

from . import headers, wsl
from .config import Root
from .index import same_stat

log = logging.getLogger(__name__)

HEX64 = re.compile(r'^[0-9a-f]{64}$')
MAX_ERRORS = 50
WSL_IDLE_TIMEOUT = 120.0  # the agent prints a heartbeat every 0.5 s: silence this long means it is gone
WSL_STALL_TIMEOUT = 600.0  # the heartbeat carries the files done so far; one header read never takes minutes


def hf_info(root: Root, rel: str, real_path: str) -> dict | None:
    """For a snapshots/ entry of a Hugging Face cache: the repo, the file inside it and the expected SHA-256 (the
    blob's name, when the entry links to blobs/<sha256>)."""
    if root.kind != 'hf_cache':
        return None
    parts = rel.split('/')
    if len(parts) < 4 or parts[1] != 'snapshots':
        return None
    segs = parts[0].split('--')
    if len(segs) < 2 or segs[0] not in ('models', 'datasets', 'spaces'):
        return None
    repo = segs[1] if len(segs) == 2 else segs[1] + '/' + '--'.join(segs[2:])
    if segs[0] != 'models':
        repo = segs[0] + '/' + repo
    expected = None
    real = real_path.replace('\\', '/')
    base = posixpath.basename(real).lower()
    if posixpath.basename(posixpath.dirname(real)) == 'blobs' and HEX64.match(base):
        expected = base
    return {'repo': repo, 'file': '/'.join(parts[3:]), 'expected_sha256': expected}


def build_record(root: Root, path: str, size: int, mtime: float, fmt: str, is_link: bool, real_path: str,
                 header: dict | None, error: str) -> dict:
    if root.side == 'wsl':
        rel = posixpath.relpath(path, root.path)
        name, folder = posixpath.basename(path), posixpath.dirname(path)
    else:
        rel = os.path.relpath(path, root.path).replace('\\', '/')
        name, folder = ntpath.basename(path), ntpath.dirname(path)
    kind, base = headers.classify(rel, fmt, header)
    meta = (header or {}).get('metadata') or {}
    return {
        'key': '%s:%s' % (root.side, path), 'side': root.side, 'path': path, 'name': name, 'folder': folder,
        'root_id': root.id, 'root_label': root.label, 'rel': rel, 'size': size, 'mtime': mtime,
        'format': fmt, 'kind': kind, 'base_model': base, 'meta': meta,
        'tensors': (header or {}).get('tensor_count') if header else None,
        'header_ok': not error, 'error': error or '', 'is_link': bool(is_link), 'real_path': real_path or path,
        'sig': (header or {}).get('sig') if header else None,
        'hf': hf_info(root, rel, real_path or path),
    }


def scan_root(root: Root, distro: str, emit: Callable[[dict], None], errors: list[str],
              cancel: threading.Event | None = None, known: Callable[[str], dict | None] | None = None) -> bool:
    """List one root, calling emit(record) per file. Returns True only when the whole root was seen (no error, not
    cancelled): then the caller may drop the rows this scan did not see."""
    problems = []

    def note(path: str, message: str) -> None:
        problems.append(message)
        if len(errors) < MAX_ERRORS:
            errors.append('%s: %s' % (path, message))

    if root.side == 'wsl':
        ok = _scan_wsl(root, distro, emit, note, cancel)
        return ok and not problems
    if not os.path.isdir(root.path):
        note(root.path, 'folder not found')
        return False
    for item in headers.iter_model_files(root.path, root.kind, on_error=note):
        if cancel is not None and cancel.is_set():
            return False
        key = 'win:' + item['path']
        header, error = None, item['error']
        old = known(key) if known else None
        if old and not error and old.get('header_ok') and same_stat(item['size'], item['mtime'], old.get('size'),
                                                                    old.get('mtime')):
            rec = build_record(root, item['path'], item['size'], item['mtime'], item['fmt'], item['is_link'],
                               item['real_path'], None, '')
            rec.update(kind=old['kind'], base_model=old['base_model'], meta=old['meta'], tensors=old['tensors'],
                       sig=old.get('sig'))
            emit(rec)
            continue
        if not error:  # a broken link has nothing to read
            header, error = headers.inspect_file(item['path'], item['fmt'], item['size'])
        emit(build_record(root, item['path'], item['size'], item['mtime'], item['fmt'], item['is_link'],
                          item['real_path'], header, error))
    return not problems


def _scan_wsl(root: Root, distro: str, emit, note, cancel) -> bool:
    if not distro:
        note(root.path, 'WSL is not available')
        return False
    state = {'done': False}

    def on_line(line: dict) -> None:
        t = line.get('type')
        if t == 'file':
            emit(build_record(root, line['path'], int(line.get('size') or 0), float(line.get('mtime') or 0),
                              line.get('format') or '', bool(line.get('is_link')),
                              line.get('real_path') or line['path'], line.get('header'), line.get('error') or ''))
        elif t == 'error':
            note(line.get('path') or root.path, line.get('message') or 'error')
        elif t == 'done':
            state['done'] = True

    rc = wsl.run_agent(distro, ['scan', '%s=%s' % (root.kind, root.path)], on_line, cancel,
                        idle_timeout=WSL_IDLE_TIMEOUT, stall_timeout=WSL_STALL_TIMEOUT)
    if cancel is not None and cancel.is_set():
        return False
    if rc != 0 or not state['done']:
        note(root.path, 'the WSL scan did not finish (exit code %s)' % rc)
        return False
    return True
