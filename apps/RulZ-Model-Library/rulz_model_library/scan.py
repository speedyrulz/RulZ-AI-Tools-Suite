"""Walking the roots: Windows folders directly, WSL folders through wsl_agent.py. Read only."""
from __future__ import annotations

import json
import logging
import ntpath
import os
import posixpath
import re
import threading
from typing import Callable

from . import fsops, headers, wsl
from .config import Root
from .index import same_stat

log = logging.getLogger(__name__)

HEX64 = re.compile(r'^[0-9a-f]{64}$')
MAX_ERRORS = 50
WSL_IDLE_TIMEOUT = 120.0  # the agent prints a heartbeat every 0.5 s: silence this long means it is gone
RULED_FORMATS = ('safetensors', 'sft', 'gguf')  # headers.compact() gives their metadata rz_v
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


def _storable(text: str) -> str:
    """Text the index can store: a lone surrogate (a broken escape in a header) becomes '?'."""
    return text.encode('utf-8', 'replace').decode('utf-8')


def _tensor_count(header: dict | None) -> int | None:
    """The header's tensor count; None when there is none or it does not fit the index (a damaged file)."""
    n = (header or {}).get('tensor_count')
    return n if isinstance(n, int) and 0 <= n < 2 ** 63 else None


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
        'format': fmt, 'kind': kind, 'base_model': _storable(base or ''), 'meta': meta,
        'tensors': _tensor_count(header),
        'header_ok': not error, 'error': _storable(error or ''), 'is_link': bool(is_link), 'real_path': real_path or path,
        'sig': (header or {}).get('sig') if header else None,
        'hf': hf_info(root, rel, real_path or path),
    }


def _unchanged(old: dict | None, item_error: str, size, mtime) -> bool:
    """The rule to skip a header read (Windows and WSL alike): the index has a row, its header was read fine, the
    file lists without an error and its size and mtime are the row's. 0.18.0: and a safetensors or GGUF row was read
    with the present layer rules (rz_v), so each of those headers is read once more after an update."""
    return bool(old and not item_error and _same_file(old, size, mtime)
                and (old.get('format') not in RULED_FORMATS
                     or (old.get('meta') or {}).get('rz_v') == headers.FAMILY_RULES))


def _same_file(old: dict | None, size, mtime) -> bool:
    return bool(old and old.get('header_ok') and same_stat(size, mtime, old.get('size'), old.get('mtime')))


def _keep_row(old: dict | None, size, mtime, error: str) -> bool:
    """The header of an unchanged file was only read again for the layer rules, and the file could not be opened now (in
    use, unreachable): what the index knows stays, as if it had not been tried. The next scan tries again."""
    return error.startswith(headers.UNREADABLE) and _same_file(old, size, mtime)


def _from_row(root: Root, old: dict, path: str, size, mtime, fmt: str, is_link: bool, real_path: str) -> dict:
    rec = build_record(root, path, size, mtime, fmt, is_link, real_path, None, '')
    rec.update(kind=headers.folder_kind(rec['rel']) or old['kind'], base_model=old['base_model'],
               meta=old['meta'], tensors=old['tensors'], sig=old.get('sig'))
    return rec


def _root_has_rows(root: Root, known, has_known) -> bool:
    """Does the index hold any row of this root? (Only then is the two-pass WSL rescan worth its second helper
    start.) `has_known` says so when the caller gives it (the Library does: Index.has_rows); a caller that gives
    nothing has the index `known` belongs to asked, by has_rows, else by listing the keys. When the index cannot
    say (an exception from any of them), False: the one-pass scan is always right."""
    try:
        if has_known is not None:
            return bool(has_known())
        owner = getattr(known, '__self__', None)
        ask = getattr(owner, 'has_rows', None)
        if ask is not None:
            return bool(ask(root.id))
        keys_for_root = getattr(owner, 'keys_for_root', None)
        return bool(keys_for_root(root.id)) if keys_for_root else False
    except Exception as e:  # the index could not say: the full scan is always right
        log.warning('could not ask the index whether %s has rows (%s): one-pass scan', root.id, e)
        return False


def scan_root(root: Root, distro: str, emit: Callable[[dict], None], errors: list[str],
              cancel: threading.Event | None = None, known: Callable[[str], dict | None] | None = None,
              has_known: Callable[[], bool] | None = None, only: dict | None = None) -> bool:
    """List one root, calling emit(record) per file. Returns True only when the whole root was seen (no error, not
    cancelled): then the caller may drop the rows this scan did not see. `known(key)` gives the index row of a file:
    a file whose size and mtime did not change is not read again.

    0.10.0, the Downloads inbox (kind 'downloads'): only the files of `only` ({path: (size, mtime_ns)}, the ready
    files the inbox poller saw) are listed, each looked at again by path and left out when it changed since; the
    folder is never walked. Without `only` nothing is listed and the answer is "not complete" (rows kept)."""
    problems = []

    def note(path: str, message: str) -> None:
        problems.append(message)
        if len(errors) < MAX_ERRORS:
            errors.append('%s: %s' % (path, message))

    if root.kind == 'downloads':
        if only is None or root.side != 'win':
            return False
        return _scan_ready(root, only, emit, note, cancel, known) and not problems
    if root.side == 'wsl':
        ok = _scan_wsl(root, distro, emit, note, cancel, known if _root_has_rows(root, known, has_known) else None)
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
        if _unchanged(old, error, item['size'], item['mtime']):
            emit(_from_row(root, old, item['path'], item['size'], item['mtime'], item['fmt'], item['is_link'],
                           item['real_path']))
            continue
        if not error:  # a broken link has nothing to read
            header, error = headers.inspect_file(item['path'], item['fmt'], item['size'])
            if _keep_row(old, item['size'], item['mtime'], error):
                emit(_from_row(root, old, item['path'], item['size'], item['mtime'], item['fmt'], item['is_link'],
                               item['real_path']))
                continue
        emit(build_record(root, item['path'], item['size'], item['mtime'], item['fmt'], item['is_link'],
                          item['real_path'], header, error))
    return not problems


def _scan_ready(root: Root, only: dict, emit, note, cancel, known) -> bool:
    """The inbox scan (see scan_root): the top-level files of `only` that are still as the poller saw them."""
    top = os.path.normcase(os.path.normpath(root.path))
    for path in sorted(only):
        if cancel is not None and cancel.is_set():
            return False
        if os.path.normcase(os.path.dirname(os.path.normpath(path))) != top:
            continue  # never below the top level
        try:
            st = os.stat(path)
        except OSError:
            continue  # gone since the poll: not ready any more
        if (st.st_size, st.st_mtime_ns) != tuple(only[path]):
            continue  # changed since the poll: not ready any more
        try:
            if fsops._is_reparse(os.lstat(path)):
                continue  # a junction, link or cloud placeholder (OneDrive): never a candidate
        except OSError:
            continue
        item = headers.model_file_item(path, note, missing_ok=True)
        if item is None or item['is_link'] or item['error']:
            continue
        if item['fmt'] == 'bin' and not headers.bin_is_model(path):
            continue
        key = 'win:' + item['path']
        old = known(key) if known else None
        if _unchanged(old, '', item['size'], item['mtime']):
            rec = _from_row(root, old, item['path'], item['size'], item['mtime'], item['fmt'], False,
                            item['real_path'])
        else:
            header, error = headers.inspect_file(item['path'], item['fmt'], item['size'])
            if not error and item['fmt'] not in ('safetensors', 'sft'):  # inspect_file has just proved these whole
                # inbox files only: curl and wget write the final name with no partial file, so a file is
                # finished only when its format proves the whole payload is there
                error = headers.inbox_unfinished(item['path'], item['fmt'])
            if _keep_row(old, item['size'], item['mtime'], error):
                rec = _from_row(root, old, item['path'], item['size'], item['mtime'], item['fmt'], False,
                                item['real_path'])
            else:
                rec = build_record(root, item['path'], item['size'], item['mtime'], item['fmt'], False,
                                   item['real_path'], header, error)
        # looked at again after the header was read: a download that resumed meanwhile is not indexed
        try:
            st = os.stat(path)
        except OSError:
            continue
        if (st.st_size, st.st_mtime_ns) != tuple(only[path]):
            continue
        emit(rec)
    return True


def _scan_wsl(root: Root, distro: str, emit, note, cancel, known=None) -> bool:
    """One WSL root. With `known` (the index has rows of this root) in two passes: the helper lists the files without
    reading a header (scan-list), the files whose size and mtime did not change are taken from their rows, and the
    helper reads the headers of the others only (scan-headers, paths on its stdin). Without it in one pass (scan)."""
    if not distro:
        note(root.path, 'WSL is not available')
        return False
    state = {'done': False}
    need: list[str] = []  # pass 2: the paths of the listed files whose header has to be read

    def full_record(line: dict) -> dict:
        return build_record(root, line['path'], int(line.get('size') or 0), float(line.get('mtime') or 0),
                            line.get('format') or '', bool(line.get('is_link')),
                            line.get('real_path') or line['path'], line.get('header'), line.get('error') or '')

    def on_line(line: dict) -> None:
        t = line.get('type')
        if t == 'file':
            size, mtime = int(line.get('size') or 0), float(line.get('mtime') or 0)
            error = line.get('error') or ''
            old = known('wsl:' + line['path']) if known is not None else None
            read = known is None or 'header' in line  # the one-pass scan, or pass 2: the header has been read
            if read and not _keep_row(old, size, mtime, error):
                emit(full_record(line))
                return
            if read or _unchanged(old, error, size, mtime):
                emit(_from_row(root, old, line['path'], size, mtime, line.get('format') or '',
                               bool(line.get('is_link')), line.get('real_path') or line['path']))
            elif error:  # a broken link: nothing to read
                emit(full_record(dict(line, header=None)))
            else:
                need.append(line['path'])
        elif t == 'error':
            note(line.get('path') or root.path, line.get('message') or 'error')
        elif t == 'done':
            state['done'] = True

    spec = '%s=%s' % (root.kind, root.path)
    rc = wsl.run_agent(distro, ['scan' if known is None else 'scan-list', spec], on_line, cancel,
                       idle_timeout=WSL_IDLE_TIMEOUT, stall_timeout=WSL_STALL_TIMEOUT)
    if cancel is not None and cancel.is_set():
        return False
    if rc != 0 or not state['done']:
        note(root.path, 'the WSL scan did not finish (exit code %s)' % rc)
        return False
    if not need:
        return True
    # pass 2: the headers of the changed and new files, read by the helper at this moment (it looks at each file
    # again: a file that changed since the list is read as it is now, one that is gone gives no line). The paths go
    # to its stdin, one JSON line each (a path may hold a newline), never on the command line.
    state['done'] = False
    data = bytearray()  # built in place: no list of lines and no second copy of the whole text
    for path in need:
        data += (json.dumps({'root': root.path, 'path': path}) + '\n').encode('ascii')
    need.clear()  # not needed again, and pass 2 can take long
    rc = wsl.run_agent(distro, ['scan-headers'], on_line, cancel, idle_timeout=WSL_IDLE_TIMEOUT,
                       stall_timeout=WSL_STALL_TIMEOUT, input_data=data)
    if cancel is not None and cancel.is_set():
        return False
    if rc != 0 or not state['done']:
        note(root.path, 'the WSL scan did not finish reading headers (exit code %s)' % rc)
        return False
    return True
