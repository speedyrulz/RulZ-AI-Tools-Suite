"""List the code a pickle-based model file refers to, WITHOUT loading it.

Files ending .ckpt, .pt, .pth and .bin may hold Python pickles, and loading a pickle can run any code. This module only
walks the pickle opcodes with pickletools.genops over bytes (never pickle.load, never torch.load, nothing is
imported from the file) and reports which `module.name` references the file holds.

Guarantees:
- Reads only: at most MAX_BYTES (64 MiB) of pickle data per pickle part; a zip entry is read through zipfile in memory,
  never extracted to disk. Opening the file is a plain open(), so \\\\wsl.localhost\\... paths work.
- scan() never raises: a broken, cut-off, unreadable or too large file gives a result with `error` set.
- Writes nothing anywhere.

Public API:
    scan(path) -> dict
        {'format': 'zip' | 'pickle' | 'not-pickle' | 'unreadable',
         'expected': [str], 'dangerous': [str], 'unknown': [str]   (sorted `module.name`, no duplicates),
         'unresolved': int   (STACK_GLOBALs whose two names could not be worked out),
         'reduce': int, 'build': int   (REDUCE/OBJ/NEWOBJ/NEWOBJ_EX/INST calls and BUILDs seen, for information),
         'error': str   ('' when the whole file was checked; else a short sentence for the user),
         'checked_bytes': int}
        'zip': PyTorch 1.6+ format, every *.pkl entry (usually archive/data.pkl) is walked.
        'pickle': raw pickle stream (old PyTorch format: up to 5 pickles in a row, then raw data that is not read).
        'not-pickle': neither (also safetensors, GGUF, random bytes): nothing else is reported.
    verdict(result) -> 'ok' | 'warn' | 'danger' | 'unknown'
        danger: any dangerous reference. unknown: the file could not be fully checked (error, unreadable) and no
        dangerous reference was seen. warn: references that are neither expected nor dangerous, or unresolved ones.
        ok: only expected references, or not a pickle file.
    is_pickle_name(path) -> bool    True for .ckpt, .pt, .pth, .bin (the files worth scanning).
    EXPECTED_EXACT, EXPECTED_PATTERNS, DANGEROUS_MODULES, DANGEROUS_EXACT: the one place the lists live.
    classify(ref) -> 'expected' | 'dangerous' | 'unknown'
"""
from __future__ import annotations

import io
import logging
import os
import pickletools
import re
import zipfile

log = logging.getLogger(__name__)

MAX_BYTES = 64 * 1024 * 1024
MAX_ZIP_PICKLES = 32
MAX_RAW_PICKLES = 5  # old PyTorch format: magic number, protocol version, system info, the state, storage keys
SCAN_SUFFIXES = ('.ckpt', '.pt', '.pth', '.bin')

# Usual tensor-rebuild names. A match here is "expected": a plain checkpoint needs exactly these.
EXPECTED_EXACT = frozenset({
    'torch._utils._rebuild_tensor', 'torch._utils._rebuild_tensor_v2', 'torch._utils._rebuild_parameter',
    'torch._utils._rebuild_parameter_with_state', 'torch._tensor._rebuild_from_type_v2',
    'torch.storage.TypedStorage', 'torch.storage.UntypedStorage', 'torch.Size', 'torch.device',
    'torch.nn.parameter.Parameter', 'collections.OrderedDict',
    'numpy.core.multiarray._reconstruct', 'numpy._core.multiarray._reconstruct',
    'numpy.core.multiarray.scalar', 'numpy._core.multiarray.scalar', 'numpy.dtype', 'numpy.ndarray',
    '_codecs.encode', 'builtins.set', 'builtins.frozenset', 'builtins.bytearray', 'builtins.slice',
    '__builtin__.set', '__builtin__.frozenset', '__builtin__.bytearray', '__builtin__.slice',
})
EXPECTED_PATTERNS = (
    re.compile(r'^torch\.\w*Storage$'),  # torch.FloatStorage, torch.HalfStorage, ...
    re.compile(r'^torch\.(?:bool|u?int\d*|float\d*|bfloat16|half|double|long|short|complex\d*|c?double|c?float)\w*$'),
)
# A module (its first segment, e.g. `os` for `os.path.join`) that runs commands, code or network access.
DANGEROUS_MODULES = frozenset({
    'os', 'posix', 'nt', 'subprocess', 'runpy', 'importlib', 'socket', 'webbrowser', 'pty', 'shutil', 'sys',
    'pickle', '_pickle', 'cPickle', 'marshal', 'types', 'ctypes', 'commands', 'popen2', 'pdb', 'code', 'codeop',
    'timeit', 'platform', 'urllib', 'http', 'ftplib', 'smtplib', 'telnetlib', 'requests', 'httplib', 'multiprocessing',
    'threading', 'tempfile', 'signal', 'asyncio',
})
DANGEROUS_BUILTINS = frozenset({'eval', 'exec', 'compile', 'getattr', 'setattr', 'delattr', '__import__', 'open',
                                'breakpoint', 'input', 'globals', 'locals', 'vars', 'execfile', 'reload'})
DANGEROUS_EXACT = frozenset({
    'torch.load', 'torch.hub.load', 'torch.hub.load_state_dict_from_url', 'torch.hub.download_url_to_file',
    'torch.jit.load', 'torch.serialization.load', 'numpy.load', 'numpy.lib.npyio.load', 'numpy.fromfile',
    'io.open', '_io.open', 'io.FileIO', '_io.FileIO', 'functools.reduce',
})

_STR_PUSH = frozenset({'STRING', 'BINSTRING', 'SHORT_BINSTRING', 'UNICODE', 'BINUNICODE', 'SHORT_BINUNICODE',
                       'BINUNICODE8'})
_GET = frozenset({'GET', 'BINGET', 'LONG_BINGET'})
_PUT = frozenset({'PUT', 'BINPUT', 'LONG_BINPUT'})
_NO_PUSH = frozenset({'PROTO', 'FRAME', 'STOP'})
_CALLS = frozenset({'REDUCE', 'OBJ', 'NEWOBJ', 'NEWOBJ_EX', 'INST'})


def is_pickle_name(path: str) -> bool:
    return str(path).lower().endswith(SCAN_SUFFIXES)


def classify(ref: str) -> str:
    """'expected', 'dangerous' or 'unknown' for a `module.name` reference."""
    if ref in DANGEROUS_EXACT:
        return 'dangerous'
    module, _, name = ref.rpartition('.')
    if module in ('builtins', '__builtin__') and name in DANGEROUS_BUILTINS:
        return 'dangerous'
    if ref.split('.', 1)[0] in DANGEROUS_MODULES:
        return 'dangerous'
    if ref in EXPECTED_EXACT or any(p.match(ref) for p in EXPECTED_PATTERNS):
        return 'expected'
    return 'unknown'


class _Acc:
    def __init__(self) -> None:
        self.refs: set[str] = set()
        self.unresolved = 0
        self.reduce = 0
        self.build = 0
        self.checked = 0


def _walk_one(stream: io.BytesIO, acc: _Acc) -> None:
    """Walk one pickle in stream (up to its STOP). Raises on anything that is not a clean pickle."""
    recent: list = []  # what the last opcodes pushed: a string or None (anything else)
    memo: dict[int, object] = {}
    for op, arg, _pos in pickletools.genops(stream):
        name = op.name
        if name in _STR_PUSH:
            recent.append(arg if isinstance(arg, str) else None)
        elif name in _GET:
            recent.append(memo.get(arg))
        elif name in _PUT:
            memo[arg] = recent[-1] if recent else None
            continue
        elif name == 'MEMOIZE':
            memo[len(memo)] = recent[-1] if recent else None
            continue
        elif name in ('GLOBAL', 'INST'):
            if isinstance(arg, str) and ' ' in arg:
                mod, _, attr = arg.partition(' ')
                acc.refs.add('%s.%s' % (mod, attr))
            else:
                acc.unresolved += 1
            recent.append(None)
        elif name == 'STACK_GLOBAL':
            if len(recent) >= 2 and isinstance(recent[-1], str) and isinstance(recent[-2], str):
                acc.refs.add('%s.%s' % (recent[-2], recent[-1]))
            else:
                acc.unresolved += 1
            recent.append(None)
        elif name in _NO_PUSH:
            continue
        else:
            recent.append(None)
        if name in _CALLS:
            acc.reduce += 1
        elif name == 'BUILD':
            acc.build += 1
        if len(recent) > 8:
            del recent[:-4]
    # genops ends at STOP; one without it raises "pickle exhausted before seeing STOP"


def _walk_part(data: bytes, acc: _Acc, multi: bool) -> str:
    """Walk data (one pickle, or up to MAX_RAW_PICKLES in a row when multi). '' or a sentence for an error."""
    stream = io.BytesIO(data)
    count = 0
    try:
        while True:
            _walk_one(stream, acc)
            count += 1
            if not multi or count >= MAX_RAW_PICKLES:
                break
            nxt = data[stream.tell():stream.tell() + 2]
            if len(nxt) < 2 or nxt[0] != 0x80 or not 1 <= nxt[1] <= 5:  # raw tensor data follows
                break
    except Exception as e:  # noqa: BLE001  genops raises ValueError and friends on damage
        log.debug('pickle walk stopped: %s', e)
        return 'The file is cut off or damaged, so only part of it could be checked.'
    finally:
        acc.checked += stream.tell()
    return ''


def _result(fmt: str) -> dict:
    return {'format': fmt, 'expected': [], 'dangerous': [], 'unknown': [], 'unresolved': 0, 'reduce': 0, 'build': 0,
            'error': '', 'checked_bytes': 0}


def _finish(res: dict, acc: _Acc) -> dict:
    for ref in sorted(acc.refs):
        res[{'expected': 'expected', 'dangerous': 'dangerous', 'unknown': 'unknown'}[classify(ref)]].append(ref)
    res['unresolved'], res['reduce'], res['build'], res['checked_bytes'] = (acc.unresolved, acc.reduce, acc.build,
                                                                           acc.checked)
    return res


def _looks_like_pickle(head: bytes) -> bool:
    if len(head) < 2:
        return False
    if head[:4] == b'GGUF':
        return False
    if head[0] == 0x80:  # PROTO
        return 1 <= head[1] <= 5
    return False


def _safetensors_like(head: bytes, size: int) -> bool:
    if len(head) < 9 or head[8:9] != b'{':
        return False
    return int.from_bytes(head[:8], 'little') < size


def scan(path) -> dict:
    """Scan one file. See the module docstring for the result. Never raises."""
    try:
        return _scan(str(path))
    except Exception as e:  # noqa: BLE001  the promise: no exception out of here
        log.exception('pickle scan failed')
        res = _result('unreadable')
        res['error'] = 'The file could not be checked (%s).' % (getattr(e, 'strerror', None) or e.__class__.__name__)
        return res


def _scan(path: str) -> dict:
    try:
        with open(path, 'rb') as f:
            head = f.read(64)
            size = os.fstat(f.fileno()).st_size
            if head[:4] == b'PK\x03\x04' or head[:4] == b'PK\x05\x06':
                return _scan_zip(path)
            if not _looks_like_pickle(head) or _safetensors_like(head, size):
                return _result('not-pickle')
            f.seek(0)
            data = f.read(MAX_BYTES + 1)
    except OSError as e:
        res = _result('unreadable')
        res['error'] = 'The file could not be read (%s).' % (e.strerror or e)
        return res
    res = _result('pickle')
    acc = _Acc()
    truncated = len(data) > MAX_BYTES
    err = _walk_part(data[:MAX_BYTES], acc, multi=True)
    if err and truncated:
        err = 'A pickle part is too large to check (over %d MiB).' % (MAX_BYTES // (1024 * 1024))
    res['error'] = err
    return _finish(res, acc)


def _scan_zip(path: str) -> dict:
    res = _result('zip')
    acc = _Acc()
    errors: list[str] = []
    try:
        with zipfile.ZipFile(path) as zf:
            parts = [zi for zi in zf.infolist() if zi.filename.lower().endswith('.pkl') and not zi.is_dir()]
            if not parts:
                return _result('not-pickle')
            if len(parts) > MAX_ZIP_PICKLES:
                errors.append('The zip holds %d pickle parts; only the first %d were checked.'
                              % (len(parts), MAX_ZIP_PICKLES))
                parts = parts[:MAX_ZIP_PICKLES]
            for zi in parts:
                if zi.file_size > MAX_BYTES:
                    errors.append('A pickle part is too large to check (over %d MiB).' % (MAX_BYTES // (1024 * 1024)))
                    continue
                try:
                    with zf.open(zi) as part:
                        data = part.read(MAX_BYTES + 1)
                except Exception as e:  # noqa: BLE001  bad CRC, encrypted, unsupported compression
                    log.debug('zip part unreadable: %s', e)
                    errors.append('A part of the zip could not be read.')
                    continue
                if len(data) > MAX_BYTES:
                    errors.append('A pickle part is too large to check (over %d MiB).' % (MAX_BYTES // (1024 * 1024)))
                    continue
                err = _walk_part(data, acc, multi=False)
                if err:
                    errors.append(err)
    except zipfile.BadZipFile:
        res['error'] = 'The zip is damaged or cut off, so it could not be checked.'
        return res
    res['error'] = ' '.join(dict.fromkeys(errors))
    return _finish(res, acc)


def verdict(result: dict) -> str:
    """'danger' | 'unknown' | 'warn' | 'ok' for a scan() result (see the module docstring)."""
    if result.get('dangerous'):
        return 'danger'
    fmt = result.get('format')
    if fmt == 'not-pickle':
        return 'ok'
    if fmt == 'unreadable' or result.get('error'):
        return 'unknown'
    if result.get('unknown') or result.get('unresolved'):
        return 'warn'
    return 'ok'
