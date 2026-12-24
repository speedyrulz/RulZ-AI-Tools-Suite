"""List the code a pickle-based model file refers to, WITHOUT loading it.

Files ending .ckpt, .pt, .pth and .bin may hold Python pickles, and loading a pickle can run any code. This module only
walks the pickle opcodes with pickletools.genops over bytes (never pickle.load, never torch.load, nothing is
imported from the file) and reports which `module.name` references the file holds.

Guarantees:
- Reads only: at most MAX_BYTES (64 MiB) of pickle data per FILE (one budget shared by all zip entries; past it the
  remaining entries are not read and the result says so); a zip entry is read through zipfile in memory, never
  extracted to disk. Opening the file is a plain open(), so \\\\wsl.localhost\\... paths work.
- scan() never raises: a broken, cut-off, unreadable or too large file gives a result with `error` set.
- Writes nothing anywhere.

Public API:
    scan(path) -> dict
        {'format': 'zip' | 'pickle' | 'not-pickle' | 'unreadable',
         'expected': [str], 'dangerous': [str], 'unknown': [str]   (sorted `module.name`, no duplicates),
         'unresolved': int   (STACK_GLOBALs whose two names could not be worked out, EXT1/EXT2/EXT4 opcodes),
         'reduce': int, 'build': int   (REDUCE/OBJ/NEWOBJ/NEWOBJ_EX/INST calls and BUILDs seen, for information),
         'error': str   ('' when the whole file was checked; else a short sentence for the user),
         'checked_bytes': int}
        'zip': PyTorch 1.6+ format, every *.pkl entry (usually archive/data.pkl) is walked, data.pkl and
               constants.pkl first so that the byte budget and the part cap always cover them. Python and PyTorch
               can disagree about a crafted zip: when its directory is not where the end record says, `error` is set.
        'pickle': raw pickle stream of any protocol (0 and 1 have no PROTO byte, so every file is walked whatever its
                  first byte is; it is a pickle when the walk reaches a STOP). Old PyTorch files hold several pickles
                  in a row, then raw tensor storage: pickles are walked until the data ends or the bytes stop being a
                  pickle after at least one clean one. Those trailing bytes are the end of the pickle part, not an
                  error (unless reading them as a pickle had already met a reference of any kind or a call opcode). A file that breaks
                  after a dangerous reference is still 'pickle' with `error` set, and so is any damaged file that
                  starts with PROTO. If the 64 MiB limit or the stream cap stops the walk, `error` says coverage is
                  incomplete.
               A tar with the members PyTorch's oldest format has is 'pickle' too, always with `error` set (raw
               tensor data between its pickles hides where the next one starts); torch.load tries it first.
        'not-pickle': neither (also safetensors, GGUF, random bytes): nothing else is reported. Decided only by the
                  walk (no header shortcut: a file can be a valid safetensors/GGUF header AND a pickle): the walk broke
                  before a STOP having recorded no reference, unresolved global, EXT, call or BUILD (for a file
                  shaped like a safetensors/GGUF header: no reference or unresolved global; with no global a call
                  has nothing to run). The opcode
                  arguments are read at least as leniently as CPython's unpickler reads them, so a break means a loader
                  would stop there too.
    verdict(result) -> 'ok' | 'warn' | 'danger' | 'unknown'
        danger: any dangerous reference. unknown: the file could not be fully checked (error, unreadable, a walk
        limit hit) and no dangerous reference was seen. warn: references that are neither expected nor dangerous, or
        unresolved ones (a STACK_GLOBAL whose names are not known strings, EXT1/EXT2/EXT4). ok: every reference is
        an expected name (fail closed), or not a pickle file.
    is_pickle_name(path) -> bool    True for .ckpt, .pt, .pth, .bin (the files worth scanning).
    EXPECTED_EXACT, EXPECTED_PATTERNS, DANGEROUS_MODULES, DANGEROUS_EXACT: the one place the lists live.
    classify(ref) -> 'expected' | 'dangerous' | 'unknown';  classify_pair(module, attr) the same for a (module, attr)
        reference as the loader resolves it (attr may be dotted: CPython walks it with getattr).
    RULES_VERSION: bumped whenever the rules change so that verdicts stored by older rules are checked again.
        2: walk-only not-pickle, a real stack model, (module, attr) classification, fail closed, bounded memo/stack.
        3: a zip whose directory is not where its end record says, zip entries with a second (Unicode) name, and
           PyTorch's oldest format, a tar.

The walk keeps a stack model (pickletools stack_before/stack_after metadata, marks included) and knows for each slot
whether it is a known string, so STACK_GLOBAL resolves from the two real top slots. Memo: only strings are kept, at
most MAX_MEMO_STRINGS, with at most MAX_MEMO distinct keys; the stack holds at most MAX_STACK slots. Past a limit the
result's `error` is set (verdict unknown), never ok.
"""
from __future__ import annotations

import codecs
import io
import logging
import os
import pickletools
import re
import struct
import tarfile
import zipfile

log = logging.getLogger(__name__)

MAX_BYTES = 64 * 1024 * 1024
MAX_ZIP_PICKLES = 32
MAX_TAR_READS = 10_000  # reads of one tar's headers: a guard against a crafted, endless one
TAR_PARTS = ('storages', 'tensors', 'pickle')  # the members torch.load reads from its oldest format
MAX_RAW_STREAMS = 1000  # old PyTorch files hold about 5 pickles in a row; this is only a guard against endless loops
PROBE_BYTES = 64 * 1024  # a file with an unknown first byte is first tried on this much, so non-pickles stay cheap
SCAN_SUFFIXES = ('.ckpt', '.pt', '.pth', '.bin')
RULES_VERSION = 3
MAX_MEMO = 1_000_000  # distinct memo keys per pickle stream (a model pickle uses thousands)
MAX_MEMO_STRINGS = 200_000  # memo entries that hold a string
MAX_SPARSE_MEMO = 100_000  # memo keys set out of order (by PUT) that are kept to number MEMOIZE exactly
MAX_STACK = 1_000_000  # stack slots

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
_EXT = frozenset({'EXT1', 'EXT2', 'EXT4'})
_CALLS = frozenset({'REDUCE', 'OBJ', 'NEWOBJ', 'NEWOBJ_EX', 'INST'})
_BUILTIN_MODULES = ('builtins', '__builtin__')


def is_pickle_name(path: str) -> bool:
    return str(path).lower().endswith(SCAN_SUFFIXES)


def classify_pair(module: str, attr: str) -> str:
    """'expected', 'dangerous' or 'unknown' for a (module, attr) reference; attr may be dotted (getattr chain)."""
    full = '%s.%s' % (module, attr)
    if full.split('.', 1)[0] in DANGEROUS_MODULES:
        return 'dangerous'
    if module in _BUILTIN_MODULES and attr.split('.', 1)[0] in DANGEROUS_BUILTINS:
        return 'dangerous'
    if any(full == e or full.startswith(e + '.') for e in DANGEROUS_EXACT):
        return 'dangerous'
    if full in EXPECTED_EXACT or any(p.fullmatch(full) for p in EXPECTED_PATTERNS):
        return 'expected'
    return 'unknown'


def classify(ref: str) -> str:
    """'expected', 'dangerous' or 'unknown' for a `module.name` reference string.

    The string does not say where the module ends, so the split that can only make it stricter is used: a reference
    starting with builtins/__builtin__ takes that as the module (builtins.exec.__call__ is exec); otherwise the last
    dot. Prefix rules (DANGEROUS_MODULES, DANGEROUS_EXACT) look at the whole string and do not depend on the split."""
    first, dot, rest = ref.partition('.')
    if first in _BUILTIN_MODULES and dot:
        return classify_pair(first, rest)
    module, _, name = ref.rpartition('.')
    return classify_pair(module, name)


class _Acc:
    def __init__(self) -> None:
        self.refs: set[tuple[str, str]] = set()  # (module, attr) exactly as the loader would get them
        self.unresolved = 0
        self.reduce = 0
        self.build = 0
        self.checked = 0
        self.pos = 0  # where _walk_part's read position ended


class _Limit(Exception):
    """A walk limit was hit: the rest of the stream was not checked. Never a 'not a pickle' or 'raw data' break."""


class _BadOpcode(ValueError):
    """A byte that is no opcode: every unpickler stops here too."""


def _readline(f) -> bytes:
    data = f.readline()
    if not data.endswith(b'\n'):
        raise ValueError('no newline found')
    return data[:-1]


def _read_line_any(f):
    """INT, LONG, FLOAT, PERSID: the value does not matter here, and CPython's C unpickler accepts more than
    pickletools does (INT is read with strtol base 0, so 0x10 and 010 pass, and anything after a NUL is ignored)."""
    _readline(f)
    return None


def _read_global_pair(f):
    """GLOBAL / INST: two lines decoded like CPython (UTF-8, no escape processing; pickletools escape-decodes)."""
    module = _readline(f).decode('utf-8')
    name = _readline(f).decode('utf-8')
    return module, name


def _read_memo_key(f):
    # CPython's C unpickler parses GET / PUT keys as a C string in base 10: a NUL ends the key and the rest of the
    # line is ignored. Otherwise like int() (spaces, sign and underscores accepted).
    return int(_readline(f).split(b'\0', 1)[0])


def _read_string_nl(f):
    """STRING: quoted like the C unpickler checks it, escapes undone. pickletools before Python 3.12.4 or so also
    decoded the result as ASCII and raised on any other byte, where a loader (encoding='latin1', 'utf-8', ...) goes
    on; so decode here without failing: UTF-8 when it is valid, else Latin-1 (a superset of names is fine)."""
    data = _readline(f)
    if len(data) < 2 or data[:1] not in (b'"', b"'") or data[-1:] != data[:1]:
        raise ValueError('the STRING opcode argument must be quoted')
    raw = codecs.escape_decode(data[1:-1])[0]
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        return raw.decode('latin-1')


_LENIENT_READERS = {'STRING': _read_string_nl, 'INT': _read_line_any, 'LONG': _read_line_any, 'FLOAT': _read_line_any,
                    'PERSID': _read_line_any, 'GLOBAL': _read_global_pair, 'INST': _read_global_pair,
                    'GET': _read_memo_key, 'PUT': _read_memo_key}
_CODE2OP = {op.code.encode('latin-1'): op for op in pickletools.opcodes}


def _genops(f):
    """pickletools.genops, but with the argument readers above, so that the walk never breaks where a loader would
    carry on. Raises _BadOpcode on a byte that is no opcode and ValueError on a broken argument or the end of data."""
    while True:
        pos = f.tell()
        code = f.read(1)
        if not code:
            raise ValueError('pickle exhausted before seeing STOP')
        op = _CODE2OP.get(code)
        if op is None:
            raise _BadOpcode('no opcode %r at %d' % (code, pos))
        reader = _LENIENT_READERS.get(op.name)
        if reader is not None:
            arg = reader(f)
        elif op.arg is not None:
            arg = op.arg.reader(f)
        else:
            arg = None
        yield op, arg, pos
        if op.name == 'STOP':
            return


_MARK = object()  # a MARK on the model stack; any other slot is a str (known string) or None (anything else)


def _plan(op) -> tuple:
    """(pops below the mark or -1 when there is no mark, plain pops, pushes) from the pickletools metadata."""
    before = op.stack_before
    if pickletools.markobject in before:
        i = before.index(pickletools.markobject)
        return i, 0, op.stack_after
    return -1, len(before), op.stack_after


_PLANS = {op.name: _plan(op) for op in pickletools.opcodes}


class _Memo:
    """The keys a loader's memo holds, numbered exactly (MEMOIZE stores at len(memo), which counts PUT keys too),
    and the string values only. Bounded: past a limit _Limit is raised."""

    def __init__(self) -> None:
        self.dense = 0  # keys 0 .. dense-1 are all set
        self.sparse: set[int] = set()  # other set keys, all >= dense
        self.count = 0  # distinct keys set: what len(memo) is in the loader
        self.strings: dict[int, str] = {}

    def store(self, key, value) -> None:
        if not isinstance(key, int) or key < 0:
            return  # a loader rejects it (or stores it out of reach of BINGET): nothing to number
        if key >= self.dense:
            if key == self.dense:
                self.dense += 1
                if self.sparse:
                    while self.dense in self.sparse:
                        self.sparse.discard(self.dense)
                        self.dense += 1
                self.count += 1
            elif key not in self.sparse:
                if len(self.sparse) >= MAX_SPARSE_MEMO:
                    raise _Limit('memo keys out of order')
                self.sparse.add(key)
                self.count += 1
            if self.count > MAX_MEMO:
                raise _Limit('memo')
        if isinstance(value, str):
            if key not in self.strings and len(self.strings) >= MAX_MEMO_STRINGS:
                raise _Limit('memo strings')
            self.strings[key] = value
        else:
            self.strings.pop(key, None)


def _walk_one(stream: io.BytesIO, acc: _Acc) -> None:
    """Walk one pickle in stream (up to its STOP), keeping a model of the unpickler's stack and memo.

    Raises _BadOpcode / ValueError on anything that is not a clean pickle, _Limit when a walk limit is hit. Where a
    real unpickler would fail on an empty stack, the model carries on (it only walks further, never less)."""
    stack: list = []
    memo = _Memo()

    def pop():
        return stack.pop() if stack else None

    def pop_to_mark():
        while stack:
            if stack.pop() is _MARK:
                return

    for op, arg, _pos in _genops(stream):
        name = op.name
        if name in _STR_PUSH:
            stack.append(arg if isinstance(arg, str) else None)
        elif name in _GET:
            stack.append(memo.strings.get(arg) if isinstance(arg, int) else None)
        elif name in _PUT:
            memo.store(arg, stack[-1] if stack else None)
        elif name == 'MEMOIZE':
            memo.store(memo.count, stack[-1] if stack else None)
        elif name == 'POP':
            pop()  # removes a MARK too when it is on top, as CPython does
        elif name == 'DUP':
            top = stack[-1] if stack else None
            stack.append(None if top is _MARK else top)
        elif name == 'STACK_GLOBAL':
            attr, module = pop(), pop()
            if isinstance(module, str) and isinstance(attr, str):
                acc.refs.add((module, attr))
            else:
                acc.unresolved += 1
            stack.append(None)
        elif name in ('GLOBAL', 'INST'):
            acc.refs.add(arg)
            if name == 'INST':
                pop_to_mark()
            stack.append(None)
        elif name in _EXT:
            if not isinstance(arg, int) or arg <= 0:
                raise ValueError('EXT code <= 0')  # CPython refuses it before any lookup
            acc.unresolved += 1  # a name from the copyreg extension registry: it cannot be known from the bytes
            stack.append(None)
        elif name == 'STOP':
            if not stack or stack[-1] is _MARK:
                raise ValueError('STOP with nothing to return')  # CPython fails here: no pickle ends like this
            stack.pop()
        else:
            below, plain, after = _PLANS[name]
            if below >= 0:
                pop_to_mark()
                plain = below
            for _ in range(plain):
                pop()
            for s in after:
                stack.append(_MARK if s is pickletools.markobject else None)
        if name in _CALLS:
            acc.reduce += 1
        elif name == 'BUILD':
            acc.build += 1
        if len(stack) > MAX_STACK:
            raise _Limit('stack')
    # _genops ends at STOP; one without it raises "pickle exhausted before seeing STOP"


def _limit_error(e: _Limit) -> str:
    log.debug('pickle walk limit: %s', e)
    return 'The pickle is too complex to check in full (%s limit), so only part of it was checked.' % e


def _too_large() -> str:
    return 'The pickle data is too large to check in full (over %d MiB).' % (MAX_BYTES // (1024 * 1024))


def _merge(acc: _Acc, sub: _Acc) -> None:
    acc.refs |= sub.refs
    acc.unresolved += sub.unresolved
    acc.reduce += sub.reduce
    acc.build += sub.build


def _saw_anything(acc: _Acc) -> bool:
    """True when a walk recorded any reference, unresolved global, call or BUILD: such a stream is not raw data."""
    return bool(acc.refs or acc.unresolved or acc.reduce or acc.build)


def _opcode_first_bytes() -> frozenset:
    return frozenset(ord(op.code) for op in pickletools.opcodes if len(op.code) == 1 and ord(op.code) < 256)


_FIRST_BYTES = _opcode_first_bytes()


def _walk_part(data: bytes, acc: _Acc, multi: bool, truncated: bool = False) -> str:
    """Walk data: one pickle, or (multi) every pickle in a row until the data ends. '' or a sentence for an error.

    multi: pickles of any protocol follow each other (old PyTorch files hold several). The walk ends at the end of the
    data, or at bytes that are not a pickle after at least one clean one: that is the raw tensor storage old PyTorch
    files keep behind the pickles, and it is not an error. Such trailing bytes are only reported when the attempt to
    read them as a pickle had already met a reference of any kind, an unresolved STACK_GLOBAL or a call opcode (a
    loader runs a stream's opcodes up to the point where it breaks). truncated: data is only the first MAX_BYTES of a
    bigger file, so reaching its end means the rest was not checked."""
    stream = io.BytesIO(data)
    count = 0
    err = ''
    end = 0  # bytes counted as checked
    while stream.tell() < len(data):
        start = stream.tell()
        sub = _Acc()
        try:
            _walk_one(stream, sub)
        except _Limit as e:  # never "raw data": the rest of this stream was not looked at
            _merge(acc, sub)
            err, end = _limit_error(e), stream.tell()
            break
        except Exception as e:  # noqa: BLE001  genops raises ValueError and friends on damage
            log.debug('pickle walk stopped: %s', e)
            if truncated and stream.tell() >= len(data):
                _merge(acc, sub)
                err, end = _too_large(), stream.tell()
            elif count > 0 and not _saw_anything(sub):
                end = start  # raw data behind the pickles (the failed walk met no reference and no call at all)
            else:
                _merge(acc, sub)
                err, end = 'The file is cut off or damaged, so only part of it could be checked.', stream.tell()
            break
        _merge(acc, sub)
        count += 1
        end = stream.tell()
        if not multi:
            break
        if count >= MAX_RAW_STREAMS and stream.tell() < len(data):
            err = 'The file holds more than %d pickles in a row; only the first %d were checked.' % (
                MAX_RAW_STREAMS, MAX_RAW_STREAMS)
            break
    else:
        if multi and truncated:
            err = _too_large()
    acc.checked += end
    acc.pos = stream.tell()
    return err


def _probe(data: bytes) -> tuple[str, _Acc]:
    """Try the first pickle of data. 'ok' (it reaches a STOP, or a walk limit was hit: a pickle that the full walk
    reports as not fully checked), 'more' (the data ended first) or 'bad' (it is not one)."""
    stream = io.BytesIO(data)
    sub = _Acc()
    try:
        _walk_one(stream, sub)
    except _Limit:
        return 'ok', sub
    except Exception:  # noqa: BLE001
        return ('more' if stream.tell() >= len(data) else 'bad'), sub
    return 'ok', sub


def _result(fmt: str) -> dict:
    return {'format': fmt, 'expected': [], 'dangerous': [], 'unknown': [], 'unresolved': 0, 'reduce': 0, 'build': 0,
            'error': '', 'checked_bytes': 0}


def _finish(res: dict, acc: _Acc) -> dict:
    kinds: dict[str, set] = {'expected': set(), 'dangerous': set(), 'unknown': set()}
    for module, attr in acc.refs:
        kinds[classify_pair(module, attr)].add('%s.%s' % (module, attr))
    for kind, names in kinds.items():
        res[kind].extend(sorted(names))
    res['unresolved'], res['reduce'], res['build'], res['checked_bytes'] = (acc.unresolved, acc.reduce, acc.build,
                                                                           acc.checked)
    return res


def _has_proto(head: bytes) -> bool:
    return len(head) >= 2 and head[0] == 0x80 and 1 <= head[1] <= 5  # PROTO, protocol 2 to 5 (1 is accepted too)


def _container_header(head: bytes, size: int) -> bool:
    """Shaped like a safetensors or GGUF header. Only used AFTER a walk that broke before a STOP having recorded no
    reference and no unresolved global: a loader stops there too, and with no global there is nothing a call or BUILD
    could run, so the header's bytes (a length that reads as PROTO, BUILD or REDUCE) are no sign of a damaged pickle."""
    if head[:4] == b'GGUF':
        return True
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


class _CappedReads:
    """A file for tarfile that refuses a huge read (a header may claim any length) and an endless number of them."""

    def __init__(self, f) -> None:
        self._f, self._reads = f, 0
        self.seek, self.tell = f.seek, f.tell

    def read(self, n: int = -1) -> bytes:
        self._reads += 1
        if n is None or n < 0 or n > MAX_BYTES + 1 or self._reads > MAX_TAR_READS:
            raise tarfile.ReadError('too much to read')
        return self._f.read(n)


def _scan_tar(f, head: bytes) -> dict | None:
    """PyTorch's oldest format: a tar whose members 'storages', 'tensors' and 'pickle' hold pickles. None when f is no tar
    or has none of them. Read in memory only, nothing is extracted. Never a complete check (see the module docstring)."""
    try:
        tarfile.TarInfo.frombuf(head, 'utf-8', 'surrogateescape')
    except Exception:  # noqa: BLE001  not a tar header (its checksum does not fit)
        return None
    res, acc, found, budget = _result('pickle'), _Acc(), False, MAX_BYTES
    f.seek(0)
    try:
        with tarfile.open(fileobj=_CappedReads(f), mode='r:') as tar:
            for m in tar:
                name = m.name[2:] if m.name.startswith('./') else m.name
                if name not in TAR_PARTS:
                    continue
                found = True
                if not m.isreg() or budget <= 0:
                    continue
                data = tar.extractfile(m).read(min(m.size, budget))
                budget -= len(data)
                _walk_part(data, acc, multi=True)
    except Exception as e:  # noqa: BLE001  damaged, cut off or crafted
        log.debug('tar walk stopped: %s', e)
        found = True  # what is behind this point is not known
    if not found:
        return None
    res['error'] = 'This is PyTorch\'s old tar format, or looks like it: only part of it could be checked.'
    return _finish(res, acc)


def _scan(path: str) -> dict:
    """One file can be read as a tar by torch.load and as a plain pickle by pickle.load: then both are looked at."""
    try:
        with open(path, 'rb') as f:
            head = f.read(PROBE_BYTES)
            if head[:4] == b'PK\x03\x04' or head[:4] == b'PK\x05\x06':
                return _scan_zip(path)
            tar = _scan_tar(f, head[:tarfile.BLOCKSIZE])
            f.seek(len(head))
            raw = _scan_raw(f, head)
    except OSError as e:
        res = _result('unreadable')
        res['error'] = 'The file could not be read (%s).' % (e.strerror or e)
        return res
    if tar is None:
        return raw
    for kind in ('expected', 'dangerous', 'unknown'):
        tar[kind] = sorted(set(tar[kind]) | set(raw[kind]))
    for n in ('unresolved', 'reduce', 'build', 'checked_bytes'):
        tar[n] += raw[n]
    return tar


def _scan_raw(f, data: bytes) -> dict:
    """data: the file's first PROBE_BYTES, with f right behind them."""
    head = data[:64]
    size = os.fstat(f.fileno()).st_size
    # No header shortcut (safetensors, GGUF, ...): a file can carry such a header AND be a loadable pickle, so
    # only the walk decides. Protocol 0 and 1 pickles have no PROTO opcode, so whatever the first byte is, the
    # file is walked.
    over = whole = False  # the file goes on past MAX_BYTES; data is the whole budget's read
    state, probe = _probe(data)
    # Not decided on the first 64 KiB (a long first value can hide what follows it): look again with the full
    # budget. Random bytes whose first byte is no opcode stay cheap: they are not read further.
    if (state != 'ok' and size > len(data) and head
            and (state == 'more' or head[0] in _FIRST_BYTES)):
        # read again from the start: adding to the first bytes would hold old, new and joined at once
        f.seek(0)
        data = b''
        data = f.read(MAX_BYTES)
        over = len(data) == MAX_BYTES and bool(f.read(1))
        whole = True
        state, probe = _probe(data)
    # A pickle: it reaches a STOP. A file whose walk met any reference, EXT, call or BUILD before it broke is
    # reported as a damaged pickle, and so is one that starts with PROTO. Anything else (random bytes) is not
    # a pickle; so is a safetensors/GGUF-shaped file whose walk broke having met no global at all.
    if (state != 'ok' and not (state == 'more' and size > MAX_BYTES)
            and ((not _has_proto(head) and not _saw_anything(probe))
                 or (_container_header(head, size) and not probe.refs and not probe.unresolved))):
        return _result('not-pickle')
    if state == 'ok' and not whole:
        # A walk that ends before the end of the first bytes (raw tensors behind the pickles) reads the same
        # bytes and decides the same with the whole file in memory: the rest is not read at all. Tried on what
        # is in memory, then on 1 MiB; not on more, as each try walks a bigger pickle once more.
        for step in (PROBE_BYTES, 1024 * 1024):
            step = min(step, MAX_BYTES)
            if len(data) < step:
                data += f.read(step - len(data))
            if len(data) >= min(size, MAX_BYTES + 1):
                break
            acc = _Acc()
            error = _walk_part(data, acc, multi=True)
            if acc.pos < len(data):
                res = _result('pickle')
                res['error'] = error
                return _finish(res, acc)
    if not whole and len(data) < min(size, MAX_BYTES + 1):
        f.seek(0)
        data = b''  # dropped first, so only one copy of the file is held
        data = f.read(MAX_BYTES)
        over = len(data) == MAX_BYTES and bool(f.read(1))
    res = _result('pickle')
    acc = _Acc()
    truncated = over or len(data) > MAX_BYTES  # the second: the first read alone was already past the budget
    res['error'] = _walk_part(data[:MAX_BYTES], acc, multi=True, truncated=truncated)
    return _finish(res, acc)


def _zip_directory_moved(path: str, start: int) -> bool:
    """zipfile works out where the directory starts (`start`) from its size; PyTorch goes by the offset in the end record.
    True when the two differ, so the entries listed here may not be the ones PyTorch loads."""
    with open(path, 'rb') as f:
        size = f.seek(0, os.SEEK_END)
        base = max(0, size - (1 << 16) - 22 - 20)  # the longest comment, the end record and the zip64 locator
        f.seek(base)
        tail = f.read()
        end = tail.rfind(b'PK\x05\x06')
        if end < 0 or len(tail) - end < 22:
            return True
        offset = struct.unpack_from('<L', tail, end + 16)[0]
        if end >= 20 and tail[end - 20:end - 16] == b'PK\x06\x07':  # zip64: its locator says where the real record is
            record = struct.unpack_from('<Q', tail, end - 12)[0]
            if record != base + end - 20 - 56:  # zipfile reads the one right before the locator
                return True
            f.seek(record)
            data = f.read(56)
            if len(data) < 56 or data[:4] != b'PK\x06\x06':
                return True
            offset = struct.unpack_from('<Q', data, 48)[0]
    return offset != start


def _scan_zip(path: str) -> dict:
    res = _result('zip')
    acc = _Acc()
    errors: list[str] = []
    try:
        with zipfile.ZipFile(path) as zf:
            if _zip_directory_moved(path, zf.start_dir):
                errors.append('The zip\'s directory is not where the file says, so PyTorch may load other parts than the '
                              'ones checked.')
            # zipfile takes an entry's name from an extra field when there is one; PyTorch goes by the plain name
            def names(zi: zipfile.ZipInfo) -> list[str]:
                return [n.lower() for n in (zi.filename, zi.orig_filename)]

            parts = [zi for zi in zf.infolist() if any(n.endswith('.pkl') for n in names(zi))]
            if not parts and not errors:
                return _result('not-pickle')
            # the parts a loader reads first go first, so neither the part cap nor the byte budget can skip them
            parts.sort(key=lambda zi: not any(n.replace('\\', '/').rsplit('/', 1)[-1] in ('data.pkl', 'constants.pkl')
                                              for n in names(zi)))
            if len(parts) > MAX_ZIP_PICKLES:
                errors.append('The zip holds %d pickle parts; only the first %d were checked.'
                              % (len(parts), MAX_ZIP_PICKLES))
                parts = parts[:MAX_ZIP_PICKLES]
            budget = MAX_BYTES  # one budget for the whole file, shared by all its pickle parts
            for zi in parts:
                if zi.file_size > budget:
                    errors.append(_too_large())
                    continue  # this part is not read; the budget left still covers the smaller parts
                try:
                    with zf.open(zi) as part:
                        data = part.read(budget + 1)
                except Exception as e:  # noqa: BLE001  bad CRC, encrypted, unsupported compression
                    log.debug('zip part unreadable: %s', e)
                    errors.append('A part of the zip could not be read.')
                    continue
                if len(data) > budget:
                    errors.append(_too_large())
                    break  # the part lied about its size and used up the budget: the rest is not read
                budget -= len(data)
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
