"""What is inside a ``.safetensors`` file on the Hub, from its header alone.

A safetensors file starts with 8 bytes (the header's length, little endian), then a JSON header: one entry per tensor
(dtype, shape, data_offsets) and ``__metadata__``, where trainers note how the file was made. Only those bytes are
read, with ranged requests; the weights are never downloaded. huggingface_hub's own reader takes a whole answer into
memory (a server that ignores the range would send the whole file) and knows no buckets, hence this one.

The file is untrusted: every number, name and length in it is checked before it is used.

Blocking I/O: call from a worker thread (``nicegui.run.io_bound``)."""

from __future__ import annotations

import itertools
import json
import posixpath
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple
from urllib.parse import quote

import httpx2
from huggingface_hub import errors as hf_errors
from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status

from . import hub

MAX_HEADER = 25_000_000  # the limit huggingface_hub uses too
FIRST_BYTES = 100_001  # almost every header fits, so most files take one request
MAX_INDEX = 25_000_000
MAX_PARTS = 1000
WORKERS = 4  # part headers read at the same time
# Across all parts of one model, so that hundreds of huge headers cannot fill the memory.
MAX_TOTAL_HEADER = 200_000_000
MAX_TOTAL_TENSORS = 1_000_000
MAX_FIELDS = 10_000  # training info entries kept
MAX_DIMS = 64
MAX_NUMBER = 2 ** 63 - 1
SORT_CHARS = 500  # names are sorted by their beginning: a hostile name can be megabytes long

TOO_SHORT = 'This file is too short to be a safetensors file.'
CUT_SHORT = 'The file ends inside its header: it is cut short or not a safetensors file.'

_SHARD = re.compile(r'^(?P<prefix>.*)-(?P<num>[0-9]{1,9})-of-(?P<count>[0-9]{1,9})\.safetensors$', re.I | re.S)
_INDEX = re.compile(r'\.safetensors\.index(\.[^./\\]+)?\.json$', re.I)
_DIGITS = re.compile(r'[0-9]+')


class HeaderError(Exception):
    """The file cannot be shown; the text says why, in words for the user."""


class Cancelled(Exception):
    """The dialog that asked was closed."""


class Tensor(NamedTuple):
    name: str
    dtype: str
    shape: tuple[int, ...]
    params: int
    size: int  # bytes in the file


@dataclass
class Header:
    tensors: list[Tensor]
    metadata: dict[str, str]
    length: int  # of the JSON, in bytes
    too_long: bool  # the tensors need more bytes than the file has
    more_fields: bool = False  # there were more than MAX_FIELDS


@dataclass
class Summary:
    """One file, or all parts of a model added up."""
    tensors: list[Tensor] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    params: int = 0
    size: int = 0
    header_bytes: int = 0
    parts: int = 1
    parts_read: int = 0
    missing: list[str] = field(default_factory=list)  # parts that are not there
    unread: list[tuple[str, str]] = field(default_factory=list)  # (part, why)
    short_files: int = 0
    absent: list[str] = field(default_factory=list)  # tensors the index lists that no part has
    odd_count: str = ''  # the parts' names speak of another number of parts
    more_fields: bool = False
    note: str = ''
    dtypes: list[tuple[str, int, int, int]] = field(default_factory=list)  # (dtype, parameters, bytes, tensors)

    @property
    def complete(self) -> bool:
        return self.parts_read == self.parts and not self.absent and not self.odd_count

    def add(self, header: Header) -> None:
        self.tensors += header.tensors
        for key, value in header.metadata.items():
            if len(self.metadata) >= MAX_FIELDS and key not in self.metadata:
                self.more_fields = True
                break
            self.metadata.setdefault(key, value)
        self.more_fields |= header.more_fields
        self.header_bytes += header.length
        self.parts_read += 1
        self.short_files += header.too_long

    def finish(self) -> Summary:
        """Totals and order, once all parts are in."""
        by_dtype: dict[str, list[int]] = {}
        for t in self.tensors:
            sums = by_dtype.get(t.dtype)
            if sums is None:
                sums = by_dtype[t.dtype] = [0, 0, 0]
            sums[0] += t.params
            sums[1] += t.size
            sums[2] += 1
        self.dtypes = sorted(((d, *s) for d, s in by_dtype.items()), key=lambda x: (-x[1], x[0]))
        self.params = sum(x[1] for x in self.dtypes)
        self.size = sum(x[2] for x in self.dtypes)
        self.tensors.sort(key=_order)
        self.metadata = dict(sorted(self.metadata.items()))
        return self


def _order(t: Tensor) -> str:
    """layers.2 before layers.10."""
    return _DIGITS.sub(lambda m: m[0].zfill(12), t.name[:SORT_CHARS])


def _clean(text: str) -> str:
    """Half a surrogate pair ("\\ud800" in the JSON) cannot be sent to the page."""
    if text.isascii():
        return text
    return text.encode('utf-8', 'replace').decode('utf-8')


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + '...'


def _int(text: str) -> int:
    if len(text) > 20:  # no size or shape is longer, and a number of millions of digits takes minutes to parse
        raise ValueError('number too long')
    return int(text)


# Headers are parsed one at a time: a hostile one takes several hundred MB while it is parsed.
_parse_lock = threading.Lock()


def parse_header(raw: bytes, data_size: int | None = None) -> Header:
    """The JSON part of a header. ``data_size``: the bytes behind it in the file, when known."""
    with _parse_lock:
        try:
            obj = json.loads(raw.decode('utf-8', 'replace'), parse_int=_int)
        except (ValueError, RecursionError):
            raise HeaderError('The header is not valid JSON, so this is not a usable safetensors file.') from None
        if not isinstance(obj, dict):
            raise HeaderError('The header is not a list of tensors, so this is not a usable safetensors file.')
        metadata: dict[str, str] = {}
        noted = obj.pop('__metadata__', None)
        more_fields = False
        if isinstance(noted, dict):
            metadata = {_clean(k): _clean(v if isinstance(v, str) else _as_json(v))
                        for k, v in itertools.islice(noted.items(), MAX_FIELDS)}
            more_fields = len(noted) > MAX_FIELDS
        elif noted is not None:
            metadata = {'__metadata__': _clean(_as_json(noted))}
        tensors: list[Tensor] = []
        dtypes: dict[str, str] = {}  # one string per dtype, not one per tensor
        end = 0
        for name, info in obj.items():
            tensor = _tensor(name, info, dtypes)
            end = max(end, info['data_offsets'][1])
            tensors.append(tensor)
    return Header(tensors, metadata, len(raw), data_size is not None and end > data_size, more_fields)


def _as_json(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (ValueError, RecursionError):
        return '(a value too deeply nested to show)'


def _tensor(name: str, info: object, dtypes: dict[str, str]) -> Tensor:
    def bad() -> HeaderError:
        return HeaderError(f'The header is damaged: tensor "{clip(_clean(name), 100)}" has no valid type, shape and '
                           'position.')

    if not isinstance(info, dict):
        raise bad()
    dtype, shape, offsets = info.get('dtype'), info.get('shape'), info.get('data_offsets')
    if not (isinstance(dtype, str) and isinstance(shape, list) and len(shape) <= MAX_DIMS
            and isinstance(offsets, list) and len(offsets) == 2
            and all(type(x) is int and 0 <= x <= MAX_NUMBER for x in offsets) and offsets[0] <= offsets[1]):
        raise bad()
    params = 1
    for n in shape:
        if type(n) is not int or not 0 <= n <= MAX_NUMBER:
            raise bad()
        params *= n
        if params > MAX_NUMBER:  # checked on the way: a list of huge numbers must not be multiplied out
            raise bad()
    known = dtypes.get(dtype)
    if known is None:
        known = dtypes[dtype] = clip(_clean(dtype), 40)
    return Tensor(_clean(name), known, tuple(shape), params, offsets[1] - offsets[0])


# ---------------------------------------------------------------- reading from the Hub

def _request(fs: hub.RemoteFS, path: str, revision: str | None) -> dict:
    """URL and headers of one file, with the token the app's other requests send. A redirect to another host (the CDN)
    drops the token: the HTTP library does that."""
    a = fs.api
    if not fs.is_bucket:
        return hub._file_request(a, fs.kind, fs.repo_id, path, revision)
    return {'url': f'{a.endpoint.rstrip("/")}/buckets/{fs.repo_id}/resolve/{quote(path)}',
            'headers': build_hf_headers(token=a.token, library_name=a.library_name,
                                        library_version=a.library_version),
            'bucket': True}


def _check(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise Cancelled


def _get(request: dict, start: int, end: int, cancel: threading.Event,
         wanted: Callable[[bytearray], int]) -> tuple[bytearray, int | None, bool]:
    """Bytes ``start``..``end`` of a file, its full size (None if the server does not say) and whether the server kept
    to the range. A server that ignores it sends the whole file: then only as many bytes as ``wanted(so far)`` says
    are taken, and the connection is dropped."""
    _check(cancel)
    headers = {**request['headers'], 'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
    data = bytearray()
    try:
        with get_session().stream('GET', request['url'], headers=headers) as r:
            if r.status_code == 416:
                raise HeaderError(TOO_SHORT)
            try:
                hf_raise_for_status(r)
            except hf_errors.RepositoryNotFoundError:
                if not request.get('bucket'):  # the library calls a bucket's 401 a missing repository
                    raise
                raise hf_errors.BucketNotFoundError('Bucket not found.', response=r) from None
            if r.headers.get('content-encoding', 'identity').lower() != 'identity':
                raise HeaderError('The server sent the file compressed, so its header cannot be read.')
            partial = r.status_code == 206
            total = None
            skip = 0
            if partial:
                m = re.fullmatch(r'bytes ([0-9]{1,19})-[0-9]{1,19}/([0-9]{1,19}|\*)',
                                 r.headers.get('content-range', ''))
                if not m or int(m[1]) != start:
                    raise HeaderError('The server sent another part of the file than was asked for.')
                total = None if m[2] == '*' else int(m[2])
            else:
                skip = start
                length = r.headers.get('content-length', '')
                total = int(length) if re.fullmatch('[0-9]{1,19}', length) else None
            # The raw bytes: decoding would let a small answer grow to any size.
            for chunk in r.iter_raw(65536):
                _check(cancel)
                if skip:
                    chunk, skip = chunk[skip:], max(0, skip - len(chunk))
                data += chunk
                limit = end - start + 1 if partial else wanted(data)
                if len(data) >= limit:
                    del data[limit:]
                    break
    except httpx2.TimeoutException:
        raise  # friendly_error has words for it
    except httpx2.TransportError:
        raise HeaderError('Could not reach the Hugging Face Hub. Check your connection and try again.') from None
    return data, total, partial


def _wanted(data: bytearray) -> int:
    if len(data) < 8:
        return 8
    length = int.from_bytes(data[:8], 'little')
    return 8 + length if length <= MAX_HEADER else 8


def read_header(request: dict, cancel: threading.Event) -> Header:
    """One file's header: 100 KB at once, and the rest in a second request when it is longer."""
    data, total, partial = _get(request, 0, FIRST_BYTES - 1, cancel, _wanted)
    if len(data) < 8:
        raise HeaderError(TOO_SHORT)
    length = int.from_bytes(data[:8], 'little')
    if length > MAX_HEADER:
        raise HeaderError(f'The file says its header is {hub.human_size(length)}; at most 25 MB is read. It is damaged '
                          'or not a safetensors file.')
    need = 8 + length
    if total is not None and need > total:
        raise HeaderError(CUT_SHORT)
    if len(data) < need and partial:
        more, again, _ = _get(request, len(data), need - 1, cancel, lambda _: need - len(data))
        if total is not None and again is not None and again != total:
            raise HeaderError('The file changed while it was read. Try again.')
        data += more
    if len(data) < need:
        raise HeaderError(CUT_SHORT)
    _check(cancel)
    return parse_header(bytes(data[8:need]), None if total is None else total - need)


def read_file(fs: hub.RemoteFS, path: str, cancel: threading.Event, progress: dict | None = None) -> Summary:
    summary = Summary()
    summary.add(read_header(_request(fs, path, fs.revision), cancel))
    return summary.finish()


# ---------------------------------------------------------------- models split over several files

def is_index(name: str) -> bool:
    return bool(_INDEX.search(name))


def is_part(name: str) -> bool:
    m = _SHARD.match(posixpath.basename(name))
    return bool(m) and 1 <= int(m['num']) <= int(m['count']) and int(m['count']) > 1


def index_names(shard: str) -> list[str]:
    """The index files that may belong to a shard: model-00001-of-00002.safetensors, or with a variant
    model.fp16-00001-of-00002.safetensors beside model.safetensors.index.fp16.json."""
    prefix = _SHARD.match(posixpath.basename(shard))['prefix']
    names = [f'{prefix}.safetensors.index.json']
    base, dot, variant = prefix.rpartition('.')
    if dot and base:
        names.append(f'{base}.safetensors.index.{variant}.json')
    return [hub.join(posixpath.dirname(shard), n) for n in names]


def part_path(folder: str, name: object) -> str:
    """Where a part named by an index is. Only files in the index's folder or below it."""
    if not isinstance(name, str) or not name.lower().endswith('.safetensors'):
        raise HeaderError('The index names a part that is not a .safetensors file.')
    if '\\' in name or re.match('[A-Za-z]:', name) or any(p in ('', '.', '..') for p in name.split('/')):
        raise HeaderError(f'The index names a part outside its own folder ("{clip(_clean(name), 100)}"), so it is '
                          'not used.')
    return hub.join(folder, _clean(name))


def read_index(request: dict, folder: str, cancel: threading.Event) -> tuple[list[str], set[str]]:
    """(the paths of the parts an index file names, the tensors it lists)."""
    data, total, _ = _get(request, 0, MAX_INDEX, cancel, lambda _: MAX_INDEX + 1)
    if len(data) > MAX_INDEX or (total or 0) > MAX_INDEX:
        raise HeaderError('The index file is larger than 25 MB, so it is not read.')
    with _parse_lock:
        try:
            weights = json.loads(data.decode('utf-8-sig', 'replace'), parse_int=_int)['weight_map']
            names, listed = set(weights.values()), {_clean(t) for t in weights}
        except (ValueError, RecursionError, KeyError, TypeError, AttributeError):
            raise HeaderError('The index file is damaged: it has no list of parts.') from None
    if not names:
        raise HeaderError('The index file names no parts.')
    if len(names) > MAX_PARTS:
        raise HeaderError(f'The index names {len(names):,} parts; more than {MAX_PARTS:,} are not added up.')
    return sorted(part_path(folder, n) for n in names), listed


def _find_parts(fs: hub.RemoteFS, path: str, revision: str | None, cancel: threading.Event
                ) -> tuple[list[str], set[str], str]:
    """(part paths, the tensors the index lists, note) for a shard or an index file."""
    folder = posixpath.dirname(path)
    if is_index(path):
        return *read_index(_request(fs, path, revision), folder, cancel), ''
    for index in index_names(path):
        try:
            parts, listed = read_index(_request(fs, index, revision), folder, cancel)
        except (hf_errors.EntryNotFoundError, hf_errors.RemoteEntryNotFoundError):
            continue
        if path in parts:  # else it is the index of another model in the same folder
            return parts, listed, ''
    name = posixpath.basename(path)
    m = _SHARD.match(name)
    count = int(m['count'])
    if count > MAX_PARTS:
        raise HeaderError(f'The name says {count:,} parts; more than {MAX_PARTS:,} are not added up.')
    end = name[m.end('num'):]  # as written, with its zeros
    start = f'{hub.join(folder, m["prefix"])}-'
    parts = [f'{start}{i:0{len(m["num"])}d}{end}' for i in range(1, count + 1)]
    return parts, set(), 'No index file lists this part, so the parts are taken from the file names.'


def _odd_count(parts: list[str]) -> str:
    """What is odd when the names say "of 3" and the index lists two of them: it is an old or damaged index."""
    groups: dict[tuple[str, int], int] = {}
    for part in parts:
        if m := _SHARD.match(part):
            key = m['prefix'], int(m['count'])
            groups[key] = groups.get(key, 0) + 1
    for (_, count), listed in groups.items():
        if listed != count:
            return f'The names of the parts say that there are {count:,}, but the index lists {listed:,} of them.'
    return ''


def read_model(fs: hub.RemoteFS, path: str, cancel: threading.Event, progress: dict | None = None) -> Summary:
    """All parts of the model that ``path`` (a shard or an index file) belongs to, added up. Every file is read at
    one commit, so a push meanwhile cannot mix two versions (a bucket has no commits)."""
    revision = None if fs.is_bucket else fs.revision_sha()
    parts, listed, note = _find_parts(fs, path, revision, cancel)
    summary = Summary(parts=len(parts), note=note, odd_count=_odd_count(parts))
    headers: dict[str, Header] = {}
    size = tensors = 0
    progress = {} if progress is None else progress
    progress.update(done=0, total=len(parts))
    lock = threading.Lock()
    stop: list[str] = []  # why the remaining parts are not asked for

    def one(part: str) -> None:
        nonlocal size, tensors
        if stop:
            with lock:
                summary.unread.append((part, stop[0]))
            return
        try:
            header = read_header(_request(fs, part, revision), cancel)
        except Cancelled:
            raise
        except (hf_errors.EntryNotFoundError, hf_errors.RemoteEntryNotFoundError):
            with lock:
                summary.missing.append(part)
        except Exception as e:  # noqa: BLE001  (one bad part must not hide the others)
            why = hub.friendly_error(e)
            with lock:
                summary.unread.append((part, why))
                if getattr(getattr(e, 'response', None), 'status_code', None) in (401, 403, 429):
                    stop.append(why)  # the Hub would refuse the others too
        else:
            with lock:
                if (size + header.length > MAX_TOTAL_HEADER
                        or tensors + len(header.tensors) > MAX_TOTAL_TENSORS):
                    stop.append('The model\'s headers are too large to add up.')
                    summary.unread.append((part, stop[0]))
                else:
                    headers[part] = header
                    size += header.length
                    tensors += len(header.tensors)
        with lock:
            progress['done'] += 1

    hub.each(one, parts, workers=WORKERS)
    _check(cancel)
    for part in parts:  # in this order, not as they came: which training info is shown must not change
        if part in headers:
            summary.add(headers.pop(part))
    if summary.parts_read == summary.parts:
        summary.absent = sorted(listed.difference(t.name for t in summary.tensors))
    summary.missing.sort()
    summary.unread.sort()
    if not summary.parts_read:
        raise HeaderError(summary.unread[0][1] if summary.unread else 'None of the parts is there.')
    return summary.finish()


def search(tensors: list[Tensor], text: str, limit: int) -> tuple[int, list[Tensor]]:
    """(how many match, the first ``limit`` of them). Every word must be in the name or the type."""
    words = text.lower().split()[:20]
    if not words:
        return len(tensors), tensors[:limit]
    count, found = 0, []
    for t in tensors:
        hay = f'{t.name} {t.dtype}'.lower()
        if all(w in hay for w in words):
            count += 1
            if len(found) < limit:
                found.append(t)
    return count, found


def readable(value: str, limit: int) -> tuple[str, bool]:
    """(a metadata value as shown in full view, whether it is JSON): JSON objects and lists indented, cut at
    ``limit`` characters."""
    if value[:1] in ('{', '[') and len(value) <= 2_000_000:
        try:
            parsed = json.loads(value, parse_int=_int)
            out, size = [], 0
            # Piece by piece: deeply nested lists indent to many times their size.
            for piece in json.JSONEncoder(indent=2, ensure_ascii=False).iterencode(parsed):
                out.append(piece)
                size += len(piece)
                if size > limit:
                    break
            return _clean(''.join(out)[:limit]), True
        except (ValueError, RecursionError):
            pass
    return value[:limit], False
