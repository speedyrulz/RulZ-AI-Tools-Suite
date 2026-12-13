"""0.2.2 P4: the GGUF reader walks a long string array from 1 MiB blocks held in memory instead of one seek+read per
string. The results and the errors must be the same as the old per-string reader for every input, valid or damaged:
the old walker is copied here as the reference and both are run on generated files."""
import random
import struct

import pytest

from rulz_model_library import headers
from rulz_model_library.headers import GGUF_BUDGET, HeaderError, _GGUF_FIXED, _Budget, _gguf_read, read_gguf

BLOCK = 1 << 20


def _ref_skip_array(f, etype: int, count: int) -> None:
    """The reader as it was before 0.2.2 (one seek+read per string)."""
    if etype in _GGUF_FIXED:
        f.skip(count * _GGUF_FIXED[etype])
        return
    if etype == 8:
        for _ in range(count):
            (n,) = struct.unpack('<Q', _gguf_read(f, 8))
            if n > headers.MAX_GGUF_STRING:  # the same sanity check as _gguf_string (audit B13)
                raise HeaderError('GGUF string length is not sane')
            f.skip(n)
            if f.tell() > GGUF_BUDGET:
                raise _Budget()
        return
    raise HeaderError('unsupported GGUF array of type %d' % etype)


def _s(b: bytes) -> bytes:
    return struct.pack('<Q', len(b)) + b


def _kv_str(key: str, val: str) -> bytes:
    return _s(key.encode()) + struct.pack('<I', 8) + _s(val.encode())


def _kv_array(key: str, etype: int, count: int, data: bytes) -> bytes:
    return _s(key.encode()) + struct.pack('<IIQ', 9, etype, count) + data


def _gguf(kvs, pad: bytes = b'') -> bytes:
    return b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 3, len(kvs)) + b''.join(kvs) + pad


def _strings(lengths, fill=b'a') -> bytes:
    return b''.join(struct.pack('<Q', n) + fill * n for n in lengths)


def _file(kvs, tail=True):
    """(bytes, offset of the end of the array kv). The array kv is the second one; a string kv follows when tail."""
    first = _kv_str('general.name', 'Synthetic')
    parts = [first, kvs]
    if tail:
        parts.append(_kv_str('general.after', 'tail'))
    head = len(b'GGUF') + 4 + 16
    end = head + len(first) + len(kvs)
    return _gguf(parts), end


def _outcome(path, skip):
    """('ok', result) or ('err', type name, message) with the given array walker."""
    orig = headers._gguf_skip_array
    if skip is not None:
        headers._gguf_skip_array = skip
    try:
        try:
            return ('ok', read_gguf(path))
        except Exception as e:  # noqa: BLE001 - the type is part of what is compared
            return ('err', type(e).__name__, str(e))
    finally:
        headers._gguf_skip_array = orig


def _same(tmp_path, data: bytes, name='x.gguf'):
    p = tmp_path / name
    p.write_bytes(data)
    old = _outcome(p, _ref_skip_array)
    new = _outcome(p, None)
    assert new == old, 'file %s (%d bytes): old %r, new %r' % (name, len(data), old, new)
    return new


def _cut_positions(data: bytes, array_start: int, array_end: int, sample: int, seed: int, extra=()):
    rnd = random.Random(seed)
    pos = {0, 1, 3, 4, 7, 8, 12, 20, 24, array_start - 9, array_start - 8, array_start - 1, array_start,
           array_start + 1, array_start + 7, array_start + 8, array_start + 9,
           array_end - 9, array_end - 8, array_end - 1, array_end, array_end + 1, len(data) - 1}
    k = 1
    while array_start + k * BLOCK < len(data):
        for d in (-9, -8, -7, -1, 0, 1, 7, 8, 9):
            pos.add(array_start + k * BLOCK + d)
        k += 1
    pos.update(extra)
    for _ in range(sample):
        pos.add(rnd.randrange(0, len(data)))
    return sorted(p for p in pos if 0 <= p <= len(data))


def _small_cuts(data: bytes, array_start: int):
    """Every position of a small file around the array and its ends, and every 5th one elsewhere (Windows file
    writes are slow, so a thousand writes per test would take a minute)."""
    near = set(range(max(0, array_start - 30), min(len(data), array_start + 30) + 1))
    near.update(range(len(data) - 40, len(data) + 1))
    near.update(range(0, len(data) + 1, 5))
    return sorted(p for p in near if 0 <= p <= len(data))


def _array_file(lengths, etype=8, tail=True):
    """A file with one string-array kv; returns (data, array data start, array end)."""
    body = _strings(lengths)
    kv = _kv_array('tokenizer.ggml.tokens', etype, len(lengths), body)
    data, end = _file(kv, tail)
    return data, end - len(body), end


# ---------------------------------------------------------------- identical results on valid files

@pytest.mark.parametrize('lengths', [
    [],
    [0],
    [1],
    [5, 0, 1, 12, 300],
    [0] * 200,
    [1] * 100,
    [3] * 70000,
    [(i * 7) % 23 for i in range(32000)],
    [(i * 13) % 31 for i in range(152000)],
    [(i * 13) % 31 for i in range(152000)] + [1, 2, 0, 3],
])
def test_string_arrays_give_the_same_result(tmp_path, lengths):
    data, _, _ = _array_file(lengths)
    outcome = _same(tmp_path, data)
    assert outcome[0] == 'ok'
    assert outcome[1]['metadata']['general.name'] == 'Synthetic'
    assert outcome[1]['metadata']['general.after'] == 'tail'


def test_vocabulary_with_merges_gives_the_same_result(tmp_path):
    vocab = _kv_array('tokenizer.ggml.tokens', 8, 152000, _strings([(i * 13) % 31 for i in range(152000)]))
    merges = _kv_array('tokenizer.ggml.merges', 8, 150000, _strings([5 + (i % 9) for i in range(150000)]))
    data = _gguf([_kv_str('general.name', 'Synthetic'), vocab, merges, _kv_str('general.after', 'tail')])
    outcome = _same(tmp_path, data)
    assert outcome[0] == 'ok' and outcome[1]['metadata']['general.after'] == 'tail'


def test_long_strings_and_strings_over_the_block_edge(tmp_path):
    # a long string, then ones whose length field starts just before, on and just after the 1 MiB edge
    for k in range(-3, 14):
        first = BLOCK - 8 - k  # the second length field then starts at BLOCK - k
        data, _, _ = _array_file([first, 3, 9, 2, 0, 5])
        assert _same(tmp_path, data, 'edge%d.gguf' % k)[0] == 'ok'
    # strings longer than a whole block, one after the other
    data, _, _ = _array_file([BLOCK + 5, BLOCK, 7, 2 * BLOCK + 1, 4])
    assert _same(tmp_path, data)[0] == 'ok'
    # many small strings so that a length field lands on each of many block edges
    rnd = random.Random(5)
    data, _, _ = _array_file([rnd.randrange(0, 90) for _ in range(60000)] + [BLOCK - 40] + [2] * 50)
    assert _same(tmp_path, data)[0] == 'ok'


@pytest.mark.parametrize('etype', sorted(_GGUF_FIXED))
def test_every_fixed_size_array_type(tmp_path, etype):
    size = _GGUF_FIXED[etype]
    kv = _kv_array('x.arr', etype, 100, b'\x01' * (100 * size))
    data, end = _file(kv)
    assert _same(tmp_path, data)[0] == 'ok'
    for cut in _small_cuts(data, end - 100 * size):
        _same(tmp_path, data[:cut], 'cut.gguf')


@pytest.mark.parametrize('etype', [9, 13, 99])
def test_nested_and_unsupported_array_types(tmp_path, etype):
    kv = _kv_array('x.arr', etype, 100, b'\x00' * 800)
    data, _ = _file(kv)
    out = _same(tmp_path, data)
    assert out[0] == 'err' and 'unsupported GGUF array' in out[2]
    for cut in _small_cuts(data, len(data) - 800 - len(_kv_str('general.after', 'tail'))):
        _same(tmp_path, data[:cut], 'cut.gguf')


def test_small_arrays_still_read_in_full(tmp_path):
    kv = _kv_array('x.names', 8, 3, _strings([1, 2, 3], b'z'))
    data, _ = _file(kv)
    out = _same(tmp_path, data)
    assert out[1]['metadata']['x.names'] == ['z', 'zz', 'zzz']


# ---------------------------------------------------------------- identical errors on damaged files

def test_every_cut_of_a_small_string_array(tmp_path):
    data, start, _ = _array_file([0, 1, 5, 0, 12, 3] * 12)  # 72 strings: the skip path
    for cut in _small_cuts(data, start):
        _same(tmp_path, data[:cut], 'cut.gguf')


@pytest.mark.parametrize('lengths, seed', [
    ([(i * 13) % 31 for i in range(32000)], 1),
    ([(i * 13) % 31 for i in range(152000)], 2),
    ([2000] * 1500 + [0, 1] * 300, 3),
    ([BLOCK - 8 - 4, 3, 9, 2, 0, 5] * 3, 4),
    ([BLOCK + 5, BLOCK, 7, 2 * BLOCK + 1, 4], 5),
])
def test_cut_files_give_the_same_error(tmp_path, lengths, seed):
    data, start, end = _array_file(lengths)
    # also the start of every string that is near a block edge, and the middle of a length field
    extra, off = [], start
    for n in lengths:
        if off % BLOCK < 40 or (off - start) % BLOCK < 40:
            extra += [off, off + 4, off + 8, off + 8 + n]
        off += 8 + n
        if off > len(data):
            break
    for cut in _cut_positions(data, start, end, 12, seed, extra[:24]):
        _same(tmp_path, data[:cut], 'cut.gguf')


def test_string_length_past_the_end_of_the_file(tmp_path):
    for bad in (6, 2000000, 2 ** 62, 2 ** 63 + 1, 2 ** 64 - 1):
        body = _strings([5, 0, 3]) + struct.pack('<Q', bad) + b'abc'
        kv = _kv_array('tokenizer.ggml.tokens', 8, 100, body)
        data, _ = _file(kv)
        out = _same(tmp_path, data)
        assert out[0] == 'err'
        # past the 64 MiB sanity limit the length itself is refused; below it the walk may read on into the bytes
        # after the file and meet an insane length there first (audit B13)
        assert ('not sane' in out[2]) if bad > headers.MAX_GGUF_STRING else ('cut off' in out[2] or 'not sane' in out[2])


def test_a_count_larger_than_the_strings_present(tmp_path):
    body = _strings([3, 4, 5])
    for count in (65, 100, 10 ** 6, 2 ** 40):
        kv = _kv_array('tokenizer.ggml.tokens', 8, count, body)
        data, _ = _file(kv, tail=False)
        assert _same(tmp_path, data)[0] == 'err'


def test_string_length_past_the_budget(tmp_path):
    # a string that reaches past GGUF_BUDGET in a file long enough to hold it: the budget stops the read
    end0 = _file(_kv_array('tokenizer.ggml.tokens', 8, 100, struct.pack('<Q', 0)))[1]
    n = GGUF_BUDGET + 100 - end0
    kv = _kv_array('tokenizer.ggml.tokens', 8, 100, struct.pack('<Q', n) + b'\0' * n)
    data, _ = _file(kv)
    out = _same(tmp_path, data, 'long.gguf')
    assert out[0] == 'ok' and 'general.after' not in out[1]['metadata']
    # the same, in a file that ends before the string does
    out = _same(tmp_path, data[:GGUF_BUDGET - 50], 'short.gguf')
    assert out[0] == 'err' and 'cut off' in out[2]
    # a string length beyond everything
    kv = _kv_array('tokenizer.ggml.tokens', 8, 100, struct.pack('<Q', GGUF_BUDGET * 4) + b'\0' * 1000)
    data, _ = _file(kv)
    assert _same(tmp_path, data)[0] == 'err'


def test_array_ending_exactly_at_the_budget_and_one_past(tmp_path):
    lengths_small = [10, 20] * 34  # 68 strings, then the last one: 69 (over 64, so the array is skipped)
    body0 = _strings(lengths_small) + struct.pack('<Q', 0)
    end0 = _file(_kv_array('tokenizer.ggml.tokens', 8, 69, body0))[1]
    for delta, tail_read in ((0, True), (1, False), (-1, True), (-9, True), (-8, True)):
        # the last string ends at BUDGET + delta; the kv after it is read only when that is not past BUDGET
        last = GGUF_BUDGET + delta - end0
        body = _strings(lengths_small) + struct.pack('<Q', last) + b'\0' * last
        kv = _kv_array('tokenizer.ggml.tokens', 8, 69, body)
        data, end = _file(kv)
        assert end == GGUF_BUDGET + delta
        out = _same(tmp_path, data, 'budget.gguf')
        assert out[0] == 'ok'
        assert ('general.after' in out[1]['metadata']) is tail_read, (delta, out)
    # and a cut-off at the same places
    cut_data = data
    for cut in (GGUF_BUDGET - 9, GGUF_BUDGET - 1, GGUF_BUDGET, GGUF_BUDGET + 1, len(cut_data) - 1):
        _same(tmp_path, cut_data[:cut], 'budget-cut.gguf')


def test_the_budget_stops_in_the_middle_of_a_long_array(tmp_path):
    # many strings, more than fit in the budget: the walk stops there, the rest of the file is never looked at
    lengths = [1000] * 20000  # about 20 MB
    data, _, _ = _array_file(lengths)
    out = _same(tmp_path, data)
    assert out[0] == 'ok' and 'general.after' not in out[1]['metadata']


# ---------------------------------------------------------------- far fewer reads (fails on the old reader)

class _CountingFile:
    def __init__(self, f, counts):
        self._f = f
        self._counts = counts

    def read(self, *a):
        self._counts['read'] += 1
        return self._f.read(*a)

    def seek(self, *a):
        self._counts['seek'] += 1
        return self._f.seek(*a)

    def tell(self):
        return self._f.tell()

    def fileno(self):
        return self._f.fileno()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self._f.close()
        return False


def test_a_big_vocabulary_is_not_read_one_string_at_a_time(tmp_path, monkeypatch):
    vocab = _kv_array('tokenizer.ggml.tokens', 8, 152000, _strings([(i * 13) % 31 for i in range(152000)]))
    merges = _kv_array('tokenizer.ggml.merges', 8, 150000, _strings([5 + (i % 9) for i in range(150000)]))
    data = _gguf([_kv_str('general.name', 'Synthetic'), vocab, merges, _kv_str('general.after', 'tail')])
    p = tmp_path / 'big.gguf'
    p.write_bytes(data)
    counts = {'read': 0, 'seek': 0}
    real_open = open

    def counting_open(*a, **k):
        return _CountingFile(real_open(*a, **k), counts)

    monkeypatch.setattr(headers, 'open', counting_open, raising=False)
    out = read_gguf(p)
    assert out['metadata']['general.after'] == 'tail'
    total = counts['read'] + counts['seek']
    # 300,000 strings: the old reader made over 600,000 calls; the new one reads blocks of 1 MiB (a handful)
    assert total < 300, counts
