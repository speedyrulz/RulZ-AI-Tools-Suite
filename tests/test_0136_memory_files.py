"""0.13.6: less memory while reading files, with the same results: safetensors headers, the header signature, the WSL
header pass, the pickle check and the Library table's rows."""

from __future__ import annotations

import asyncio
import builtins
import gc
import hashlib
import json
import pickle
import struct
import tracemalloc
import weakref

import pytest
from nicegui.testing import user_simulation

from rulz_model_library import headers, picklescan, scan, wsl
from rulz_model_library.config import Root
from test_ui_actions import _page
from test_ui_pages import FakeLibrary

MIB = 1024 * 1024
EVIL = b"cos\nsystem\n(S'x'\ntR."  # a protocol 0 pickle that calls os.system
SMALL = pickle.dumps(12345, 2)  # like the magic number an old PyTorch file starts with


def peak_of(call):
    gc.collect()
    tracemalloc.start()
    try:
        result = call()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# ------------------------------------------------------------------ safetensors headers

def write_header(path, header: dict, data: int = 0):
    body = json.dumps(header).encode('utf-8')
    path.write_bytes(struct.pack('<Q', len(body)) + body + bytes(data))
    return path


def test_a_large_header_is_not_held_as_bytes_and_text_while_it_is_parsed(tmp_path):
    path = write_header(tmp_path / 'big.safetensors', {'__metadata__': {'note': 'x' * (16 * MIB)}})
    got, peak = peak_of(lambda: headers.read_safetensors(path))
    assert got == {'metadata': {'note': 'x' * headers.META_VALUE_LIMIT + '…'}, 'tensors': {}}
    assert peak < 40 * MIB  # the text and the parsed string are 32 MiB; the raw bytes on top would be 48


def test_parsed_tensor_entries_are_released_as_they_are_read(tmp_path, monkeypatch):
    tensors = {'t%d' % i: {'dtype': 'F32', 'shape': [i], 'data_offsets': [0, 4]} for i in range(20)}
    path = write_header(tmp_path / 'a.safetensors', dict({'__metadata__': {'k': 'v'}}, **tensors), data=4)
    parsed = []
    real = json.loads
    monkeypatch.setattr(headers.json, 'loads', lambda *a, **k: parsed.append(real(*a, **k)) or parsed[-1])
    got = headers.read_safetensors(path)
    assert got == {'metadata': {'k': 'v'},
                   'tensors': {n: {'dtype': 'F32', 'shape': t['shape']} for n, t in tensors.items()}}
    assert [parsed[0][n] for n in tensors] == [None] * 20


def test_a_cut_off_file_is_still_found_by_the_last_tensor_offset(tmp_path):
    header = {'a': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 9]},
              'b': {'dtype': 'F32', 'shape': [1], 'data_offsets': [9, 10]}}
    with pytest.raises(headers.HeaderError, match='shorter than its header says'):
        headers.read_safetensors(write_header(tmp_path / 'cut.safetensors', header, data=9))


# ------------------------------------------------------------------ the header signature

def old_signature(meta, tensors):
    body = [[n, tensors[n].get('dtype'), tensors[n].get('shape')] for n in sorted(tensors)]
    return hashlib.sha1(json.dumps([meta, body], default=str).encode('utf-8')).hexdigest()


@pytest.mark.parametrize('count', [0, 1, 999, 1000, 1001, 2000, 3500])
def test_the_signature_is_the_sha1_of_the_whole_json_text(count):
    odd = [None, float('nan'), float('inf'), 'é中\ud800😀"\\\n', {'b': [1, {'c': -0.0}]}, 10 ** 30, {1, 2}]
    tensors = {'é.%d\udfff' % i: {'dtype': odd[i % len(odd)], 'shape': [i, odd[(i + 3) % len(odd)]]}
               for i in range(count)}
    for meta in ({}, {'ключ': 'värde', 'n': '1'}):
        got = headers.compact({'metadata': meta, 'tensors': tensors}, 'safetensors')
        assert got['sig'] == old_signature(meta, tensors)
        assert got['tensor_count'] == count


def test_the_signature_is_made_without_the_whole_text_in_memory():
    tensors = {'model.diffusion_model.block.%06d.weight' % i: {'dtype': 'F32', 'shape': [320, 320]}
               for i in range(30_000)}
    got, peak = peak_of(lambda: headers.compact({'metadata': {}, 'tensors': tensors}, 'safetensors'))
    assert got['sig'] == old_signature({}, tensors)
    assert peak < 8 * MIB  # the body list, the 2 MB text and its bytes took several times this


# ------------------------------------------------------------------ the WSL header pass

class Line(dict):
    """A dict that can be watched with a weak reference."""


def test_the_header_pass_keeps_paths_only_and_sends_the_same_bytes(monkeypatch):
    root = Root('w', 'WSL', 'wsl', '/home/u/models', 'custom')
    paths = ['/home/u/models/loras/é "%d"\n.safetensors' % i for i in range(50)]
    lines: list = []
    seen = {}

    def run_agent(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None, input_data=None):
        if args[0] == 'scan-list':
            for p in paths:
                line = Line(type='file', path=p, size=1, mtime=2.0, format='safetensors')
                lines.append(weakref.ref(line))
                on_line(line)
                del line
        else:
            gc.collect()
            seen['alive'] = sum(1 for r in lines if r() is not None)
            seen['data'] = bytes(input_data)
        on_line({'type': 'done', 'count': len(paths)})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', run_agent)
    assert scan._scan_wsl(root, 'Ubuntu', lambda rec: None, lambda *a: None, None, known=lambda key: None)
    assert seen['alive'] == 0
    assert seen['data'] == ''.join(json.dumps({'root': root.path, 'path': p}) + '\n' for p in paths).encode('ascii')


# ------------------------------------------------------------------ the pickle check

def count_reads(monkeypatch):
    total = [0]

    class Counted:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

        def read(self, *a):
            data = self.f.read(*a)
            total[0] += len(data)
            return data

        def __getattr__(self, name):
            return getattr(self.f, name)

    monkeypatch.setattr(picklescan, 'open', lambda *a, **k: Counted(builtins.open(*a, **k)), raising=False)
    return total


def found(dangerous, checked, error=''):
    return {'format': 'pickle', 'expected': [], 'dangerous': dangerous, 'unknown': [], 'unresolved': 0,
            'reduce': len(dangerous), 'build': 0, 'error': error, 'checked_bytes': checked}


@pytest.mark.parametrize('size, most', [(100_000, MIB), (900_000, MIB)])
def test_an_old_pytorch_file_is_not_read_whole(tmp_path, monkeypatch, size, most):
    pickles = SMALL + pickle.dumps(b'x' * size, 3) + EVIL
    path = tmp_path / 'old.pt'
    path.write_bytes(pickles + bytes(20 * MIB))  # raw tensor storage
    total = count_reads(monkeypatch)
    assert picklescan.scan(path) == found(['os.system'], len(pickles))
    assert total[0] <= most + 64


@pytest.mark.parametrize('size', [100_000, 3 * MIB // 2, 9 * MIB])
def test_a_dangerous_name_far_into_a_file_is_still_found(tmp_path, size):
    path = tmp_path / 'far.pt'
    pickles = SMALL + pickle.dumps(b'x' * size, 3) + EVIL
    for tail in (b'', bytes(2 * MIB)):
        path.write_bytes(pickles + tail)
        assert picklescan.scan(path) == found(['os.system'], len(pickles))
    inside = b'\x80\x03B' + struct.pack('<I', size) + b'x' * size + b'0' + EVIL  # inside one long first pickle
    path.write_bytes(inside + bytes(2 * MIB))
    assert picklescan.scan(path) == found(['os.system'], len(inside))
    path.write_bytes(SMALL + pickle.dumps(b'x' * size, 3) + bytes(2 * MIB) + EVIL)  # behind raw data: never loaded
    assert picklescan.scan(path) == found([], len(pickles) - len(EVIL))


@pytest.mark.parametrize('over', [-10, 0, 1, 100])
def test_a_full_read_holds_one_copy_of_the_file(tmp_path, monkeypatch, over):
    limit = 16 * MIB
    monkeypatch.setattr(picklescan, 'MAX_BYTES', limit)
    first = b'\x80\x03B' + struct.pack('<I', 100_000) + b'x' * 100_000 + b'.'  # longer than the first look
    path = tmp_path / 'long.pt'
    path.write_bytes(first + bytes(limit + over - len(first)))
    got, peak = peak_of(lambda: picklescan.scan(path))
    assert got == found([], len(first))
    assert peak < limit + 8 * MIB  # the first bytes, the rest and the two joined took twice the budget


@pytest.mark.parametrize('extra, error', [(0, False), (1, True)])
def test_the_budget_is_still_reported_when_the_file_goes_on(tmp_path, monkeypatch, extra, error):
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 200_000)
    one = b'\x80\x03B' + struct.pack('<I', 200_000 - 8) + b'x' * (200_000 - 8) + b'.'
    assert len(one) == 200_000
    path = tmp_path / 'edge.pt'
    path.write_bytes(one + b'.' * extra)
    got = picklescan.scan(path)
    assert got == found([], 200_000, picklescan._too_large() if error else '')


@pytest.mark.parametrize('limit', [10, 1000])
def test_a_budget_below_the_first_read_still_cuts_the_data(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(picklescan, 'MAX_BYTES', limit)
    path = tmp_path / 'short.pt'
    path.write_bytes(pickle.dumps(b'x' * 5000, 3))
    got = picklescan.scan(path)
    assert got['error'] == picklescan._too_large() and got['checked_bytes'] == limit


# ------------------------------------------------------------------ the Library table

def test_the_table_holds_one_page_of_the_rows_the_tab_holds():
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, FakeLibrary())
            tab = h['page'].library_tab
            tab._pager['rowsPerPage'] = 2
            tab.refresh_table()
            assert len(tab._drawn_rows) == 3 and len(tab._table.rows) == 2
            sent = []
            tab._table.update = lambda: sent.append(1)
            tab.refresh_table(force=False)
            assert sent == []  # unchanged rows are not sent again
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
