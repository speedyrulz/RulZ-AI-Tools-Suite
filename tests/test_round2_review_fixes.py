"""Round 2 review fixes (0.2.1): shutdown during a hash write, a new link to a hashed file, Civitai run stops."""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import urllib.error

import pytest

from rulz_model_library import civitai, hashing, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index
from rulz_model_library.service import Library


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


LOCKED = sqlite3.OperationalError('database is locked')


@pytest.fixture
def index(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    yield ix
    ix.close()


def rec(key, path, size=100, mtime=1000.0, side='win', real=None):
    return {'key': key, 'side': side, 'path': path, 'name': os.path.basename(path), 'folder': '/x', 'root_id': 'r',
            'root_label': 'R', 'rel': os.path.basename(path), 'size': size, 'mtime': mtime, 'format': 'safetensors',
            'kind': 'lora', 'real_path': real or path}


# ---------------------------------------------------------------- R1: shutdown during the hash write


def test_r1_a_closed_queue_does_not_write_the_hash_again_after_the_pause(index, monkeypatch):
    monkeypatch.setattr(hashing, 'LOCK_RETRY_PAUSE', 0.5)
    q = hashing.HashQueue(index, lambda: '')
    calls = []

    def set_hash(*a):
        calls.append(a)
        raise LOCKED

    monkeypatch.setattr(index, 'set_hash', set_hash)
    threading.Timer(0.1, lambda: setattr(q, '_closed', True)).start()
    with pytest.raises(sqlite3.OperationalError):
        q._store_hash('win', 'C:/m.safetensors', {'sha256': 'a' * 64, 'size': 1, 'mtime': 1.0})
    assert len(calls) == 1


def make_model(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b'x' * 100)
    return p


def add_real_row(index, path):
    key = 'win:' + str(path)
    index.upsert_file(rec(key, str(path), 100, os.stat(path).st_mtime), 1)
    return key


def test_r1_a_closed_queue_leaves_the_row_alone_when_the_write_was_cut_short(index, tmp_path, monkeypatch):
    monkeypatch.setattr(hashing, 'LOCK_RETRY_PAUSE', 0.5)
    key = add_real_row(index, make_model(tmp_path, 'a.safetensors'))
    q = hashing.HashQueue(index, lambda: '')
    errors = []
    first = []

    def set_hash(*a):
        if not first:
            first.append(1)
            threading.Timer(0.1, lambda: setattr(q, '_closed', True)).start()
        raise LOCKED

    monkeypatch.setattr(index, 'set_hash', set_hash)
    monkeypatch.setattr(index, 'set_hash_error', lambda *a: errors.append(a))
    assert q.start([key]) == 1
    wait_until(lambda: not q.status()['running'])
    assert errors == []
    assert index.get(key)['hash_state'] == 'none'


def test_r1_a_failed_error_write_does_not_end_the_worker(index, tmp_path, monkeypatch):
    monkeypatch.setattr(hashing, 'LOCK_RETRY_PAUSE', 0.01)
    keys = [add_real_row(index, make_model(tmp_path, n)) for n in ('a.safetensors', 'b.safetensors')]
    idle = threading.Event()
    q = hashing.HashQueue(index, lambda: '', on_idle=idle.set)
    stored = []

    def set_hash(side, real, *a):
        stored.append(real)
        raise LOCKED

    def set_hash_error(*a):
        raise LOCKED

    monkeypatch.setattr(index, 'set_hash', set_hash)
    monkeypatch.setattr(index, 'set_hash_error', set_hash_error)
    assert q.start(keys) == 2
    assert idle.wait(20)
    wait_until(lambda: not q.status()['running'])
    assert {os.path.basename(r) for r in stored} == {'a.safetensors', 'b.safetensors'}


# ---------------------------------------------------------------- R2: a new link takes the hash of its real file


SHA = 'c' * 64


def hashed_index(index, side='win', real='C:/m/real.safetensors', size=100, mtime=1000.0):
    index.upsert_files([rec(side + ':' + real, real, size, mtime, side=side)], 1)
    index.set_hash(side, real, SHA, size, mtime)


def link(key, real='C:/m/real.safetensors', size=100, mtime=1000.0, side='win'):
    return rec(key, 'C:/m/link.safetensors', size, mtime, side=side, real=real)


def test_r2_a_new_link_to_a_hashed_file_starts_with_its_hash(index):
    hashed_index(index)
    index.upsert_files([link('win:C:/m/link.safetensors')], 2)
    row = index.get('win:C:/m/link.safetensors')
    assert row['sha256'] == SHA and row['hash_state'] == 'done'


@pytest.mark.parametrize('size,mtime', [(101, 1000.0), (100, 1005.0)])
def test_r2_a_different_size_or_mtime_takes_no_hash(index, size, mtime):
    hashed_index(index)
    index.upsert_files([link('win:C:/m/link.safetensors', size=size, mtime=mtime)], 2)
    row = index.get('win:C:/m/link.safetensors')
    assert not row['sha256'] and row['hash_state'] == 'none'


@pytest.mark.parametrize('state', ['stale', 'error'])
def test_r2_a_stale_or_error_row_gives_no_hash(index, state):
    hashed_index(index)
    conn = index._conn()
    conn.execute("UPDATE files SET hash_state=? WHERE key=?", (state, 'win:C:/m/real.safetensors'))
    conn.commit()
    index.upsert_files([link('win:C:/m/link.safetensors')], 2)
    row = index.get('win:C:/m/link.safetensors')
    assert not row['sha256'] and row['hash_state'] == 'none'


def test_r2_a_row_on_the_other_side_gives_no_hash(index):
    hashed_index(index, side='wsl', real='/home/u/real.safetensors')
    index.upsert_files([link('win:C:/m/link.safetensors', real='/home/u/real.safetensors')], 2)
    row = index.get('win:C:/m/link.safetensors')
    assert not row['sha256'] and row['hash_state'] == 'none'


def test_r2_a_row_whose_key_exists_behaves_as_before(index):
    hashed_index(index)
    index.upsert_files([rec('win:C:/m/real.safetensors', 'C:/m/real.safetensors', 100, 1000.0)], 2)
    row = index.get('win:C:/m/real.safetensors')
    assert row['sha256'] == SHA and row['hash_state'] == 'done'
    index.upsert_files([rec('win:C:/m/real.safetensors', 'C:/m/real.safetensors', 200, 1000.0)], 3)
    row = index.get('win:C:/m/real.safetensors')
    assert row['sha256'] == SHA and row['hash_state'] == 'stale'


# ---------------------------------------------------------------- R3, R4: the Civitai lookup run


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.0)


@pytest.fixture
def lib(tmp_path, make_st):
    root_dir = tmp_path / 'models'
    for i in range(3):
        make_st(root_dir / ('m%d.safetensors' % i), {'w%d' % i: ('F32', [i + 1])})
    roots = [Root(id='r', label='R', side='win', path=str(root_dir), kind='custom')]
    lib = Library(Settings(roots=roots, hash_auto=False), data_dir=tmp_path / 'data')
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'])
    yield lib
    lib.close()


def run_all(lib):
    lib.civitai_lookup_all()
    wait_until(lambda: not lib.civitai_status()['running'])
    return lib.civitai_status()


def test_r3_a_run_stopped_by_slow_down_answers_counts_its_file(lib, monkeypatch):
    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 429, 'slow', {}, None)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(lib._shutdown, 'wait', lambda timeout=None: False)
    st = run_all(lib)
    assert 'slow down' in st['stopped'] and 'stopped' in st['stopped']
    assert st['errors'] == 1 and st['done'] == 1


def test_r4_a_run_that_fails_before_its_first_file_says_why(lib, monkeypatch):
    def boom():
        raise RuntimeError('index unreadable')

    monkeypatch.setattr(lib, '_assemble', boom)
    st = run_all(lib)
    assert st['running'] is False
    assert st['stopped'] == 'The lookup stopped because of an error in the app. The details are in app.log.'
