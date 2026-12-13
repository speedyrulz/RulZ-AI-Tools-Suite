"""B8: a background thread's database connection is closed when that thread's work ends.

Every scan, file action, hash run and Civitai run is a new thread; before 0.2.2 each left its connection open until
the index closed, so the count grew with every scan (measured: 5 after 3 scans). The page's own thread keeps its own.
"""
from __future__ import annotations

import threading
import time

import pytest

from rulz_model_library import civitai, service, sources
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


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def lib(tmp_path, make_st):
    root = tmp_path / 'models'
    make_st(root / 'a.safetensors', {'w': ('F32', [2])})
    make_st(root / 'b.safetensors', {'w': ('F32', [3])})
    r = Root(id='win-t', label='T', side='win', path=str(root), kind='custom')
    made = Library(Settings(roots=[r], hash_auto=False), data_dir=tmp_path / 'data')
    yield made
    made.close()


def conns(library) -> int:
    return len(library._index._conns)


def settle(library):
    """Wait until the background work a scan or a hash run sets off has ended, connection release included: the hash
    worker (its after-hashing step too) and the pickle check that a scan or that step starts. Without this, a count
    taken while the pickle check still held its connection made these tests fail now and then (measured: 4 runs in
    80)."""
    assert library._hash.wait_idle(10)
    for t in list(library._pickle_threads):
        t.join(10)
        assert not t.is_alive()


def scan_once(library):
    library.rescan()
    wait_until(lambda: not library.scan_status()['running'])
    library._scan_thread.join(10)
    assert not library._scan_thread.is_alive()
    settle(library)


def test_connections_stay_bounded_across_many_scans(lib):
    lib._ready.wait(10)
    lib._startup_thread.join(10)
    lib.files()  # the page's own thread (this one) has its connection
    scan_once(lib)
    first = conns(lib)
    for _ in range(4):
        scan_once(lib)
    assert conns(lib) == first, 'a connection was left behind by a scan thread'
    assert conns(lib) <= 1  # only this (the page's) thread


def test_a_file_action_thread_closes_its_connection(lib):
    lib._ready.wait(10)
    lib._startup_thread.join(10)
    scan_once(lib)
    before = conns(lib)
    for name in ('a.safetensors', 'b.safetensors'):
        key = next(r['key'] for r in lib.files() if r['name'] == name)
        new = 'x-' + name
        lib.rename(key, new)
        wait_until(lambda: not lib.action_status()['running'])
        lib._act_thread.join(10)
    settle(lib)
    assert conns(lib) == before


def test_a_hash_run_closes_its_connection(lib):
    lib._ready.wait(10)
    lib._startup_thread.join(10)
    scan_once(lib)
    before = conns(lib)
    for _ in range(2):
        lib.start_hashing()
        wait_until(lambda: not lib.hash_status()['running'])
        worker = lib._hash._worker
        if worker is not None:
            worker.join(10)
        # a second pass over done files starts nothing: force one by hashing the keys given
        lib.start_hashing([r['key'] for r in lib.files()])
        wait_until(lambda: not lib.hash_status()['running'])
    wait_until(lambda: all(not t.name == 'hash-queue' for t in threading.enumerate()))
    settle(lib)
    assert conns(lib) == before


def test_a_civitai_run_closes_its_connection(lib, monkeypatch):
    lib._ready.wait(10)
    lib._startup_thread.join(10)
    scan_once(lib)
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'])
    wait_until(lambda: all(t.name != 'hash-queue' for t in threading.enumerate()))
    settle(lib)
    before = conns(lib)
    monkeypatch.setattr(civitai, 'lookup', lambda sha, index, force=False: None)
    lib.civitai_lookup_all()
    wait_until(lambda: not lib.civitai_status()['running'])
    wait_until(lambda: all(t.name != 'ml-civitai' for t in threading.enumerate()))
    settle(lib)
    assert conns(lib) == before


def test_release_thread_closes_only_this_threads_connection(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    ix.count()
    seen = {}

    def work():
        ix.count()
        seen['during'] = len(ix._conns)
        ix.release_thread()
        seen['after'] = len(ix._conns)
        ix.count()  # the thread may use the index again: a new connection is made
        seen['again'] = len(ix._conns)
        ix.release_thread()

    t = threading.Thread(target=work)
    t.start()
    t.join(10)
    assert seen == {'during': 2, 'after': 1, 'again': 2}
    assert len(ix._conns) == 1
    ix.release_thread()  # the main thread's own: harmless, and reopens on the next use
    assert len(ix._conns) == 0
    assert ix.count() == 0
    ix.release_thread()
    ix.release_thread()  # twice: nothing happens
    ix.close()
    ix.release_thread()  # after close: nothing happens
