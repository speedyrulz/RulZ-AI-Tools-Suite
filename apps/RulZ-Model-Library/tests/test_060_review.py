"""0.6.0 review fixes: Accept checks the file on disk, the opened file's identity is checked in the Windows re-check,
a queued hash job holds the automatic rescan during a re-check, and nothing of a re-check touches the index after close."""
from __future__ import annotations

import json
import os
import threading
import time

import pytest

from rulz_model_library import fsops, hashing, wsl, wsl_agent
from rulz_model_library.index import Index
from test_060_space import hashed_library, libs, no_real_detection, recheck, tamper, wait_until  # noqa: F401
from test_060_verify import add_row, idle, job_for


# ---------------------------------------------------------------- 1. Accept looks at the file itself

def test_accept_refuses_when_the_file_changed_on_disk_after_the_recheck(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    tamper(lib, key)
    recheck(lib)
    before = lib._index.get(key)['sha256']
    path = lib._index.get(key)['path']
    with open(path, 'ab') as f:  # changed after the re-check; no rescan has run, so the index row is still old
        f.write(b'more')
    with pytest.raises(ValueError, match='use Hash again first'):
        lib.accept_new_contents(key)
    assert lib._index.get(key)['sha256'] == before
    assert lib.file(key)['verify']['state'] == 'changed'


def test_accept_refuses_when_only_the_mtime_changed(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    tamper(lib, key)
    recheck(lib)
    path = lib._index.get(key)['path']
    os.utime(path, (time.time() + 500, time.time() + 500))
    with pytest.raises(ValueError, match='use Hash again first'):
        lib.accept_new_contents(key)


def test_accept_takes_a_disk_mtime_within_the_index_tolerance(libs, tmp_path, make_st, monkeypatch):
    # 0.6.1: the verify row holds the index row's mtime, which a rescan keeps when the disk differs by under 2 ms; an
    # exact compare refused Accept forever for such a file (Hash again stores the same row mtime again)
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    tamper(lib, key)
    recheck(lib)
    row = lib._index.get(key)
    vrow = lib._index.get_verify(row['side'], row['real_path'])
    monkeypatch.setattr(lib, '_disk_stat', lambda r: (vrow['size'], float(vrow['mtime']) + 0.0005))
    assert lib.accept_new_contents(key)['ok']
    assert lib._index.get(key)['sha256'] == vrow['found']


def test_a_wsl_file_is_looked_at_through_the_agent_stat_command(libs, tmp_path, make_st, monkeypatch):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    calls = []

    def fake(distro, args, on_line, *a, **k):
        calls.append(list(args))
        on_line({'type': 'stat', 'size': 7, 'mtime': 12.5})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', fake)
    monkeypatch.setattr(lib, '_wsl_distro', lambda cancel=None: 'Ubuntu')
    assert lib._disk_stat({'side': 'wsl', 'path': '/home/u/m.safetensors'}) == (7, 12.5)
    assert calls == [['stat', '/home/u/m.safetensors']]
    monkeypatch.setattr(wsl, 'run_agent', lambda d, a, on_line, *x, **k: on_line({'type': 'error', 'message': 'gone'}) or 0)
    with pytest.raises(ValueError, match='gone'):
        lib._disk_stat({'side': 'wsl', 'path': '/x'})


def test_the_agent_stat_command(tmp_path, capsys):
    p = tmp_path / 'f.bin'
    p.write_bytes(b'12345')
    assert wsl_agent.cmd_stat([str(p)]) == 0
    line = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert line == {'type': 'stat', 'size': 5, 'mtime': p.stat().st_mtime}
    assert wsl_agent.cmd_stat([str(tmp_path / 'nope')]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])['type'] == 'error'
    assert wsl_agent.cmd_stat([]) == 2


# ---------------------------------------------------------------- 2. the opened file is the path's file

class FakeReader:
    """A reader like the Windows unbuffered one: no descriptor, an identity of its own."""

    def __init__(self, path, idents):
        self._f = open(path, 'rb', buffering=0)
        self._idents = list(idents)

    def identity(self):
        return self._idents.pop(0) if len(self._idents) > 1 else self._idents[0]

    def fileno(self):
        return -1

    def readinto(self, buf):
        return self._f.readinto(buf)

    def close(self):
        self._f.close()


def run_job(index, key, monkeypatch, idents):
    st = os.stat(index.get(key)['path'])
    monkeypatch.setattr(fsops, '_open_verify',
                        lambda p: FakeReader(p, [(st.st_dev, st.st_ino) if i is None else i for i in idents]))
    q = hashing.HashQueue(index, lambda: '', on_verify_done=lambda s: None)
    q.start_verify([job_for(index, key)])
    idle(q)
    q.close()
    return index.get_verify('win', index.get(key)['real_path'])


@pytest.fixture
def index(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    yield ix
    ix.close()


@pytest.fixture
def model(tmp_path):
    p = tmp_path / 'm.safetensors'
    p.write_bytes(b'abc' * 1000)
    return p


def test_a_reader_that_opened_another_file_is_an_error(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), model.read_bytes())
    v = run_job(index, key, monkeypatch, [(1, 2)])
    assert v['state'] == 'error' and 'changed while' in v['error']


def test_an_identity_that_changes_after_the_read_is_an_error(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), model.read_bytes())
    v = run_job(index, key, monkeypatch, [None, (1, 2)])  # right at the open, wrong at the end (e.g. after a fallback)
    assert v['state'] == 'error'
    v = run_job(index, key, monkeypatch, [None, None])
    assert v['state'] == 'ok'


@pytest.mark.skipif(os.name != 'nt', reason='Windows handle')
def test_the_native_identity_matches_os_stat(model):
    r = fsops._UncachedReader(str(model))
    try:
        st = os.stat(model)
        assert r.identity() == (st.st_dev, st.st_ino)
    finally:
        r.close()


@pytest.mark.skipif(os.name != 'nt', reason='Windows handle')
def test_without_file_id_info_the_older_call_still_names_the_file(model, tmp_path, monkeypatch):
    # FAT/exFAT have no FileIdInfo: the older GetFileInformationByHandle (32-bit volume serial) must still tell files
    # apart, so the identity check is not skipped there
    r = fsops._UncachedReader(str(model))
    try:
        real = r._k32

        class NoFileIdInfo:
            def __getattr__(self, name):
                if name == 'GetFileInformationByHandleEx':
                    return lambda *a: False
                return getattr(real, name)

        r._k32 = NoFileIdInfo()
        got = r.identity()
        r._k32 = real
    finally:
        r.close()
    assert got is not None
    st = os.stat(model)
    assert hashing.same_identity(got, (st.st_dev, st.st_ino))
    other = tmp_path / 'other.bin'
    other.write_bytes(b'x')
    so = os.stat(other)
    assert not hashing.same_identity(got, (so.st_dev, so.st_ino))


def test_same_identity_compares_the_low_bits_the_older_call_gives():
    assert hashing.same_identity((5, 9), (5, 9))
    assert hashing.same_identity((0x1234ABCD, 9), ((7 << 32) | 0x1234ABCD, 9))
    assert not hashing.same_identity((0x1234ABCD, 9), (0x1234ABCD, 10))
    assert not hashing.same_identity((1, 9), (2, 9))


# ---------------------------------------------------------------- 3. a queued hash job holds the rescan

def test_a_hash_job_queued_during_a_recheck_is_reported_and_holds_the_automatic_rescan(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    gate, started = threading.Event(), threading.Event()
    real = lib._hash._verify_windows

    def slow(job):
        started.set()
        gate.wait(10)
        return real(job)

    lib._hash._verify_windows = slow
    lib.start_verify()
    assert started.wait(10)
    assert lib._hash.status()['hash_queue'] == 0 and lib._auto_rescan_busy() is False
    lib._hash.pause()  # keep the hash job queued
    lib._hash.start([key])
    lib._hash.pause()
    st = lib._hash.status()
    assert st['mode'] == 'verify' and st['hash_queue'] == 1
    assert lib._auto_rescan_busy() is True
    with pytest.raises(ValueError):
        lib.start_verify()
    gate.set()
    lib._hash.resume()
    wait_until(lambda: not lib._hash.status()['running'])


# ---------------------------------------------------------------- 4. nothing touches the index after close

def test_a_recheck_that_finishes_after_close_stores_nothing_and_announces_nothing(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), model.read_bytes())
    done = []
    q = hashing.HashQueue(index, lambda: '', on_verify_done=done.append)
    gate, started = threading.Event(), threading.Event()
    real = q._verify_windows

    def slow(job):
        started.set()
        gate.wait(10)
        return real(job)

    q._verify_windows = slow
    q.start_verify([job_for(index, key)])
    assert started.wait(10)
    monkeypatch.setattr(q, '_join_threads', lambda timeout: False)  # the join gives up, as with a slow helper
    q.close()
    stored = []
    monkeypatch.setattr(index, 'put_verify', lambda *a, **k: stored.append(a) or True)
    monkeypatch.setattr(index, 'set_meta', lambda *a, **k: stored.append(a))
    gate.set()
    wait_until(lambda: not q._threads or not any(t.is_alive() for t in q._threads))
    assert stored == [] and done == []
    assert index.get_verify('win', str(model)) is None


def test_the_library_does_not_write_meta_once_closed(libs, tmp_path, make_st, monkeypatch):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    writes = []
    monkeypatch.setattr(lib._index, 'set_meta', lambda *a, **k: writes.append(a))
    lib._closed = True
    lib._verify_done({'started': 1.0, 'files': 1})
    lib._closed = False
    assert writes == []
