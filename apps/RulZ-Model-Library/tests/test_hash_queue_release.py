"""B4: the hash queue lets go of a file's real path on every way out of a job."""
from __future__ import annotations

import os
import threading
import time

import pytest

from rulz_model_library import hashing, wsl
from rulz_model_library.index import Index


def wait_until(fn, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out')


def add_row(index, side, path, size):
    index.upsert_file({'key': side + ':' + path, 'side': side, 'path': path, 'name': 'm.safetensors',
                       'folder': '/x', 'root_id': 'r', 'root_label': 'R', 'rel': 'm.safetensors', 'size': size,
                       'mtime': os.stat(path).st_mtime if side == 'win' else 1.0, 'format': 'safetensors', 'kind': 'lora', 'real_path': path}, 1)
    return side + ':' + path


def idle(q):
    wait_until(lambda: not q.status()['running'])
    assert q._pending == {} and q._pending_real == {} and q._rows_real == {}
    assert q.status()['queue'] == 0 and q.queued_keys() == set()


@pytest.fixture
def index(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    yield ix
    ix.close()


@pytest.fixture
def model(tmp_path):
    p = tmp_path / 'm.safetensors'
    p.write_bytes(b'x' * 100)
    return p


def test_a_file_whose_row_is_gone_can_be_queued_again(index, model):
    key = add_row(index, 'win', str(model), 100)
    q = hashing.HashQueue(index, lambda: '')
    q.pause()
    assert q.start([key]) == 1
    index.delete_side('win')  # the row is gone before the job comes up
    q.resume()
    idle(q)
    add_row(index, 'win', str(model), 100)
    assert q.start([key]) == 1  # the old code skipped it: its path was still reserved
    idle(q)
    assert index.get(key)['sha256']
    q.close()


def test_a_wsl_file_without_a_distro_can_be_queued_again(index, monkeypatch):
    monkeypatch.setattr(wsl, 'run_agent', lambda *a, **k: 0)
    path = '/home/u/m.safetensors'
    key = add_row(index, 'wsl', path, 5)
    q = hashing.HashQueue(index, lambda: '')
    assert q.start([key]) == 1
    idle(q)
    assert any('WSL is not available' in e for e in q.status()['errors'])
    assert q.start([key]) == 1  # not 0: the path was released
    idle(q)
    q.close()


def test_a_cancelled_queue_leaves_nothing_reserved(index, model):
    key = add_row(index, 'win', str(model), 100)
    q = hashing.HashQueue(index, lambda: '')
    q.pause()
    q.start([key])
    q.cancel()
    q.resume()
    idle(q)
    assert q.start([key]) == 1
    idle(q)
    q.close()


def test_a_hash_error_leaves_nothing_reserved(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), 100)
    q = hashing.HashQueue(index, lambda: '')

    def boom(self, path):
        raise RuntimeError('boom')

    monkeypatch.setattr(hashing.HashQueue, '_hash_windows', boom)
    assert q.start([key]) == 1
    idle(q)
    monkeypatch.undo()
    assert q.start([key]) == 1
    idle(q)
    assert index.get(key)['sha256']
    q.close()


def test_a_file_that_changed_while_hashed_leaves_nothing_reserved(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), 100)
    q = hashing.HashQueue(index, lambda: '')
    real = hashing.HashQueue._hash_windows
    monkeypatch.setattr(hashing.HashQueue, '_hash_windows',
                        lambda self, p: {'error': 'the file changed while it was hashed'})
    assert q.start([key]) == 1
    idle(q)
    monkeypatch.setattr(hashing.HashQueue, '_hash_windows', real)
    assert q.start([key]) == 1
    idle(q)
    q.close()


def test_a_job_cancelled_while_hashing_leaves_nothing_reserved(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), 100)
    q = hashing.HashQueue(index, lambda: '')
    inside = threading.Event()
    real = hashing.HashQueue._hash_windows

    def hold(self, path):
        inside.set()
        while not self._cancel.is_set():
            time.sleep(0.01)
        return None

    monkeypatch.setattr(hashing.HashQueue, '_hash_windows', hold)
    q.start([key])
    assert inside.wait(10)
    q.cancel()
    idle(q)
    monkeypatch.setattr(hashing.HashQueue, '_hash_windows', real)
    assert q.start([key]) == 1
    idle(q)
    q.close()


def test_close_leaves_nothing_reserved(index, model):
    key = add_row(index, 'win', str(model), 100)
    q = hashing.HashQueue(index, lambda: '')
    q.pause()
    q.start([key])
    q.close()
    assert q._pending == {} and q._pending_real == {} and q._rows_real == {}


def test_a_blocked_file_leaves_nothing_reserved(index, model):
    key = add_row(index, 'win', str(model), 100)
    q = hashing.HashQueue(index, lambda: '')
    q.pause()
    q.start([key])
    with q._lock:
        q._blocked[('win', str(model))] = 1  # a file action took it after it was queued
    q.resume()
    idle(q)
    q.unblock('win', str(model))
    assert q.start([key]) == 1
    idle(q)
    q.close()
