"""B3: a scan holds the index write lock only for short writes, and a finished hash is not thrown away."""
import sqlite3
import time

import pytest

from rulz_model_library import hashing, headers, scan, service, sources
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


def make_lib(tmp_path, make_st, n):
    root_dir = tmp_path / 'models'
    for i in range(n):
        make_st(root_dir / ('m%02d.safetensors' % i), {'w%d' % i: ('F32', [i + 1])})
    roots = [Root(id='r', label='R', side='win', path=str(root_dir), kind='custom')]
    return Library(Settings(roots=roots, hash_auto=False), data_dir=tmp_path / 'data'), root_dir


def scan_wait(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])


def test_no_transaction_is_open_while_a_header_is_read(tmp_path, make_st, monkeypatch):
    lib, _ = make_lib(tmp_path, make_st, 4)
    real = headers.inspect_file
    seen = {'open': [], 'blocked': [], 'reads': 0}
    db = str(lib._index.path)

    def slow_inspect(path, fmt, size):
        seen['reads'] += 1
        # same thread as the scan: its own connection must have no transaction open
        seen['open'].append(lib._index._conn().in_transaction)
        # another writer must get in at once
        other = sqlite3.connect(db, timeout=0.3)
        try:
            other.execute('BEGIN IMMEDIATE')
            other.execute('COMMIT')
        except sqlite3.OperationalError as e:
            seen['blocked'].append(str(e))
        finally:
            other.close()
        return real(path, fmt, size)

    monkeypatch.setattr(headers, 'inspect_file', slow_inspect)
    try:
        scan_wait(lib)
        assert seen['reads'] == 4
        assert seen['open'] == [False] * 4
        assert seen['blocked'] == []
        assert len(lib._index.all_files()) == 4
    finally:
        lib.close()


def test_a_count_that_is_not_a_multiple_of_the_batch_keeps_every_row_and_hash(tmp_path, make_st, monkeypatch):
    monkeypatch.setattr(service, "SCAN_BATCH", 3, raising=False)
    lib, root_dir = make_lib(tmp_path, make_st, 7)
    try:
        scan_wait(lib)
        assert len(lib._index.all_files()) == 7 and lib.scan_status()['files'] == 7
        lib.start_hashing()
        wait_until(lambda: not lib.hash_status()['running'])
        hashes = {r['key']: r['sha256'] for r in lib._index.all_files()}
        assert len(hashes) == 7 and all(hashes.values())
        scan_wait(lib)  # nothing changed: every hash survives the rescan
        rows = lib._index.all_files()
        assert len(rows) == 7 and {r['key']: r['sha256'] for r in rows} == hashes
        assert all(r['hash_state'] == 'done' for r in rows)
    finally:
        lib.close()


def test_a_root_whose_scan_raises_keeps_old_rows_and_the_records_so_far(tmp_path, make_st, monkeypatch):
    lib, root_dir = make_lib(tmp_path, make_st, 3)
    try:
        scan_wait(lib)
        assert len(lib._index.all_files()) == 3
        new = make_st(root_dir / 'new.safetensors', {'n': ('F32', [2])})

        def failing(root, distro, emit, errors, cancel=None, known=None, has_known=None):
            st = new.stat()
            emit(scan.build_record(root, str(new), st.st_size, st.st_mtime, 'safetensors', False, str(new), None, ''))
            raise RuntimeError('boom')

        monkeypatch.setattr(scan, 'scan_root', failing)
        scan_wait(lib)
        names = {r['name'] for r in lib._index.all_files()}
        assert names == {'m00.safetensors', 'm01.safetensors', 'm02.safetensors', 'new.safetensors'}
        assert any('boom' in e for e in lib.scan_status()['errors'])
    finally:
        lib.close()


def test_a_cancelled_scan_writes_what_it_collected(tmp_path, make_st, monkeypatch):
    lib, _ = make_lib(tmp_path, make_st, 5)
    real = headers.inspect_file
    count = {'n': 0}

    def cancelling(path, fmt, size):
        count['n'] += 1
        if count['n'] == 3:
            lib._scan_cancel.set()
        return real(path, fmt, size)

    monkeypatch.setattr(headers, 'inspect_file', cancelling)
    try:
        scan_wait(lib)
        assert len(lib._index.all_files()) == 3  # the three emitted before the cancel were written
    finally:
        lib.close()


def test_the_hash_write_is_retried_when_the_database_is_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(hashing, "LOCK_RETRY_PAUSE", 0.01, raising=False)
    ix = Index(tmp_path / 'i.sqlite')
    try:
        p = tmp_path / 'f.bin'
        p.write_bytes(b'x' * 50)
        key = 'win:' + str(p)
        ix.upsert_file({'key': key, 'side': 'win', 'path': str(p), 'name': 'f.bin', 'folder': str(tmp_path),
                        'root_id': 'r', 'root_label': 'R', 'rel': 'f.bin', 'size': 50, 'mtime': p.stat().st_mtime,
                        'format': 'safetensors', 'kind': 'lora', 'real_path': str(p)}, 1)
        real = ix.set_hash
        calls = []

        def flaky(*a, **kw):
            calls.append(1)
            if len(calls) <= 2:
                raise sqlite3.OperationalError('database is locked')
            return real(*a, **kw)

        monkeypatch.setattr(ix, 'set_hash', flaky)
        q = hashing.HashQueue(ix, lambda: '')
        q.start([key])
        wait_until(lambda: not q.status()['running'])
        assert len(calls) == 3
        row = ix.get(key)
        assert row['hash_state'] == 'done' and row['sha256']
        assert q.status()['errors'] == []
        q.close()
    finally:
        ix.close()


def test_the_hash_write_gives_up_after_the_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(hashing, "LOCK_RETRY_PAUSE", 0.01, raising=False)
    ix = Index(tmp_path / 'i.sqlite')
    try:
        p = tmp_path / 'f.bin'
        p.write_bytes(b'x' * 50)
        key = 'win:' + str(p)
        ix.upsert_file({'key': key, 'side': 'win', 'path': str(p), 'name': 'f.bin', 'folder': str(tmp_path),
                        'root_id': 'r', 'root_label': 'R', 'rel': 'f.bin', 'size': 50, 'mtime': p.stat().st_mtime,
                        'format': 'safetensors', 'kind': 'lora', 'real_path': str(p)}, 1)
        calls = []

        def always(*a, **kw):
            calls.append(1)
            raise sqlite3.OperationalError('database is locked')

        monkeypatch.setattr(ix, 'set_hash', always)
        q = hashing.HashQueue(ix, lambda: '')
        q.start([key])
        wait_until(lambda: not q.status()['running'])
        assert len(calls) == 6  # one try and five retries
        assert q.status()['errors'] and ix.get(key)['hash_state'] == 'error'
        q.close()
    finally:
        ix.close()
