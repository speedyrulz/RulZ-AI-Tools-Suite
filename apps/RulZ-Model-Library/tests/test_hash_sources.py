"""B6: "Hash all" only queues files of sources that are turned on."""
import dataclasses
import time

import pytest

from rulz_model_library import sources
from rulz_model_library.config import Root, Settings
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


def test_hash_all_skips_sources_that_are_off(tmp_path, make_st):
    on_dir, off_dir = tmp_path / 'on', tmp_path / 'off'
    make_st(on_dir / 'a.safetensors')
    make_st(off_dir / 'b.safetensors')
    roots = [Root(id='r-on', label='On', side='win', path=str(on_dir), kind='custom'),
             Root(id='r-off', label='Off', side='win', path=str(off_dir), kind='custom')]
    lib = Library(Settings(roots=roots, hash_auto=False), data_dir=tmp_path / 'data')
    try:
        lib.rescan()
        wait_until(lambda: not lib.scan_status()['running'])
        # turn the second source off after it has been scanned: its rows stay in the index
        lib._settings = dataclasses.replace(
            lib._settings, roots=[roots[0], dataclasses.replace(roots[1], enabled=False)])
        assert len(lib._index.all_files()) == 2

        lib.start_hashing()
        wait_until(lambda: not lib.hash_status()['running'])
        rows = {r['name']: r for r in lib._index.all_files()}
        assert rows['a.safetensors']['hash_state'] == 'done'
        assert rows['b.safetensors']['sha256'] is None and rows['b.safetensors']['hash_state'] == 'none'

        # an explicit key of the off source is still hashed (the user asked for that file)
        lib.start_hashing([rows['b.safetensors']['key']])
        wait_until(lambda: not lib.hash_status()['running'])
        assert lib._index.get(rows['b.safetensors']['key'])['hash_state'] == 'done'
    finally:
        lib.close()


def test_hash_queue_start_takes_root_ids(tmp_path):
    from rulz_model_library import hashing
    from rulz_model_library.index import Index
    ix = Index(tmp_path / 'i.sqlite')
    try:
        for rid in ('r1', 'r2'):
            p = tmp_path / (rid + '.bin')
            p.write_bytes(b'x' * 10)
            ix.upsert_file({'key': 'win:' + str(p), 'side': 'win', 'path': str(p), 'name': p.name, 'folder': str(tmp_path),
                            'root_id': rid, 'root_label': rid, 'rel': p.name, 'size': 10, 'mtime': p.stat().st_mtime,
                            'format': 'safetensors', 'kind': 'lora', 'real_path': str(p)}, 1)
        q = hashing.HashQueue(ix, lambda: '')
        assert q.start(None, root_ids=set()) == 0
        assert q.start(None, root_ids={'r2'}) == 1
        wait_until(lambda: not q.status()['running'])
        states = {r['root_id']: r['hash_state'] for r in ix.all_files()}
        assert states == {'r1': 'none', 'r2': 'done'}
        q.close()
    finally:
        ix.close()
