"""0.2.2: Library.view_version() changes exactly when what the Library tab shows may have changed (P1)."""
from __future__ import annotations

from rulz_model_library import hashing
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library


def _lib(tmp_path):
    root = tmp_path / 'models'
    (root / 'loras').mkdir(parents=True)
    (root / 'loras' / 'a.safetensors').write_bytes(b'\x08\x00\x00\x00\x00\x00\x00\x00{}      ')
    settings = Settings(roots=[Root(id='r1', label='Models', side='win', path=str(root), kind='custom',
                                    enabled=True, detected=False)], hash_auto=False, civitai_auto=False,
                        holding_days=0)
    return Library(settings, data_dir=tmp_path / 'data')  # conftest: temp homes, no WSL, no auto-empty


def test_view_version_is_stable_while_nothing_changes(tmp_path):
    lib = _lib(tmp_path)
    try:
        assert lib.view_version() == lib.view_version()
    finally:
        lib.close()


def test_view_version_changes_on_an_index_write(tmp_path):
    lib = _lib(tmp_path)
    try:
        before = lib.view_version()
        lib._index._bump()
        assert lib.view_version() != before
    finally:
        lib.close()


def test_hash_queue_version_changes_when_keys_are_queued_or_dropped():
    class FakeIndex:
        def all_files(self):
            return []

        def get(self, key):
            return {'key': key, 'side': 'win', 'real_path': 'C:\\x\\' + key, 'size': 5, 'sha256': None,
                    'hash_state': 'none', 'root_id': 'r1'}

    q = hashing.HashQueue(FakeIndex(), lambda: '')
    q.pause()  # keep the worker from taking the file
    v0 = q.version
    q._worker = object()  # pretend a worker runs, so start() does not start a thread
    assert q.start(['k1']) == 1
    v1 = q.version
    assert v1 != v0
    assert q.start(['k1']) == 0 and q.version == v1  # nothing new queued: unchanged
    q.cancel()
    assert q.version != v1
