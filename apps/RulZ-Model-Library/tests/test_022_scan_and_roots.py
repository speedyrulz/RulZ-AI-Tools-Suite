"""0.2.2, stage 3: the scan and the sources.

- P3 (joining item): the Library tells the scan whether the index has rows of a root (Index.has_rows) instead of the
  scan listing every key of the root;
- B11: a source removed while a scan runs gets no rows back;
- B12: a cancelled scan is not recorded as a finished one;
- B20: side "win" on a Linux host is this machine's own case-sensitive file system.
"""
from __future__ import annotations

import json
import threading
import time

import pytest

from rulz_model_library import fsops, headers, scan, service, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index
from rulz_model_library.service import Library, find_overlap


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
def libs(tmp_path):
    made = []

    def make(roots, **kw):
        lib = Library(Settings(roots=roots, hash_auto=False, **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


def scan_and_wait(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    lib._scan_thread.join(10)


# ---------------------------------------------------------------- P3: has_rows

WSL_ROOT = Root('wsl-comfyui', 'ComfyUI', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
WSL_FILES = {'/home/u/ComfyUI/models/loras/a.safetensors': 1000, '/home/u/ComfyUI/models/ck.safetensors': 2000}


class FakeHelper:
    def __init__(self, monkeypatch):
        self.calls = []
        monkeypatch.setattr(wsl, 'run_agent', self.run_agent)

    def line(self, path, size, with_header):
        d = {'type': 'file', 'root': WSL_ROOT.path, 'path': path, 'size': size, 'mtime': 1733000000.5,
             'is_link': False, 'real_path': path, 'format': 'safetensors', 'error': ''}
        if with_header:
            d['header'] = {'metadata': {'rz_v': headers.FAMILY_RULES}, 'tensor_count': 2, 'tensor_hints': {}, 'sig': 's' + str(size)}
        return d

    def run_agent(self, distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None, cancel_grace=0.0,
                  input_data=None):
        self.calls.append(args[0])
        if args[0] in ('scan', 'scan-list'):
            for p, size in WSL_FILES.items():
                on_line(self.line(p, size, args[0] == 'scan'))
            on_line({'type': 'done', 'count': len(WSL_FILES)})
            return 0
        if args[0] == 'scan-headers':
            n = 0
            for raw in (input_data or b'').decode('ascii').splitlines():
                p = json.loads(raw)['path']
                on_line(self.line(p, WSL_FILES[p], True))
                n += 1
            on_line({'type': 'done', 'count': n})
            return 0
        return 0


def test_index_has_rows_is_a_cheap_look_up(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    assert ix.has_rows('r1') is False
    rec = {'key': 'win:/a', 'side': 'win', 'path': '/a', 'name': 'a', 'folder': '/', 'root_id': 'r1', 'root_label': 'R',
           'rel': 'a', 'size': 1, 'mtime': 1.0, 'format': 'safetensors', 'kind': 'lora'}
    ix.upsert_file(rec, 1)
    assert ix.has_rows('r1') is True and ix.has_rows('r2') is False
    ix.delete_root('r1')
    assert ix.has_rows('r1') is False
    ix.close()


def test_a_first_scan_runs_scan_and_a_rescan_runs_scan_list(libs, monkeypatch):
    fake = FakeHelper(monkeypatch)

    def boom(self, root_id):
        raise AssertionError('the scan listed every key of the root just to see if there is one')

    monkeypatch.setattr(Index, 'keys_for_root', boom)
    lib = libs([WSL_ROOT], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    assert fake.calls == ['scan']  # no rows yet: the one-pass scan
    assert len(lib.files()) == 2
    scan_and_wait(lib)
    assert fake.calls == ['scan', 'scan-list']  # rows now: list first, nothing changed, no second pass
    assert len(lib.files()) == 2


def test_the_scan_fallback_without_has_known_still_asks_the_index(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    root = Root('r', 'R', 'wsl', '/x', 'custom')
    assert scan._root_has_rows(root, ix.get, None) is False
    ix.upsert_file({'key': 'wsl:/x/a', 'side': 'wsl', 'path': '/x/a', 'name': 'a', 'folder': '/x', 'root_id': 'r',
                    'root_label': 'R', 'rel': 'a', 'size': 1, 'mtime': 1.0, 'format': 'safetensors',
                    'kind': 'lora'}, 1)
    assert scan._root_has_rows(root, ix.get, None) is True
    assert scan._root_has_rows(root, None, None) is False
    assert scan._root_has_rows(root, ix.get, lambda: False) is False  # the caller's answer wins
    ix.close()


def test_a_has_known_that_raises_falls_back_to_the_one_pass_scan(monkeypatch):
    """The caller's has_known cannot answer (the index is busy, or closing): the one-pass scan, which is always
    right, as for callers that give nothing."""
    import sqlite3

    def boom():
        raise sqlite3.OperationalError('database is locked')

    root = Root('r', 'R', 'wsl', '/x', 'custom')
    assert scan._root_has_rows(root, None, boom) is False
    fake = FakeHelper(monkeypatch)
    got, errors = [], []
    assert scan.scan_root(WSL_ROOT, 'Ubuntu-24.04', got.append, errors, None, known=lambda key: None,
                          has_known=boom) is True
    assert fake.calls == ['scan'] and len(got) == 2 and errors == []


# ---------------------------------------------------------------- B11 and B12: a scan with a fake walk

def win_root(path, rid='win-t'):
    return Root(id=rid, label='T', side='win', path=str(path), kind='custom')


def record(root, name, size=10):
    path = str(root.path) + '/' + name
    return scan.build_record(root, path, size, 1733000000.0, 'safetensors', False, path,
                             {'metadata': {}, 'tensor_count': 1, 'sig': 'x' + name}, '')


@pytest.mark.parametrize('flushed_before', [False, True])
def test_a_source_removed_during_a_scan_gets_no_rows_back(libs, tmp_path, monkeypatch, flushed_before):
    root = win_root(tmp_path / 'm')
    other = win_root(tmp_path / 'o', 'win-other')
    lib = libs([root, other])
    started, proceed = threading.Event(), threading.Event()

    def fake_scan_root(r, distro, emit, errors, cancel=None, known=None, has_known=None):
        if r.id == root.id:
            for i in range(service.SCAN_BATCH if flushed_before else 2):
                emit(record(r, 'f%d.safetensors' % i))  # SCAN_BATCH records are written at once
            started.set()
            proceed.wait(10)
            emit(record(r, 'late.safetensors'))
        else:
            emit(record(r, 'keep.safetensors'))
        return True

    monkeypatch.setattr(scan, 'scan_root', fake_scan_root)
    lib.rescan()
    assert started.wait(10)
    remover = threading.Thread(target=lib.remove_root, args=(root.id,))
    remover.start()  # remove_root may wait for the scan's write: it must not deadlock
    time.sleep(0.2)
    proceed.set()
    remover.join(10)
    assert not remover.is_alive()
    wait_until(lambda: not lib.scan_status()['running'])
    lib._scan_thread.join(10)
    assert lib._index.keys_for_root(root.id) == []  # no row of the removed source came back
    assert [r['name'] for r in lib.files()] == ['keep.safetensors']  # the other source is scanned as usual
    assert [r.id for r in lib.roots()] == [other.id]


def test_a_removed_and_added_again_source_is_not_mistaken_for_the_old_one(libs, tmp_path, monkeypatch):
    first = tmp_path / 'first'
    second = tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    lib = libs([win_root(first, 'custom-1')])
    started, proceed = threading.Event(), threading.Event()

    def fake_scan_root(r, distro, emit, errors, cancel=None, known=None, has_known=None):
        emit(record(r, 'old.safetensors'))
        started.set()
        proceed.wait(10)
        return True

    monkeypatch.setattr(scan, 'scan_root', fake_scan_root)
    lib.rescan()
    assert started.wait(10)
    lib.remove_root('custom-1')
    added = lib.add_root('win', str(second))
    assert added.id == 'custom-1'  # the id is reused
    proceed.set()
    wait_until(lambda: not lib.scan_status()['running'])
    lib._scan_thread.join(10)
    assert lib._index.keys_for_root('custom-1') == []  # what the old scan read from the old folder is not stored


def test_a_cancelled_scan_is_not_recorded_as_finished(libs, tmp_path, monkeypatch):
    root = win_root(tmp_path / 'm')
    lib = libs([root])
    assert lib.scan_status()['finished_at'] is None

    def cancelled_scan_root(r, distro, emit, errors, cancel=None, known=None, has_known=None):
        emit(record(r, 'a.safetensors'))
        cancel.set()  # the user pressed Cancel
        return False

    monkeypatch.setattr(scan, 'scan_root', cancelled_scan_root)
    scan_and_wait(lib)
    assert lib._index.last_finished() is None  # the scan log does not call it finished
    assert lib.scan_status()['finished_at'] is None
    assert len(lib.files()) == 1  # what was read is kept (rows are only dropped by a complete scan)
    # a complete scan after it is recorded
    monkeypatch.setattr(scan, 'scan_root', lambda r, d, emit, errors, cancel=None, known=None, has_known=None:
                        (emit(record(r, 'a.safetensors')), True)[1])
    scan_and_wait(lib)
    assert lib._index.last_finished() is not None
    assert lib.scan_status()['finished_at']


def test_a_scan_that_ends_while_the_app_shuts_down_is_not_recorded_as_finished(libs, tmp_path, monkeypatch):
    """close() sets the shutdown event before it cancels the scan: a scan that ends in between is not a finished
    one either."""
    lib = libs([win_root(tmp_path / 'm')])

    def closing(r, distro, emit, errors, cancel=None, known=None, has_known=None):
        emit(record(r, 'a.safetensors'))
        lib._shutdown.set()  # the app is closing; the scan's cancel is not set yet
        return True

    monkeypatch.setattr(scan, 'scan_root', closing)
    scan_and_wait(lib)
    assert lib._index.last_finished() is None
    assert lib.scan_status()['finished_at'] is None


def test_a_scan_that_failed_as_a_whole_is_not_recorded_as_finished(libs, tmp_path, monkeypatch):
    lib = libs([win_root(tmp_path / 'm')])

    def boom(*a, **k):
        raise RuntimeError('the index broke')

    monkeypatch.setattr(lib._index, 'finish_root', boom)
    monkeypatch.setattr(scan, 'scan_root', lambda r, d, emit, errors, cancel=None, known=None, has_known=None: True)
    scan_and_wait(lib)
    assert lib.scan_status()['finished_at'] is None
    assert lib._index.last_finished() is None


# ---------------------------------------------------------------- B20: side "win" on a Linux host

def test_on_a_linux_host_win_paths_are_case_sensitive(monkeypatch):
    monkeypatch.setattr(fsops, 'IS_WINDOWS', False)
    here = [Root('a', 'A', 'win', '/data/Models', 'custom')]
    assert find_overlap('win', '/data/models', here) is None  # a different folder
    assert find_overlap('win', '/data/Models', here)[1] == 'same'
    assert find_overlap('win', '/data/Models/sub', here)[1] == 'inside'
    assert find_overlap('win', '/data', here)[1] == 'contains'
    assert find_overlap('win', '/data/Models2', here) is None  # a name that only starts the same
    assert service._norm_path('win', '/data/Models/') == '/data/Models'
    assert service._norm_path('win', '/data/a\\b') == '/data/a\\b'  # a backslash is a file name character there
    assert service._is_inside('win', '/data/Models/sub', '/data/Models')
    assert not service._is_inside('win', '/data/Models2', '/data/Models')


def test_on_windows_win_paths_are_case_insensitive_as_before(monkeypatch):
    monkeypatch.setattr(fsops, 'IS_WINDOWS', True)
    here = [Root('a', 'A', 'win', 'C:\\Models', 'custom')]
    assert find_overlap('win', 'c:\\models', here)[1] == 'same'
    assert find_overlap('win', 'C:/MODELS/sub', here)[1] == 'inside'
    assert find_overlap('win', 'C:\\', here)[1] == 'contains'
    assert find_overlap('win', 'C:\\Models2', here) is None
    assert service._norm_path('win', 'C:/Models/') == 'c:\\models'


def test_wsl_paths_are_unchanged_on_both_hosts(monkeypatch):
    for host in (True, False):
        monkeypatch.setattr(fsops, 'IS_WINDOWS', host)
        here = [Root('a', 'A', 'wsl', '/home/u/Models', 'custom')]
        assert find_overlap('wsl', '/home/u/models', here) is None
        assert find_overlap('wsl', '/home/u\\Models', here)[1] == 'same'
