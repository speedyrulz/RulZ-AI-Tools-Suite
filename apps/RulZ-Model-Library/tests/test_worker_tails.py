"""Background workers that clear their "running" mark before they have really ended: the hash worker (then it still
runs the on_idle hook, which uses the index, and closes its index connection) and the pickle check (then it still
closes its index connection). wait_idle() and close() must wait for all of that: before, they waited only while the
mark was set, so Library.close() could return with a worker still busy. On Windows that left the index's -wal file
unmerged (and the file held open) right after close(), which made test_022_rebuild_index fail now and then
(measured: 2 runs in 150)."""
import threading

from rulz_model_library import hashing, wsl
from rulz_model_library.index import Index

ROW = {'key': 'wsl:/x/b.safetensors', 'side': 'wsl', 'path': '/x/b.safetensors', 'name': 'b.safetensors',
       'folder': '/x', 'root_id': 'w', 'root_label': 'W', 'rel': 'b.safetensors', 'size': 5, 'mtime': 1.0,
       'format': 'safetensors', 'kind': 'other'}


def queue_with_a_slow_hook(tmp_path, monkeypatch):
    """A queue whose one job hashes at once, then whose on_idle hook waits until the test releases it (hook['go'])
    and reads the index."""
    index = Index(tmp_path / 'i.sqlite')
    index.upsert_file(dict(ROW), 1)
    hook = {'started': threading.Event(), 'go': threading.Event(), 'ended': threading.Event()}

    def slow_hook():
        hook['started'].set()
        hook['go'].wait(30)
        index.get(ROW['key'])  # the hook uses the index, as Library._after_hashing does
        hook['ended'].set()

    monkeypatch.setattr(wsl, 'run_agent', lambda *a, **k: (a[2]({'type': 'hash', 'sha256': 'a' * 64, 'size': 5,
                                                                  'mtime': 1.0}), 0)[1])
    q = hashing.HashQueue(index, lambda: 'U', on_idle=slow_hook)
    q.start([ROW['key']])
    assert hook['started'].wait(10)  # the queue ran dry: status() already says not running
    assert not q.status()['running']
    return q, index, hook


def test_close_waits_for_the_after_hashing_hook(tmp_path, monkeypatch):
    """Fails on the old code: close() returned while the hook was still sleeping."""
    q, index, hook = queue_with_a_slow_hook(tmp_path, monkeypatch)
    threading.Timer(0.3, hook['go'].set).start()  # released while close() waits
    q.close()
    assert hook['ended'].is_set()
    assert not any(t.name == 'hash-queue' and t.is_alive() for t in threading.enumerate())
    index.close()


def test_wait_idle_waits_for_the_after_hashing_hook(tmp_path, monkeypatch):
    """Fails on the old code: wait_idle() said idle at once."""
    q, index, hook = queue_with_a_slow_hook(tmp_path, monkeypatch)
    threading.Timer(0.3, hook['go'].set).start()  # released while wait_idle() waits
    assert q.wait_idle(10)
    assert hook['ended'].is_set()
    q.close()
    index.close()


def test_wait_idle_says_so_when_the_hook_outlasts_the_timeout(tmp_path, monkeypatch):
    q, index, hook = queue_with_a_slow_hook(tmp_path, monkeypatch)
    assert q.wait_idle(0.05) is False  # the hook is held: never released yet
    hook['go'].set()
    assert q.wait_idle(10) is True
    q.close()
    index.close()


# ---- the pickle check: the same tail (it clears _pickle_thread, then closes its index connection)

def test_library_close_waits_for_the_pickle_check_to_release_its_connection(tmp_path, make_st, monkeypatch):
    """Fails on the old code: close() joined only _pickle_thread, which the thread clears before it closes its
    connection, so the connection could still be open (and the index -wal unmerged) after close() returned."""
    from rulz_model_library.config import Root, Settings
    from rulz_model_library.service import Library
    make_st(tmp_path / 'models' / 'a.safetensors', {'w': ('F32', [2])})
    lib = Library(Settings(roots=[Root('win-t', 'T', 'win', str(tmp_path / 'models'), 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    lib._ready.wait(10)
    lib._startup_thread.join(10)
    tail = {'in': threading.Event(), 'go': threading.Event(), 'out': threading.Event()}
    real = Library._release_index

    def slow_release(self):
        if threading.current_thread().name == 'ml-pickle':
            tail['in'].set()
            tail['go'].wait(30)
            real(self)
            tail['out'].set()
        else:
            real(self)

    monkeypatch.setattr(Library, '_release_index', slow_release)
    monkeypatch.setattr(Library, '_pickle_pass', lambda self: self._index.count())  # uses the index, quickly
    lib._start_pickle_check()
    assert tail['in'].wait(10)
    assert lib._pickle_thread is None  # the check has stopped; only its connection release is left
    threading.Timer(0.3, tail['go'].set).start()
    lib.close()
    assert tail['out'].is_set()
