"""B10: a hash is checked against the file that was opened, not only against whatever the path names afterwards."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

from rulz_model_library import hashing, wsl
from rulz_model_library.index import Index

POSIX = not sys.platform.startswith('win')
CHANGED = 'the file changed while it was hashed'


@pytest.fixture
def wsl_agent():
    """The helper module, imported the way it is on the machine it runs on (it sits next to wsl.py)."""
    if str(Path(wsl.AGENT).parent) not in sys.path:
        sys.path.insert(0, str(Path(wsl.AGENT).parent))
    import wsl_agent as module
    return module


@pytest.fixture
def queue(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    q = hashing.HashQueue(ix, lambda: '')
    yield q
    q.close()
    ix.close()


def replace_by_rename(path, data):
    """A new file with the same size and mtime takes the old one's name (a rename over it)."""
    st = os.stat(path)
    tmp = str(path) + '.new'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(tmp, path)
    assert os.stat(path).st_size == st.st_size and os.stat(path).st_mtime_ns == st.st_mtime_ns


# ---- WSL helper (Linux: a rename over an open file works)

@pytest.mark.skipif(not POSIX, reason='a file that is open cannot be renamed over on Windows')
def test_the_wsl_helper_refuses_a_hash_when_the_path_was_replaced_during_the_read(wsl_agent, tmp_path, monkeypatch):
    p = tmp_path / 'm.safetensors'
    old = b'a' * 5000
    p.write_bytes(old)
    lines = []
    monkeypatch.setattr(wsl_agent, 'emit', lines.append)
    real_sha = hashlib.sha256

    class Hook:
        def __init__(self):
            self.h = real_sha()
            self.done = False

        def update(self, block):
            self.h.update(block)
            if not self.done:
                self.done = True
                replace_by_rename(p, b'b' * 5000)

        def hexdigest(self):
            return self.h.hexdigest()

    monkeypatch.setattr(wsl_agent.hashlib, 'sha256', Hook)
    assert wsl_agent.cmd_hash([str(p)]) == 0
    assert [x for x in lines if x['type'] == 'hash'] == [], 'the old file was hashed under the new file\'s name'
    assert lines[-1]['type'] == 'error' and CHANGED in lines[-1]['message']


@pytest.mark.skipif(not POSIX, reason='a file that is open cannot be renamed over on Windows')
def test_the_wsl_helper_still_hashes_an_untouched_file(wsl_agent, tmp_path, monkeypatch):
    p = tmp_path / 'm.safetensors'
    p.write_bytes(b'abc' * 3000)
    lines = []
    monkeypatch.setattr(wsl_agent, 'emit', lines.append)
    assert wsl_agent.cmd_hash([str(p)]) == 0
    assert lines[-1]['type'] == 'hash' and lines[-1]['sha256'] == hashlib.sha256(b'abc' * 3000).hexdigest()


def test_the_wsl_helper_refuses_when_the_path_names_another_file_by_identity(wsl_agent, tmp_path, monkeypatch):
    """Same size and mtime, other file: seen through the stat of the path (also works on a Windows host)."""
    p = tmp_path / 'm.safetensors'
    p.write_bytes(b'a' * 100)
    lines = []
    monkeypatch.setattr(wsl_agent, 'emit', lines.append)
    real_stat = os.stat
    calls = {'n': 0}

    def fake_stat(path, *a, **k):
        st = real_stat(path, *a, **k)
        if str(path) == str(p):
            calls['n'] += 1
            if calls['n'] >= 2:  # the check after the read: the path now names a file with another identity
                return os.stat_result((st.st_mode, st.st_ino + 1, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                       st.st_size, st.st_atime, st.st_mtime, st.st_ctime))
        return st

    monkeypatch.setattr(wsl_agent.os, 'stat', fake_stat)
    assert wsl_agent.cmd_hash([str(p)]) == 0
    assert [x for x in lines if x['type'] == 'hash'] == []
    assert lines[-1]['type'] == 'error' and CHANGED in lines[-1]['message']


# ---- Windows side (hashing.HashQueue._hash_windows)

def test_the_windows_hash_refuses_when_the_path_names_another_file_afterwards(queue, tmp_path, monkeypatch):
    p = tmp_path / 'm.safetensors'
    p.write_bytes(b'a' * 100)
    real_stat = os.stat
    calls = {'n': 0}

    def fake_stat(path, *a, **k):
        st = real_stat(path, *a, **k)
        if str(path) == str(p):
            calls['n'] += 1
            if calls['n'] >= 2:  # same size and mtime, another file index
                return os.stat_result((st.st_mode, st.st_ino + 1, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                       st.st_size, st.st_atime, st.st_mtime, st.st_ctime))
        return st

    monkeypatch.setattr(hashing.os, 'stat', fake_stat)
    assert queue._hash_windows(str(p)) == {'error': CHANGED}


@pytest.mark.skipif(not POSIX, reason='a file that is open cannot be renamed over on Windows')
def test_the_windows_side_code_refuses_a_replaced_file_too(queue, tmp_path, monkeypatch):
    """The same hash code run on Linux (where the rename over an open file is possible)."""
    p = tmp_path / 'm.safetensors'
    p.write_bytes(b'a' * 5000)
    real_sha = hashlib.sha256

    class Hook:
        def __init__(self):
            self.h = real_sha()
            self.done = False

        def update(self, block):
            self.h.update(block)
            if not self.done:
                self.done = True
                replace_by_rename(p, b'b' * 5000)

        def hexdigest(self):
            return self.h.hexdigest()

    monkeypatch.setattr(hashing.hashlib, 'sha256', Hook)
    assert queue._hash_windows(str(p)) == {'error': CHANGED}


def test_the_windows_hash_of_an_untouched_file_is_unchanged(queue, tmp_path):
    p = tmp_path / 'm.safetensors'
    data = b'xyz' * 4000
    p.write_bytes(data)
    r = queue._hash_windows(str(p))
    assert r['sha256'] == hashlib.sha256(data).hexdigest() and r['size'] == len(data)
    assert r['mtime'] == os.stat(p).st_mtime
