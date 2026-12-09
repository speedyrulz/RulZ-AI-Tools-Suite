"""HF Manager 1.8.3: the instance helper (remote_agent.py): "already there" by checksum, token_sent, pid reuse and a
full disk. No network, no instance: the Hub is replaced by a small stand-in."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulz_hf_manager import remote_agent  # noqa: E402


def make_runner(tmp_path, items, mode='keep', **extra) -> remote_agent.Runner:
    folder = tmp_path / 'job'
    folder.mkdir(exist_ok=True)
    job = {'id': 'j1', 'dest': str(tmp_path / 'dest'), 'mode': mode, 'items': items}
    job.update(extra)
    (folder / 'job.json').write_text(json.dumps(job))
    return remote_agent.Runner(str(folder))


class FakeHub:
    """hf_hub_download into local_dir: writes NEW into the staged file."""

    def __init__(self, content: bytes = b'NEW!') -> None:
        self.calls: list = []
        self.content = content

    def hf_hub_download(self, repo, path, repo_type=None, revision=None, local_dir=None, cache_dir=None):
        self.calls.append(path)
        target = Path(local_dir, *path.split('/'))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.content)
        return str(target)


def item(data: bytes, **kw) -> dict:
    base = {'kind': 'model', 'repo': 'a/m', 'rev': None, 'path': 'w.bin', 'size': len(data), 'dest': 'w.bin',
            'sha256': None, 'blob_id': None}
    base.update(kw)
    return base


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def put_old(tmp_path, data: bytes) -> Path:
    final = tmp_path / 'dest' / 'w.bin'
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_bytes(data)
    return final


# ---------------------------------------------------------------- B6: size and checksum

def test_same_size_same_sha256_is_skipped(tmp_path):
    old = b'OLD!'
    it = item(old, sha256=hashlib.sha256(old).hexdigest())
    r = make_runner(tmp_path, [it])
    final = put_old(tmp_path, old)
    hf = FakeHub()
    r.fetch(hf, None, it)
    assert hf.calls == [] and r.skipped == 1 and r.skipped_by_size == 0 and r.replaced == 0
    assert final.read_bytes() == old


def test_same_size_other_sha256_is_replaced(tmp_path):
    it = item(b'NEW!', sha256=hashlib.sha256(b'NEW!').hexdigest())
    r = make_runner(tmp_path, [it])
    final = put_old(tmp_path, b'OLD!')
    hf = FakeHub()
    r.fetch(hf, None, it)
    assert hf.calls == ['w.bin'] and r.skipped == 0 and r.replaced == 1
    assert final.read_bytes() == b'NEW!'
    r.write()
    st = json.loads((tmp_path / 'job' / 'status.json').read_text())
    assert st['replaced'] == 1 and st['skipped'] == 0 and st['skipped_by_size'] == 0


def test_same_size_blob_id_decides_when_there_is_no_sha256(tmp_path):
    old = b'OLD!'
    r = make_runner(tmp_path, [])
    final = put_old(tmp_path, old)
    hf = FakeHub()
    r.fetch(hf, None, item(old, blob_id=blob_id(old)))
    assert hf.calls == [] and r.skipped == 1 and r.skipped_by_size == 0
    r.fetch(hf, None, item(old, blob_id=blob_id(b'NEW!')))
    assert hf.calls == ['w.bin'] and r.skipped == 1 and r.replaced == 1
    assert final.read_bytes() == b'NEW!'


def test_same_size_without_a_checksum_is_skipped_by_size(tmp_path):
    r = make_runner(tmp_path, [])
    put_old(tmp_path, b'OLD!')
    hf = FakeHub()
    r.fetch(hf, None, item(b'OLD!'))  # sha256 None, blob_id None
    old_style = item(b'OLD!')
    del old_style['sha256'], old_style['blob_id']  # a job.json from before 1.8.3
    r.fetch(hf, None, old_style)
    assert hf.calls == [] and r.skipped == 2 and r.skipped_by_size == 2 and r.replaced == 0
    r.write()
    st = json.loads((tmp_path / 'job' / 'status.json').read_text())
    assert (st['skipped'], st['skipped_by_size'], st['replaced']) == (2, 2, 0)


def test_other_size_is_downloaded_whatever_the_checksum(tmp_path):
    new = b'NEW!!'
    it = item(new, sha256=hashlib.sha256(b'OLD!').hexdigest())
    r = make_runner(tmp_path, [it])
    final = put_old(tmp_path, b'OLD!')
    hf = FakeHub(new)
    r.fetch(hf, None, it)
    # the old file of another size was overwritten: the card says so (live test 2026-12-09: a 548 MB file was
    # overwritten by a 6.4 GB one of the same name and the card showed nothing)
    assert hf.calls and r.skipped == 0 and r.replaced == 1 and final.read_bytes() == new


def test_a_new_file_is_not_counted_as_replaced(tmp_path):
    it = item(b'NEW!', sha256=hashlib.sha256(b'NEW!').hexdigest())
    r = make_runner(tmp_path, [it])
    hf = FakeHub()
    r.fetch(hf, None, it)
    assert hf.calls == ['w.bin'] and r.replaced == 0 and (tmp_path / 'dest' / 'w.bin').read_bytes() == b'NEW!'


def test_failed_download_keeps_the_old_file(tmp_path):
    it = item(b'NEW!', sha256=hashlib.sha256(b'NEW!').hexdigest())
    r = make_runner(tmp_path, [it])
    final = put_old(tmp_path, b'OLD!')

    class Broken:
        def hf_hub_download(self, *a, **k):
            raise RuntimeError('connection reset')

    with pytest.raises(RuntimeError):
        r.fetch(Broken(), None, it)
    assert final.read_bytes() == b'OLD!' and r.replaced == 0


def test_digest_reads_in_chunks(tmp_path):
    data = os.urandom((1 << 20) * 2 + 5)
    p = tmp_path / 'big'
    p.write_bytes(data)
    assert remote_agent.file_digest(str(p), 'sha256') == hashlib.sha256(data).hexdigest()
    assert remote_agent.file_digest(str(p), 'blob', len(data)) == blob_id(data)


# ---------------------------------------------------------------- token_sent

def start_payload(job_id, token):
    return {'job': {'id': job_id, 'dest': str(Path('x')), 'items': []}, 'token': token, 'source': ''}


def test_token_sent_is_recorded_before_spawn_and_echoed(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    seen = {}

    def spawn(folder, token, source):
        seen['job'] = json.loads(Path(folder, 'job.json').read_text())  # already written when spawn runs
        return 999999

    monkeypatch.setattr(remote_agent, 'spawn', spawn)
    payload = start_payload('j1', 'hf_secret')
    payload['job']['dest'] = str(tmp_path / 'd')
    st = remote_agent.cmd_start(payload)
    assert seen['job']['token_sent'] is True and st['token_sent'] is True
    assert 'hf_secret' not in (tmp_path / 'j1' / 'job.json').read_text()

    payload = start_payload('j2', '')
    payload['job']['dest'] = str(tmp_path / 'd')
    assert remote_agent.cmd_start(payload)['token_sent'] is False


def test_retry_rewrites_token_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    folder = tmp_path / 'j1'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path), 'items': [], 'token_sent': True}))
    (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'error', 'finished': 1}))
    monkeypatch.setattr(remote_agent, 'spawn', lambda *a: 999999)
    assert remote_agent.job_status('j1')['token_sent'] is True
    st = remote_agent.cmd_retry({'id': 'j1', 'token': '', 'source': ''})
    assert st['token_sent'] is False
    assert json.loads((folder / 'job.json').read_text())['token_sent'] is False


def test_old_job_has_no_token_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    folder = tmp_path / 'j1'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path), 'items': []}))
    (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'done', 'finished': 1}))
    assert 'token_sent' not in remote_agent.job_status('j1')


def test_runner_keeps_token_sent_in_job_json(tmp_path):
    make_runner(tmp_path, [], token_sent=True)
    assert json.loads((tmp_path / 'job' / 'job.json').read_text())['token_sent'] is True


# ---------------------------------------------------------------- B9: pid reuse

def test_runner_alive_checks_the_command_line(tmp_path, monkeypatch):
    folder = str(tmp_path / 'jobs' / 'j1')
    monkeypatch.setattr(remote_agent, 'pid_alive', lambda pid: True)
    monkeypatch.setattr(os, 'name', 'posix')
    cases = [([sys.executable, folder + '/runner.py', '--run', folder], True),
             ([sys.executable, 'runner.py', '--run', folder], True),
             (['sleep', '60'], False),
             ([sys.executable, folder + '/runner.py', '--run', str(tmp_path / 'other')], False),
             (['python', 'other.py', '--run', folder], False),
             (None, False), ([], False)]
    for args, expected in cases:
        monkeypatch.setattr(remote_agent, 'proc_cmdline', lambda pid, a=args: a)
        assert remote_agent.runner_alive(4242, folder) is expected, args
    monkeypatch.setattr(remote_agent, 'pid_alive', lambda pid: False)
    assert remote_agent.runner_alive(4242, folder) is False


@pytest.mark.skipif(os.name == 'nt', reason='needs /proc and a POSIX sleep')
def test_status_and_cancel_ignore_a_reused_pid(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    folder = tmp_path / 'j1'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path), 'items': []}))
    decoy = subprocess.Popen(['sleep', '60'], start_new_session=True)
    try:
        (folder / 'runner.pid').write_text(str(decoy.pid))
        assert remote_agent.job_status('j1')['state'] == 'stopped'  # queued, no spawn time: older than the grace
        st = remote_agent.cmd_cancel({'id': 'j1'})
        assert st['state'] == 'stopped'  # no runner of ours: already over, as for any dead runner
        assert decoy.poll() is None  # the unrelated process was never signalled
        # A status that says "running" with the decoy's pid, inside the grace: cancel still must not signal it.
        (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'running', 'pid': decoy.pid,
                                                        'spawned': 0}))
        monkeypatch.setattr(remote_agent, 'job_status', lambda jid: json.loads((folder / 'status.json').read_text()))
        st = remote_agent.cmd_cancel({'id': 'j1'})
        assert decoy.poll() is None
        assert json.loads((folder / 'status.json').read_text())['state'] == 'cancelled'
    finally:
        decoy.kill()
        decoy.wait()


# ---------------------------------------------------------------- B28: disk full

def run_with(tmp_path, monkeypatch, errors, count=3):
    items = [item(b'x' * (10 * (count - i)), path='f%d.bin' % i, dest='f%d.bin' % i) for i in range(count)]
    r = make_runner(tmp_path, items, workers=1)
    fetched = []

    def fetch(hf, api, it):
        fetched.append(it['path'])
        if len(fetched) == 1 and errors is not None:
            raise errors

    monkeypatch.setattr(r, 'fetch', fetch)
    monkeypatch.setattr(r, 'hub', lambda: types.SimpleNamespace(HfApi=lambda: None))
    monkeypatch.setattr(remote_agent.time, 'sleep', lambda *_a: None)
    r.run()
    st = json.loads((tmp_path / 'job' / 'status.json').read_text())
    return st, fetched


def test_enospc_stops_the_whole_job(tmp_path, monkeypatch):
    st, fetched = run_with(tmp_path, monkeypatch, OSError(errno.ENOSPC, 'No space left on device'))
    assert st['state'] == 'error'
    assert st['error'] == "The instance's disk is full: 0 of 3 files done. Free space, then Retry."
    assert fetched == ['f0.bin']  # not tried again, and the other two never fetched


def test_disk_full_by_text_only(tmp_path, monkeypatch):
    st, fetched = run_with(tmp_path, monkeypatch, RuntimeError('write failed: No space left on device (os error 28)'))
    assert st['state'] == 'error' and st['error'].startswith("The instance's disk is full: 0 of 3 files")
    assert fetched == ['f0.bin']


def test_other_errors_still_retry(tmp_path, monkeypatch):
    st, fetched = run_with(tmp_path, monkeypatch, RuntimeError('connection reset'))
    assert st['state'] == 'done' and fetched.count('f0.bin') == 2


# ---------------------------------------------------------------- review fixes

def _cross_volume(monkeypatch, copy_fails: bool):
    """os.replace / os.rename of a staged file fail like EXDEV; the copy can fail half way like ENOSPC."""
    real_replace, real_rename, real_copyfile = os.replace, os.rename, remote_agent.shutil.copyfile

    def exdev(real):
        def f(src, dst, *a, **k):
            if '.rulz-hf-partial' in str(src):
                raise OSError(errno.EXDEV, 'Invalid cross-device link')
            return real(src, dst, *a, **k)
        return f

    def copyfile(src, dst, *a, **k):
        if copy_fails:
            Path(dst).write_bytes(b'NE')  # half a file, then the disk is full
            raise OSError(errno.ENOSPC, 'No space left on device')
        return real_copyfile(src, dst, *a, **k)

    monkeypatch.setattr(os, 'replace', exdev(real_replace))
    monkeypatch.setattr(os, 'rename', exdev(real_rename))
    monkeypatch.setattr(remote_agent.shutil, 'copyfile', copyfile)


def test_cross_volume_copy_failure_keeps_the_old_file(tmp_path, monkeypatch):
    it = item(b'NEW!', sha256=hashlib.sha256(b'NEW!').hexdigest())
    r = make_runner(tmp_path, [it])
    final = put_old(tmp_path, b'OLD!')
    _cross_volume(monkeypatch, copy_fails=True)
    with pytest.raises(OSError):
        r.fetch(FakeHub(), None, it)
    assert final.read_bytes() == b'OLD!' and r.replaced == 0
    assert sorted(p.name for p in final.parent.iterdir() if not p.name.startswith('.rulz-hf-partial')) == ['w.bin']  # no temporary file left


def test_cross_volume_copy_replaces_in_one_step(tmp_path, monkeypatch):
    it = item(b'NEW!', sha256=hashlib.sha256(b'NEW!').hexdigest())
    r = make_runner(tmp_path, [it])
    final = put_old(tmp_path, b'OLD!')
    _cross_volume(monkeypatch, copy_fails=False)
    r.fetch(FakeHub(), None, it)
    assert final.read_bytes() == b'NEW!' and r.replaced == 1
    assert sorted(p.name for p in final.parent.iterdir() if not p.name.startswith('.rulz-hf-partial')) == ['w.bin']
    assert not (Path(r.staging_for(it)) / 'w.bin').exists()


def test_disk_full_status_is_written_after_freeing_the_staging_folder(tmp_path, monkeypatch):
    items = [item(b'x' * 10, path='f0.bin', dest='f0.bin')]
    r = make_runner(tmp_path, items, workers=1)
    real_write = remote_agent.write_json

    def write_json(path, data):  # a full disk: writing fails while the partial download is still there
        if os.path.isdir(r.staging):
            raise OSError(errno.ENOSPC, 'No space left on device')
        return real_write(path, data)

    def fetch(hf, api, it):
        os.makedirs(r.staging, exist_ok=True)
        Path(r.staging, 'f0.bin.incomplete').write_bytes(b'partial')
        raise OSError(errno.ENOSPC, 'No space left on device')

    monkeypatch.setattr(r, 'fetch', fetch)
    monkeypatch.setattr(r, 'hub', lambda: types.SimpleNamespace(HfApi=lambda: None))
    monkeypatch.setattr(remote_agent, 'write_json', write_json)
    r.run()
    st = json.loads((tmp_path / 'job' / 'status.json').read_text())
    assert st['state'] == 'error' and st['error'].startswith("The instance's disk is full: 0 of 1 files")
    assert not os.path.isdir(r.staging)


def test_final_write_failure_does_not_crash_the_runner(tmp_path, monkeypatch):
    r = make_runner(tmp_path, [])
    r.hub = lambda: types.SimpleNamespace(HfApi=lambda: None)
    calls = {'n': 0}
    real_write = remote_agent.write_json

    def write_json(path, data):
        calls['n'] += 1
        if data.get('state') in ('done', 'error'):
            raise OSError(errno.ENOSPC, 'No space left on device')
        return real_write(path, data)

    monkeypatch.setattr(remote_agent, 'write_json', write_json)
    r.run()  # must not raise


def test_reporter_cannot_write_after_the_final_status(tmp_path, monkeypatch):
    items = [item(b'x' * 10, path='f0.bin', dest='f0.bin')]
    r = make_runner(tmp_path, items, workers=1)

    def slow_partial():
        time.sleep(0.6)  # the reporter is inside this when the job ends
        return 123

    def fetch(hf, api, it):
        time.sleep(2.2)  # the reporter's first round starts at 2 s

    monkeypatch.setattr(r, 'fetch', fetch)
    monkeypatch.setattr(r, 'partial_bytes', slow_partial)
    monkeypatch.setattr(r, 'hub', lambda: types.SimpleNamespace(HfApi=lambda: None))
    r.run()
    time.sleep(0.8)
    st = json.loads((tmp_path / 'job' / 'status.json').read_text())
    assert st['state'] == 'done' and st['partial'] == 0


def test_backoff_wakes_when_the_job_is_stopped(tmp_path):
    it = item(b'x' * 10, path='f0.bin', dest='f0.bin')
    r = make_runner(tmp_path, [it])

    def fetch(hf, api, item_):
        threading.Timer(0.2, r.stop.set).start()
        raise RuntimeError('connection reset')

    r.fetch = fetch
    t0 = time.time()
    r.one(None, None, it)
    assert time.time() - t0 < 2  # the first backoff is 3 s


def test_reporter_held_past_the_join_timeout_still_cannot_write(tmp_path, monkeypatch):
    items = [item(b'x' * 10, path='f0.bin', dest='f0.bin')]
    r = make_runner(tmp_path, items, workers=1)
    monkeypatch.setattr(remote_agent, 'REPORTER_JOIN_TIMEOUT', 0.1)

    def slow_partial():
        time.sleep(1.2)  # far longer than the join waits
        return 123

    def fetch(hf, api, it):
        time.sleep(2.2)

    monkeypatch.setattr(r, 'fetch', fetch)
    monkeypatch.setattr(r, 'partial_bytes', slow_partial)
    monkeypatch.setattr(r, 'hub', lambda: types.SimpleNamespace(HfApi=lambda: None))
    r.run()
    assert r.reporter_thread.is_alive()  # the join gave up
    r.reporter_thread.join(5)
    st = json.loads((tmp_path / 'job' / 'status.json').read_text())
    assert st['state'] == 'done' and st['partial'] == 0
