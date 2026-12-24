"""Audit 2026-12-13, core fixes: folder downloads without snapshot_download (P6), a mirror keeps files changed on the
Hub meanwhile (B3), plans pinned to one commit (B4), the cross-volume copy name (B5), the per-job lock (B1), the job
list trim (B6), result_is_dir, and no save for an unchanged recent list (U6).

No network, no token, no instance: the Hub and the instance are faked."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import pytest
from huggingface_hub.hf_api import RepoFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulz_hf_manager import config, hub, jobs, remote_agent, vast  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, '_unread', False)
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')


SHA = 'a1' * 20


def _file(path: str, size: int = 3, oid: str = 'o1') -> RepoFile:
    return RepoFile(path=path, size=size, oid=oid)


# ---------------------------------------------------------------- P6: folder downloads fetch the known files

class DownloadHub:
    """What RepoFS.download calls. snapshot_download is a trap: it lists the whole repo first."""

    def __init__(self, files: dict[str, int], fail: str | None = None) -> None:
        self.files = files
        self.fail = fail
        self.calls: list[tuple] = []
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0

    def repo_info(self, repo_id, **kw):
        return types.SimpleNamespace(sha=SHA)

    def list_repo_tree(self, repo_id, path_in_repo=None, recursive=False, **kw):
        prefix = (path_in_repo + '/') if path_in_repo else ''
        return iter([_file(p, s) for p, s in self.files.items() if p.startswith(prefix)])

    def get_paths_info(self, repo_id, paths, **kw):
        return [_file(p, self.files[p]) for p in paths if p in self.files]

    def hf_hub_download(self, repo_id, filename, repo_type=None, revision=None, local_dir=None, **kw):
        with self.lock:
            self.calls.append((repo_id, filename, repo_type, revision, str(local_dir)))
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            time.sleep(0.02)
            if filename == self.fail:
                raise OSError('connection lost')
            target = Path(local_dir, *filename.split('/'))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'x' * self.files[filename])
            return str(target)
        finally:
            with self.lock:
                self.running -= 1

    def snapshot_download(self, *a, **kw):
        raise AssertionError('snapshot_download lists the whole repo before it filters: not for a known file list')


class FakeJob:
    written_bytes = 0

    def __init__(self) -> None:
        self.progress = None
        self.message = ''
        self.detail = ''

    def set(self, progress=None, message=None, detail=None):
        if progress is not None:
            self.progress = progress
        if message is not None:
            self.message = message
        if detail is not None:
            self.detail = detail


def test_p6_folder_download_fetches_the_listed_files_without_snapshot_download(monkeypatch, tmp_path):
    files = {f'sample/10BT/{i:03d}.parquet': 10 + i for i in range(15)}
    files['other/skip.bin'] = 5
    fake = DownloadHub(files)
    monkeypatch.setattr(hub, 'api', lambda: fake)
    job = FakeJob()
    out = hub.RepoFS('dataset', 'u/d', 'main').download([hub.Entry('sample', True)], tmp_path / 'out', job)
    assert out == tmp_path / 'out'
    assert sorted(c[1] for c in fake.calls) == sorted(p for p in files if p.startswith('sample/'))
    assert {(c[0], c[2], c[3], c[4]) for c in fake.calls} == {('u/d', 'dataset', SHA, str(tmp_path / 'out'))}
    assert fake.peak <= 8
    assert (tmp_path / 'out' / 'sample' / '10BT' / '014.parquet').stat().st_size == 24
    assert not (tmp_path / 'out' / 'other').exists()
    assert job.progress == 1.0 and job.message == '15/15 files'


def test_p6_a_failing_file_stops_the_download_and_raises(monkeypatch, tmp_path):
    files = {f'd/{i:03d}.bin': 4 for i in range(40)}
    fake = DownloadHub(files, fail='d/001.bin')
    monkeypatch.setattr(hub, 'api', lambda: fake)
    with pytest.raises(Exception, match='connection lost|not downloaded'):
        hub.RepoFS('model', 'u/m').download([hub.Entry('d', True)], tmp_path / 'out', FakeJob())
    assert len(fake.calls) < 40  # the files nobody had started yet were skipped


# ---------------------------------------------------------------- B3: a mirror keeps what changed on the Hub meanwhile

def _mirror(monkeypatch, tmp_path, remote, now, revision=None, pr=None, create_pr=False):
    """upload_folder(mirror=True) of a folder holding keep.txt; ``remote`` is the planning listing, ``now`` what
    get_paths_info finds when the deletion commit is about to go. Returns (commits, lookups)."""
    lookups: list[tuple] = []
    api = types.SimpleNamespace(
        upload_folder=lambda **kw: types.SimpleNamespace(pr_revision=pr),
        # the branch or pull request head after the upload: every look and the deletion are at this commit
        repo_info=lambda repo, **kw: (lookups.append(('head', kw.get('revision'))),
                                      types.SimpleNamespace(sha='HEAD1'))[1],
        get_paths_info=lambda repo, paths, **kw: (lookups.append((list(paths), kw.get('revision'))),
                                                  [_file(p, 1, now[p]) for p in paths if p in now])[1])
    monkeypatch.setattr(hub, 'api', lambda: api)
    (tmp_path / 'keep.txt').write_text('x')
    monkeypatch.setattr(hub.RepoFS, 'list_files',
                        lambda self, folder='': [hub.Entry(p, False, size=1, blob_id=b) for p, b in remote.items()])
    commits: list[tuple] = []
    monkeypatch.setattr(hub.RepoFS, '_commit',
                        lambda self, ops, message, create_pr_, parent_commit=None: commits.append(
                            ([o.path_in_repo for o in ops], message, self.revision, create_pr_, parent_commit)))
    hub.RepoFS('model', 'a/m', revision).upload_folder(tmp_path, '', 'msg', mirror=True, create_pr=create_pr)
    return commits, lookups


def test_b3_mirror_deletes_only_files_unchanged_since_the_plan(monkeypatch, tmp_path):
    remote = {'same.bin': 'b1', 'changed.bin': 'b2', 'gone.bin': 'b3'}
    now = {'same.bin': 'b1', 'changed.bin': 'NEW'}  # gone.bin was removed by someone else already
    commits, lookups = _mirror(monkeypatch, tmp_path, remote, now)
    assert commits[0][0] == ['same.bin']
    assert '1 file(s)' in commits[0][1] and '1 kept' in commits[0][1]
    assert lookups[0] == ('head', None)
    assert set(lookups[1][0]) == set(remote) and lookups[1][1] == 'HEAD1'  # looked at the head commit
    assert commits[0][4] == 'HEAD1'  # and the deletion names it: a change made after the look is refused


def test_b3_mirror_looks_in_the_pull_request_the_upload_opened(monkeypatch, tmp_path):
    commits, lookups = _mirror(monkeypatch, tmp_path, {'old.bin': 'b1'}, {'old.bin': 'b1'}, pr='refs/pr/7',
                               create_pr=True)
    assert lookups[0] == ('head', 'refs/pr/7')
    assert commits[0][0] == ['old.bin'] and commits[0][2] == 'refs/pr/7' and commits[0][4] == 'HEAD1'


def test_b3_a_file_without_known_checksum_is_still_looked_up(monkeypatch, tmp_path):
    # gone.bin has no checksum in the plan; it is gone at the head, so it is not in the deletion (which would fail)
    commits, _ = _mirror(monkeypatch, tmp_path, {'a.bin': None, 'gone.bin': None}, {'a.bin': 'x'})
    assert commits[0][0] == ['a.bin']


def test_b3_nothing_left_to_delete_makes_no_commit(monkeypatch, tmp_path):
    commits, _ = _mirror(monkeypatch, tmp_path, {'old.bin': 'b1'}, {'old.bin': 'CHANGED'}, revision='dev')
    assert commits == []


# ---------------------------------------------------------------- B4: a plan is pinned to one commit

class TreeApi:
    def __init__(self, files, sha=SHA):
        self.files = files
        self.sha = sha
        self.revisions: list = []

    def repo_info(self, repo_id, **kw):
        self.revisions.append(('repo_info', kw.get('revision')))
        return types.SimpleNamespace(sha=self.sha)

    def list_repo_tree(self, repo_id, path_in_repo=None, recursive=False, **kw):
        self.revisions.append(('tree', kw.get('revision')))
        prefix = (path_in_repo + '/') if path_in_repo else ''
        return iter([f for f in self.files if f.path.startswith(prefix)])

    def get_paths_info(self, repo_id, paths, **kw):
        self.revisions.append(('paths', kw.get('revision')))
        return [f for f in self.files if f.path in paths]


A = vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='Instance 111 - A')


@pytest.fixture
def remote_calls(monkeypatch):
    calls: list = []

    class FakeRemote:
        def __init__(self, conn):
            self.conn = conn

        def call(self, cmd, timeout=90, **args):
            calls.append((cmd, self.conn, args))
            return {'id': 'job1', 'state': 'queued'}

    monkeypatch.setattr(vast, 'Remote', FakeRemote)
    monkeypatch.setattr(vast, 'runner_source', lambda: 'runner-src')
    monkeypatch.setattr(hub, 'configured_token', lambda: 'hf_test_token')
    return calls


def test_b4_listing_and_items_use_one_commit_but_the_cache_layout_keeps_the_branch(monkeypatch, remote_calls):
    api = TreeApi([_file('a.bin', 5, 'o1'), _file('sub/b.bin', 6, 'o2')])
    monkeypatch.setattr(hub, 'api', lambda: api)
    src = vast.Source('model', 'u/r', None, ['a.bin', 'sub'], ['sub'])
    rows = vast.list_source_files(src)
    assert [r[0] for r in rows] == ['a.bin', 'sub/b.bin']
    listing = [rev for what, rev in api.revisions if what in ('tree', 'paths')]
    assert listing and set(listing) == {SHA}  # every listing at the commit, not at the branch

    keep = vast.build_plan([src], 'keep', listed={0: rows})
    assert [i.rev for i in keep.items] == [None, None]  # identity stays on the branch
    vast.save_attached(A)
    vast.start_transfer(keep, '/workspace', 'keep', 't', A, False)
    items = remote_calls[-1][2]['job']['items']
    assert [i['rev'] for i in items] == [SHA, SHA]  # the instance fetches the commit that was planned

    cache = vast.build_plan([src], 'cache', listed={0: rows})
    vast.start_transfer(cache, '/workspace', 'cache', 't', A, False)
    assert [i['rev'] for i in remote_calls[-1][2]['job']['items']] == [None, None]  # refs/<branch> is written


def test_b4_the_same_file_planned_at_two_commits_is_still_one_file(monkeypatch):
    api = TreeApi([_file('a.bin', 5, 'o1')])
    monkeypatch.setattr(hub, 'api', lambda: api)
    src = vast.Source('model', 'u/r')
    first = vast.list_source_files(src)
    api.sha = 'b2' * 20
    second = vast.list_source_files(src)
    plan = vast.build_plan([src, src], 'keep', listed={0: first, 1: second})
    assert len(plan.items) == 1 and plan.collisions() == []


# ---------------------------------------------------------------- B5: the cross-volume copy never reuses a name

def test_b5_cross_volume_copy_leaves_a_file_with_the_old_part_name_alone(tmp_path, monkeypatch):
    folder = tmp_path / 'job'
    folder.mkdir()
    data = b'NEW!'
    item = {'kind': 'model', 'repo': 'a/m', 'rev': None, 'path': 'w.bin', 'size': len(data), 'dest': 'w.bin',
            'sha256': None, 'blob_id': None}
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path / 'dest'), 'mode': 'keep',
                                                 'items': [item]}))
    runner = remote_agent.Runner(str(folder))
    final = tmp_path / 'dest' / 'w.bin'
    final.parent.mkdir()
    old_part = Path(str(final) + '.rulz-part-%d' % os.getpid())
    old_part.write_bytes(b'someone else')

    class Hub:
        def hf_hub_download(self, repo, path, repo_type=None, revision=None, local_dir=None, cache_dir=None):
            target = Path(local_dir, *path.split('/'))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return str(target)

    real_replace = os.replace
    state = {'n': 0}

    def replace(src, dst):
        state['n'] += 1
        if state['n'] == 1:
            raise OSError(18, 'Invalid cross-device link')
        return real_replace(src, dst)

    monkeypatch.setattr(remote_agent.os, 'replace', replace)
    runner.fetch(Hub(), None, item)
    assert final.read_bytes() == data
    assert old_part.read_bytes() == b'someone else'
    assert {p.name for p in final.parent.iterdir() if p.is_file()} == {'w.bin', old_part.name}  # no leftover temp


def test_r10_the_cross_volume_temp_name_does_not_grow_with_the_file_name(tmp_path, monkeypatch):
    """A long (valid) file name plus '.' and '.rulz-part-' and the random part passed NAME_MAX, and the copy failed.
    NAME_MAX is made small here (100) so that the folder paths of the test stay short on Windows."""
    name = 'x' * 90 + '.bin'
    folder = tmp_path / 'job'
    folder.mkdir()
    data = b'DATA'
    item = {'kind': 'model', 'repo': 'a/m', 'rev': None, 'path': name, 'size': len(data), 'dest': name,
            'sha256': None, 'blob_id': None}
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path / 'dest'), 'mode': 'keep',
                                                 'items': [item]}))
    runner = remote_agent.Runner(str(folder))
    final = tmp_path / 'dest' / name

    class Hub:
        def hf_hub_download(self, repo, path, repo_type=None, revision=None, local_dir=None, cache_dir=None):
            target = Path(local_dir, *path.split('/'))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return str(target)

    real_replace, real_mkstemp = os.replace, tempfile.mkstemp
    state = {'n': 0}

    def replace(src, dst):
        state['n'] += 1
        if state['n'] == 1:
            raise OSError(18, 'Invalid cross-device link')
        return real_replace(src, dst)

    def mkstemp(suffix=None, prefix=None, dir=None, text=False):
        if len(prefix or '') + 8 > 100:  # the random part is 8 characters
            raise OSError(36, 'File name too long')
        return real_mkstemp(suffix, prefix, dir, text)

    monkeypatch.setattr(remote_agent.os, 'replace', replace)
    monkeypatch.setattr(remote_agent.tempfile, 'mkstemp', mkstemp)
    runner.fetch(Hub(), None, item)
    assert final.read_bytes() == data
    assert {p.name for p in final.parent.iterdir() if p.is_file()} == {name}  # no leftover temp


# ---------------------------------------------------------------- B1: one status check + write + spawn at a time

def test_b1_retry_and_cancel_hold_an_exclusive_job_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    folder = tmp_path / 'j1'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path), 'items': []}))
    (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'error', 'finished': 1}))
    events: list = []

    class FakeFcntl:
        LOCK_EX = 2
        LOCK_UN = 8

        @staticmethod
        def flock(fd, op):
            events.append(('flock', op))

    monkeypatch.setitem(sys.modules, 'fcntl', FakeFcntl)
    monkeypatch.setattr(remote_agent, 'spawn', lambda *a: events.append('spawn') or 999999)
    remote_agent.cmd_retry({'id': 'j1', 'token': '', 'source': ''})
    assert events[0] == ('flock', FakeFcntl.LOCK_EX)  # taken before the status is read
    assert 'spawn' in events
    assert (folder / '.lock').exists()
    events.clear()
    (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'queued', 'spawned': time.time(),
                                                    'pid': None}))
    remote_agent.cmd_cancel({'id': 'j1'})
    assert events and events[0] == ('flock', FakeFcntl.LOCK_EX)


def test_b1_without_fcntl_the_lock_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    folder = tmp_path / 'j1'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path), 'items': []}))
    (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'error', 'finished': 1}))
    monkeypatch.setitem(sys.modules, 'fcntl', None)  # import fcntl -> ImportError, as on Windows
    spawned = []
    monkeypatch.setattr(remote_agent, 'spawn', lambda *a: spawned.append(1) or 999999)
    assert remote_agent.cmd_retry({'id': 'j1', 'token': '', 'source': ''})['state'] == 'queued'
    assert spawned == [1]


# ---------------------------------------------------------------- B6: the job list trim never drops an active job

def test_b6_trim_keeps_active_jobs_and_drops_the_oldest_finished(monkeypatch):
    monkeypatch.setattr(jobs.background_tasks, 'create', lambda coro, name=None: coro.close())
    m = jobs.JobManager()
    running = m.submit('long', lambda j: None)  # still queued/running the whole time
    finished = []
    for i in range(250):
        j = m.submit(f'f{i}', lambda j: None)
        j.status = 'done'
        finished.append(j)
    assert running in m.jobs and running.active
    assert len(m.jobs) == 200
    assert m.jobs[0] is finished[-1]  # the newest first, the oldest finished ones gone
    assert finished[0] not in m.jobs and m.active_count == 1


def test_b6_many_active_jobs_are_all_kept(monkeypatch):
    monkeypatch.setattr(jobs.background_tasks, 'create', lambda coro, name=None: coro.close())
    m = jobs.JobManager()
    active = [m.submit(f'a{i}', lambda j: None) for i in range(230)]
    assert m.active_count == 230 and all(j in m.jobs for j in active)


# ---------------------------------------------------------------- result_is_dir: computed in the worker thread

def test_job_result_is_dir_is_set_in_the_worker_thread(monkeypatch, tmp_path):
    seen: dict = {}
    real_is_dir = Path.is_dir

    def is_dir(self):
        seen['thread'] = threading.current_thread() is not threading.main_thread()
        return real_is_dir(self)

    monkeypatch.setattr(Path, 'is_dir', is_dir)

    async def io_bound(fn, *a):
        return await asyncio.to_thread(fn, *a)

    tasks: list = []
    monkeypatch.setattr(jobs.run, 'io_bound', io_bound)
    monkeypatch.setattr(jobs.background_tasks, 'create',
                        lambda coro, name=None: tasks.append(asyncio.ensure_future(coro)))
    folder = tmp_path / 'dl'
    folder.mkdir()
    (tmp_path / 'f.txt').write_text('x')

    async def scenario():
        m = jobs.JobManager()
        a = m.submit('dir', lambda j: folder)
        b = m.submit('file', lambda j: tmp_path / 'f.txt')
        c = m.submit('text', lambda j: 'done')
        await asyncio.gather(*tasks)
        assert (a.result_is_dir, b.result_is_dir, c.result_is_dir) == (True, False, False)
        assert jobs.Job(id=1, title='x').result_is_dir is False

    asyncio.run(scenario())
    assert seen['thread'] is True


# ---------------------------------------------------------------- U6: no save when the recent list is unchanged

def test_u6_add_recent_saves_only_when_the_list_changes(monkeypatch):
    saves: list = []
    monkeypatch.setattr(config, 'save', lambda: saves.append(1))
    s = config.Settings()
    s.add_recent('model', 'a/m')
    assert len(saves) == 1
    s.add_recent('model', 'a/m')  # already first: nothing to write
    assert len(saves) == 1
    s.add_recent('model', 'b/m')
    s.add_recent('model', 'a/m')  # moves up: a change
    assert len(saves) == 3 and s.recent[0]['id'] == 'a/m'


def test_p6_the_worker_that_fails_starts_no_other_file(monkeypatch, tmp_path):
    # Review follow-up: the stop is set by the failing worker itself, before it can take the next queued file.
    files = {f'd/{i:03d}.bin': 4 for i in range(10)}
    fake = DownloadHub(files, fail='d/000.bin')
    monkeypatch.setattr(hub, 'api', lambda: fake)
    real = hub.ThreadPoolExecutor
    monkeypatch.setattr(hub, 'ThreadPoolExecutor', lambda max_workers, **kw: real(max_workers=1, **kw))
    with pytest.raises(OSError, match='connection lost'):
        hub.RepoFS('model', 'u/m').download([hub.Entry('d', True)], tmp_path / 'out', FakeJob())
    assert [c[1] for c in fake.calls] == ['d/000.bin']


def test_b1_a_retry_after_forget_starts_nothing(tmp_path, monkeypatch):
    # Review follow-up: Forget takes the job lock too; a Retry that waited for it finds the job gone.
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    folder = tmp_path / 'j1'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path), 'items': []}))
    (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'error', 'finished': 1}))
    spawned: list = []
    monkeypatch.setattr(remote_agent, 'spawn', lambda *a: spawned.append(a) or 999999)
    locks: list = []
    real_lock = remote_agent.job_lock
    monkeypatch.setattr(remote_agent, 'job_lock', lambda f: (locks.append(f), real_lock(f))[1])
    assert remote_agent.cmd_forget({'id': 'j1'}) == {'forgotten': 'j1'}
    assert locks == [str(folder)]
    out = remote_agent.cmd_retry({'id': 'j1', 'token': '', 'source': ''})
    assert 'forgotten' in out['error'] and not spawned


def test_b1_forget_moves_the_job_away_before_the_slow_delete(tmp_path, monkeypatch):
    # Codex re-review: the lock file is inside the job folder. While the delete runs, the folder must already be gone
    # from its name, so a Retry at that moment cannot make a fresh lock file there and start a runner.
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    folder = tmp_path / 'j1'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path), 'items': []}))
    (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'error', 'finished': 1}))
    seen: list = []
    real_rmtree = remote_agent.shutil.rmtree

    def rmtree(path, *a, **kw):
        seen.append((str(path), folder.exists(), sorted(n for n in os.listdir(tmp_path))))
        # A list of transfers asked for while the delete runs shows no half-deleted job.
        seen.append(remote_agent.list_jobs())
        return real_rmtree(path, *a, **kw)
    monkeypatch.setattr(remote_agent.shutil, 'rmtree', rmtree)
    assert remote_agent.cmd_forget({'id': 'j1'}) == {'forgotten': 'j1'}
    (path, still_there, names), listed = seen
    assert not still_there and path != str(folder) and os.path.basename(path).startswith('.forgotten-j1-')
    assert listed == []
    assert os.listdir(tmp_path) == []
