"""HF Manager 1.17.0: "Save from vast.ai", the core. The instance uploads its own files, and "done" must be true: the
user may delete the instance on the strength of it. No network, no instance: most tests run the real uploader against a
stand-in for huggingface_hub that fails the ways the real one does; the last ones run the whole helper as the detached
process it is on an instance, with the real huggingface_hub talking to a small Hub on this computer."""

from __future__ import annotations

import ast
import base64
import fnmatch
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_hub import FakeHub  # noqa: E402

from rulz_hf_manager import config, remote_agent, vast  # noqa: E402

TOKEN = 'hf_' + 'Abcdefgh12' * 3 + 'wxyz'
REPO = 'me/saves'
LISTED = 1_700_000_000.0  # when the dialog listed the files, in the tests' jobs
posix = pytest.mark.skipif(os.name == 'nt', reason='the instance is Linux')


# ---------------------------------------------------------------- a stand-in for huggingface_hub

class HubError(OSError):
    def __init__(self, status: int, text: str = '', failures: list | None = None) -> None:
        super().__init__(text or f'{status} error')
        self.response = types.SimpleNamespace(status_code=status)
        self.server_message = text or None
        if failures is not None:
            self.failures = failures


class BucketFile:
    def __init__(self, path: str, data: bytes, mtime_ms: int) -> None:
        self.type, self.path, self.size, self.xet_hash = 'file', path, len(data), xet(data)
        self.mtime = datetime.fromtimestamp(mtime_ms / 1000, tz=timezone.utc)
        self.data = data


class RepoFile:
    def __init__(self, path: str, data: bytes) -> None:
        self.path, self.size, self.xet_hash, self.lfs = path, len(data), None, None
        if b'\0' in data:  # binary: LFS, whose blob id is its pointer's
            self.lfs = types.SimpleNamespace(sha256=hashlib.sha256(data).hexdigest(), size=len(data))
            self.blob_id = 'f' * 40
        else:
            self.blob_id = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


class RepoFolder:
    def __init__(self, path: str) -> None:
        self.path, self.tree_id = path, 'e' * 40


def xet(data: bytes) -> str:
    return hashlib.md5(data).hexdigest() * 2 if data else '0' * 64


class Api:
    """One repo or bucket. ``on`` maps a call's name to functions run (once each, in order) before it does its work;
    one that raises makes the call fail. ``after`` the same for the end of a call: the work is done, the answer lost."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.versions = [('a' * 40, dict(files or {}))]
        self.times = {p: 1 for p in files or {}}
        self.private: bool | None = True
        self.on: dict[str, list] = {}
        self.after: dict[str, list] = {}
        self.calls: list[tuple] = []
        self.tokens: list = []

    def HfApi(self, token=None):  # noqa: N802
        self.tokens.append(token)
        return self

    @staticmethod
    def CommitOperationAdd(path_in_repo, path_or_fileobj):  # noqa: N802
        if not os.path.isfile(path_or_fileobj):
            raise ValueError(f'Provided path: {path_or_fileobj!r} is not a file')
        return types.SimpleNamespace(path=path_in_repo, local=path_or_fileobj)

    @property
    def files(self) -> dict[str, bytes]:
        return self.versions[-1][1]

    def commit(self, changed: dict[str, bytes | None], mtimes: dict[str, int] | None = None) -> str:
        files = {p: d for p, d in {**self.files, **changed}.items() if d is not None}
        oid = hashlib.sha1(f'{len(self.versions)}'.encode()).hexdigest()
        self.versions.append((oid, files))
        self.times.update(mtimes or {p: 5 for p in changed})
        return oid

    def happen(self, which: dict[str, list], name: str) -> None:
        if which.get(name):
            what = which[name].pop(0)
            if what is not None:
                what()

    def note(self, name: str, *args) -> None:
        self.calls.append((name, *args))
        self.happen(self.on, name)

    # repos
    def repo_info(self, repo, repo_type=None, revision=None):
        self.note('repo_info')
        return types.SimpleNamespace(sha=self.versions[-1][0], private=self.private)

    def get_paths_info(self, repo, paths, repo_type=None, revision=None):
        self.note('ask', len(paths))
        files = dict(self.versions)[revision]
        folders = {'/'.join(p.split('/')[:n]) for p in files for n in range(1, p.count('/') + 1)}
        return [RepoFile(p, files[p]) if p in files else RepoFolder(p) for p in paths if p in files or p in folders]

    def preupload_lfs_files(self, repo, additions, repo_type=None, revision=None):
        self.note('preupload')

    def create_commit(self, repo, operations, commit_message=None, repo_type=None, revision=None, parent_commit=None):
        data = {o.path: Path(o.local).read_bytes() for o in operations}
        self.note('commit', sorted(data))
        if parent_commit != self.versions[-1][0]:
            raise HubError(412, 'A commit has happened since')
        if b'broken: [' in data.get('README.md', b''):
            raise ValueError('Invalid metadata in README.md')
        rules = data.get('.gitignore', self.files.get('.gitignore', b'')).decode().split()
        kept = {p: d for p, d in data.items() if not any(fnmatch.fnmatch(p, r) for r in rules)}
        oid = self.commit(kept)
        self.happen(self.after, 'commit')
        return types.SimpleNamespace(oid=oid)

    # buckets
    def bucket_info(self, repo):
        self.note('bucket_info')
        return types.SimpleNamespace(private=self.private)

    def get_bucket_paths_info(self, repo, paths):
        self.note('ask', len(paths))
        return [BucketFile(p, self.files[p], self.times[p]) for p in paths if p in self.files]

    def batch_bucket_files(self, repo, add):
        data = {d: (Path(s).read_bytes(), int(os.stat(s).st_mtime * 1000)) for s, d in add}
        self.note('batch', sorted(data))
        self.commit({p: d for p, (d, _) in data.items()}, {p: t for p, (_, t) in data.items()})
        self.happen(self.after, 'batch')

    def download_bucket_files(self, repo, files):
        self.note('download')
        for info, target in files:
            Path(target).write_bytes(info.data)

    def sent(self) -> list[list[str]]:
        return [c[1] for c in self.calls if c[0] in {'commit', 'batch'}]


def fails(status: int, text: str = '', **kw):
    def go():
        raise HubError(status, text, **kw)
    return go


# ---------------------------------------------------------------- one save

class Save:
    """A folder on the "instance", a job for it, and runs of the real uploader."""

    def __init__(self, tmp: Path, monkeypatch, kind: str = 'model', hub: dict | None = None) -> None:
        if os.name == 'nt':
            pytest.skip('the instance is Linux')
        self.src = tmp / 'out'
        self.src.mkdir()
        self.kind, self.api, self.mp = kind, Api(hub), monkeypatch
        self.spawned: list = []
        monkeypatch.setattr(remote_agent, 'spawn', lambda *a, **k: self.spawned.append((a, k)))

    def put(self, name: str, data: bytes) -> Path:
        path = self.src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def start(self, *names: str, seen: dict | None = None, **job) -> dict:
        items = [{'src': str(self.src / n), 'dest': n, 'size': (self.src / n).stat().st_size,
                  'seen': (seen if seen is not None else self.seen()).get(n, '')} for n in names]
        st = remote_agent.cmd_start({'job': {'id': 'j1', 'title': 't', 'direction': 'up', 'items': items,
                                             'paths': [i['src'] for i in items], 'listed_at': LISTED,
                                             'target': {'kind': self.kind, 'repo': REPO}, **job},
                                     'token': TOKEN, 'token_kind': 'normal', 'source': ''})
        assert 'error' not in st or not st['error'], st
        return self.run()

    def seen(self) -> dict:
        return {p: remote_agent.fingerprint(BucketFile(p, d, 1) if self.kind == 'bucket' else RepoFile(p, d))
                for p, d in self.api.files.items()}

    @property
    def folder(self) -> Path:
        return Path(remote_agent.JOBS, 'j1')

    def runner(self) -> remote_agent.Uploader:
        self.mp.setenv('HF_TOKEN', TOKEN)
        up = remote_agent.Uploader(str(self.folder))
        self.mp.setattr(up, 'hub', lambda: self.api)
        return up

    def run(self) -> dict:
        self.runner().run()
        return self.status()

    def retry(self, **kw) -> dict:
        st = remote_agent.cmd_retry({'id': 'j1', 'token': TOKEN, 'token_kind': 'normal', 'source': '', **kw})
        assert st['state'] == 'queued', st
        return self.run()

    def status(self) -> dict:
        return json.loads((self.folder / 'status.json').read_text())


@pytest.fixture(autouse=True)
def quick(monkeypatch, tmp_path):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path / 'rulz' / 'jobs'))
    monkeypatch.setattr(remote_agent, 'STATE', str(tmp_path / 'rulz'))
    monkeypatch.setattr(remote_agent, 'SETTLE_SECONDS', 0)
    monkeypatch.setattr(remote_agent, 'ASK_AGAIN', (0, 0.01))
    monkeypatch.setattr(remote_agent, 'SECRETS', [])
    real_wait = threading.Event.wait
    monkeypatch.setattr(threading.Event, 'wait',  # the pauses between tries
                        lambda self, timeout=None: real_wait(self, min(timeout, 0.01) if timeout else timeout))
    monkeypatch.setitem(sys.modules, 'hf_xet', types.SimpleNamespace(
        hash_files=lambda paths: [types.SimpleNamespace(hash=xet(Path(p).read_bytes())) for p in paths]))


@pytest.fixture(params=['model', 'bucket'])
def save(request, tmp_path, monkeypatch) -> Save:
    return Save(tmp_path, monkeypatch, request.param)


@pytest.fixture
def repo(tmp_path, monkeypatch) -> Save:
    return Save(tmp_path, monkeypatch, 'model')


@pytest.fixture
def bucket(tmp_path, monkeypatch) -> Save:
    return Save(tmp_path, monkeypatch, 'bucket')


def looks(save: Save, *steps) -> None:
    """``steps`` run at the looks at the target of a save with one batch, the last one at the check at the end. Before
    it: at the start of the batch, before it is sent, and for a repo once more between the contents and the commit."""
    first = [None] * ((3 if save.kind == 'model' else 2) + 1 - len(steps))
    save.api.on['bucket_info' if save.kind == 'bucket' else 'repo_info'] = [*first, *steps]


def why(st: dict, name: str) -> str:
    return next(f['error'] for f in st['failed'] if f['file'] == name)


# ---------------------------------------------------------------- it works

def test_everything_is_saved_and_proven(save):
    save.put('a.txt', b'text')
    save.put('sub/w.safetensors', b'\0big')
    save.put('empty', b'')
    began = time.time()
    st = save.start('a.txt', 'sub/w.safetensors', 'empty')
    assert st['state'] == 'done', st
    assert save.api.files == {'a.txt': b'text', 'sub/w.safetensors': b'\0big', 'empty': b''}
    assert st['verified'] == st['files_total'] == st['files_done'] == 3 and st['bytes_done'] == st['bytes_total'] == 8
    assert began <= st['verified_at'] <= time.time()
    assert st['direction'] == 'up' and st['mode'] == 'upload' and st['failed'] == [] and st['error'] == ''
    assert st['dest'] == ('hf://buckets/me/saves' if save.kind == 'bucket' else 'hf://me/saves')
    assert vast.upload_proven(st) and '(8 B) are on the Hub' in vast.verified_note(st)
    if save.kind == 'model':
        assert st['commit'] == save.api.versions[-1][0]


def test_a_file_already_there_is_not_sent_again(save):
    save.api.commit({'a': b'\0one'})
    save.put('a', b'\0one')
    save.put('b', b'\0two')
    st = save.start('a', 'b')
    assert st['state'] == 'done' and st['skipped'] == 1 and save.api.sent() == [['b']]


def test_the_batches_keep_to_their_limits(repo, monkeypatch):
    monkeypatch.setattr(remote_agent, 'REPO_BATCH', (3, 100))
    names = ['README.md', '.gitignore', *(f'f{i}' for i in range(4)), 'huge', 'last']
    for n in names:
        repo.put(n, b'\0' * (500 if n == 'huge' else 1) if n not in names[:2] else b'x')
    st = repo.start(*names)
    assert st['state'] == 'done'
    # README.md alone (a wrong header fails its whole commit), .gitignore last (it leaves files out from then on)
    assert repo.api.sent() == [['f0', 'f1', 'f2'], ['f3'], ['huge'], ['last'], ['README.md'], ['.gitignore']]


def test_text_files_do_not_make_one_giant_commit_request(repo, monkeypatch):
    monkeypatch.setattr(remote_agent, 'INLINE_BATCH', 10)
    for n in ('a', 'b', 'c'):
        repo.put(n, b'texttext')
    repo.put('d', b'\0binary, sent beside the commit')
    assert repo.start('a', 'b', 'c', 'd')['state'] == 'done' and repo.api.sent() == [['a'], ['b'], ['c', 'd']]


# ---------------------------------------------------------------- a false "done" in every way we could think of

def test_a_changed_file_between_its_check_and_the_end(save, monkeypatch):
    """A training writes last.safetensors again while the next batches are sent."""
    monkeypatch.setattr(remote_agent, 'REPO_BATCH', (1, 100))
    monkeypatch.setattr(remote_agent, 'BUCKET_BATCH', (1, 100))
    a = save.put('a', b'\0old')
    save.put('b', b'\0b')
    save.api.on['batch' if save.kind == 'bucket' else 'commit'] = [None, lambda: a.write_bytes(b'\0new')]
    st = save.start('a', 'b')
    assert st['state'] == 'error' and 'changed after it was saved' in why(st, 'a')
    assert st['files_done'] == 1 and st['verified'] == 0 and not vast.upload_proven(st)
    st = save.retry()  # its own upload may be replaced, also without Replace
    assert st['state'] == 'done' and save.api.files['a'] == b'\0new'


def test_same_size_and_mtime_but_other_content(save, monkeypatch):
    """cp -p and rsync set the old date again."""
    a = save.put('a', b'\0old')
    save.put('b', b'\0b')
    monkeypatch.setattr(remote_agent, 'REPO_BATCH', (1, 100))
    monkeypatch.setattr(remote_agent, 'BUCKET_BATCH', (1, 100))

    def sneak():
        st = a.stat()
        a.write_bytes(b'\0new')
        os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns))
    save.api.on['batch' if save.kind == 'bucket' else 'commit'] = [None, sneak]
    assert 'changed after it was saved' in why(save.start('a', 'b'), 'a')


def test_touched_but_the_same_content_is_fine(save, monkeypatch):
    monkeypatch.setattr(remote_agent, 'REPO_BATCH', (1, 100))
    monkeypatch.setattr(remote_agent, 'BUCKET_BATCH', (1, 100))
    a = save.put('a', b'\0old')
    save.put('b', b'\0b')
    save.api.on['batch' if save.kind == 'bucket' else 'commit'] = [None, lambda: a.write_bytes(b'\0old')]
    assert save.start('a', 'b')['state'] == 'done'


def test_a_file_that_is_gone_at_the_end(save, monkeypatch):
    monkeypatch.setattr(remote_agent, 'REPO_BATCH', (1, 100))
    monkeypatch.setattr(remote_agent, 'BUCKET_BATCH', (1, 100))
    a = save.put('a', b'\0old')
    save.put('b', b'\0b')
    save.api.on['batch' if save.kind == 'bucket' else 'commit'] = [None, a.unlink]
    st = save.start('a', 'b')
    assert st['state'] == 'error' and 'cannot be read' in why(st, 'a')


def test_a_file_that_changes_while_it_is_sent(save):
    a = save.put('a', b'\0old')
    save.api.after['batch' if save.kind == 'bucket' else 'commit'] = [lambda: a.write_bytes(b'\0new')]
    st = save.start('a')
    assert st['state'] == 'error' and 'changed while it was being saved' in why(st, 'a')
    st = save.retry()  # what the Hub has now is this job's own
    assert st['state'] == 'done' and save.api.files['a'] == b'\0new'


def test_a_file_still_being_written(save, monkeypatch):
    monkeypatch.setattr(remote_agent, 'SETTLE_SECONDS', 10)
    a = save.put('a', b'\0half')
    real = threading.Event.wait

    def wait(self, timeout=None):
        if timeout == 10:
            a.write_bytes(b'\0half and more')
        return real(self, timeout)
    monkeypatch.setattr(threading.Event, 'wait', wait)
    st = save.start('a')
    assert st['state'] == 'error' and 'still being written' in why(st, 'a') and not save.api.sent()


def test_an_aria2_download_is_not_finished_whatever_its_size(save):
    save.put('a', b'\0\0\0\0')
    control = save.put('a.aria2', b'x')
    st = save.start('a')
    assert 'still being downloaded' in why(st, 'a')
    control.unlink()
    assert save.retry()['state'] == 'done'


def test_the_hub_has_something_else_after_the_upload(save):
    """Another program writes the same name, or the upload was damaged."""
    save.put('a', b'\0mine')
    save.api.after['batch' if save.kind == 'bucket' else 'commit'] = [
        lambda: save.api.versions[-1][1].update({'a': b'\0evil'})]
    st = save.start('a')
    assert st['state'] == 'error' and 'something else under this name' in why(st, 'a')


def test_missing_after_the_upload(repo):
    repo.api.commit({'.gitignore': b'*.log\n'})
    repo.put('train.log', b'lines')
    repo.put('w', b'\0w')
    st = repo.start('train.log', 'w')
    assert st['state'] == 'error' and '.gitignore' in why(st, 'train.log') and st['files_done'] == 1


def test_a_listing_that_lags_behind_is_asked_again(bucket):
    bucket.api.commit({'a': b'\0old'})
    bucket.put('a', b'\0new')
    fresh = {}

    def stale():
        fresh.update(bucket.api.files)
        bucket.api.versions[-1][1].update({'a': b'\0old'})

    def there():
        bucket.api.versions[-1][1].update(fresh)
    bucket.api.after['batch'] = [stale]
    bucket.api.on['ask'] = [None, None, None, there]  # before the batch twice, then two looks at what arrived
    assert bucket.start('a', replace=True, seen={'a': 'xet:' + xet(b'\0old')})['state'] == 'done'


@pytest.mark.parametrize('what, text', [(None, 'not on the Hub any more'), (b'\0oth', 'changed after that')])
def test_the_hub_is_asked_once_more_at_the_end(save, what, text):
    save.put('a', b'\0one')
    looks(save, lambda: save.api.commit({'a': what}))
    st = save.start('a')
    assert st['state'] == 'error' and text in why(st, 'a') and not vast.upload_proven(st)


def test_no_last_answer_is_no_done(save):
    save.put('a', b'\0one')
    looks(save, fails(500))
    save.api.on['bucket_info' if save.kind == 'bucket' else 'repo_info'] += [fails(500)] * 8
    st = save.start('a')
    assert st['state'] == 'error' and 'last check' in st['error'] and st['verified_at'] is None


def test_a_part_of_the_batch_failed(bucket):
    """A bucket batch is not all or nothing."""
    for n in 'abc':
        bucket.put(n, b'\0' + n.encode())

    def part():
        bucket.api.commit({'a': b'\0a'})
        raise HubError(422, 'some failed', failures=[{'path': 'b', 'error': 'quota'}, {'path': 'c', 'error': 'quota'}])
    bucket.api.on['batch'] = [part]
    st = bucket.start(*'abc')
    assert st['state'] == 'done' and bucket.api.sent() == [['a', 'b', 'c'], ['b', 'c']]


def test_a_part_that_never_gets_through(bucket):
    for n in 'ab':
        bucket.put(n, b'\0' + n.encode())

    def part():
        bucket.api.commit({'a': b'\0a'})
        raise HubError(200, 'one failed', failures=[{'path': 'b', 'error': 'name not allowed'}])
    bucket.api.on['batch'] = [part] * 9
    st = bucket.start(*'ab')
    assert st['state'] == 'error' and why(st, 'b') == 'name not allowed' and st['files_done'] == 1
    assert len(bucket.api.sent()) == 4 and st['error'].startswith('1 of 2 file(s) are not saved.')


def test_the_answer_was_lost_but_the_files_got_there(save):
    save.put('a', b'\0one')
    save.api.after['batch' if save.kind == 'bucket' else 'commit'] = [fails(504)]
    st = save.start('a')
    assert st['state'] == 'done' and len(save.api.sent()) == 1


def test_a_check_that_fails_is_done_again_not_skipped(save):
    save.put('a', b'\0one')
    save.api.on['ask'] = [None, *([None] if save.kind == 'bucket' else []), fails(503)]
    st = save.start('a')
    assert st['state'] == 'done' and len(save.api.sent()) == 1


def test_what_was_decided_before_a_failure_stays_decided(bucket):
    """The look after the upload failed for good for one file and proved another; then the connection broke."""
    bucket.api.commit({'a': b'\0old'})
    a = bucket.put('a', b'\0new')
    bucket.put('b', b'\0b')

    def late():
        a.write_bytes(b'\0newer')
        bucket.api.versions[-1][1].pop('b')
    bucket.api.after['batch'] = [late]
    bucket.api.on['ask'] = [None, None, None, fails(503)]
    st = bucket.start('a', 'b', replace=True)
    assert [f['file'] for f in st['failed']] == ['a'] and st['files_done'] == 1 and bucket.api.sent()[1] == ['b']
    assert st['error'].startswith('1 of 2 file(s) are not saved')


@pytest.mark.parametrize('status', [401, 403])
def test_a_refused_token_stops_at_once(save, status, monkeypatch):
    monkeypatch.setattr(remote_agent, 'REPO_BATCH', (1, 100))
    monkeypatch.setattr(remote_agent, 'BUCKET_BATCH', (1, 100))
    save.put('a', b'\0a')
    save.put('b', b'\0b')
    save.api.on['batch' if save.kind == 'bucket' else 'commit'] = [fails(status, f'no write access for {TOKEN}')] * 9
    st = save.start('a', 'b')
    assert st['state'] == 'error' and len(save.api.sent()) == 1
    assert st['error'].endswith('no write access for hf_***\n2 of 2 file(s) are not saved.')
    assert st['error'].startswith('Hugging Face does not')


def test_one_bad_file_does_not_take_the_others_with_it(repo):
    def refuse_c():
        if 'c' in repo.api.calls[-1][1]:
            raise HubError(400, 'bad name c')
    repo.api.on['commit'] = [refuse_c] * 50
    for n in 'abcde':
        repo.put(n, b'\0' + n.encode())
    st = repo.start(*'abcde')
    assert st['state'] == 'error' and [f['file'] for f in st['failed']] == ['c'] and st['files_done'] == 4


def test_a_wrong_readme_fails_alone(repo):
    repo.put('README.md', b'---\nbroken: [\n---\n')
    repo.put('w', b'\0w')
    st = repo.start('README.md', 'w')
    assert [f['file'] for f in st['failed']] == ['README.md'] and 'w' in repo.api.files


def test_a_panic_in_the_library_is_an_error(save, monkeypatch):
    class Panic(BaseException):
        pass

    def panic():
        raise Panic('rust')
    save.put('a', b'\0a')
    save.api.on['batch' if save.kind == 'bucket' else 'commit'] = [panic]
    st = save.start('a')
    assert st['state'] == 'error' and 'Panic: rust' in st['error']


def test_done_needs_every_file_checked(save, monkeypatch):
    """Whatever goes wrong inside, a file nobody checked is not saved."""
    save.put('a', b'\0a')
    save.put('b', b'\0b')
    monkeypatch.setattr(remote_agent.Uploader, 'batches', lambda self: [['a']])  # b is forgotten
    st = save.start('a', 'b')
    assert st['state'] == 'error' and '1 of 2 file(s) are not saved' in st['error']


def test_a_full_disk_is_said_so(save):
    save.put('a', b'\0a')
    save.api.on['batch' if save.kind == 'bucket' else 'commit'] = [
        lambda: (_ for _ in ()).throw(OSError(28, 'No space left on device'))]
    assert "disk is full" in save.start('a')['error']


# ---------------------------------------------------------------- the bucket's hash

def test_another_hash_is_not_another_file(bucket, monkeypatch):
    """hash_files can give another Xet hash for the same content: the copy is read back and compared."""
    monkeypatch.setitem(sys.modules, 'hf_xet', types.SimpleNamespace(
        hash_files=lambda paths: [types.SimpleNamespace(hash='9' * 64) for _ in paths]))
    bucket.put('a', b'\0one')
    st = bucket.start('a')
    assert st['state'] == 'done' and ('download',) in bucket.api.calls
    assert json.loads((bucket.folder / 'job.json').read_text())['staging'] == ''
    assert not list(bucket.folder.glob('.rulz-hf-partial-*'))
    n = len(bucket.api.sent())
    a = bucket.src / 'a'
    bucket.api.on['ask'] = [None, lambda: a.write_bytes(b'\0one')]  # touched: compared by its checksum
    assert bucket.retry()['state'] == 'done' and len(bucket.api.sent()) == n


def test_a_damaged_copy_is_found_by_reading_it_back(bucket, monkeypatch):
    monkeypatch.delitem(sys.modules, 'hf_xet')
    monkeypatch.setitem(sys.modules, 'hf_xet', None)  # an old hf_xet without hash_files, or none
    bucket.put('a', b'\0one')
    bucket.api.after['batch'] = [lambda: bucket.api.versions[-1][1].update({'a': b'\0onf'})]
    st = bucket.start('a')
    assert st['state'] == 'error' and 'something else' in why(st, 'a')


def test_no_room_to_read_back_is_not_done(bucket, monkeypatch):
    monkeypatch.setitem(sys.modules, 'hf_xet', None)
    monkeypatch.setattr(remote_agent.shutil, 'disk_usage', lambda p: types.SimpleNamespace(free=1000, total=1))
    bucket.put('a', b'\0one')
    st = bucket.start('a')
    assert st['state'] == 'error' and why(st, 'a').startswith('Uploaded, but could not be checked')
    assert ('download',) not in bucket.api.calls
    bucket.api.calls.clear()
    st = bucket.retry()  # there, own, and still not comparable: sent again, never called done or different
    assert st['state'] == 'error' and 'could not be checked' in why(st, 'a')


def test_a_file_of_others_that_cannot_be_compared(bucket, monkeypatch):
    monkeypatch.setitem(sys.modules, 'hf_xet', None)
    monkeypatch.setattr(remote_agent.shutil, 'disk_usage', lambda p: types.SimpleNamespace(free=0, total=1))
    bucket.api.commit({'a': b'\0one'})
    bucket.put('a', b'\0one')
    st = bucket.start('a')
    assert 'could not be compared' in why(st, 'a') and 'different' not in why(st, 'a') and not bucket.api.sent()


def test_the_repo_hashes():
    class Info:
        blob_id = 'a' * 40
        lfs = xet_hash = None
    assert remote_agent.fingerprint(Info) == 'blob:' + 'a' * 40
    assert remote_agent.fingerprint(types.SimpleNamespace(blob_id='b', lfs={'sha256': 'AB'})) == 'sha256:ab'
    assert remote_agent.fingerprint(types.SimpleNamespace(blob_id='b', lfs={})) == ''  # the pointer's id: no use
    assert remote_agent.fingerprint(RepoFolder('x')) == 'folder'


def test_git_blob_ids_of_both_kinds(tmp_path):
    f = tmp_path / 'f'
    f.write_bytes(b'hello\n')
    assert remote_agent.file_digest(str(f), 'blob', 6) == 'ce013625030ba8dba906f756967f9e9ca394464a'
    assert remote_agent.file_digest(str(f), 'blob256', 6) == hashlib.sha256(b'blob 6\0hello\n').hexdigest()


# ---------------------------------------------------------------- what is on the Hub already

def test_a_different_file_is_not_replaced_unless_ticked(save):
    save.api.commit({'a': b'\0theirs', 'b': b'\0oth'})
    save.put('a', b'\0mine')  # another size
    save.put('b', b'\0own')  # the same size
    save.put('c', b'\0c')
    st = save.start('a', 'b', 'c')
    assert st['state'] == 'error' and st['files_done'] == 1 and save.api.files['a'] == b'\0theirs'
    for n in 'ab':
        assert why(st, n) == 'A different file with this name is already on the Hub (Replace was not ticked).'
    assert save.api.sent() == [['c']]


def test_replace(save):
    save.api.commit({'a': b'\0theirs'})
    save.put('a', b'\0mine')
    st = save.start('a', replace=True)
    assert st['state'] == 'done' and st['replaced'] == 1 and save.api.files['a'] == b'\0mine'


def test_replace_a_file_of_the_same_size(save):
    """Same size, other hash: in a bucket that proves nothing, so it is sent, never taken for the same."""
    save.api.commit({'a': b'\0old'})
    save.put('a', b'\0new')
    st = save.start('a', replace=True)
    assert st['state'] == 'done' and save.api.files['a'] == b'\0new' and st['replaced'] == 1


def test_replace_only_what_was_there_when_it_was_ticked(save):
    save.api.commit({'a': b'\0theirs'})
    save.put('a', b'\0mine')
    save.put('b', b'\0b')
    st = save.start('a', 'b', replace=True, seen={})  # nothing was there at Start; both names were free
    assert 'changed after this save was started' in why(st, 'a') and save.api.files['a'] == b'\0theirs'
    assert save.api.files['b'] == b'\0b'


def test_retry_does_not_replace_what_came_meanwhile(save):
    save.api.commit({'a': b'\0theirs'})
    a = save.put('a', b'\0mine')
    save.api.after['batch' if save.kind == 'bucket' else 'commit'] = [lambda: a.write_bytes(b'\0mine 2')]
    st = save.start('a', replace=True)
    assert st['state'] == 'error'
    save.api.commit({'a': b'\0a colleague'})
    st = save.retry()
    assert 'changed after this save was started' in why(st, 'a') and save.api.files['a'] == b'\0a colleague'


def test_somebody_commits_between_the_check_and_the_commit(repo):
    """The commit is only taken on top of the version that was checked; then everything is looked at again."""
    repo.put('a', b'\0mine')
    repo.put('b', b'\0b')
    repo.api.on['commit'] = [lambda: repo.api.commit({'a': b'\0theirs'})]
    st = repo.start('a', 'b')
    assert repo.api.files == {'a': b'\0theirs', 'b': b'\0b'} and 'A different file' in why(st, 'a')
    assert repo.api.sent() == [['a', 'b'], ['b']]


def test_a_branch_that_never_stands_still_ends(repo):
    repo.put('a', b'\0mine')
    n = iter(range(1000))
    repo.api.on['commit'] = [lambda: repo.api.commit({'other': b'%d' % next(n)})] * 99
    st = repo.start('a')
    assert st['state'] == 'error' and 'keeps changing me/saves' in why(st, 'a') and len(repo.api.sent()) < 30


def test_a_folder_on_the_hub_is_not_overwritten_by_a_file(repo):
    repo.api.commit({'x/y': b'\0y', 'f': b'\0f'})
    repo.put('x', b'\0x')
    st = repo.start('x', replace=True)
    assert 'the name of a folder' in why(st, 'x') and repo.api.files['x/y'] == b'\0y'


def test_a_file_on_the_hub_is_not_overwritten_by_a_folder(repo):
    repo.api.commit({'f': b'\0f'})
    repo.put('f/g', b'\0g')
    st = repo.start('f/g', replace=True)
    assert 'On the Hub f is a file' in why(st, 'f/g') and not repo.api.sent()


def test_an_upload_cut_off_before_its_check_is_still_this_jobs_own(bucket):
    """The process was killed after the batch landed: the bucket keeps the uploaded file's time, which tells."""
    a = bucket.put('a', b'\0half')
    os.utime(a, (1700000000.123, 1700000000.123))
    bucket.api.after['batch'] = [fails(403)]
    assert bucket.start('a')['state'] == 'error' and bucket.api.files['a'] == b'\0half'
    assert 'sent' not in json.loads((bucket.folder / 'files.json').read_text())['a']
    a.write_bytes(b'\0finished')
    st = bucket.retry()
    assert st['state'] == 'done' and bucket.api.files['a'] == b'\0finished'


def test_a_file_changed_while_it_is_compared(save, monkeypatch):
    save.api.commit({'a': b'\0one'})
    a = save.put('a', b'\0one')
    real_same = save.api.get_bucket_paths_info if save.kind == 'bucket' else save.api.get_paths_info

    def change_then_answer(*args, **kw):
        found = real_same(*args, **kw)
        a.write_bytes(b'\0two')
        a.write_bytes(b'\0one')  # the content is right when it is read, but nobody can say for how long
        return found
    monkeypatch.setattr(save.api, 'get_bucket_paths_info' if save.kind == 'bucket' else 'get_paths_info',
                        change_then_answer)
    st = save.start('a')
    assert st['state'] == 'error' and 'still being written' in why(st, 'a')


# ---------------------------------------------------------------- progress

def test_the_librarys_progress_moves_the_bar(save, monkeypatch):
    from huggingface_hub.utils import _xet_progress_reporting as bars
    monkeypatch.setattr(bars, 'XetUploadProgressReporter', bars.XetUploadProgressReporter)  # put back afterwards
    save.put('a', b'\0' * 10)
    shown = []
    up = None

    def on_the_way():
        meter = bars.XetUploadProgressReporter(total_files=1)
        for n in (4, 99):  # never more than the batch
            meter.update_progress(types.SimpleNamespace(total_bytes_completed=n), {})
            shown.append(up.partial_bytes())
        meter.close()
    save.api.on['batch' if save.kind == 'bucket' else 'commit'] = [on_the_way]
    save.mp.setattr(remote_agent.Uploader, 'run', lambda self: None)
    save.start('a')
    up = save.runner()
    remote_agent.Runner.run(up)
    assert shown == [4, 10] and up.partial_bytes() == 0 and save.status()['state'] == 'done'


# ---------------------------------------------------------------- privacy and the token

@pytest.mark.parametrize('private', [False, None])
def test_nothing_goes_to_a_target_that_became_public(save, private):
    save.put('a', b'\0a')
    save.api.private = private
    st = save.start('a')
    assert st['state'] == 'error' and not save.api.sent() and 'Nothing more was sent' in st['error']
    assert ('is public now' if private is False else 'does not say whether') in st['error']
    st = save.retry(public_ok=True)
    assert st['state'] == 'done'


def test_public_between_two_batches(save, monkeypatch):
    monkeypatch.setattr(remote_agent, 'REPO_BATCH', (1, 100))
    monkeypatch.setattr(remote_agent, 'BUCKET_BATCH', (1, 100))
    save.put('a', b'\0a')
    save.put('b', b'\0b')
    save.api.after['batch' if save.kind == 'bucket' else 'commit'] = [lambda: setattr(save.api, 'private', False)]
    st = save.start('a', 'b')
    assert st['state'] == 'error' and len(save.api.sent()) == 1


def test_the_token_is_passed_on_and_written_nowhere(save):
    save.put('a', b'\0a')
    save.api.on['ask'] = [fails(500, f'Authorization: Bearer {TOKEN}')] * 20
    st = save.start('a')
    assert st['state'] == 'error' and 'hf_***' in st['failed'][0]['error']
    assert save.api.tokens == [TOKEN] and 'HF_TOKEN' not in os.environ  # not for pip or any other child
    assert TOKEN not in ''.join(p.read_text() for p in save.folder.iterdir() if p.is_file())


def test_the_log_is_scrubbed():
    log = io.StringIO()
    out = remote_agent.Scrubbed(log)
    remote_agent.SECRETS.append('secret-of-another-shape')
    print(f'x {TOKEN} secret-of-another-shape hf_oauth_eyJhbGciOi.JFZERTQS.x_y-z', file=out)
    out.flush()
    assert log.getvalue() == 'x hf_*** hf_*** hf_***\n'


def test_a_job_without_a_token_or_files_does_not_start(tmp_path):
    def start(token=TOKEN, **job):
        base = {'id': 'j', 'direction': 'up', 'target': {'kind': 'model', 'repo': REPO},
                'items': [{'src': '/x', 'dest': 'x', 'size': 1}]}
        return remote_agent.cmd_start({'job': {**base, **job}, 'token': token, 'source': ''})['error']
    assert 'needs a token' in start(token='')
    assert 'no file to save' in start(items=[])
    assert 'not a model' in start(target={'kind': 'space', 'repo': REPO})
    assert 'same name' in start(items=[{'src': '/x', 'dest': 'x'}, {'src': '/y', 'dest': 'x'}])
    for dest in ('../x', '/x', 'a//b', ''):
        assert 'nothing was started' in start(items=[{'src': '/x', 'dest': dest}])
    assert not os.path.exists(remote_agent.JOBS)


def test_retry_needs_a_token_and_the_apps_question(save):
    save.put('a', b'\0a')
    save.api.private = False
    save.start('a')
    before = save.status()
    for payload in ({'token': '', 'token_kind': 'normal'}, {'token': TOKEN}):
        assert 'nothing was started' in remote_agent.cmd_retry({'id': 'j1', 'source': '', **payload})['error']
    assert save.status() == before and len(save.spawned) == 1


# ---------------------------------------------------------------- other versions of the app

def test_an_older_app_stops_instead_of_running_it_as_a_download(save):
    """Its runner reads job['dest'] first of all. With that key there it would "download" the items and say done."""
    save.put('a', b'\0a')
    save.start('a')
    job = json.loads((save.folder / 'job.json').read_text())
    assert 'dest' not in job and job['direction'] == 'up'
    with pytest.raises(KeyError):
        remote_agent.Runner(str(save.folder))


def test_the_status_alone_is_enough_for_the_card(save):
    save.put('a', b'\0a')
    save.start('a', left_out={'hidden': {'count': 1, 'names': ['.x']}}, folder='runs/')
    (save.folder / 'job.json').unlink()
    st = remote_agent.job_status('j1')
    assert st['dest'].endswith('/runs') and st['target'] == {'kind': save.kind, 'repo': REPO}
    assert st['left_out'] == {} and st['token_sent'] is False  # what the last look found


def test_a_job_without_a_direction_is_still_a_download(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(remote_agent.Runner, 'run', lambda self: seen.append(type(self).__name__))
    monkeypatch.setattr(sys, 'stdout', sys.stdout)
    monkeypatch.setattr(sys, 'stderr', sys.stderr)
    for job in ({'id': 'j', 'dest': str(tmp_path), 'items': []},
                {'id': 'j', 'direction': 'up', 'items': [], 'target': {'kind': 'model', 'repo': REPO}}):
        (tmp_path / 'job.json').write_text(json.dumps(job))
        (tmp_path / 'status.json').unlink(missing_ok=True)
        monkeypatch.setattr(sys, 'argv', ['runner.py', '--run', str(tmp_path)])
        remote_agent.main()
    assert seen == ['Runner', 'Uploader']


def test_the_helper_runs_on_python_38():
    ast.parse(Path(remote_agent.__file__).read_text(encoding='utf-8'), feature_version=(3, 8))


# ---------------------------------------------------------------- the scan, and what is never uploaded

@pytest.fixture
def box(tmp_path, monkeypatch) -> Path:
    """An instance's disk: a home with logins, and a workspace that holds HF_HOME."""
    if os.name == 'nt':
        pytest.skip('the instance is Linux')
    home, work = tmp_path / 'home', tmp_path / 'work'
    for p in (home / '.ssh', work / 'out' / 'sub', work / '.hf_home' / 'hub'):
        p.mkdir(parents=True)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('HF_HOME', str(work / '.hf_home'))
    (home / '.ssh' / 'known').write_text('ssh')
    (work / '.hf_home' / 'token').write_text(TOKEN)
    (work / '.hf_home' / 'hub' / 'blob').write_text('x')
    (work / 'out' / 'w.safetensors').write_bytes(b'\0w')
    (work / 'out' / 'sub' / 's.txt').write_text('s')
    return work


def scan(*paths, hidden=False) -> tuple[dict, list, dict]:
    r = remote_agent.cmd_scan({'paths': [str(p) for p in paths], 'hidden': hidden})
    assert r['count'] == len(r['files']) and r['bytes'] == sum(f['size'] for f in r['files'])
    return r, sorted(f['rel'] for f in r['files']), {k: (v['count'], v['names']) for k, v in r['left_out'].items()}


def test_a_folder_keeps_its_name_and_a_file_gives_its_own(box):
    r, rels, left = scan(box / 'out', box / 'out' / 'w.safetensors')
    assert rels == ['out/sub/s.txt', 'out/w.safetensors', 'w.safetensors'] and left == {} and r['blocked'] == []
    row = next(f for f in r['files'] if f['rel'] == 'out/sub/s.txt')
    assert row['src'] == str(box / 'out' / 'sub' / 's.txt') and row['size'] == 1 and row['mtime'] > 0


@posix
def test_nothing_is_left_out_silently(box):
    out = box / 'out'
    (out / '.git').mkdir()
    (out / '.hidden').write_text('h')
    (out / '.cache' / 'huggingface').mkdir(parents=True)
    for n in ('m.incomplete', 'n.part', 'o.aria2', 'o'):
        (out / n).write_text('half')
    (out / '.rulz-hf-partial-1').mkdir()
    (out / 'todir').symlink_to(box)
    (out / 'nowhere').symlink_to(box / 'gone')
    (out / 'tofile').symlink_to(out / 'w.safetensors')
    os.mkfifo(out / 'pipe')
    (out / 'new\nline').write_text('n')
    with open(os.path.join(os.fsencode(out), b'caf\xe9'), 'w') as f:
        f.write('x')
    _, rels, left = scan(out)
    assert rels == ['out/sub/s.txt', 'out/tofile', 'out/w.safetensors']
    assert left == {'internal': (1, ['out/.git/']), 'hidden': (2, ['out/.cache/', 'out/.hidden']),
                    'half': (5, ['out/.rulz-hf-partial-1/', 'out/m.incomplete', 'out/n.part', 'out/o', 'out/o.aria2']),
                    'linked': (1, ['out/todir/']), 'unreadable': (1, ['out/nowhere']), 'special': (1, ['out/pipe']),
                    'odd': (2, ['out/caf\N{REPLACEMENT CHARACTER}', 'out/new\nline'])}
    _, rels, left = scan(out, hidden=True)
    assert 'out/.hidden' in rels and left['internal'] == (2, ['out/.git/', 'out/.cache/huggingface/'])
    assert 'hidden' not in left
    notes = vast.left_out_notes({'hidden': {'count': 30, 'names': ['a', 'b']}, 'odd': {'count': 1, 'names': ['c']}})
    assert notes == ['30 hidden files or folders: a, b, ...', '1 names Hugging Face cannot store: c']


def test_the_names_are_limited_but_not_the_count(box):
    for i in range(30):
        (box / 'out' / f'.h{i:02}').write_text('')
    left = scan(box / 'out')[2]
    assert left['hidden'][0] == 30 and len(left['hidden'][1]) == 20


def test_too_many_files_are_refused(box, monkeypatch):
    monkeypatch.setattr(remote_agent, 'MAX_SCAN', 1)
    assert 'More than 1 files' in remote_agent.cmd_scan({'paths': [str(box / 'out')]})['error']


@posix
@pytest.mark.parametrize('hidden', [False, True])
def test_logins_are_never_listed(box, hidden, monkeypatch, tmp_path):
    out, home = box / 'out', tmp_path / 'home'
    for n in ('.env', '.env.local', 'id_rsa', 'id_ed25519.pub', 'stored_tokens', 'server.PEM', 'tls.key', '.netrc',
              '.git-credentials', 'vast_api_key'):
        (out / n).write_text('secret')
    (out / 'copy.txt').write_text(f'  {TOKEN}\n')  # the login file under another name
    (out / 'train.yaml').write_text(f'steps: 10\nhf_token: "{TOKEN}"\n')
    (out / 'notes').write_text('-----BEGIN OPENSSH PRIVATE KEY-----\n')
    (out / 'link').symlink_to(box / '.hf_home' / 'token')
    (out / 'link2').symlink_to(home / '.ssh' / 'known')
    (out / 'link3').symlink_to(out / 'id_rsa')
    os.link(box / '.hf_home' / 'token', out / 'hard')
    (out / 'passwd').symlink_to('/etc/passwd')
    _, rels, left = scan(box, hidden=hidden)
    assert rels == ['work/out/sub/s.txt', 'work/out/w.safetensors']
    assert left['protected'][0] == 15 and 'work/.hf_home/' in left['protected'][1]
    assert left['secret'] == (4, ['work/out/copy.txt', 'work/out/hard', 'work/out/notes', 'work/out/train.yaml'])


@posix
def test_a_protected_pick_is_said_plainly(box, tmp_path, monkeypatch):
    r = scan(box / '.hf_home', tmp_path / 'home' / '.ssh', box / 'gone', '/')[0]
    assert r['files'] == [] and [b['path'] for b in r['blocked']][0] == str(box / '.hf_home')
    texts = [b['why'] for b in r['blocked']]
    assert 'Hugging Face keeps your login there' in texts[0] and 'ssh keys' in texts[1]
    assert 'not on the instance' in texts[2] and 'whole disk' in texts[3]
    monkeypatch.setenv('HF_HOME', str(box))  # HF_HOME holds the picked folder
    r = scan(box / 'out')[0]
    assert r['files'] == [] and str(box) in r['blocked'][0]['why']
    (tmp_path / 'link').symlink_to(box / 'out')
    monkeypatch.setenv('HF_HOME', '')
    r = scan(tmp_path / 'link')[0]
    assert 'open that folder' in r['blocked'][0]['why'] and r['left_out']['linked']['count'] == 1


@posix
def test_the_login_folder_of_the_container_is_known_too(box, monkeypatch, tmp_path):
    """An ssh command does not always get the container's variables."""
    monkeypatch.delenv('HF_HOME')
    real_open = open
    fake = tmp_path / 'environ'
    fake.write_bytes(b'PATH=/bin\0HF_HOME=' + os.fsencode(box / '.hf_home') + b'\0')
    monkeypatch.setattr('builtins.open', lambda p, *a, **k: real_open(fake if p == '/proc/1/environ' else p, *a, **k))
    (box / '.hf_home' / 'other').write_text('x')
    assert scan(box / '.hf_home' / 'other')[0]['blocked']


@posix
def test_a_link_changed_after_the_scan(save, tmp_path):
    secret = save.put('real', b'\0fine')
    link = save.src / 'a'
    link.symlink_to(secret)
    key = tmp_path / 'id_rsa'
    key.write_bytes(b'\0key')
    st = save.start('a')
    assert st['state'] == 'done'
    link.unlink()
    link.symlink_to(key)
    n = len(save.api.sent())
    st = save.retry()
    assert 'never uploaded' in why(st, 'a') and len(save.api.sent()) == n


def test_a_token_written_into_a_file_after_the_scan(save):
    save.put('cfg', b'fine')
    a = save.src / 'cfg'
    save.api.on['bucket_info' if save.kind == 'bucket' else 'repo_info'] = [lambda: a.write_text(TOKEN)]
    st = save.start('cfg')
    assert 'never uploaded' in why(st, 'cfg') and not save.api.sent()


@posix
def test_the_real_file_is_sent_not_the_link(save, monkeypatch):
    real = save.put('real', b'\0fine')
    (save.src / 'a').symlink_to(real)
    seen = []
    name = 'batch_bucket_files' if save.kind == 'bucket' else 'create_commit'
    send = getattr(save.api, name)

    def spy(repo, *a, **k):
        seen.extend([s for s, _ in k['add']] if save.kind == 'bucket' else [o.local for o in a[0]])
        return send(repo, *a, **k)
    monkeypatch.setattr(save.api, name, spy)
    assert save.start('a')['state'] == 'done' and seen == [os.path.realpath(real)]


# ---------------------------------------------------------------- the app's side

CONN = vast.Conn(host='1.2.3.4', port=22, instance_id=7, label='box')


@pytest.fixture
def app(monkeypatch):
    """The app with this instance attached; what it would send is in ``app.calls``."""
    calls: list = []
    box = types.SimpleNamespace(calls=calls, private=True, there={}, settings=config.Settings(token='hf_normal'))
    monkeypatch.setattr(config, '_settings', box.settings)
    monkeypatch.setattr(vast, 'attached', lambda: CONN)
    monkeypatch.setattr(vast.Remote, 'call', lambda self, cmd, **kw: calls.append((cmd, kw)) or {'id': 'j'})

    def summary(kind, repo):
        if box.private == 'fails':
            raise OSError('offline')
        return {'private': box.private}
    monkeypatch.setattr(vast.hub, 'repo_summary', summary)
    monkeypatch.setattr(vast.hub, 'api', lambda: types.SimpleNamespace(
        get_paths_info=lambda repo, paths, **k: [RepoFile(p, box.there[p]) for p in paths if p in box.there],
        get_bucket_paths_info=lambda repo, paths: [BucketFile(p, box.there[p], 1) for p in paths if p in box.there]))
    return box


ROWS = [{'src': '/w/out/a', 'rel': 'out/a', 'size': 3, 'mtime': 1.0}, {'src': '/w/b', 'rel': 'b', 'size': 4}]


def test_start_sends_the_plan_and_what_the_hub_has(app):
    app.there = {'runs/b': b'\0old'}
    items = vast.upload_items(ROWS, 'model', '/runs/')
    vast.start_upload(items, 'model', REPO, 'My run', CONN, folder='/runs/', replace=True,
                      left_out={'hidden': {'count': 1, 'names': ['x']}})
    (cmd, kw), = app.calls
    job = kw['job']
    assert cmd == 'start' and kw['token'] == 'hf_normal' and kw['token_kind'] == 'normal'
    assert len(kw['job']['id']) == 24, 'named here: a start that is sent again after a lost answer is known'
    assert 'dest' not in job and job['target'] == {'kind': 'model', 'repo': REPO} and job['folder'] == 'runs'
    assert [(i['dest'], i['seen']) for i in job['items']] == [
        ('runs/out/a', ''), ('runs/b', 'sha256:' + hashlib.sha256(b'\0old').hexdigest())]
    assert job['replace'] is True and job['public_ok'] is False and 'hf_normal' not in json.dumps(job)


def test_a_save_that_is_started_twice_runs_once(tmp_path, monkeypatch):
    """The connection dropped after the start, and the same call is sent again."""
    save = Save(tmp_path, monkeypatch)
    save.put('a.bin', b'one')
    first = save.start('a.bin')
    commits = len(save.spawned)
    job = json.loads((save.folder / 'job.json').read_text())
    again = remote_agent.cmd_start({'job': job, 'token': TOKEN, 'token_kind': 'normal', 'source': ''})
    assert commits == len(save.spawned) == 1 and again['id'] == first['id'] == 'j1'
    assert again['state'] == first['state'] == 'done', 'and what it did is still known'


@pytest.mark.parametrize('private, word', [(False, 'is public'), ('fails', 'Could not check'), (None, 'Could not')])
def test_a_public_target_is_asked_about_each_time(app, private, word):
    app.private = private
    items = vast.upload_items(ROWS, 'bucket')
    with pytest.raises(vast.UploadNeedsOk, match=word) as e:
        vast.start_upload(items, 'bucket', REPO, 't', CONN)
    assert e.value.public and not e.value.normal_token and app.calls == []
    vast.start_upload(items, 'bucket', REPO, 't', CONN, public_ok=True)
    assert app.calls[0][1]['job']['public_ok'] is True
    st = {'id': 'j', 'target': {'kind': 'bucket', 'repo': REPO}, 'token_kind': 'normal', 'public_ok': True}
    with pytest.raises(vast.UploadNeedsOk):  # the first yes does not count for a Retry
        vast.retry_upload(st, CONN)
    vast.retry_upload(st, CONN, public_ok=True)
    assert app.calls[1][0] == 'retry' and app.calls[1][1]['public_ok'] is True


def test_the_limited_token_goes_and_is_not_swapped_silently(app):
    app.settings.vast_upload_token = ' hf_limited '
    assert vast.upload_token() == ('hf_limited', 'limited')
    vast.start_upload(vast.upload_items(ROWS, 'bucket'), 'bucket', REPO, 't', CONN)
    assert app.calls[0][1]['token'] == 'hf_limited' and app.calls[0][1]['token_kind'] == 'limited'
    app.settings.vast_upload_token = ''
    st = {'id': 'j', 'target': {'kind': 'bucket', 'repo': REPO}, 'token_kind': 'limited'}
    with pytest.raises(vast.UploadNeedsOk) as e:
        vast.retry_upload(st, CONN)
    assert e.value.normal_token and not e.value.public and len(app.calls) == 1
    vast.retry_upload(st, CONN, normal_token_ok=True)
    assert app.calls[1][1]['token'] == 'hf_normal'


def test_no_token_no_start(app):
    app.settings.token = ''
    with pytest.raises(vast.VastError, match='No Hugging Face token'):
        vast.start_upload(vast.upload_items(ROWS, 'bucket'), 'bucket', REPO, 't', CONN)
    assert app.calls == []


def test_another_instance_was_attached_meanwhile(app, monkeypatch):
    monkeypatch.setattr(vast, 'attached', lambda: vast.Conn(host='9.9.9.9', instance_id=8, label='other'))
    for call in (lambda: vast.scan_instance(CONN, ['/w']),
                 lambda: vast.start_upload(vast.upload_items(ROWS, 'bucket'), 'bucket', REPO, 't', CONN),
                 lambda: vast.retry_upload({'id': 'j', 'target': {}}, CONN)):
        with pytest.raises(vast.VastError, match='other'):
            call()
    assert app.calls == []


def test_names_that_cannot_work_are_refused():
    def row(rel):
        return {'src': '/' + rel, 'rel': rel, 'size': 1}
    with pytest.raises(vast.VastError, match='same name'):
        vast.upload_items([row('out/a'), row('out/a')], 'bucket')
    with pytest.raises(vast.VastError, match='name of the folder'):
        vast.upload_items([row('out'), row('out/a')], 'bucket')
    with pytest.raises(vast.VastError, match='pick a bucket'):
        vast.upload_items([row('out/.cache/a')], 'dataset')
    assert vast.upload_items([row('out/.cache/a')], 'bucket')
    with pytest.raises(vast.VastError, match='folder name'):
        vast.upload_items([row('a')], 'bucket', 'x/../y')


def test_the_outcome_says_what_was_checked_and_what_was_left(save):
    save.put('a', b'\0a')
    (save.src / 'link').symlink_to(save.src)
    st = save.start('a', paths=[str(save.src)])
    lines = vast.describe_outcome(st).splitlines()
    listed = time.strftime('%Y-%m-%d %H:%M', time.localtime(LISTED))
    assert lines[0].startswith(f'All 1 files listed at {listed} (2 B) are on the Hub and match the instance, checked ')
    assert 'Files made after the list, or changed after the check, are not included.' in lines[0]
    assert st['dest'] in lines[0] and lines[1:] == ['NOT saved: 1 links to folders: out/link/']
    for broken in ({'verified': 0}, {'verified_at': None}, {'files_total': 0}):
        assert vast.verified_note({**st, **broken}) == ''
        with pytest.raises(vast.VastError):
            vast.describe_outcome({**st, **broken})
    with pytest.raises(vast.TransferCancelled, match='stay on the Hub'):
        vast.describe_outcome({**st, 'state': 'cancelled'})
    with pytest.raises(vast.VastError, match='boom'):
        vast.describe_outcome({**st, 'state': 'error', 'error': 'boom'})


def test_the_settings_are_kept(app):
    app.settings.vast_upload_token = 'hf_limited'
    vast.remember_upload_target('bucket', REPO, '/runs/')
    config._settings = None
    assert config.get().vast_upload_target == {'kind': 'bucket', 'repo': REPO, 'folder': 'runs'}
    assert config.get().vast_upload_token == 'hf_limited'


# ---------------------------------------------------------------- the whole helper, as it runs on an instance

class Box:
    """An "instance": its home on this disk, the helper piped into Python as over ssh, the real huggingface_hub."""

    def __init__(self, tmp: Path, hub: FakeHub) -> None:
        self.home, self.hub = tmp / 'root', hub
        self.jobs = self.home / '.rulz-hf' / 'jobs'
        pylib = self.home / '.rulz-hf' / f'pylib-py{sys.version_info[0]}{sys.version_info[1]}'
        pylib.mkdir(parents=True)
        (pylib / '.rulz-ok').write_text(remote_agent.HUB_REQUIREMENT)
        # In front of the installed library: the runner is not given another address for Hugging Face on purpose
        # (NOT_FOR_UPLOADS), so this sets it and then makes way for the real one.
        (pylib / 'huggingface_hub.py').write_text(
            'import os, sys\nassert not {"HF_ENDPOINT", "HF_DEBUG", "HF_TOKEN"} & set(os.environ)\n'
            f'os.environ["HF_ENDPOINT"] = {hub.url!r}\nsys.path.remove({str(pylib)!r})\n'
            'del sys.modules["huggingface_hub"]\nimport huggingface_hub\n')
        # The waits are for real instances: shorter here, and only here.
        self.source = (Path(remote_agent.__file__).read_text(encoding='utf-8')
                       .replace('SETTLE_SECONDS = 10', 'SETTLE_SECONDS = 0.2')
                       .replace('ASK_AGAIN = (0, 2, 5, 10)', 'ASK_AGAIN = (0, 0.1)'))
        self.env = {**os.environ, 'HOME': str(self.home), 'HF_HOME': str(self.home / 'hf'),
                    'HF_ENDPOINT': 'http://127.0.0.1:9/mirror', 'HF_DEBUG': '1', 'NO_PROXY': '*'}

    def call(self, cmd: str, **kw) -> dict:
        encoded = vast.agent_program({'cmd': cmd, **kw})
        done = subprocess.run([sys.executable, '-'], input=encoded, capture_output=True, env=self.env, timeout=60)
        assert done.stdout.strip(), done.stderr.decode()
        return json.loads(done.stdout.splitlines()[-1])

    def start(self, rows: list, **job) -> dict:
        items = [{'src': r['src'], 'dest': r['rel'], 'size': r['size'], 'seen': ''} for r in rows]
        return self.call('start', job={'direction': 'up', 'title': 'run', 'items': items,
                                       'target': {'kind': 'model', 'repo': REPO}, **job},
                         token=TOKEN, token_kind='limited', source=base64.b64encode(self.source.encode()).decode())

    def retry(self, job_id: str) -> dict:
        return self.call('retry', id=job_id, token=TOKEN, token_kind='limited',
                         source=base64.b64encode(self.source.encode()).decode())

    def wait(self, job_id: str, *states: str) -> dict:
        end = time.time() + 40
        while True:
            st = self.call('status', id=job_id)
            if st['state'] in (states or remote_agent.FINAL):
                return st
            assert time.time() < end, (st, (self.jobs / job_id / 'runner.log').read_text())


@pytest.fixture
def instance(tmp_path):
    hub = FakeHub({REPO: {'.gitattributes': b'* text\n'}})
    hub.live = True
    yield Box(tmp_path, hub)
    hub.close()


@posix
def test_the_detached_process_saves_with_the_real_library(instance, tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    for i in range(5):
        (out / f'{i}.txt').write_text(f'file {i}')
    (out / 'README.md').write_text('---\nlicense: mit\n---\nhello')
    (out / 'empty').write_text('')
    (out / 'token.txt').write_text(TOKEN)
    listed = instance.call('scan', paths=[str(out)])
    assert listed['count'] == 7 and listed['left_out']['secret']['names'] == ['out/token.txt']
    st = instance.start(listed['files'], left_out=listed['left_out'])
    assert st['state'] in {'queued', 'starting', 'running', 'done'} and st['direction'] == 'up'
    st = instance.wait(st['id'])
    log = (instance.jobs / st['id'] / 'runner.log').read_text()
    assert st['state'] == 'done', (st, log)
    assert st['verified'] == 7 and st['commit'] == instance.hub.head(REPO) and st['token_kind'] == 'limited'
    saved = instance.hub.files[REPO]
    assert {p: d for p, d in saved.items() if p != '.gitattributes'} == {
        f'out/{f.name}': f.read_bytes() for f in out.iterdir() if f.name != 'token.txt'}
    # The token: in no file of the job, the log included.
    assert not [p for p in instance.jobs.rglob('*') if p.is_file() and TOKEN.encode() in p.read_bytes()]


@posix
def test_the_real_librarys_ignored_file_and_moved_branch(instance, tmp_path):
    (tmp_path / 'a.log').write_text('log')
    (tmp_path / 'b.txt').write_text('b')
    instance.hub.ignored = {'a.log'}
    rows = [{'src': str(tmp_path / n), 'rel': n, 'size': 1} for n in ('a.log', 'b.txt')]
    real = instance.hub.head
    moves = iter([None, lambda: instance.hub.files[REPO].update({'else': b'x'})])

    def head(repo):  # the first look gives a commit that is old by the time of the commit
        oid = real(repo)
        move = next(moves, None)
        if move:
            move()
        return oid
    instance.hub.head = head
    st = instance.wait(instance.start(rows)['id'])
    assert st['state'] == 'error' and [f['file'] for f in st['failed']] == ['a.log'], st
    assert instance.hub.files[REPO]['b.txt'] == b'b' and st['files_done'] == 1


@posix
def test_cancel_and_retry_of_the_process(instance, tmp_path):
    rows = []
    for i in range(3):
        (tmp_path / f'{i}.txt').write_text(f'file {i}')
        rows.append({'src': str(tmp_path / f'{i}.txt'), 'rel': f'{i}.txt', 'size': 6})
    instance.source = instance.source.replace('REPO_BATCH = (1000,', 'REPO_BATCH = (1,')
    instance.hub.wait = 0.25
    st = instance.start(rows)
    end = time.time() + 40
    while '0.txt' not in instance.hub.files[REPO] and time.time() < end:
        time.sleep(0.02)
    st = instance.call('cancel', id=st['id'])
    assert st['state'] == 'cancelled' and not vast.upload_proven(st)
    time.sleep(1)
    assert '2.txt' not in instance.hub.files[REPO]  # it really stopped
    instance.hub.wait = 0
    instance.hub.files[REPO]['0.txt'] = b'file 0'
    commits = len(instance.hub.commits)
    st = instance.wait(instance.retry(st['id'])['id'])
    assert st['state'] == 'done' and st['verified'] == 3 and st['skipped'] >= 1, st
    assert len(instance.hub.commits) - commits <= 2  # what was there already was not sent again


@posix
def test_a_killed_process_is_stopped_never_done(instance, tmp_path):
    (tmp_path / 'a.txt').write_text('a')
    instance.hub.wait = 30
    st = instance.start([{'src': str(tmp_path / 'a.txt'), 'rel': 'a.txt', 'size': 1}])
    st = instance.wait(st['id'], 'running')
    os.kill(st['pid'], 9)
    status = instance.jobs / st['id'] / 'status.json'
    status.write_text(json.dumps({**json.loads(status.read_text()), 'spawned': 0}))  # past the grace of a fresh start
    st = instance.wait(st['id'])
    assert st['state'] == 'stopped' and 'Retry resumes it' in st['error'] and not vast.upload_proven(st)
