"""HF Manager 1.17.0, "Save from vast.ai" with the real huggingface_hub and the real hf_xet: big files of a repo, and
buckets. The helper runs as the detached process it is on an instance and talks to a small Hub on this computer, which
sends hf_xet to a folder on this disk instead of Hugging Face's storage. So a wrong argument, a renamed field of the
library or a hash that is not the one the library uploads with shows here."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from fake_hub import Big, FakeHub
from rulz_hf_manager import remote_agent, vast
from test_1170_upload_core import REPO, TOKEN, Box, posix

pytestmark = posix
hf_xet = pytest.importorskip('hf_xet')


class XetHub(FakeHub):
    """Also takes big files and buckets. ``source``: the folder the uploads come from; what arrives is only a hash, and
    the file that has it is looked up there (a hash that no file has is refused, as on the real Hub)."""

    def __init__(self, tmp: Path, source: Path) -> None:
        super().__init__({REPO: {'.gitattributes': b'* text\n'}})
        self.live, self.source, self.cas = True, source, tmp / 'cas'
        self.bucket: dict[str, dict] = {}  # path -> {'data', 'xetHash', 'mtime'}
        self.batches: list[list[str]] = []
        self.on_batch: list = []  # run after a batch is in, before its answer; one may give the answer (code, text)
        self.on_commit: list = []  # the same before a commit is taken
        self.cas.mkdir()
        self.more = self.big

    def files_there(self) -> list[Path]:
        return [p for p in self.source.rglob('*') if p.is_file()]

    def big(self, handler, path: str, body: bytes) -> bool:
        parts = path.strip('/').split('/')
        what = parts[4] if len(parts) > 4 else ''
        if parts[0] == 'api' and what.startswith('xet-'):
            handler.answer(json.dumps({'casUrl': f'local://{self.cas}', 'exp': int(time.time()) + 3600,
                                       'accessToken': 'cas'}).encode())
        elif parts[0] == 'api' and what == 'preupload':
            rows = json.loads(body)['files']
            handler.answer(json.dumps({'files': [
                {'path': f['path'], 'shouldIgnore': False,
                 'uploadMode': 'lfs' if b'\0' in base64.b64decode(f['sample']) else 'regular'}
                for f in rows]}).encode())
        elif parts[0] == 'api' and what == 'commit':
            if self.on_commit and (answer := self.on_commit.pop(0)()):
                handler.answer(json.dumps({'error': answer[1]}).encode(), answer[0])
                return True
            by_sha = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in self.files_there()}
            for row in map(json.loads, body.splitlines()):
                if row['key'] == 'lfsFile':
                    self.files[REPO][row['value']['path']] = Big(by_sha[row['value']['oid']].read_bytes())
            # The parent was the commit before these: hand on what is left of it.
            return False if not any(json.loads(x)['key'] == 'lfsFile' for x in body.splitlines()) else self.taken(
                handler, body)
        elif parts[:2] == ['api', 'buckets']:
            self.bucket_call(handler, what, body)
        elif parts[0] == 'buckets':  # .../resolve/<path>: what a download asks first
            row = self.bucket['/'.join(parts[4:])]
            handler.answer(row['data'], headers={
                'X-Xet-Hash': row['xetHash'], 'X-Xet-Refresh-Route': f'{self.url}/api/buckets/{REPO}/xet-read-token'})
        else:
            return False
        return True

    def taken(self, handler, body: bytes) -> bool:
        for row in map(json.loads, body.splitlines()):
            if row['key'] == 'file':
                self.files[REPO][row['value']['path']] = base64.b64decode(row['value']['content'])
        self.commits.append((REPO, [json.loads(x) for x in body.splitlines()]))
        handler.answer(json.dumps({'commitUrl': f'https://huggingface.co/{REPO}/commit/{self.head(REPO)}',
                                   'commitOid': self.head(REPO), 'success': True}).encode())
        return True

    def bucket_call(self, handler, what: str, body: bytes) -> None:
        if what == 'paths-info':
            handler.answer(json.dumps([
                {'type': 'file', 'path': p, 'size': len(self.bucket[p]['data']), 'xetHash': self.bucket[p]['xetHash'],
                 'mtime': self.bucket[p]['mtime'], 'uploadedAt': '2026-12-24T01:02:03.004Z', 'mode': 0o100644}
                for p in json.loads(body)['paths'] if p in self.bucket]).encode())
        elif what == 'batch':
            files = self.files_there()
            by_hash = dict(zip((str(r.hash) for r in hf_xet.hash_files([str(p) for p in files])), files))
            rows = [json.loads(x) for x in body.splitlines()]
            failed = [{'path': r['path'], 'error': 'no such content'} for r in rows if r['xetHash'] not in by_hash]
            for r in rows:
                if r['xetHash'] in by_hash:
                    at = datetime.fromtimestamp(r['mtime'] / 1000, tz=timezone.utc).isoformat(timespec='milliseconds')
                    self.bucket[r['path']] = {'data': by_hash[r['xetHash']].read_bytes(), 'xetHash': r['xetHash'],
                                              'mtime': at.replace('+00:00', 'Z')}
            self.batches.append(sorted(r['path'] for r in rows))
            answer = self.on_batch.pop(0)() if self.on_batch else None
            if answer:
                handler.answer(json.dumps({'error': answer[1]}).encode(), answer[0])
            else:
                handler.answer(json.dumps({'success': not failed, 'processed': len(rows), 'succeeded': len(rows)
                                           - len(failed), 'failed': failed}).encode(), 422 if failed else 200)
        else:
            handler.answer(json.dumps({'id': REPO, 'private': self.live_private, 'createdAt': '2026-01-01T00:00:00.000Z',
                                       'size': 1, 'totalFiles': 1}).encode())


@pytest.fixture
def instance(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    hub = XetHub(tmp_path, out)
    box = Box(tmp_path, hub)
    box.out = out
    # What the library tells about its progress, as the uploader understood it.
    seen = "owner.sent_now = int(getattr(group, 'total_bytes_completed', 0) or 0)"
    assert box.source.count(seen) == 1
    box.source = box.source.replace(seen, seen + "\n                open(os.path.join(owner.folder, 'progress'), 'a')"
                                                 ".write('%d\\n' % owner.sent_now)")
    yield box
    hub.close()


def fill(out: Path) -> dict[str, bytes]:
    files = {'w.safetensors': b'\0' + os.urandom(300_000), 'sub/v.bin': b'\0' + os.urandom(70_000),
             'notes.txt': b'text\n' * 9, 'empty': b''}
    for name, data in files.items():
        (out / name).parent.mkdir(exist_ok=True)
        (out / name).write_bytes(data)
    return {f'out/{n}': d for n, d in files.items()}


def save(box: Box, kind: str, **job) -> dict:
    listed = box.call('scan', paths=[str(box.out)])
    st = box.start(listed['files'], target={'kind': kind, 'repo': REPO}, paths=[str(box.out)], listed_at=listed['at'],
                   **job)
    return box.wait(st['id'])


def log(box: Box, st: dict) -> str:
    return (box.jobs / st['id'] / 'runner.log').read_text()


def no_token_on_disk(box: Box) -> None:
    """In no file of the instance, hf_xet's own log and cache included."""
    files = [p for p in box.home.rglob('*') if p.is_file()]
    assert files and not [p for p in files if TOKEN.encode() in p.read_bytes()]


def test_big_files_of_a_repo(instance):
    files = fill(instance.out)
    st = save(instance, 'model')
    assert st['state'] == 'done', (st, log(instance, st))
    saved = {p: d for p, d in instance.hub.files[REPO].items() if p != '.gitattributes'}
    assert saved == files and isinstance(saved['out/w.safetensors'], Big)
    assert st['verified'] == 4 and st['newer'] == {'count': 0, 'names': []}
    sent = [int(x) for x in (instance.jobs / st['id'] / 'progress').read_text().split()]
    assert max(sent) == 370_002  # the two big ones: the field of the library is still called that
    no_token_on_disk(instance)


def test_a_bucket(instance):
    files = fill(instance.out)
    st = save(instance, 'bucket')
    assert st['state'] == 'done', (st, log(instance, st))
    assert {p: r['data'] for p, r in instance.hub.bucket.items()} == files
    assert instance.hub.batches == [sorted(files)] and st['dest'] == f'hf://buckets/{REPO}'
    assert max(int(x) for x in (instance.jobs / st['id'] / 'progress').read_text().split()) > 370_000
    assert 'read back' not in log(instance, st)
    st = instance.wait(instance.retry(st['id'])['id'])  # hash_files knows them again: nothing is sent twice
    assert st['state'] == 'done' and st['skipped'] == 4 and len(instance.hub.batches) == 1
    no_token_on_disk(instance)


def test_a_bucket_copy_is_read_back_when_the_hash_does_not_tell(instance):
    files = fill(instance.out)
    shim = next(instance.home.rglob('huggingface_hub.py'))
    shim.write_text(shim.read_text() + 'import hf_xet\nhf_xet.hash_files = None\n')
    st = save(instance, 'bucket')
    assert st['state'] == 'done' and st['verified'] == len(files), (st, log(instance, st))
    reads = [p for m, p in instance.hub.requests if p.startswith('/buckets/')]
    assert len(reads) >= 3  # all but the empty one: BucketFile objects of the real library went into the download
    assert not list(instance.home.rglob('.rulz-hf-partial-*'))


def test_the_answer_of_a_batch_was_lost_and_the_file_changed(instance):
    """The bucket gives back the time the file had (a real BucketFile.mtime): so it is this job's own to replace."""
    (instance.out / 'a').write_bytes(b'\0one')
    instance.hub.on_batch = [lambda: (403, 'no')]
    st = save(instance, 'bucket')
    assert st['state'] == 'error' and instance.hub.bucket['out/a']['data'] == b'\0one'
    assert st['error'].startswith('Hugging Face does not allow this save to write to me/saves: no\n')
    (instance.out / 'a').write_bytes(b'\0two and more')
    st = instance.wait(instance.retry(st['id'])['id'])
    assert st['state'] == 'done' and instance.hub.bucket['out/a']['data'] == b'\0two and more', st


def test_a_file_of_others_in_a_bucket_stays(instance):
    (instance.out / 'a').write_bytes(b'\0mine')
    theirs = {'data': b'\0another size', 'xetHash': 'b' * 64, 'mtime': '2026-12-24T01:02:03.004Z'}
    instance.hub.bucket['out/a'] = dict(theirs)
    st = save(instance, 'bucket')
    assert st['state'] == 'error' and instance.hub.bucket['out/a'] == theirs and instance.hub.batches == []


def test_what_the_library_says_is_scrubbed_in_the_log_of_the_process(instance):
    (instance.out / 'a').write_bytes(b'\0one')
    instance.hub.on_commit = [lambda: (400, f'bad header: Bearer {TOKEN}')]
    st = save(instance, 'model')
    assert st['state'] == 'error' and 'did not take it (400): bad header: Bearer hf_***' in st['failed'][0]['error']
    assert 'Traceback' in log(instance, st) and 'Bearer hf_***' in log(instance, st)
    no_token_on_disk(instance)


def test_a_file_made_while_the_commit_ran(instance):
    fill(instance.out)
    instance.hub.on_commit = [lambda: (instance.out / 'ckpt-2').write_bytes(b'\0new') and None]
    st = save(instance, 'model')
    assert st['state'] == 'done' and st['newer'] == {'count': 1, 'names': ['out/ckpt-2']}
    assert 'NOT saved: 1 newer file' in vast.describe_outcome(st) and 'out/ckpt-2' not in instance.hub.files[REPO]


def test_the_uploaders_names_exist_in_the_library():
    """The signatures the uploader relies on, by name: a rename shows here and not on a rented instance."""
    import inspect

    from huggingface_hub import CommitOperationAdd, HfApi

    def has(fn, *names):
        assert set(names) <= set(inspect.signature(fn).parameters), fn
    has(HfApi.repo_info, 'repo_type', 'revision')
    has(HfApi.get_paths_info, 'paths', 'repo_type', 'revision')
    has(HfApi.preupload_lfs_files, 'additions', 'repo_type', 'revision')
    has(HfApi.create_commit, 'operations', 'commit_message', 'repo_type', 'revision', 'parent_commit')
    has(HfApi.get_bucket_paths_info, 'paths')
    has(HfApi.batch_bucket_files, 'add')
    has(HfApi.download_bucket_files, 'files', 'raise_on_missing_files')
    op = CommitOperationAdd(path_in_repo='x', path_or_fileobj=__file__)
    assert op.upload_info.is_hashed is False
    local = remote_agent.Local(__file__, {})
    assert remote_agent.Uploader.will_be(op, local, 'c' * 40) == [
        'blob:' + remote_agent.file_digest(__file__, 'blob', os.path.getsize(__file__))]
    assert op.upload_info.sha256 and len(remote_agent.Uploader.will_be(op, local, 'c' * 40)) == 2
