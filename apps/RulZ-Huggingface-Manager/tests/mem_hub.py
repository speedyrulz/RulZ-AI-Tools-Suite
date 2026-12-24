"""A repo or bucket in memory behind the app's real RepoFS / BucketFS: listings in pages, like the Hub's, that a test
can hold, and commits and bucket changes that really change what is there."""

from __future__ import annotations

import hashlib
import posixpath
import threading
import time
from types import SimpleNamespace

import httpx2
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, hf_api
from huggingface_hub import _buckets as hf_buckets
from huggingface_hub import errors as hf_errors

WHEN = '2026-01-02T03:04:05.000Z'


class MemHub:
    """Stands in for HfApi. ``files``: {path: content}. ``calls``: what was asked, a page of a listing as 'page'."""

    endpoint = 'http://memory'

    def __init__(self, files, page: int = 1000, wait: float = 0.0) -> None:
        self.files = dict(files) if isinstance(files, dict) else dict.fromkeys(files, b'x')
        self.page, self.wait = page, wait
        self.calls: list[str] = []
        self.gate = threading.Event()  # a recursive listing waits here for its page number ``hold``
        self.hold: int | None = None
        self.held = threading.Event()
        self.broken_page: int | None = None  # this page of a recursive listing fails
        self.commits: list[list] = []
        self.before_commit = lambda: None  # something that happens on the Hub right before a commit arrives

    # ---- listings
    def _hash(self, path: str) -> str:
        return hashlib.sha1(self.files[path]).hexdigest()

    def _file(self, path: str, bucket: bool):
        if bucket:
            return hf_buckets.BucketFile(type='file', path=path, size=len(self.files[path]), xetHash=self._hash(path),
                                         mtime=WHEN, uploadedAt=WHEN)
        return hf_api.RepoFile(path=path, size=len(self.files[path]), oid=self._hash(path))

    def _tree(self, folder: str, recursive: bool, bucket: bool):
        above = f'{folder}/' if folder else ''
        paths = [p for p in list(self.files) if p.startswith(above)]
        if not paths and folder and not bucket:
            raise hf_errors.EntryNotFoundError(f'no {folder}')
        folders, items = set(), []
        for p in paths:
            sub = posixpath.dirname(p)
            while len(sub) > len(folder) and sub not in folders:
                folders.add(sub)
                items.append(sub)
                sub = posixpath.dirname(sub)
            items.append(p)
        if not recursive:
            items = [p for p in items if '/' not in p[len(above):]]
        for i, p in enumerate(items):
            if i % self.page == 0:
                self.calls.append('page' if recursive else 'folder')
                number = i // self.page
                if recursive and number == self.hold:
                    self.held.set()
                    self.gate.wait(20)
                if recursive and number == self.broken_page:
                    raise ConnectionError('the line is down')
                time.sleep(self.wait)
            if p in folders:
                yield (hf_buckets.BucketFolder(type='directory', path=p, uploadedAt=WHEN) if bucket
                       else hf_api.RepoFolder(path=p, oid='0' * 40))
            elif p in self.files:
                yield self._file(p, bucket)

    def list_repo_tree(self, repo_id, path_in_repo=None, *, recursive=False, expand=False, repo_type=None,
                       revision=None):
        return self._tree(path_in_repo or '', recursive, False)

    def list_bucket_tree(self, bucket_id, prefix=None, recursive=None):
        return self._tree(prefix or '', bool(recursive), True)

    def get_paths_info(self, repo_id, paths, *, expand=False, repo_type=None, revision=None):
        self.calls.append('info')
        return [self._file(p, False) for p in paths if p in self.files]

    def get_bucket_paths_info(self, bucket_id, paths):
        self.calls.append('info')
        return [self._file(p, True) for p in paths if p in self.files]

    def head(self) -> str:
        return hashlib.sha1(repr(sorted(self.files.items())).encode()).hexdigest()

    def repo_info(self, repo_id, **kw):
        return SimpleNamespace(id=repo_id, sha=self.head(), private=False)

    # ---- changes
    def create_commit(self, repo_id, operations, *, commit_message, parent_commit=None, **kw):
        self.before_commit()
        if parent_commit not in (None, self.head()):
            answer = httpx2.Response(412, request=httpx2.Request('POST', f'{self.endpoint}/commit'))
            raise hf_errors.HfHubHTTPError('a commit has happened since', response=answer)
        self.commits.append(list(operations))
        if kw.get('create_pr'):
            return
        for op in operations:
            if isinstance(op, CommitOperationDelete):
                folder = op.path_in_repo.rstrip('/') + '/'
                gone = [p for p in self.files if p.startswith(folder)] if op.is_folder else [op.path_in_repo]
                for p in gone:
                    del self.files[p]  # the Hub refuses a file that is not there, too
            elif isinstance(op, CommitOperationAdd):
                self.files[op.path_in_repo] = op.path_or_fileobj
            else:
                self.files[op.path_in_repo] = self.files[op.src_path_in_repo]

    def batch_bucket_files(self, bucket_id, *, add=None, copy=None, delete=None, **kw):
        self.commits.append([('delete', p) for p in delete or []])
        by_hash = {self._hash(p): c for p, c in self.files.items()}
        for _kind, _repo, xet_hash, dest in copy or []:
            self.files[dest] = by_hash[xet_hash]
        for content, dest in add or []:
            self.files[dest] = content
        for p in delete or []:
            self.files.pop(p, None)

    # ---- downloads
    def hf_hub_download(self, repo_id, path, *, local_dir, **kw):
        target = local_dir.joinpath(*path.split('/'))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.files[path])
        return str(target)

    def download_bucket_files(self, bucket_id, *, files, raise_on_missing_files=False):
        for path, target in files:
            target.parent.mkdir(parents=True, exist_ok=True)  # as the real one
            target.write_bytes(self.files[path])
