"""A Hub with old versions of large files: refs, the tree of each commit, pull requests and the list of large files, in
pages, and the request that deletes some of them, over real HTTP. The answers have the shape that the real Hub gives and
describes (/.well-known/openapi.json)."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

from bulk_hub import BulkHub

DAY = 86400


def sha(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def commit(name: str) -> str:
    return hashlib.sha1(name.encode()).hexdigest()


def when(days_ago: float) -> str:
    return datetime.fromtimestamp(time.time() - days_ago * DAY, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.000Z')


def big(path: str, content: str, size: int = 1000) -> dict:
    """A large file in a tree."""
    return {'type': 'file', 'path': path, 'oid': commit(content), 'size': size, 'xetHash': sha(f'xet {content}'),
            'lfs': {'oid': sha(content), 'size': size, 'pointerSize': 134}}


def small(path: str, size: int = 10) -> dict:
    return {'type': 'file', 'path': path, 'oid': commit(path), 'size': size}


def stored(content: str, name: str | None = 'model.safetensors', size: int = 1000, days: float = 30, **other) -> dict:
    """A row of the list of large files."""
    row = {'fileOid': sha(content), 'oid': commit(content), 'size': size, 'pushedAt': when(days), 'ref': 'main',
           'filename': name, 'xetHash': sha(f'xet {content}'), 'pusher': {'name': 'u'}, **other}
    return {k: v for k, v in row.items() if v is not None}


class StorageHub(BulkHub):
    """One repo, u/r. ``groups``: {'branches': {'main': 'c1'}}, ``trees``: {'c1': [rows]}, ``lfs``: [rows]."""

    def __init__(self, repo: str = 'model:u/r', others: tuple[str, ...] = ()) -> None:
        super().__init__(dict.fromkeys((repo, *others), 'private'))
        self.repo = repo
        self.groups: dict[str, dict[str, str]] = {'branches': {'main': 'c1'}, 'tags': {}, 'converts': {},
                                                  'pullRequests': {}}
        self.trees: dict[str, list[dict]] = {'c1': [small('README.md'), big('model.safetensors', 'new')]}
        self.lfs = [stored('new', days=20), stored('old', size=5000)]
        self.pulls: list[int] | None = None  # on the Community page; None: those that have a ref
        self.page = 1000
        # what is asked for ('refs', 'lfs-files', 'discussions', 'tree', 'tree/c1', 'info') -> what happens instead: a
        # status, (status, message), (status, message, headers), 'cut' (the answer breaks off), or
        # a function that does something and returns one
        self.instead: dict[str, object] = {}
        self.asked: list[str] = []  # 'refs', 'tree/c1', ...
        self.batches: list[dict] = []  # what was sent to delete large files ('batch' in ``instead``)
        self.later = 0  # it deletes them only when the list has been asked for so many times after that
        self._due: list[tuple[int, list[str]]] = []
        self.usual, self.more = self.more, self._storage

    def rename(self, old: str, new: str) -> None:
        super().rename(old, new)
        self.repo = new

    def drop(self, shas: list[str]) -> None:
        self.lfs = [r for r in self.lfs if r['fileOid'] not in shas]

    def delete_large(self, deletions: dict) -> None:
        """As the Hub says it does: the history is rewritten unless it is told not to."""
        if deletions.get('rewriteHistory', True):
            for refs in self.groups.values():
                for name, c in refs.items():
                    refs[name] = f'{c} rewritten'
                    self.trees[refs[name]] = [r for r in self.trees[c]
                                              if r.get('lfs', {}).get('oid') not in deletions['sha']]
        self._due.append((self.later, deletions['sha'])) if self.later else self.drop(deletions['sha'])

    def _storage(self, handler, path: str, body: bytes) -> bool:
        kind, name = self.repo.split(':')
        base = f'/api/{kind}s/{name}'
        old = next((o for o, new in self.moved.items() if new == self.repo
                    and path.startswith(f'/api/{o.split(":")[0]}s/{o.split(":")[1]}/')), None)
        if old:  # (without a name behind it: BulkHub answers that)
            handler.answer(b'{}', 307, {'Location': handler.path.replace(old.split(':')[1], name)})
            return True
        batch = path == f'{base}/lfs-files/batch' and handler.command == 'POST'
        if not batch and (not (path + '/').startswith(base + '/') or handler.command != 'GET'):
            return self.usual(handler, path, body)
        what = 'batch' if batch else path.removeprefix(base).strip('/') or 'info'
        names = {commit(c): c for c in self.trees}
        if what.startswith('tree/'):
            what = f'tree/{names.get(what[5:], what[5:])}'
        query = {k: v[0] for k, v in parse_qs(urlsplit(handler.path).query).items()}
        self.asked.append(what)
        if batch:
            self.batches.append(json.loads(body))
        if what == 'lfs-files' and 'cursor' not in query:
            self._due = [(n - 1, shas) for n, shas in self._due]
            for _n, shas in [d for d in self._due if d[0] < 0]:
                self.drop(shas)
            self._due = [d for d in self._due if d[0] >= 0]
        for key in dict.fromkeys((what, what.split('/')[0])):  # (each one once: it can be a function)
            act = self.instead.get(key)
            act = act() if isinstance(act, Callable) else act
            if act == 'cut':
                handler.send_response(200)
                handler.send_header('Content-Length', '500')
                handler.end_headers()
                handler.wfile.write(b'[{"type": "fi')
                handler.close_connection = True
                return True
            if act is not None:
                code, text, *more = act if isinstance(act, tuple) else (act, 'no')
                handler.answer(json.dumps({'error': text}).encode() if isinstance(text, str) else text, code,
                               ({'X-Error-Message': text} if isinstance(text, str) else {}) | (more[0] if more else {}))
                return True
        if what == 'info':
            return self.usual(handler, path, body)
        if batch:
            self.delete_large(self.batches[-1]['deletions'])
            handler.answer(b'')
            return True
        headers = {}
        if what == 'refs':
            pre = {'branches': 'refs/heads/', 'tags': 'refs/tags/', 'converts': 'refs/convert/',
                   'pullRequests': 'refs/pr/'}
            out = {g: [{'name': n, 'ref': pre.get(g, 'refs/other/') + n, 'targetCommit': commit(c)}
                       for n, c in refs.items()]
                   for g, refs in self.groups.items() if g != 'pullRequests' or 'include_prs' in query}
        elif what == 'discussions':
            nums = [int(n) for n in self.groups['pullRequests']] if self.pulls is None else self.pulls
            if query.get('status') != 'all':  # (they are all closed, and the Hub shows the open ones unless asked)
                nums = []
            rows = [{'num': n, 'isPullRequest': True, 'status': 'closed'} for n in nums]
            if query.get('type') != 'pull_request':
                rows.append({'num': 999, 'isPullRequest': False, 'status': 'open'})
            start = int(query['p']) * 50
            out = {'count': len(rows), 'start': start, 'discussions': rows[start:start + 50]}
        else:
            rows = self.lfs if what == 'lfs-files' else self.trees[what[5:]] if what[5:] in self.trees else None
            if rows is None:
                handler.answer(b'{"error":"no"}', 404, {'X-Error-Code': 'RevisionNotFound'})
                return True
            if what != 'lfs-files' and query.get('recursive') != 'true':
                rows = [r for r in rows if '/' not in r['path']]
            at = int(query.get('cursor', 0))
            out = rows[at:at + self.page]
            if at + self.page < len(rows):
                keep = '&recursive=true' if 'recursive' in query else ''
                headers['Link'] = f'<{self.url}{urlsplit(handler.path).path}?cursor={at + self.page}{keep}>; rel="next"'
        handler.answer(json.dumps(out).encode(), headers=headers)
        return True
