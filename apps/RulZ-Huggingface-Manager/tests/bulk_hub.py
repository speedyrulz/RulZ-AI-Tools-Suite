"""A Hub with repos and buckets that can be deleted, renamed and made public, over real HTTP for the real
huggingface_hub. A renamed repo answers under its old name as the real Hub does: 307 to the new one, for every method
that has the name in its address."""

from __future__ import annotations

import json
from collections.abc import Callable

from fake_hub import COMMIT, FakeHub
from huggingface_hub import HfApi

OLD = '2026-01-01T00:00:00.000Z'


class BulkHub(FakeHub):
    def __init__(self, repos: dict[str, str], files: dict | None = None) -> None:
        """``repos``: {'model:u/a': 'private'}."""
        super().__init__({r.split(':')[1]: {'config.json': b'{}'} for r in repos} | (files or {}))
        self.repos = {r: {'uid': f'{n + 1:024x}', 'visibility': v, 'created': OLD, 'size': 1024 ** 3}
                      for n, (r, v) in enumerate(repos.items())}
        self.moved: dict[str, str] = {}  # old -> new
        self.changes: list[tuple[str, str]] = []  # what was really done: ('delete', 'model:u/a')
        # (method, repo) -> what happens instead: a status, (status, message), or a function that may return either
        self.fail: dict[tuple[str, str], int | tuple[int, str] | Callable] = {}
        self.says_visibility = True  # for Spaces
        self.more = self._answer
        self.users = {'hf_test': 'u'}

    def api(self) -> HfApi:
        return HfApi(endpoint=self.url, token='hf_test')

    def rename(self, old: str, new: str) -> None:
        self.repos[new] = self.repos.pop(old)
        self.moved[old] = new
        self.files[new.split(':')[1]] = self.files.pop(old.split(':')[1])

    def remake(self, repo: str, created: str = OLD) -> None:
        self.repos[repo] = {**self.repos[repo], 'uid': 'f' * 24, 'created': created}

    def asked_for(self) -> list[tuple[str, str]]:
        """The changes asked for, by path."""
        return [r for r in self.requests if r[0] in ('PUT', 'DELETE')]

    def _answer(self, handler, path: str, body: bytes) -> bool:
        def say(data, code: int = 200, headers: dict | None = None) -> bool:
            handler.answer(json.dumps(data).encode(), code, headers)
            return True

        parts, method = path.strip('/').split('/'), handler.command
        if parts[:2] == ['api', 'buckets'] and parts[4:5] == ['tree']:  # its files have a hash and no commit
            files = self.files['/'.join(parts[2:4])]
            return say([{**self.info(files, p), 'xetHash': 'a' * 64, 'mtime': OLD} for p in sorted(files)])
        if parts[:2] == ['api', 'buckets'] and parts[4:5] == ['paths-info']:
            files = self.files['/'.join(parts[2:4])]
            return say([{**self.info(files, p), 'xetHash': 'a' * 64, 'mtime': OLD}
                        for p in json.loads(body)['paths'] if p in files])
        if path == '/api/settings/repositories':
            return say([{'id': r.split(':')[1], 'type': r.split(':')[0], 'updatedAt': OLD, 'storagePercent': 1,
                         'visibility': v['visibility'], 'storage': v['size']} for r, v in self.repos.items()])
        if method == 'DELETE' and path == '/api/repos/delete':
            data = json.loads(body)
            repo = f'{data["type"]}:{data["organization"]}/{data["name"]}'
        elif parts[0] == 'api' and len(parts) in (4, 5) and parts[1] in ('models', 'datasets', 'spaces', 'buckets') \
                and (len(parts) == 4 or parts[4] == 'settings'):
            repo = f'{parts[1][:-1]}:{parts[2]}/{parts[3]}'
        else:
            return False
        what = self.fail.get((method, repo))
        what = what() if callable(what) else what
        if what is not None:
            code, text = what if isinstance(what, tuple) else (what, 'no')
            return say({'error': text}, code, {'X-Error-Message': text})
        if repo in self.moved and 'delete' not in path:
            return say({}, 307, {'Location': path.replace(repo.split(':')[1], self.moved[repo].split(':')[1])})
        if repo not in self.repos:
            return say({'error': 'Repository not found'}, 404, {'X-Error-Code': 'RepoNotFound'})
        kind, name = repo.split(':')
        if method == 'DELETE':
            del self.repos[repo]
            self.changes.append(('delete', repo))
            return say({})
        have = self.repos[repo]
        if method == 'PUT':
            data = json.loads(body)
            have['visibility'] = data.get('visibility') or ('private' if data['private'] else 'public')
            self.changes.append((have['visibility'], repo))
            return say({})
        out = {'_id': have['uid'], 'id': name, 'private': have['visibility'] != 'public', 'createdAt': have['created'],
               'usedStorage': have['size'], 'sha': COMMIT, 'siblings': []}
        if kind == 'space' and self.says_visibility:
            out['visibility'] = have['visibility']
        if kind == 'bucket':
            out.update(size=have['size'], totalFiles=3)
        return say(out)
