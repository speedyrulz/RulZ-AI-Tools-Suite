"""1.8.2 downloads and Hub requests: time limits on Hub requests (B8), the download check at the sha (B5), dates by
batches (P1), the pruned folder walk (P5), links without https (B19), the error text (B20), bucket copies without
hashes (B22), names Windows cannot store (B23) and the Duplicate note (B24). No real network: a fake Hub, or a local
socket server on 127.0.0.1."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import httpx2
import huggingface_hub
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub.hf_api import RepoFile, RepoFolder  # noqa: E402
from huggingface_hub.utils import filter_repo_objects  # noqa: E402

from rulz_hf_manager import config, hub  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')


# ---------------------------------------------------------------------------------------------- B8: time limits

def _request(method: str, path: str, **timeout) -> httpx2.Request:
    values = {'connect': None, 'read': None, 'write': None, 'pool': None, **timeout}
    return httpx2.Request(method, f'https://huggingface.co{path}', extensions={'timeout': values})


def _hook():
    return hub.make_limits_hook(connect=15, read=30, pool=60)


def test_b8_hook_fills_get_and_head():
    for method in ('GET', 'HEAD'):
        req = _request(method, '/api/models/u/m')
        _hook()(req)
        assert req.extensions['timeout'] == {'connect': 15, 'read': 30, 'write': None, 'pool': 60}


def test_b8_hook_fills_read_for_paths_info_post_only():
    req = _request('POST', '/api/models/u/m/paths-info/main')
    _hook()(req)
    assert req.extensions['timeout']['read'] == 30
    assert req.extensions['timeout']['write'] is None


def test_b8_hook_never_gives_a_write_a_read_limit():
    for method, path in (('POST', '/api/models/u/m/commit/main'), ('PUT', '/api/x'), ('DELETE', '/api/x'),
                         ('POST', '/api/buckets/u/b/batch')):
        req = _request(method, path)
        _hook()(req)
        assert req.extensions['timeout'] == {'connect': 15, 'read': None, 'write': None, 'pool': 60}, (method, path)


def test_b8_hook_keeps_values_a_call_sets_itself():
    req = _request('GET', '/x', connect=10, read=99, write=7, pool=3)
    _hook()(req)
    assert req.extensions['timeout'] == {'connect': 10, 'read': 99, 'write': 7, 'pool': 3}


@pytest.fixture
def silent_server():
    """A local server that accepts connections and never answers."""
    srv = socket.socket()
    srv.bind(('127.0.0.1', 0))
    srv.listen(20)
    held: list[socket.socket] = []

    def accept_forever():
        while True:
            try:
                c, _ = srv.accept()
            except OSError:
                return
            held.append(c)

    threading.Thread(target=accept_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.getsockname()[1]}'
    for c in held:
        c.close()
    srv.close()


@pytest.fixture
def tiny_limits(monkeypatch):
    # The library refuses every request while HF_HUB_OFFLINE is set; these go to 127.0.0.1 only.
    monkeypatch.setattr(huggingface_hub.constants, 'HF_HUB_OFFLINE', False)
    hub.install_http_limits(connect=2, read=0.5, pool=2)
    yield
    hub.install_http_limits()  # the normal limits again


def test_b8_real_client_get_times_out(silent_server, tiny_limits):
    session = huggingface_hub.get_session()
    t = time.perf_counter()
    with pytest.raises(httpx2.TimeoutException):
        session.get(silent_server + '/api/models/x/y', timeout=None)  # explicit None, like repo_info and paginate
    assert time.perf_counter() - t < 2.5


def test_b8_real_client_commit_post_keeps_waiting(silent_server, tiny_limits):
    session = huggingface_hub.get_session()
    out: dict = {}

    def post():
        try:
            session.post(silent_server + '/api/models/x/y/commit/main', content=b'x', timeout=None)
            out['r'] = 'answered'
        except Exception as e:  # noqa: BLE001
            out['r'] = type(e).__name__

    th = threading.Thread(target=post, daemon=True)
    th.start()
    th.join(2)
    assert th.is_alive(), f'the commit POST must not time out on read: {out}'
    # the fixture closes the server's sockets after the test; close the client so the thread ends now
    huggingface_hub.close_session()
    th.join(5)


def test_b8_normal_limits_are_back():
    hub.install_http_limits()
    hooks = huggingface_hub.get_session().event_hooks['request']
    assert len(hooks) == 2  # the library's own hook and ours


# ---------------------------------------------------------------------------------------------- fake Hub

def _file(path: str, size: int = 3, lfs: bool = False, date: str | None = None) -> RepoFile:
    kw: dict = {'path': path, 'size': size, 'oid': 'o'}
    if lfs:
        kw['lfs'] = {'size': size, 'oid': 'sha', 'pointerSize': 130}
    if date:
        kw['lastCommit'] = {'id': 'c', 'title': 't', 'date': date}
    return RepoFile(**kw)


def _folder(path: str, date: str | None = None) -> RepoFolder:
    kw: dict = {'path': path, 'oid': 'o'}
    if date:
        kw['lastCommit'] = {'id': 'c', 'title': 't', 'date': date}
    return RepoFolder(**kw)


class FakeHub:
    """Just the calls RepoFS.download makes. ``files`` is what the repo holds at the sha."""

    def __init__(self, files: dict[str, int], sha: str = 'abc123', writes: bool = True) -> None:
        self.files = files
        self.sha = sha
        self.writes = writes
        self.calls: list[tuple] = []
        self.tree_error: Exception | None = None

    def repo_info(self, repo_id, **kw):
        self.calls.append(('repo_info', kw))
        return types.SimpleNamespace(sha=self.sha)

    def list_repo_tree(self, repo_id, path_in_repo=None, recursive=False, **kw):
        self.calls.append(('list_repo_tree', path_in_repo, kw.get('revision')))
        if self.tree_error:
            raise self.tree_error
        prefix = (path_in_repo + '/') if path_in_repo else ''
        return iter([_file(p, s) for p, s in self.files.items() if p.startswith(prefix)])

    def get_paths_info(self, repo_id, paths, **kw):
        self.calls.append(('get_paths_info', list(paths), kw.get('revision'), kw.get('expand', False)))
        return [_file(p, self.files[p], date='2026-01-02T03:04:05.000Z' if kw.get('expand') else None)
                for p in paths if p in self.files]

    def _write(self, local_dir: Path, rel: str) -> None:
        if self.writes:
            target = Path(local_dir) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'x' * self.files[rel])

    def hf_hub_download(self, repo_id, filename, local_dir=None, **kw):
        self.calls.append(('hf_hub_download', filename, kw.get('revision')))
        self._write(local_dir, filename)
        return str(Path(local_dir) / filename)

    def snapshot_download(self, repo_id, local_dir=None, allow_patterns=None, **kw):
        self.calls.append(('snapshot_download', list(allow_patterns or []), kw.get('revision')))
        import fnmatch
        for rel in self.files:
            if any(fnmatch.fnmatch(rel, p.replace('[[]', '[')) for p in (allow_patterns or [])):
                self._write(local_dir, rel)
        return str(local_dir)


@pytest.fixture
def fake_hub(monkeypatch):
    def make(files: dict[str, int], **kw) -> FakeHub:
        fake = FakeHub(files, **kw)
        monkeypatch.setattr(hub, 'api', lambda: fake)
        return fake
    return make


def _fs() -> hub.RepoFS:
    return hub.RepoFS('model', 'u/m', 'main')


def _downloads(fake: FakeHub) -> list:
    return [c for c in fake.calls if c[0] in ('hf_hub_download', 'snapshot_download')]


# ---------------------------------------------------------------------------------------------- B5: check at the sha

def test_b5_listing_that_times_out_is_an_error_not_a_return(fake_hub, tmp_path):
    fake = fake_hub({'sub/a.bin': 3, 'sub/b.bin': 5}, writes=False)
    fake.tree_error = TimeoutError('listing stalled')
    dest = tmp_path / 'out'
    (dest / 'sub').mkdir(parents=True)
    (dest / 'sub' / 'old.bin').write_bytes(b'old')  # a folder that is not empty
    with pytest.raises(TimeoutError):
        _fs().download([hub.Entry('sub', True)], dest)


def test_b5_nothing_written_while_an_old_file_sits_there_is_an_error(fake_hub, tmp_path):
    fake = fake_hub({'a.bin': 3, 'b.bin': 5}, writes=False)  # snapshot_download returns without writing
    dest = tmp_path / 'out'
    dest.mkdir()
    (dest / 'a.bin').write_bytes(b'old-and-longer')  # different size than the 3 bytes at the sha
    with pytest.raises(Exception, match=r'2 of 2 file\(s\) were not downloaded \(first: a\.bin\)'):
        _fs().download([hub.Entry('a.bin', False, size=3), hub.Entry('b.bin', False, size=5)], dest)
    assert _downloads(fake)  # it did try


def test_b5_file_missing_at_the_sha_names_it(fake_hub, tmp_path):
    fake = fake_hub({'a.bin': 3})
    with pytest.raises(Exception, match='gone.bin.*no longer on the Hub at this revision'):
        _fs().download([hub.Entry('a.bin', False, size=3), hub.Entry('gone.bin', False, size=1)], tmp_path / 'out')
    assert not _downloads(fake)  # nothing was downloaded


def test_b5_empty_folder_is_an_error(fake_hub, tmp_path):
    fake = fake_hub({'a.bin': 3})
    with pytest.raises(Exception, match='Nothing to download'):
        _fs().download([hub.Entry('empty', True)], tmp_path / 'out')
    assert not _downloads(fake)


def test_b5_happy_path_folder_and_file(fake_hub, tmp_path):
    fake = fake_hub({'sub/a.bin': 3, 'sub/deep/b.bin': 5, 'c.txt': 2, 'other.bin': 9})
    dest = tmp_path / 'out'
    out = _fs().download([hub.Entry('sub', True), hub.Entry('c.txt', False, size=2)], dest)
    assert out == dest
    assert (dest / 'sub' / 'deep' / 'b.bin').stat().st_size == 5
    assert (dest / 'c.txt').stat().st_size == 2
    assert not (dest / 'other.bin').exists()
    # 1.8.7: the known files are fetched one by one at the sha (snapshot_download lists the whole repo first)
    assert sorted(c[:2] for c in _downloads(fake)) == [('hf_hub_download', 'c.txt'), ('hf_hub_download', 'sub/a.bin'),
                                                       ('hf_hub_download', 'sub/deep/b.bin')]
    assert {c[2] for c in _downloads(fake)} == {'abc123'}  # at the sha


def test_b5_single_file_uses_the_sha_and_is_checked(fake_hub, tmp_path):
    fake = fake_hub({'a.bin': 3})
    dest = tmp_path / 'out'
    assert _fs().download([hub.Entry('a.bin', False, size=3)], dest) == dest
    assert _downloads(fake) == [('hf_hub_download', 'a.bin', 'abc123')]
    fake2 = fake_hub({'a.bin': 3}, writes=False)
    with pytest.raises(Exception, match=r'1 of 1 file\(s\) were not downloaded'):
        _fs().download([hub.Entry('a.bin', False, size=3)], tmp_path / 'out2')
    assert fake2.calls


# ---------------------------------------------------------------------------------------------- B23: names on Windows

def test_b23_windows_name_problem_pure():
    p = hub.windows_name_problem
    assert p('model/weights.safetensors') is None
    for ok in ('aux.txt', 'AUX', 'con', 'nul.json', 'com1.bin', 'lpt9', 'conin$', 'a/.hidden', 'dir.d/f'):
        assert p(ok) is None, ok  # reserved device names are stored under their own names on this PC
    assert p('name.')
    assert p('name ')
    assert p('dir./file')
    assert p('dir /file')
    for bad in '<>:"|?*':
        assert p(f'a{bad}b'), bad
    assert p('a\x01b')
    assert p('a\x1fb')
    assert 'ends' in p('name.') and 'character' in p('a?b')


def test_b23_download_refuses_bad_names_before_downloading(fake_hub, tmp_path, monkeypatch):
    monkeypatch.setattr(hub, '_on_windows', lambda: True)
    fake = fake_hub({'ok.bin': 3, 'bad.': 2, 'also?.bin': 1})
    with pytest.raises(Exception, match=r'bad\.') as ei:
        _fs().download([hub.Entry('ok.bin', False, size=3), hub.Entry('bad.', False, size=2),
                        hub.Entry('also?.bin', False, size=1)], tmp_path / 'out')
    assert '2 file(s)' in str(ei.value)
    assert not _downloads(fake)


def test_b23_download_allows_those_names_off_windows(fake_hub, tmp_path, monkeypatch):
    monkeypatch.setattr(hub, '_on_windows', lambda: False)
    fake_hub({'name.': 2})
    if os.name == 'nt':
        pytest.skip('this system stores "name." as "name"')
    _fs().download([hub.Entry('name.', False, size=2)], tmp_path / 'out')


def test_b23_local_target_refuses_bad_names_on_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, '_on_windows', lambda: True)
    with pytest.raises(ValueError, match='Windows'):
        hub.local_target(tmp_path, 'a/name.')
    with pytest.raises(ValueError):
        hub.local_target(tmp_path, 'a/x?.bin')
    assert hub.local_target(tmp_path, 'a/aux.txt') == tmp_path / 'a' / 'aux.txt'


# ---------------------------------------------------------------------------------------------- P1: dates

def test_p1_paths_dates_maps_files_and_folders(monkeypatch):
    seen: list = []

    class Api:
        def get_paths_info(self, repo_id, paths, **kw):
            seen.append((list(paths), kw))
            return [_file('a.bin', date='2026-03-04T05:06:07.000Z'), _folder('sub', date='2025-01-01T00:00:00.000Z')]

    monkeypatch.setattr(hub, 'api', lambda: Api())
    out = _fs().paths_dates(['a.bin', 'sub'])
    assert out == {'a.bin': datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc),
                   'sub': datetime(2025, 1, 1, tzinfo=timezone.utc)}
    assert seen[0][1]['expand'] is True and seen[0][1]['revision'] == 'main'


def test_p1_paths_dates_refuses_more_than_500(monkeypatch):
    monkeypatch.setattr(hub, 'api', lambda: types.SimpleNamespace(get_paths_info=lambda *a, **k: []))
    assert _fs().paths_dates([f'f{i}' for i in range(500)]) == {}
    with pytest.raises(ValueError):
        _fs().paths_dates([f'f{i}' for i in range(501)])


# ---------------------------------------------------------------------------------------------- P5: pruned walk

def _reference_local_relative_files(folder: Path, ignore_patterns: list[str]) -> set[str]:
    """Today's (1.8.1) implementation, kept as the reference."""
    rel = [p.relative_to(folder).as_posix() for p in folder.glob('**/*') if p.is_file()]
    return set(filter_repo_objects(rel, ignore_patterns=[*ignore_patterns, *hub.DEFAULT_IGNORE_PATTERNS]))


def _touch(p: Path, text: str = 'x') -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _build_tree(root: Path) -> list[str]:
    notes: list[str] = []
    for rel in ('a.txt', '.hidden', 'sub/b.txt', 'sub/.git/config', '.git/HEAD', '.git/objects/ab/cd',
                'sub/deeper/.git/x', '.cache/huggingface/download/f.metadata', '.cache/other/keep.txt',
                'sub/.cache/huggingface/y', 'sub/.cache/keep2.txt', 'huggingface/real.txt',
                'sub/huggingface/real2.txt', 'x.git/file', '.GIT/upper', 'sub2/.git',  # a FILE named .git
                '.cache/huggingface', 'dotfiles/.env', 'ünï/c.txt'):
        if rel in ('sub2/.git',):
            _touch(root / rel)
        elif rel == '.cache/huggingface':
            continue  # that name is a folder above
        else:
            _touch(root / rel)
    try:
        os.symlink(root / 'a.txt', root / 'link_to_file')
        notes.append('file link')
    except (OSError, NotImplementedError):
        pass
    try:
        os.symlink(root / 'sub', root / 'link_to_dir', target_is_directory=True)
        notes.append('dir link')
    except (OSError, NotImplementedError):
        pass
    try:
        os.symlink(root / 'missing', root / 'broken_link')
        notes.append('broken link')
    except (OSError, NotImplementedError):
        pass
    if os.name == 'nt':
        try:
            import _winapi
            _winapi.CreateJunction(str(root / 'sub'), str(root / 'junction'))
            notes.append('junction')
        except (OSError, ImportError, AttributeError):
            pass
    return notes


@pytest.mark.parametrize('extra', [[], ['*.txt'], ['sub/*']])
def test_p5_local_relative_files_equals_the_glob_walk(tmp_path, extra):
    root = tmp_path / 'tree'
    root.mkdir()
    _build_tree(root)
    ignore = [*hub.RepoFS._PUSH_IGNORE, *extra]
    assert hub.local_relative_files(root, ignore) == _reference_local_relative_files(root, ignore)


def test_p5_walk_prunes_git_and_hf_cache(tmp_path, monkeypatch):
    root = tmp_path / 'tree'
    _touch(root / 'keep.txt')
    for i in range(50):
        _touch(root / '.git' / 'objects' / f'o{i}')
        _touch(root / 'sub' / '.git' / f'o{i}')
        _touch(root / '.cache' / 'huggingface' / f'm{i}')
    visited: list[str] = []
    real_walk = os.walk

    def spy(top, *a, **k):
        for r, d, f in real_walk(top, *a, **k):
            visited.append(r)
            yield r, d, f

    monkeypatch.setattr(hub.os, 'walk', spy)
    assert hub.local_relative_files(root, []) == {'keep.txt'}
    assert visited, 'the folder is walked with os.walk'
    assert not any('.git' in Path(v).parts or 'huggingface' in Path(v).parts for v in visited), visited


# ---------------------------------------------------------------------------------------------- B19: link without https

@pytest.mark.parametrize('text, expected', [
    ('huggingface.co/user/model', (None, 'user/model', '', None)),
    ('HuggingFace.CO/user/model', (None, 'user/model', '', None)),
    ('www.huggingface.co/user/model', (None, 'user/model', '', None)),
    ('hf.co/user/model', (None, 'user/model', '', None)),
    ('huggingface.co/datasets/u/d/tree/dev/x', ('dataset', 'u/d', 'x', 'dev')),
    ('hf.co/spaces/u/s', ('space', 'u/s', '', None)),
    ('user/model', (None, 'user/model', '', None)),
])
def test_b19_link_without_https(text, expected):
    kind, repo_id, path, rev = hub._parse(text)
    # a bare huggingface.co/<user>/<name> is a model, like the same link with https
    want_kind = 'model' if expected[0] is None and text != 'user/model' else expected[0]
    assert (kind, repo_id, path, rev) == (want_kind, *expected[1:])
    if text != 'user/model':
        assert hub._parse('https://' + text) == hub._parse(text)


# ---------------------------------------------------------------------------------------------- B20: error text

def test_b20_keeps_the_line_naming_the_first_failed_file():
    msg = hub.friendly_error(RuntimeError('Stopped after 2/5 files.\nFirst: a.bin: No space left'))
    assert msg == 'Stopped after 2/5 files. First: a.bin: No space left'


def test_b20_caps_lines_and_length():
    msg = hub.friendly_error(RuntimeError('one\n\ntwo\nthree\nfour'))
    assert msg == 'one two three'
    long = hub.friendly_error(RuntimeError('x' * 300 + '\n' + 'y' * 300))
    assert len(long) <= 403 and long.endswith('...')
    assert hub.friendly_error(RuntimeError('plain')) == 'plain'


# ---------------------------------------------------------------------------------------------- B22: bucket copy

def test_b22_bucket_to_bucket_copy_refuses_missing_hashes(monkeypatch):
    calls: list = []
    monkeypatch.setattr(hub, 'api', lambda: types.SimpleNamespace(
        batch_bucket_files=lambda *a, **k: calls.append((a, k))))
    fs = hub.BucketFS('bucket', 'u/src')
    entries = [hub.Entry('a.bin', False, size=1, xet_hash='h1'), hub.Entry('b.bin', False, size=1, xet_hash=None)]
    with pytest.raises(ValueError, match=r'Missing content hash for 1 file\(s\); refresh and try again\.'):
        fs.copy_to(entries, 'bucket', 'u/dst', '')
    assert not calls


# ---------------------------------------------------------------------------------------------- B24: duplicate

class _Url(str):
    files_copy_pending = True


def test_b24_duplicate_returns_the_pending_flag(monkeypatch):
    monkeypatch.setattr(hub, 'api', lambda: types.SimpleNamespace(duplicate_repo=lambda *a, **k: _Url('https://x/u/n')))
    assert hub.duplicate_repo('model', 'u/m', 'u/n', True) == ('https://x/u/n', True)
    monkeypatch.setattr(hub, 'api', lambda: types.SimpleNamespace(duplicate_repo=lambda *a, **k: 'https://x/u/n'))
    assert hub.duplicate_repo('model', 'u/m', 'u/n', True) == ('https://x/u/n', False)


# ---------------------------------------------------------------------------------------------- P1: one gate per page

def test_p1_two_listings_share_one_gate_of_four():
    import asyncio

    from rulz_hf_manager.ui import browser
    state = {'now': 0, 'peak': 0}

    async def fetch(batch):
        state['now'] += 1
        state['peak'] = max(state['peak'], state['now'])
        await asyncio.sleep(0.02)
        state['now'] -= 1
        return {b: 1 for b in batch}

    async def main():
        gate = asyncio.Semaphore(4)
        applied: list = []
        first = asyncio.create_task(browser.run_date_batches(
            [[f'a{i}'] for i in range(8)], gate, lambda: True, fetch, applied.append))
        await asyncio.sleep(0.005)  # the second listing starts while the first one's batches are in flight
        current = {'ok': True}
        second = asyncio.create_task(browser.run_date_batches(
            [[f'b{i}'] for i in range(8)], gate, lambda: current['ok'], fetch, applied.append))
        out = await asyncio.gather(first, second)
        return out, applied


    out, applied = asyncio.run(main())
    assert state['peak'] == 4
    assert len(applied) == 16 and not out[0]['failed'] and not out[1]['skipped']


def test_p1_old_listing_waiting_for_the_gate_is_skipped():
    import asyncio
    from rulz_hf_manager.ui import browser
    calls: list = []

    async def fetch(batch):
        calls.append(batch)
        await asyncio.sleep(0.01)
        return {}

    async def main():
        gate = asyncio.Semaphore(1)
        stale = {'ok': True}
        task = asyncio.create_task(browser.run_date_batches([['x'], ['y'], ['z']], gate, lambda: stale['ok'], fetch,
                                                            lambda d: None))
        await asyncio.sleep(0.005)
        stale['ok'] = False  # the user opened another folder
        return await task

    out = asyncio.run(main())
    assert out['skipped'] and len(calls) == 1
