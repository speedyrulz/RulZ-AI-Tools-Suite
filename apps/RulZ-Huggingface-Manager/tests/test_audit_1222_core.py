"""Regression tests for the 2026-12-22 audit: hub, vast, the instance helper, settings, start and tray."""

from __future__ import annotations

import json
import os
import socket
import sys
import types
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from huggingface_hub import errors as hf_errors

from rulz_hf_manager import config, hub, main, platform_utils, remote_agent, vast
from rulz_hf_manager.ui import browser, common

NS = types.SimpleNamespace
WEB = 'https://huggingface.co/'


def bucket_file(path, xet='h', size=1):
    return NS(type='file', path=path, xet_hash=xet, size=size, mtime=None, uploaded_at=None)


# ---------------------------------------------------------------- links

@pytest.mark.parametrize('text, expected', [
    (WEB + 'u/m/blob/main/my%20lora%231.safetensors', ('model', 'u/m', 'my lora#1.safetensors', None, 'blob')),
    ('huggingface.co/u/m/tree/dev/my%20folder', ('model', 'u/m', 'my folder', 'dev', 'tree')),
    (WEB + 'u/m/raw/dev/config.json', ('model', 'u/m', 'config.json', 'dev', 'raw')),
    (WEB + 'u/m/blame/main/a/b.py', ('model', 'u/m', 'a/b.py', None, 'blame')),
    (WEB + 'u/m/tree/refs/pr/3/sub', ('model', 'u/m', 'sub', 'refs/pr/3', 'tree')),
    (WEB + 'u/m/tree/refs%2Fpr%2F3/sub', ('model', 'u/m', 'sub', 'refs/pr/3', 'tree')),
    (WEB + 'datasets/u/d/resolve/refs/convert/parquet/x/0.parquet',
     ('dataset', 'u/d', 'x/0.parquet', 'refs/convert/parquet', 'resolve')),
    ('u/m@dev', (None, 'u/m', '', 'dev', '')),
    ('u/m@refs/pr/3', (None, 'u/m', '', 'refs/pr/3', '')),
    (WEB + 'buckets/u/b/tree/runs/my%20run', ('bucket', 'u/b', 'runs/my run', None, 'tree')),
    (WEB + 'buckets/u/b/tree', ('bucket', 'u/b', '', None, 'tree')),
    (WEB + 'buckets/u/b/resolve/a.bin', ('bucket', 'u/b', 'a.bin', None, 'resolve')),
    (WEB + 'tree/blob/tree/main/src/blob/v1', ('model', 'tree/blob', 'src/blob/v1', None, 'tree')),
    ('u/m/blob/main/a%20b', (None, 'u/m', 'a%20b', None, 'blob')),  # typed, not a browser's link: as it is
])
def test_links(text, expected):
    assert hub._parse_link(text) == expected


def test_a_pasted_link_sends_the_right_thing(monkeypatch):
    files = {'ckpt/a.bin'}
    monkeypatch.setattr(hub, 'api', lambda: NS(get_bucket_paths_info=lambda b, paths:
                                               iter([bucket_file(p) for p in paths if p in files])))
    s = vast.source_from_text(WEB + 'buckets/u/b/tree/ckpt')
    assert (s.paths, s.dirs) == (['ckpt'], ['ckpt'])
    s = vast.source_from_text(WEB + 'buckets/u/b/tree/ckpt/a.bin')
    assert (s.paths, s.dirs) == (['ckpt/a.bin'], [])
    s = vast.source_from_text(WEB + 'u/r/blob/main/tree/f.bin')  # a file in a folder named "tree"
    assert (s.paths, s.dirs) == (['tree/f.bin'], [])


@pytest.mark.parametrize('text, folder', [
    (WEB + 'u/r/tree/main/src/blob/v1', 'src/blob/v1'),
    (WEB + 'u/r/raw/main/src/a.py', 'src'),
    (WEB + 'buckets/u/b/tree/runs/a.bin', 'runs'),
    (WEB + 'buckets/u/b/tree/runs/x', 'runs/x'),
])
def test_open_goes_to_the_folder_of_a_link(monkeypatch, text, folder):
    import asyncio
    went, errors = [], []
    monkeypatch.setattr(hub, 'api', lambda: NS(get_bucket_paths_info=lambda b, paths:
                                               [bucket_file(p) for p in paths if p.endswith('.bin')]))
    monkeypatch.setattr(common, 'ui', NS(navigate=NS(to=went.append)))
    monkeypatch.setattr(common, 'notify_error', errors.append)

    async def direct(fn, *a):
        return fn(*a)
    monkeypatch.setattr(common, 'run', NS(io_bound=direct))
    monkeypatch.setattr(common, 'browse_url', lambda kind, repo_id, path, rev: path)
    asyncio.run(common.open_location(text))
    assert (went, errors) == ([folder], [])


# ---------------------------------------------------------------- errors, download, zip

def test_an_outage_is_not_reported_as_a_missing_file():
    gone = hf_errors.LocalEntryNotFoundError('cannot find the file on the Hub nor in the cache')
    gone.__cause__ = ConnectionError('refused')
    assert 'Could not reach' in hub.friendly_error(gone)
    gone.__cause__ = hub.httpx2.ReadTimeout('timed out')
    assert 'did not answer in time' in hub.friendly_error(gone)


def test_an_emptied_bucket_folder_is_not_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, 'api', lambda: NS(list_bucket_tree=lambda *a, **k: [],
                                               download_bucket_files=lambda *a, **k: None))
    with pytest.raises(ValueError, match='Nothing to download'):
        hub.BucketFS('bucket', 'u/b').download([hub.Entry('runs', True)], tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_the_browser_zip_keeps_the_users_cache_folder(monkeypatch):
    def download(self, entries, local_dir, job=None):
        for rel in ('.cache/whisper/base.pt', '.cache/huggingface/x.lock', 'a.txt'):
            p = local_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('x')
    monkeypatch.setattr(hub.RepoFS, 'download', download)
    path, _ = hub.RepoFS('model', 'u/m').download_to_temp([hub.Entry('.cache', True), hub.Entry('a.txt', False)])
    try:
        with zipfile.ZipFile(path) as z:
            assert sorted(z.namelist()) == ['.cache/whisper/base.pt', 'a.txt']
    finally:
        hub.cleanup_temp(path)


# ---------------------------------------------------------------- buckets: moves and copies

class Bucket:
    """A bucket in memory: path -> content hash."""

    def __init__(self, files):
        self.files, self.after_copy, self.copied = dict(files), None, []

    def get_bucket_paths_info(self, bucket_id, paths):
        return iter([bucket_file(p, self.files[p]) for p in paths if p in self.files])

    def batch_bucket_files(self, bucket_id, copy=(), delete=(), add=()):
        self.copied += copy
        for _, _, xet, dest in copy:
            self.files[dest] = xet
        for p in delete:
            del self.files[p]
        if copy and self.after_copy:
            self.after_copy()


def test_a_bucket_move_takes_the_content_the_file_has_now(monkeypatch):
    b = Bucket({'last.bin': 'new'})
    monkeypatch.setattr(hub, 'api', lambda: b)
    fs = hub.BucketFS('bucket', 'u/b')
    seen = hub.Entry('last.bin', False, size=1, xet_hash='old')  # the page listed it before a run wrote it again
    fs.move([(seen, 'v1.bin')])
    assert b.files == {'v1.bin': 'new'}
    with pytest.raises(ValueError, match='no longer in the bucket'):
        fs.move([(seen, 'v2.bin')])
    fs.copy_to([hub.Entry('v1.bin', False, xet_hash='old')], 'bucket', 'u/other', 'd')
    assert b.copied[-1] == ('bucket', 'u/b', 'new', 'd/v1.bin')


def test_a_file_written_during_a_bucket_move_is_kept(monkeypatch):
    b = Bucket({'a': '1', 'b': '2'})
    b.after_copy = lambda: b.files.update(a='newer')
    monkeypatch.setattr(hub, 'api', lambda: b)
    plan = [(hub.Entry(n, False, xet_hash=h), 'd/' + n) for n, h in (('a', '1'), ('b', '2'))]
    with pytest.raises(RuntimeError, match='1 file.s. changed'):
        hub.BucketFS('bucket', 'u/b').move(plan)
    assert b.files == {'a': 'newer', 'd/a': '1', 'd/b': '2'}


def test_repo_to_bucket_leaves_gitattributes_and_never_writes_over_a_file(monkeypatch):
    calls = []

    def copy_files(src, dst):
        calls.append(src)
        if 'onlygit' in src or 'gone' in src:
            raise hf_errors.EntryNotFoundError('No files found')

    def tree(repo, path_in_repo=None, **k):
        if path_in_repo == 'gone':
            raise hf_errors.EntryNotFoundError('no such folder')
        return [NS(path=f'{path_in_repo}/.gitattributes', size=1, lfs=None, xet_hash=None, blob_id='b')]
    monkeypatch.setattr(hub, 'api', lambda: NS(
        copy_files=copy_files, list_repo_tree=tree,
        get_bucket_paths_info=lambda b, paths: [bucket_file(p) for p in paths if p == 'backup']))
    fs = hub.RepoFS('model', 'u/m')
    git, a = hub.Entry('.gitattributes', False), hub.Entry('a.bin', False)
    fs.copy_to([git, hub.Entry('onlygit', True), a], 'bucket', 'u/b', 'dest')
    assert calls == ['hf://u/m/onlygit/', 'hf://u/m/a.bin']
    with pytest.raises(ValueError, match='gitattributes'):
        fs.copy_to([git], 'bucket', 'u/b', 'dest')
    with pytest.raises(hf_errors.EntryNotFoundError):
        fs.copy_to([hub.Entry('gone', True)], 'bucket', 'u/b', 'dest')
    calls.clear()
    with pytest.raises(ValueError, match='is a file'):
        fs.copy_to([a], 'bucket', 'u/b', 'backup')
    assert not calls


# ---------------------------------------------------------------- a folder that cannot be read

def test_an_unreadable_folder_stops_an_upload(monkeypatch, tmp_path):
    for d in ('ok', 'locked', 'lost+found'):
        (tmp_path / d).mkdir()
        (tmp_path / d / 'f.bin').write_text('x')
    real, locked = os.scandir, {'lost+found'}

    def scandir(path='.'):
        if os.path.basename(os.fspath(path)) in locked:
            raise PermissionError(13, 'Permission denied', os.fspath(path))
        return real(path)
    monkeypatch.setattr(os, 'scandir', scandir)
    assert len(hub.local_items_to_uploads([tmp_path], '')) == 2  # a drive's own locked folder is no obstacle
    locked.add('locked')
    with pytest.raises(RuntimeError, match='Cannot read the folder .*locked'):
        hub.local_items_to_uploads([tmp_path], '')
    hub._unreadable_folder(FileNotFoundError(2, 'gone', str(tmp_path / 'ckpt-1')))  # deleted while the walk ran
    touched = []
    monkeypatch.setattr(hub, 'api', lambda: NS(upload_folder=lambda **k: touched.append(k)))
    monkeypatch.setattr(hub.RepoFS, 'list_files', lambda self, folder='': [hub.Entry('locked/f.bin', False)])
    monkeypatch.setattr(hub.RepoFS, '_commit', lambda *a, **k: touched.append(a))
    for mirror in (True, False):
        with pytest.raises(RuntimeError, match='Nothing was uploaded'):
            hub.RepoFS('model', 'u/m').upload_folder(tmp_path, '', 'm', mirror=mirror)
    assert not touched


# ---------------------------------------------------------------- settings, start, tray

def test_settings_in_other_encodings(monkeypatch, tmp_path):
    path = tmp_path / 'settings.json'
    monkeypatch.setattr(config, 'settings_path', lambda: path)
    text = json.dumps({'download_dir': 'C:/Mod\xe8les'}, ensure_ascii=False)
    path.write_bytes(text.encode('utf-16'))  # PowerShell
    assert config._load().download_dir == 'C:/Mod\xe8les'
    path.write_bytes(text.encode('latin-1'))
    assert config._load() == config.Settings()
    assert [p.name.split('.')[2][:6] for p in tmp_path.iterdir()] == ['broken']


def test_a_port_out_of_range_is_a_clear_message(monkeypatch, capsys):
    monkeypatch.setattr(config, 'get', lambda: config.Settings())
    with pytest.raises(SystemExit):
        main.main(['--port', '70000'])
    assert '--port is 70000' in capsys.readouterr().err
    monkeypatch.setattr(config, 'get', lambda: config.Settings(port=70000))
    with pytest.raises(SystemExit):
        main.main([])
    assert 'settings.json is 70000' in capsys.readouterr().err


def test_no_ipv6_is_not_a_crash(monkeypatch):
    def refuse(*a):
        raise OSError(97, 'Address family not supported by protocol')
    monkeypatch.setattr(main.socket, 'socket', refuse)
    assert main._port_free('::1', 8765) is False


def test_an_ipv6_address_has_free_ports():
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(('::1', 0))
            port = s.getsockname()[1]
    except OSError:
        pytest.skip('no IPv6 here')
    assert main._port_free('::1', port)


def test_a_proxy_is_never_asked_about_this_computer(monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import rulz_tray
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            body = json.dumps({'app': main.APP_NAME, 'busy': False}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    server = HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_port
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            free = s.getsockname()[1]
        monkeypatch.setenv('HTTP_PROXY', f'http://127.0.0.1:{port}')
        monkeypatch.setenv('http_proxy', f'http://127.0.0.1:{port}')
        for name in ('NO_PROXY', 'no_proxy'):
            monkeypatch.delenv(name, raising=False)
        assert not rulz_tray.http_answers(f'http://127.0.0.1:{free}/')
        assert not rulz_tray.is_our_app(free) and not main._already_running(free)
        assert not asked
        assert rulz_tray.http_answers(f'http://127.0.0.1:{port}/') and rulz_tray.is_our_app(port)
        assert main._already_running(port) and main._already_running(port, '::1')
        opened = []
        monkeypatch.setattr(main, 'open_url', opened.append)
        monkeypatch.setattr(main, 'background_mode', lambda: False)
        monkeypatch.setattr(main, '_port_free', lambda host, p: True)  # ::1 is free beside a copy on 127.0.0.1
        monkeypatch.setattr(config, 'get', lambda: config.Settings())
        main.main(['--host', '::1', '--port', str(port)])
        assert opened == [f'http://localhost:{port}']
    finally:
        server.shutdown()


def test_a_gone_drive_does_not_stop_the_file_picker(monkeypatch):
    real = os.stat

    def stat(path, *a, **k):
        if str(path) == str(Path('/mnt/e')):
            raise OSError(19, 'No such device')
        return real(path, *a, **k)
    monkeypatch.setattr(os, 'stat', stat)
    monkeypatch.setattr(platform_utils, 'IS_WINDOWS', False)
    monkeypatch.setattr(platform_utils, 'is_wsl', lambda: True)
    monkeypatch.setattr(platform_utils, 'windows_home_in_wsl', lambda: None)
    monkeypatch.setattr(platform_utils.Path, 'iterdir', lambda self: iter([Path('/mnt/e')]))
    monkeypatch.setattr(platform_utils.Path, 'exists', lambda self: True)
    monkeypatch.setattr(platform_utils.Path, 'is_dir', lambda self: bool(os.stat(self)))
    assert not any('E:' in label for label, _, _ in platform_utils.quick_locations())


def test_an_age_is_never_negative():
    assert common.fmt_ago(datetime.now(timezone.utc) + timedelta(minutes=5)) == '0 s ago'


def test_json_with_half_an_emoji_is_shown_as_written():
    text = r'{"a":"\ud83d"}'
    assert browser._pretty_json(text) == text
    assert browser._pretty_json('{"a":1}') == '{\n  "a": 1\n}'


# ---------------------------------------------------------------- vast

def test_known_hosts_in_a_folder_with_a_space(monkeypatch, tmp_path):
    """ssh reads the option as a list of files split at spaces, so the path is quoted inside it."""
    monkeypatch.setenv('RULZ_HF_CONFIG_DIR', str(tmp_path / 'John Doe'))
    monkeypatch.setattr(vast, 'ssh_exe', lambda: 'ssh')
    conn = vast.Conn(host='1.1.1.1', port=40001, user='root', route='direct')
    option = next(x for x in vast.ssh_command(conn) if x.startswith('UserKnownHostsFile='))
    assert option == f'UserKnownHostsFile="{vast.known_hosts_file(conn).as_posix()}"'
    monkeypatch.setenv('RULZ_HF_CONFIG_DIR', str(tmp_path / 'plain'))
    assert not any('"' in x for x in vast.ssh_command(conn))


def test_lines_that_end_in_crlf_keep_their_text():
    assert vast.split_output('a\r\r\nb\r\n') == ([('line', 'a'), ('line', 'b')], '')
    pieces, rest = vast.split_output('a\r\r')  # cut inside the line end
    assert (pieces, rest) == ([], 'a\r\r')
    assert vast.split_output(rest + '\n') == ([('line', 'a')], '')
    assert vast.split_output('10%\r20%\r') == ([('cr', '10%')], '20%\r')


def test_two_repos_with_the_same_file_name_can_go_to_the_cache():
    sources = [vast.Source('model', 'u/a'), vast.Source('model', 'u/b')]
    listed = {i: [('config.json', 1, 'config.json', {})] for i in range(2)}
    assert vast.build_plan(sources, 'keep', [], [], listed=listed).collisions() == ['config.json']
    assert vast.build_plan(sources, 'cache', [], [], listed=listed).collisions() == []


def test_key_files_of_every_encoding(monkeypatch, tmp_path):
    bad, good = tmp_path / 'bad', tmp_path / 'good'
    monkeypatch.setattr(vast, '_key_files', lambda: [bad, good])
    bad.write_bytes(b'\xff\xfe\x00')  # broken UTF-16: the next file is asked
    for encoding in ('utf-16', 'utf-8-sig', 'utf-8'):
        good.write_bytes('KEY\n'.encode(encoding))
        assert vast.api_key() == 'KEY' and str(good) in vast.key_source()
    good.unlink()
    assert vast.api_key() is None and vast.key_source() == ''


# ---------------------------------------------------------------- the helper on the instance

def test_ls_with_names_that_are_not_utf8(tmp_path):
    if sys.platform != 'linux':
        pytest.skip('Linux file names')
    os.mkdir(os.fsencode(tmp_path) + b'/dir\xe9')
    open(os.fsencode(tmp_path) + b'/caf\xe9.txt', 'w').close()
    (tmp_path / 'ok').mkdir()
    r = remote_agent.cmd_ls({'path': str(tmp_path)})
    json.dumps(r, ensure_ascii=False).encode('utf-8')
    assert [d['name'] for d in r['dirs']] == ['ok'] and [f['name'] for f in r['files']] == ['caf\ufffd.txt']
    assert r['unreadable'] == 1


def test_a_transfer_that_died_says_why(monkeypatch, tmp_path):
    monkeypatch.setattr(remote_agent, 'runner_alive', lambda pid, folder: False)  # on Windows it always says True
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    (tmp_path / 'j').mkdir()
    (tmp_path / 'j' / 'job.json').write_text('{"id": "j"}')
    (tmp_path / 'j' / 'status.json').write_text('{"id": "j", "state": "running", "error": "", "pid": 999999999}')
    st = remote_agent.job_status('j')
    assert st['state'] == 'stopped' and 'ended unexpectedly' in st['error']


@pytest.mark.parametrize('mode', ['keep', 'cache'])
def test_leftovers_of_a_cancelled_run_are_not_progress(tmp_path, mode):
    folder, dest = tmp_path / 'j', tmp_path / 'dest'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({'id': 'j', 'dest': str(dest), 'mode': mode, 'items': [
        {'kind': 'model', 'repo': 'u/r', 'path': 'm.bin', 'size': 100}]}))
    r = remote_agent.Runner(str(folder))
    parts = Path(r.partial_dirs()[0]) / ('.cache/huggingface/download' if mode == 'keep' else '')
    parts.mkdir(parents=True)
    dead, old = parts / 'etag.0a1b2c3d.incomplete', parts / 'etag.incomplete'
    dead.write_bytes(b'x' * 60)
    old.write_bytes(b'x' * 5)  # an older huggingface_hub goes on with this one
    r.set_leftovers_aside()
    assert old.exists() and dead.exists() == (mode == 'cache')  # the cache is shared: nothing is deleted there
    assert r.partial_bytes() == (5 if mode == 'keep' else 0)
    if sys.platform == 'linux':
        mine = parts / 'other.11111111.incomplete'
        with open(mine, 'wb') as f:
            f.write(b'x' * 7)
            f.flush()
            assert r.partial_bytes() == (12 if mode == 'keep' else 7)
            r.drop_open_parts()  # on Cancel
        assert not mine.exists() and dead.exists() == (mode == 'cache')
