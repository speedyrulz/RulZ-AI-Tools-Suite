"""Regression tests for the 2026-12-23 audit: stability, security and the start of the app. No network, no instance."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from nicegui import ui

from rulz_hf_manager import config, hub, main as app_main, remote_agent, vast
from rulz_hf_manager.ui import browser, settings_page, vast_page
from test_audit_1213_ui import (  # noqa: F401  (fixtures are used by name)
    SEND_CONN, Browse, Page, fresh_settings, fresh_warnings, press_in_slot, vast_harness)
from test_audit_1222_ui import file, folder, jobs, notes, open_send  # noqa: F401

B = vast.Instance(id=222, label='B', status='running', gpu='RTX')
B_CONN = vast.Conn(host='2.2.2.2', port=40002, route='direct', instance_id=222, label='B 222')


# ---------------------------------------------------------------- buckets: sync, copy, zip

def planned(*ops):
    return SimpleNamespace(operations=[SimpleNamespace(action=a, path=p) for a, p in ops])


def bucket(monkeypatch, plan=None):
    fs, calls = hub.BucketFS('bucket', 'u/b'), []
    fake = SimpleNamespace(sync_bucket=lambda *a, **k: calls.append((a, k)) or plan, calls=calls)
    monkeypatch.setattr(hub, 'api', lambda: fake)
    return fs, calls


def test_sync_up_stops_at_a_folder_it_cannot_read(monkeypatch, tmp_path):
    # huggingface_hub leaves such a folder out silently; with delete its files in the bucket were then deleted.
    (tmp_path / 'locked').mkdir()
    (tmp_path / 'a.txt').write_text('a')
    fs, calls = bucket(monkeypatch)
    real = os.scandir

    def scandir(path='.'):
        if os.path.basename(os.fspath(path)) == 'locked':
            raise PermissionError(errno.EACCES, 'Permission denied', os.fspath(path))
        return real(path)
    monkeypatch.setattr(os, 'scandir', scandir)
    with pytest.raises(RuntimeError, match='Cannot read the folder .*locked'):
        fs.sync(str(tmp_path), '', 'up', True, None, None)
    assert not calls
    monkeypatch.setattr(os, 'scandir', real)
    fs.sync(str(tmp_path), '', 'up', True, None, None)
    assert len(calls) == 1


@pytest.mark.parametrize('include, exclude, stops', [
    (None, ['locked/*'], False), (None, ['locked/'], False), (None, ['lock*'], False), (['data/*'], None, False),
    (None, ['locked'], True), (None, ['locked/*.log'], True), (['*.bin'], None, True), (['locked/*'], None, True),
])
def test_an_unreadable_folder_that_is_left_out_does_not_stop_the_sync(monkeypatch, tmp_path, include, exclude, stops):
    (tmp_path / 'locked').mkdir()
    fs, calls = bucket(monkeypatch)
    real = os.scandir

    def scandir(path='.'):
        if os.path.basename(os.fspath(path)) == 'locked':
            raise PermissionError(errno.EACCES, 'Permission denied', os.fspath(path))
        return real(path)
    monkeypatch.setattr(os, 'scandir', scandir)
    if stops:
        with pytest.raises(RuntimeError, match='Cannot read the folder'):
            fs.sync(str(tmp_path), '', 'up', True, include, exclude)
    else:
        fs.sync(str(tmp_path), '', 'up', True, include, exclude)
    assert len(calls) == (0 if stops else 1)


@pytest.mark.parametrize('windows', [True, False])
def test_sync_down_refuses_names_windows_cannot_store(monkeypatch, tmp_path, windows):
    monkeypatch.setattr(hub, '_on_windows', lambda: windows)
    plan = planned(('download', 'ok.bin'), ('download', 'model:v1.bin'), ('skip', 'run.'), ('delete', 'old.'))
    fs, _ = bucket(monkeypatch, plan)
    if windows:
        with pytest.raises(ValueError, match=r'1 of 2 files .*model:v1\.bin'):
            fs.sync(str(tmp_path), '', 'down', False, None, None)
    else:
        assert fs.sync(str(tmp_path), '', 'down', False, None, None) is plan


@pytest.mark.parametrize('dest', ['bucket', 'model'])
def test_copy_to_of_nothing_is_an_error(monkeypatch, dest):
    fs, _ = bucket(monkeypatch)
    monkeypatch.setattr(type(fs), 'list_files', lambda self, path: [])
    with pytest.raises(ValueError, match='Nothing to copy'):
        fs.copy_to([folder('gone')], dest, 'u/other', '')


@pytest.mark.parametrize('kind, kept', [('bucket', True), ('model', False)])
def test_the_zip_keeps_a_buckets_own_cache_folder(monkeypatch, kind, kept):
    fs = hub.open_fs(kind, 'u/r')

    def download(entries, local_dir, job=None):
        for rel in ('a.txt', '.cache/huggingface/b.txt'):
            (local_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (local_dir / rel).write_text('x')
    fs.download = download
    path, _ = fs.download_to_temp([folder('a'), folder('b')])
    try:
        with zipfile.ZipFile(path) as z:
            assert ('.cache/huggingface/b.txt' in z.namelist()) is kept and 'a.txt' in z.namelist()
    finally:
        hub.cleanup_temp(path)


# ---------------------------------------------------------------- "Copy to..." asks before it overwrites

class Dest:
    def __init__(self, there=(), error=None):
        self.there, self.error, self.asked = set(there), error, []

    def existing(self, paths):
        self.asked.append(list(paths))
        if self.error:
            raise self.error
        return self.there & set(paths)


def test_copy_to_conflicts(monkeypatch):
    dest = Dest({'in/cfg/x.json'})
    monkeypatch.setattr(hub, 'open_fs', lambda *a: dest)
    entries = [file('m/cfg/x.json'), file('m/cfg/.gitattributes'), folder('m/cfg/new')]
    entries[2].raw = None  # a "New folder": not on the Hub, so there is nothing to ask about
    fs = SimpleNamespace(kind='model', expand=lambda es: [e for e in es if not e.is_dir])
    assert hub.copy_to_conflicts(fs, entries, 'bucket', 'u/b', '/in/cfg/') == ['in/cfg/x.json']
    assert dest.asked == [['in/cfg/x.json']]  # .gitattributes never goes to a bucket
    hub.copy_to_conflicts(fs, entries, 'model', 'u/m', '')
    assert dest.asked[1] == ['x.json', '.gitattributes']
    dest.error = hub.hf_errors.BucketNotFoundError('no', response=httpx2.Response(404, request=httpx2.Request('GET', 'http://x')))
    assert hub.copy_to_conflicts(fs, entries, 'bucket', 'u/b', '') == []  # the copy says it itself
    dest.error = RuntimeError('down')
    with pytest.raises(RuntimeError):
        hub.copy_to_conflicts(fs, entries, 'bucket', 'u/b', '')


@pytest.mark.parametrize('case', ['clash', 'refuse', 'free', 'unknown'])
def test_copy_to_warns_before_it_overwrites(monkeypatch, jobs, case):
    page = Browse(monkeypatch, [file('config.json')])

    def conflicts(*a):
        if case == 'unknown':
            raise RuntimeError('down')
        return ['config.json'] if case != 'free' else []
    monkeypatch.setattr(hub, 'copy_to_conflicts', conflicts)

    async def main():
        await page.open_browser()
        await page.send(page.table, 'selection', {'added': True, 'keys': ['config.json']})
        copying = asyncio.ensure_future(press_in_slot(page.button('Copy to...')))
        await asyncio.sleep(0.15)
        page.find(ui.input, lambda e: 'Destination id' in str(e.props.get('label')))[0].value = 'u/other'
        await page.close(page.dialogs()[-1], True)
        await asyncio.sleep(0.15)
        if case != 'free':
            assert not jobs
            texts = ' '.join(e.text for e in page.dialogs()[-1].descendants() if isinstance(e, ui.label))
            assert 'overwritten' in texts and 'A bucket keeps no earlier version.' in texts
            await page.close(page.dialogs()[-1], case != 'refuse')
        await copying
        assert len(jobs) == (0 if case == 'refuse' else 1)
    asyncio.run(main())


# ---------------------------------------------------------------- settings

def test_wrong_items_in_the_settings_lists_are_dropped(monkeypatch, tmp_path):
    good = {'kind': 'model', 'id': 'u/m', 'later': 1}
    config.settings_path().write_text(json.dumps({
        'favorites': ['u/m', None, {'kind': 'model'}, {'kind': 'model', 'id': 5}, good], 'recent': [None, good],
        'vast_recent_dests': [1, '', '/workspace'], 'port': 9000}), encoding='utf-8')
    s = config._load()
    assert s.favorites == [good] and s.recent == [good] and s.vast_recent_dests == ['/workspace'] and s.port == 9000
    assert s.is_favorite('model', 'u/m')


def cannot_write(monkeypatch):
    def fail():
        raise PermissionError(errno.EACCES, 'Permission denied')
    monkeypatch.setattr(config, 'save', fail)


@pytest.mark.parametrize('button, typed, kept', [('Save & test', 'hf_new', 'hf_old'), ('Remove saved token', '', 'hf_old')])
def test_a_token_that_cannot_be_saved_says_so(monkeypatch, notes, button, typed, kept):
    page = Page(monkeypatch, '/t-nosave')
    config.get().token = 'hf_old'

    async def yes(*args, **kw):  # removing the token asks first
        return True
    monkeypatch.setattr(settings_page, 'confirm', yes)

    async def main():
        await page.open(settings_page.settings_page)
        cannot_write(monkeypatch)
        box = page.find(ui.input, lambda e: e.props.get('label') == 'Token')[0]
        box.value = typed
        await page.press(page.button(button))
        assert config.get().token == kept and box.value == typed
        assert any('Could not save the settings' in n for n in notes) and 'Token saved' not in notes
    asyncio.run(main())


@pytest.mark.parametrize('typed, saved', [('models', None), ('.', None), ('D:', None), ('""', ''), ('', ''), ('FULL', 'FULL')])
def test_the_download_folder_must_be_a_full_path(monkeypatch, tmp_path, notes, typed, saved):
    full, before = str(tmp_path / 'not made yet'), str(tmp_path)
    page = Page(monkeypatch, '/t-dl')
    config.get().download_dir = before

    async def main():
        await page.open(settings_page.settings_page)
        box = page.find(ui.input, lambda e: e.props.get('label') == 'Download folder')[0]
        box.value = full if typed == 'FULL' else typed
        await page.send(box, 'blur')
        want = before if saved is None else full if saved == 'FULL' else saved
        assert config.get().download_dir == want and box.value == want
        assert any('full path' in n for n in notes) is (saved is None)
    asyncio.run(main())


def test_an_address_from_the_settings_file_is_shown_and_kept(monkeypatch, notes):
    page = Page(monkeypatch, '/t-host')
    config.get().host = '192.168.1.5'

    async def main():
        await page.open(settings_page.settings_page)
        select = page.find(ui.select, lambda e: e.props.get('label') == 'Listen on')[0]
        assert select.value == '192.168.1.5'  # it said "This computer only", and Save made that true
        page.find(ui.number, lambda e: e.props.get('label') == 'Port')[0].value = 9001
        await page.press(page.find(ui.button, lambda b: b.text == 'Save' and b.props.get('icon') == 'save')[-1])
        assert config.get().port == 9001 and config.get().host == '192.168.1.5'
    asyncio.run(main())


# ---------------------------------------------------------------- messages

@pytest.mark.parametrize('error, text', [
    (httpx2.ConnectError('[Errno -2] Name or service not known'), 'Could not reach the Hugging Face Hub'),
    (httpx2.ConnectError('[SSL: CERTIFICATE_VERIFY_FAILED] self-signed'), 'CERTIFICATE_VERIFY_FAILED'),  # not hidden
    (httpx2.ReadError(''), 'Network problem: ReadError'),
    (httpx2.RemoteProtocolError('peer closed'), 'Network problem: peer closed'),
    (httpx2.ConnectTimeout('timed out'), 'did not answer in time'),
    (ConnectionResetError('reset'), 'Network problem: reset'),
])
def test_a_lost_connection_has_a_plain_message(error, text):
    assert text in hub.friendly_error(error)


@pytest.mark.parametrize('key', ['SECRET123\nSECOND', '\u201cSECRET123\u201d', 'SECRET123\u200b'])
def test_a_malformed_vast_key_is_named_but_never_shown(monkeypatch, key):
    monkeypatch.setenv('VAST_API_KEY', key)
    monkeypatch.setattr(vast.urllib.request, 'urlopen', lambda *a, **k: pytest.fail('the key was sent'))
    with pytest.raises(vast.VastError) as e:
        vast.list_instances()
    assert 'VAST_API_KEY' in str(e.value) and 'SECRET123' not in str(e.value) and e.value.__cause__ is None


# ---------------------------------------------------------------- vast.ai: the transfer

def test_a_start_that_is_sent_twice_runs_once(monkeypatch, tmp_path):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path / 'jobs'))
    spawned = []
    monkeypatch.setattr(remote_agent, 'spawn', lambda f, token, source: spawned.append(f) or 1)
    sent = []
    monkeypatch.setattr(vast.Remote, 'call', lambda self, cmd, **kw: sent.append(kw) or {})
    vast.save_attached(SEND_CONN)
    plan = vast.Plan(items=[vast.PlanItem(**{**dict(kind='model', repo='u/m', path='w.bin', size=1, dest='w.bin'),
                                             **extra_item_fields()})])
    vast.start_transfer(plan, '/workspace', 'keep', 'x', SEND_CONN, False)
    vast.start_transfer(plan, '/workspace', 'keep', 'x', SEND_CONN, False)
    ids = [s['job']['id'] for s in sent]
    assert ids[0] != ids[1] and all(re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{8}', i) for i in ids)

    def start():
        return remote_agent.cmd_start(json.loads(json.dumps({'job': sent[0]['job'], 'token': '', 'source': ''})))
    first = start()
    status = Path(tmp_path, 'jobs', ids[0], 'status.json')
    status.write_text(json.dumps({**json.loads(status.read_text()), 'state': 'done'}))  # what the runner wrote
    again = start()
    assert first['id'] == again['id'] == ids[0] and again['state'] == 'done' and len(spawned) == 1


def extra_item_fields() -> dict:
    import dataclasses
    known = {'kind', 'repo', 'path', 'size', 'dest'}
    return {f.name: None for f in dataclasses.fields(vast.PlanItem) if f.name not in known
            and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}


def test_an_instance_with_an_old_python_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(remote_agent.sys, 'version_info', (3, 9, 2, 'final', 0))
    monkeypatch.setattr(remote_agent, '_pip', lambda cmd: pytest.fail('pip ran'))
    runner = remote_agent.Runner.__new__(remote_agent.Runner)
    with pytest.raises(RuntimeError, match=r'Python 3\.9\. Transfers need Python 3\.10'):
        runner.install_hub(str(tmp_path), str(tmp_path / 'm'))


# ---------------------------------------------------------------- vast.ai: the command prompt

def shell(monkeypatch, code: str) -> tuple[list, vast.ShellRun]:
    monkeypatch.setattr(vast, 'shell_ssh_command', lambda *a: [sys.executable, '-c', 'import sys\nw = sys.stdout.buffer.write\n' + code])
    done = vast.ShellRun(SEND_CONN, 'x', '/w')
    return list(done.events()), done


def test_one_endless_line_is_shown_in_parts(monkeypatch):
    size, seen = 8 * 1024 * 1024, []
    real = vast.split_output
    monkeypatch.setattr(vast, 'split_output', lambda text: seen.append(len(text)) or real(text))
    events, done = shell(monkeypatch, f'w(b"A" * {size}); w(b"\\n__RULZ_SHELL_DONE__ 3 /there\\n")')
    lines = [t for k, t in events if k == 'line']
    assert ''.join(lines) == 'A' * size and '' not in lines  # nothing lost, no line made up
    assert max(seen) <= 3 * vast.LONG_LINE  # it went through the whole line again with every read
    assert (done.code, done.cwd) == (3, '/there')


def test_long_line_then_normal_lines(monkeypatch):
    events, done = shell(monkeypatch, 'w(b"\\n\\n" + b"B" * 200000 + b"\\r\\nnext\\n\\nlast\\n\\n__RULZ_SHELL_DONE__ 0 /w\\n")')
    lines = [t for k, t in events if k == 'line']
    assert lines[:2] == ['', ''] and [x for x in lines if not x.startswith('B')][2:] in (['next', '', 'last'], ['', 'next', '', 'last'])
    assert sum(len(x) for x in lines if x.startswith('B')) == 200000 and done.code == 0


# ---------------------------------------------------------------- vast.ai: the page

def test_test_attached_says_that_the_instance_answers(monkeypatch, notes):
    page = vast_harness(monkeypatch)

    async def main():
        vast.save_attached(SEND_CONN)
        await page.open('/t-test')
        await press_in_slot(page.button('Test'))  # its card is drawn again before the message
        assert 'The instance answers' in notes
    asyncio.run(main())


def test_attach_shows_the_instance_after_a_refresh_meanwhile(monkeypatch, notes):
    page, gate = vast_harness(monkeypatch), threading.Event()
    monkeypatch.setattr(vast, 'list_instances', lambda: [B])

    def attach(inst):
        gate.wait(10)
        vast.save_attached(B_CONN)
        return B_CONN, {'gpus': ['RTX']}
    monkeypatch.setattr(vast, 'attach_instance', attach)

    async def main():
        config.get().vast_api_key = 'k'
        await page.open('/t-attach')
        attaching = asyncio.ensure_future(press_in_slot(page.button('Attach')))
        await asyncio.sleep(0.1)
        await page.press(page.find(ui.button, lambda b: b.props.get('icon') == 'refresh')[0])
        gate.set()
        await attaching
        assert any('Attached: B 222' in t for t in page.texts()) and any(n.startswith('Attached') for n in notes)
    asyncio.run(main())


def test_an_open_cancel_question_survives_new_cards(monkeypatch):
    page = vast_harness(monkeypatch)
    made, cancelled = [], []
    real = vast_page.TransferCards
    monkeypatch.setattr(vast_page, 'TransferCards', lambda *a: made.append(real(*a)) or made[-1])
    monkeypatch.setattr(vast, 'cancel_transfer', lambda job, conn: cancelled.append((job, conn.host)))
    two = [{'id': i, 'state': 'running', 'title': i, 'bytes_total': 9} for i in ('j1', 'j2')]

    async def main():
        vast.save_attached(SEND_CONN)
        await page.open('/t-cancel')
        with page.client:
            made[0].reset()
            made[0].show(two)
        asking = asyncio.ensure_future(press_in_slot(page.button('Cancel')))
        await asyncio.sleep(0.1)
        dialog = page.dialogs()[-1]
        with page.client:
            assert made[0].show([two[0], {**two[1], 'state': 'done'}])  # the other one ended: all cards anew
        await asyncio.sleep(0.1)
        assert not dialog.is_deleted
        dialog.submit(True)
        await asking
        assert cancelled == [('j1', '1.1.1.1')]
    asyncio.run(main())


def test_send_goes_on_when_the_settings_cannot_be_written(monkeypatch):
    page = vast_harness(monkeypatch)
    monkeypatch.setattr(vast, 'list_source_files', lambda s: [('w.bin', 10, 'w.bin', {})])
    monkeypatch.setattr(vast, 'start_transfer', lambda *a: {'id': 'j1'})
    started = []

    async def main():
        vast.save_attached(SEND_CONN)
        opened = await open_send(page, '/t-send-nosave', lambda: started.append(1))
        await page.settle()
        cannot_write(monkeypatch)
        dialog = page.dialogs()[0]
        await press_in_slot(page.button('Send'))
        await asyncio.sleep(0.05)
        assert page.follows == ['j1'] and dialog.is_deleted and started == [1]
        if opened is not None and hasattr(opened, '__await__'):
            await opened
    asyncio.run(main())


# ---------------------------------------------------------------- the README preview

def test_a_previewed_readme_is_kept_in_its_place(monkeypatch):
    """What the browser does with it was looked at in Chromium; here: the page brings the guard, the preview wears it."""
    page = Browse(monkeypatch, [file('README.md')], files={'README.md': b'# hi'})

    async def main():
        await page.open_browser()
        head = page.client.head_html
        assert "FORBID_TAGS: ['style', 'form']" in head and '.rz-readme { contain: paint;' in head
        with page.client:
            from test_audit_1213_ui import event
            await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview', 'row': {'path': 'README.md'}}))
        shown = page.find(ui.markdown)[-1]
        assert 'rz-readme' in shown.parent_slot.parent.classes
    asyncio.run(main())


# ---------------------------------------------------------------- the start: address and port

def test_the_address_the_app_says_to_open():
    url = app_main._local_url
    assert {url(h, 8765) for h in ('', '127.0.0.1', 'localhost', '0.0.0.0', '::', '::1')} == {'http://localhost:8765'}
    assert url('192.168.1.5', 80) == 'http://192.168.1.5:80' and url('fd00::5', 80) == 'http://[fd00::5]:80'


@pytest.mark.parametrize('strict', [False, True])
def test_an_address_of_another_computer_is_not_a_busy_port(monkeypatch, capsys, strict):
    monkeypatch.setattr(app_main, '_already_running', lambda *a: pytest.fail('taken for a busy port'))
    if strict:
        monkeypatch.setenv('RULZ_STRICT_PORT', '1')
    with pytest.raises(SystemExit) as e:
        app_main.main(['--no-browser', '--host', '192.0.2.1'])  # reserved for documentation: nobody has it
    err = capsys.readouterr().err
    assert e.value.code == 1 and 'Cannot listen on 192.0.2.1' in err and 'in use' not in err


@pytest.mark.skipif(sys.platform == 'darwin', reason='only 127.0.0.1 answers there')
def test_a_copy_on_another_address_is_found(monkeypatch, capsys):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Ping(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({'app': app_main.APP_NAME}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    server = HTTPServer(('127.0.0.2', 0), Ping)  # this computer, but not 127.0.0.1
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        app_main.main(['--no-browser', '--host', '127.0.0.2', '--port', str(port)])
        assert f'already running at http://127.0.0.2:{port}' in capsys.readouterr().out
    finally:
        server.shutdown()
        server.server_close()


def test_a_name_with_only_an_ipv6_address_is_ours(monkeypatch):
    tried = []

    class Socket:
        def __init__(self, family, kind):
            self.family = family

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def setsockopt(self, *a):
            pass

        def bind(self, address):
            tried.append(self.family)
            if self.family == app_main.socket.AF_INET:
                raise app_main.socket.gaierror(-9, 'Address family for hostname not supported')
    monkeypatch.setattr(app_main.socket, 'socket', Socket)
    assert app_main._bind_error('ip6-localhost', 8765) is None
    assert tried == [app_main.socket.AF_INET, app_main.socket.AF_INET6]


def test_a_copy_found_elsewhere_is_opened_where_it_answers(monkeypatch, capsys):
    monkeypatch.setattr(app_main, '_bind_error', lambda host, port: None)
    monkeypatch.setattr(app_main, '_running_name', lambda port, host: '127.0.0.1')
    app_main.main(['--no-browser', '--host', 'fd00::5'])
    assert 'already running at http://localhost:8765' in capsys.readouterr().out


def test_every_place_says_the_same_python():
    import importlib.metadata
    app = Path(__file__).resolve().parents[1]
    needed = re.search(r'requires-python = ">=([\d.]+)"', (app / 'pyproject.toml').read_text(encoding='utf-8')).group(1)
    assert needed in importlib.metadata.metadata('nicegui')['Requires-Python']
    minor = needed.split('.')[1]
    for name in ('start-linux.sh', 'start-windows.bat'):
        assert f'sys.version_info < (3, {minor})' in (app / name).read_text(encoding='utf-8')
    assert f'Python {needed} or newer' in (app / 'README.md').read_text(encoding='utf-8')
    wants = [x for x in (app / 'requirements.txt').read_text().splitlines() if 'win32' not in x]
    assert all(f'"{x}"' in (app / 'pyproject.toml').read_text(encoding='utf-8') for x in wants)
