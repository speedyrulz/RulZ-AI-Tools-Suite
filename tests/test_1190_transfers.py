"""1.19.0: a transfer runs in a process of its own, so that it can be cancelled alone. Here with the real child process,
the real huggingface_hub and a small Hub on this computer."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fake_hub import FakeHub

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulz_hf_manager import config, hub, transfers  # noqa: E402
from rulz_hf_manager.jobs import Job, JobCancelled  # noqa: E402

TOKEN = 'hf_abcdefghijklmnopqrstuvwxyz'
BIG = b'0123456789' * 60_000  # above the size the library reads at once, so half of it is on the disk while it waits
posix = pytest.mark.skipif(os.name == 'nt', reason='looks at the process as Linux shows it')


@pytest.fixture(autouse=True)
def real_child(monkeypatch, tmp_path):
    monkeypatch.setattr(transfers, 'execute', transfers.in_child)
    monkeypatch.setattr(config, '_settings', config.Settings(token=TOKEN))
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')
    monkeypatch.setenv('NO_PROXY', '*')


@pytest.fixture
def fake(monkeypatch):
    fake = FakeHub({'u/m': {'d/a.txt': b'a' * 300, 'd/b.bin': BIG, 'd/c.txt': b'c' * 200}})
    monkeypatch.setenv('HF_ENDPOINT', fake.url)
    yield fake
    for event in fake.hold.values():
        event.set()
    fake.close()


class Running:
    """``transfers.run`` in a thread, as a job's worker does it."""

    def __init__(self, spec: dict) -> None:
        self.job = Job(1, 'test', status='running', stoppable=True, started=time.time())
        self.result = self.error = None
        self.seen: list = []
        real = self.job.set
        self.job.set = lambda *a, **kw: (real(*a, **kw), self.seen.append((self.job.message, self.job.detail)))

        def work():
            try:
                self.result = transfers.run(spec, self.job)
            except BaseException as e:  # noqa: BLE001
                self.error = e
        self.thread = threading.Thread(target=work)
        self.thread.start()

    def pid(self) -> int:
        until(lambda: transfers._children)
        return next(iter(transfers._children)).proc.pid

    def cancel(self) -> None:
        self.job.cancelling = True
        if self.job.cancel_fn:
            self.job.cancel_fn()

    def end(self, limit: float = 30) -> Running:
        self.thread.join(limit)
        assert not self.thread.is_alive() and not transfers._children
        return self


def until(what, limit: float = 30) -> None:
    end = time.monotonic() + limit
    while not what():
        assert time.monotonic() < end, 'waited too long'
        time.sleep(0.02)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'


def folder_spec(target: Path) -> dict:
    return transfers.make('download', 'model', 'u/m', None, entries=[hub.Entry('d', True, raw=True)], target=target)


def b_is_half_here(r: Running, folder: Path) -> bool:
    return r.job.files_done == 2 and any(p.endswith('.incomplete') for p in files_in(folder))


def upload_spec(tmp_path: Path) -> dict:
    (tmp_path / 'new.txt').write_bytes(b'hello')
    return transfers.make('upload', 'model', 'u/m', None, pairs=[(tmp_path / 'new.txt', 'x/new.txt')],
                          message='Add it', create_pr=False)


def files_in(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file())


# ---------------------------------------------------------------- the spec

def test_a_spec_is_plain_json_and_the_entries_come_back_the_same():
    entries = [hub.Entry('a', True, raw=object()), hub.Entry('new', True),
               hub.Entry('b\udc80.bin', False, size=5, lfs=True, xet_hash='x', sha256='s', blob_id='b', raw=True)]
    spec = json.loads(json.dumps(transfers.make('browser_zip', 'dataset', 'u/d', 'dev', entries=entries)))
    assert {k: spec[k] for k in ('v', 'op', 'kind', 'repo_id', 'revision')} == {
        'v': 1, 'op': 'browser_zip', 'kind': 'dataset', 'repo_id': 'u/d', 'revision': 'dev'}
    back = transfers._entries(spec['args'])
    assert [e.raw for e in back] == [True, None, True]
    assert back[2] == entries[2]


def test_a_spec_takes_nothing_it_does_not_know():
    with pytest.raises(TypeError):
        transfers.make('sync_up', 'bucket', 'u/b', None, plan_file='p', token=TOKEN)


# ---------------------------------------------------------------- a download

def test_a_download_reports_and_ends_as_in_this_process(fake, tmp_path):
    r = Running(folder_spec(tmp_path / 'dl')).end()
    assert r.error is None and r.result is None
    assert (tmp_path / 'dl/d/b.bin').read_bytes() == BIG and (tmp_path / 'dl/d/a.txt').read_bytes() == b'a' * 300
    total = hub.human_size(len(BIG) + 500)
    assert (r.job.progress, r.job.message, r.job.detail) == (1.0, '3/3 files', f'{total} of {total}')
    assert r.job.written_bytes == len(BIG) + 500 and r.job.files_done == 3
    assert fake.auth == {f'Bearer {TOKEN}'}


def test_a_cancelled_download_stops_and_leaves_only_whole_files(fake, tmp_path):
    fake.hold['d/b.bin'] = threading.Event()
    r = Running(folder_spec(tmp_path / 'dl'))
    until(lambda: b_is_half_here(r, tmp_path / 'dl'))  # and shown while the third one is still coming
    pid = r.pid()
    assert r.job.message == '2/3 files'
    began = time.monotonic()
    r.cancel()
    r.end()
    assert time.monotonic() - began < 1.5  # by itself: before it would have been killed
    assert isinstance(r.error, JobCancelled)
    assert str(r.error) == 'Cancelled. Files already finished stay in the folder.'
    left = files_in(tmp_path / 'dl')
    assert {'d/a.txt', 'd/c.txt'} <= set(left) and not [p for p in left if p.endswith(('b.bin', '.incomplete'))]
    if os.name != 'nt':
        assert not alive(pid)


def test_unfinished_files_stay_while_another_download_writes_into_the_folder(fake, tmp_path):
    folder, notes = tmp_path / 'dl', tmp_path / 'dl/.cache/huggingface/download/d'
    transfers._enter(folder)
    try:
        fake.hold['d/b.bin'] = threading.Event()
        r = Running(folder_spec(folder))
        until(lambda: b_is_half_here(r, folder))
        (notes / 'old.incomplete').write_bytes(b'x')
        os.utime(notes / 'old.incomplete', (1, 1))
        r.cancel()
        r.end()
        assert len(list(notes.parent.rglob('*.incomplete'))) == 2
    finally:
        transfers._leave(folder, 'other', None)  # the last one tidies up, but only what is not older
    assert [p.name for p in notes.parent.rglob('*.incomplete')] == ['old.incomplete']
    assert not transfers._folders and not transfers._leftovers


def test_a_cancelled_browser_download_leaves_no_temp_folder(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(hub.tempfile, 'tempdir', str(tmp_path / 'temp'))
    (tmp_path / 'temp').mkdir()
    spec = transfers.make('browser_zip', 'model', 'u/m', None, entries=[hub.Entry('d', True, raw=True)])
    path, name = Running(spec).end().result
    assert name == 'd.zip' and path.is_file() and path.parent.parent == tmp_path / 'temp'
    hub.cleanup_temp(path)
    fake.hold['d/b.bin'] = threading.Event()
    r = Running(spec)
    until(lambda: r.job.files_done == 2)
    r.cancel()
    assert str(r.end().error) == 'Cancelled.' and not list((tmp_path / 'temp').iterdir())


# ---------------------------------------------------------------- an upload

def test_an_upload_arrives(fake, tmp_path):
    r = Running(upload_spec(tmp_path)).end()
    assert r.error is None and fake.committed() == {None: [], 'x/new.txt': b'hello'}
    assert fake.auth == {f'Bearer {TOKEN}'}


@pytest.mark.parametrize('step, text', [
    ('preupload', 'Cancelled.'),
    ('commit', 'Cancelled. The Hub may already have saved part of it: check the repo.')])
def test_a_cancelled_upload_says_whether_the_hub_may_have_it(fake, tmp_path, step, text):
    fake.hold[step] = threading.Event()
    r = Running(upload_spec(tmp_path))
    assert fake.held.wait(30)
    r.cancel()
    assert str(r.end().error) == text and len(fake.commits) == (step == 'commit')


def test_a_push_arrives_and_a_cancelled_one_always_warns(fake, tmp_path):
    folder = tmp_path / 'run'
    folder.mkdir()
    (folder / 'one.txt').write_bytes(b'1')
    spec = transfers.make('push', 'model', 'u/m', None, local_dir=folder, dest='loras', message='Push', mirror=False,
                          create_pr=False)
    assert Running(spec).end().error is None and fake.committed()['loras/one.txt'] == b'1'
    fake.hold['preupload'] = threading.Event()  # the library sends a big folder in parts, at moments it chooses
    r = Running(spec)
    assert fake.held.wait(30)
    r.cancel()
    assert 'may already have saved part of it' in str(r.end().error)


def test_the_temp_folder_of_a_bucket_to_repo_copy_goes_however_it_ends(monkeypatch, tmp_path):
    monkeypatch.setattr(hub.tempfile, 'tempdir', str(tmp_path))
    spec = transfers.make('copy_to', 'bucket', 'u/b', None, entries=[], dest_kind='model', dest_id='u/m',
                          dest_folder='', dest_revision=None)
    used = []

    def execute(spec, job, tmp):
        (tmp / 'big.bin').write_bytes(b'x')
        used.append(tmp)
        raise JobCancelled
    monkeypatch.setattr(transfers, 'execute', execute)
    with pytest.raises(JobCancelled):
        transfers.run(spec, None)
    assert used[0].parent == tmp_path and used[0].name.startswith(hub.TEMP_PREFIX) and not used[0].exists()


def test_what_a_cancel_says():
    spec = {'op': 'copy_to', 'kind': 'bucket', 'args': {'dest_kind': 'model'}}
    assert transfers.cancelled_text(spec, True, 0).endswith('check the repo.')
    spec = {'op': 'upload', 'kind': 'bucket', 'args': {}}
    assert transfers.cancelled_text(spec, True, 0).endswith('check the bucket.')
    assert transfers.cancelled_text({'op': 'download', 'kind': 'model', 'args': {}}, False, 0) == 'Cancelled.'


# ---------------------------------------------------------------- what can go wrong

def test_the_error_text_is_the_one_of_this_process(fake, tmp_path, monkeypatch):
    spec = {**upload_spec(tmp_path), 'repo_id': 'u/gone'}
    child = Running(spec).end().error
    assert hub.friendly_error(child) == 'Repository not found, or your token cannot access it.'
    assert not isinstance(child, JobCancelled)


@posix
def test_a_killed_child_is_an_error_and_its_files_go(fake, tmp_path, caplog):
    fake.hold['d/b.bin'] = threading.Event()
    r = Running(folder_spec(tmp_path / 'dl'))
    until(lambda: b_is_half_here(r, tmp_path / 'dl'))
    os.kill(r.pid(), signal.SIGKILL)
    text = hub.friendly_error(r.end().error)
    assert text.startswith('The transfer ended unexpectedly (code -9).')
    assert not [p for p in files_in(tmp_path / 'dl') if p.endswith('.incomplete')]


def test_a_child_that_cannot_start_says_why(monkeypatch, tmp_path, fake, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(transfers.sys, 'executable', _script(tmp_path, f'echo "no such thing: {TOKEN}" >&2; exit 7'))
    text = hub.friendly_error(Running(upload_spec(tmp_path)).end().error)
    assert text == 'The transfer ended unexpectedly (code 7). Its last message: no such thing: hf_...'
    assert 'no such thing' in caplog.text and TOKEN not in caplog.text


def test_a_child_that_never_answers_is_given_up(monkeypatch, tmp_path, fake):
    monkeypatch.setattr(transfers, 'START_LIMIT', 0.3)
    monkeypatch.setattr(transfers.sys, 'executable', _script(tmp_path, 'sleep 60'))
    text = hub.friendly_error(Running(upload_spec(tmp_path)).end(10).error)
    assert text == 'The transfer did not start in time. Try again.'


def test_a_child_that_does_not_stop_is_killed(monkeypatch, tmp_path, fake):
    monkeypatch.setattr(transfers.sys, 'executable', _script(tmp_path, """echo '{"event": "ready"}'; sleep 60"""))
    r = Running(upload_spec(tmp_path))
    pid = r.pid()
    time.sleep(0.5)
    r.cancel()
    assert str(r.end(8).error) == 'Cancelled.' and not alive(pid)


def test_on_windows_the_whole_tree_is_killed(monkeypatch):
    # A venv's python.exe there only starts the real one, which ending the first would leave running.
    ran = []
    monkeypatch.setattr(transfers, 'IS_WINDOWS', True)
    monkeypatch.setattr(transfers.subprocess, 'run', lambda cmd, **kw: ran.append((cmd, kw['creationflags'])))
    transfers._kill(NS(pid=42, kill=lambda: ran.append('kill')))
    assert ran == [(['taskkill', '/PID', '42', '/T', '/F'], 0x08000000), 'kill']


def _script(tmp_path: Path, body: str) -> str:
    if os.name == 'nt':
        pytest.skip('a shell script')
    path = tmp_path / 'fake-python'
    path.write_text(f'#!/bin/sh\n{body}\n')
    path.chmod(0o755)
    return str(path)


# ---------------------------------------------------------------- the token

@posix
def test_the_token_is_nowhere_but_on_the_pipe(fake, tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv('HF_TOKEN', TOKEN)
    monkeypatch.setenv('SOMETHING_ELSE', f'x{TOKEN}')
    monkeypatch.setenv('RULZ_TRAY_TOKEN', 'tray')
    fake.hold['d/b.bin'] = threading.Event()
    spec = folder_spec(tmp_path / 'dl')
    r = Running(spec)
    until(lambda: r.job.files_done == 2)
    seen = Path(f'/proc/{r.pid()}/cmdline').read_text() + Path(f'/proc/{r.pid()}/environ').read_text()
    assert 'transfer_child' in seen and TOKEN not in seen and 'RULZ_TRAY_TOKEN' not in seen
    assert TOKEN not in json.dumps(spec)
    fake.hold['d/b.bin'].set()
    r.end()
    assert r.error is None and TOKEN not in caplog.text


def test_without_a_token_no_other_one_is_looked_for(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(hub, 'current_token', lambda: None)
    monkeypatch.setenv('HF_TOKEN', TOKEN)
    login = tmp_path / 'login'
    login.write_text(TOKEN)
    monkeypatch.setenv('HF_TOKEN_PATH', str(login))
    assert Running(folder_spec(tmp_path / 'dl')).end().error is None
    assert Running(upload_spec(tmp_path)).end().error is None
    assert fake.auth == {None}


def test_the_child_leaves_the_settings_file_alone(fake, tmp_path):
    folder = Path(os.environ['RULZ_HF_CONFIG_DIR'])
    folder.mkdir(parents=True)
    (folder / 'settings.json').write_text('{"token": "hf_damaged", broken')  # reading it would move it aside
    assert Running(upload_spec(tmp_path)).end().error is None
    assert [p.name for p in folder.iterdir()] == ['settings.json']


# ---------------------------------------------------------------- the app goes away

def test_closing_the_app_ends_the_transfers_and_starts_no_more(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(transfers, '_closing', False)
    fake.hold['d/b.bin'] = threading.Event()
    r = Running(folder_spec(tmp_path / 'dl'))
    until(lambda: r.job.files_done == 2)
    began = time.monotonic()
    transfers.stop_all()
    assert time.monotonic() - began < 3
    assert isinstance(r.end().error, JobCancelled)
    assert isinstance(Running(folder_spec(tmp_path / 'dl')).end().error, JobCancelled)


@posix
def test_a_child_does_not_outlive_an_app_that_was_killed(fake, tmp_path):
    fake.hold['d/b.bin'] = threading.Event()
    code = ('import json, sys, threading, time\n'
            'from rulz_hf_manager import transfers\n'
            'from rulz_hf_manager.jobs import Job\n'
            'job = Job(1, "x", started=time.time())\n'
            'threading.Thread(target=transfers.run, args=(json.loads(sys.argv[1]), job), daemon=True).start()\n'
            'while job.files_done < 2: time.sleep(0.05)\n'
            'print(next(iter(transfers._children)).proc.pid, flush=True)\n'
            'time.sleep(60)\n')
    app = subprocess.Popen([sys.executable, '-c', code, json.dumps(folder_spec(tmp_path / 'dl'))],
                           cwd=Path(__file__).parents[1], stdout=subprocess.PIPE)
    pid = int(app.stdout.readline())
    assert alive(pid)
    app.kill()
    app.wait()
    app.stdout.close()
    until(lambda: not alive(pid), 5)
