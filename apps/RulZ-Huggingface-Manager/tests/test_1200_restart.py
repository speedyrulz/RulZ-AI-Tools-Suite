"""1.20.0: the app is killed or closed during a transfer, started again, and Retry is pressed. The real app
(``main.main``) and the real transfer processes, against a small Hub on this computer."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fake_hub import FakeHub
from test_1200_saved import items_in

ROOT = Path(__file__).resolve().parents[1]
TOKEN, OTHER = 'hf_abcdefghijklmnopqrstuvwxyz', 'hf_zyxwvutsrqponmlkjihgfedcba'
BIG = b'0123456789' * 60_000

# argv: the folder for notes, the port, then what to do. It answers in "<step>.json".
APP = """
import asyncio, json, os, sys
from pathlib import Path
from nicegui import Client, app, ui
from rulz_hf_manager import hub, main, transfers, unfinished
from rulz_hf_manager.jobs import manager
from rulz_hf_manager.ui import common

NOTES, STEP = Path(sys.argv[1]), sys.argv[3]
ARGS = json.loads(sys.argv[4])


def note(name, value):
    (NOTES / 'tmp').write_text(json.dumps(value))
    os.replace(NOTES / 'tmp', NOTES / f'{STEP}-{name}.json')


def jobs():
    return [[j.title, j.status, j.can_retry, j.account] for j in manager.jobs]


async def until(what):
    for _ in range(3000):
        if what():
            return
        await asyncio.sleep(0.01)
    note('failed', jobs())


def download(n):
    entries = [hub.Entry('d', True, raw=True)]
    args = dict(entries=entries, target=ARGS['target'])
    again = unfinished.make('download', 'model', 'u/m', None, paths=['d/'], target=ARGS['target'], since=1.0)
    spec = transfers.make('download', 'model', 'u/m', None, **args)
    manager.submit(f'Download {n}', lambda job: transfers.run(spec, job), stoppable=True, redo=again)


def upload(n):
    pairs = [(ARGS['file'], 'x/new.txt')]
    again = unfinished.make('upload', 'model', 'u/m', None, files=unfinished.files_of(pairs), message='m',
                            create_pr=False, card=None, left_out=[])
    spec = transfers.make('upload', 'model', 'u/m', None, pairs=pairs, message='m', create_pr=False)
    manager.submit(f'Upload {n}', lambda job: transfers.run(spec, job), stoppable=True, redo=again)


async def start():
    for n, kind in enumerate(ARGS['start']):
        globals()[kind](n)
    await until(lambda: all(j.account is not None for j in manager.jobs))
    note('started', [os.getpid(), *jobs()])


async def retry():
    await until(lambda: manager.news or manager.jobs)
    note('found', jobs())
    with Client(ui.page('/t')) as client:
        common._job_list({})
    Client.has_socket_connection = property(lambda self: True)
    from rulz_hf_manager.ui.retry import retry
    old = next(j for j in manager.jobs if j.title.startswith(ARGS['retry']))
    said = []
    ui.notify = lambda text, **kw: said.append(text)

    async def press():
        with client:
            await retry(old)
    pressed = asyncio.ensure_future(press())
    for _ in range(3000):
        for b in [e for e in client.elements.values() if isinstance(e, ui.button) and e.text == 'Upload']:
            next(e for e in client.elements.values() if isinstance(e, ui.dialog) and e.value).submit(True)
        if pressed.done():
            break
        await asyncio.sleep(0.01)
    await until(lambda: not manager.active_count)
    note('retried', [os.getpid(), jobs(), said])


async def look():
    if ARGS.get('late'):
        await asyncio.sleep(1)
    note('found', [os.getpid(), *jobs()])
    if ARGS.get('late'):
        upload(9)
        await until(lambda: manager.jobs[-1].title != 'Upload 9')
        note('later', jobs())

app.on_startup(lambda: {'start': start, 'retry': retry, 'look': look}[STEP.split('-')[0]]())
main.main(['--no-browser', '--port', sys.argv[2]])
"""


def until(what, limit: float = 60):
    end = time.monotonic() + limit
    while not (found := what()):
        assert time.monotonic() < end, 'waited too long'
        time.sleep(0.02)
    return found


class Runs:
    """Starts the app, on its own settings folder, and ends it."""

    def __init__(self, tmp_path: Path, url: str) -> None:
        self.dir, self.procs = tmp_path, []
        self.config = tmp_path / 'config'
        self.config.mkdir()
        self.token(TOKEN)
        keep = {k: v for k, v in os.environ.items() if not k.startswith(('PYTEST', 'NICEGUI'))}
        self.env = {**keep, 'PYTHONPATH': str(ROOT), 'RULZ_HF_CONFIG_DIR': str(self.config), 'HF_ENDPOINT': url,
                    'NO_PROXY': '*', 'RULZ_BACKGROUND': '1'}
        (tmp_path / 'app.py').write_text(APP)
        (tmp_path / 'notes').mkdir()

    def token(self, token: str) -> None:
        (self.config / 'settings.json').write_text(json.dumps({'token': token, 'look_chosen': True}))

    def start(self, step: str, **args) -> subprocess.Popen:
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        with open(self.dir / f'{step}.log', 'wb') as out:
            proc = subprocess.Popen([sys.executable, str(self.dir / 'app.py'), str(self.dir / 'notes'), str(port), step,
                                     json.dumps(args)], cwd=self.dir, env=self.env, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=out)
        self.procs.append(proc)
        return proc

    def note(self, name: str):
        path = self.dir / 'notes' / f'{name}.json'
        try:
            until(path.exists)
        except AssertionError:
            step = '-'.join(name.split('-')[:-1])
            raise AssertionError((self.dir / f'{step}.log').read_text(errors='replace')) from None
        return json.loads(path.read_text())

    def list(self) -> list[dict]:
        return items_in(self.config / 'transfers.json')

    def kill(self, proc: subprocess.Popen, pid: int) -> None:
        """Without a chance to say goodbye. ``pid``: the app's own; in a venv on Windows ``proc`` only started it."""
        os.kill(pid, signal.SIGTERM if os.name == 'nt' else signal.SIGKILL)
        proc.wait(20)

    def text(self) -> str:
        # (Windows does not let another process read a file that is locked)
        files = [*self.dir.glob('*.log'), *(p for p in self.config.iterdir()
                                            if p.name != 'settings.json' and p.suffix != '.lock')]
        return ''.join(p.read_text(errors='replace') for p in files)


@pytest.fixture
def fake():
    fake = FakeHub({'u/m': {'d/a.txt': b'a' * 300, 'd/b.bin': BIG, 'd/c.txt': b'c' * 200}})
    fake.users = {TOKEN: 'bob', OTHER: 'eve'}
    yield fake
    for event in fake.hold.values():
        event.set()
    fake.close()


@pytest.fixture
def runs(tmp_path, fake):
    runs = Runs(tmp_path, fake.url)
    yield runs
    for path in (tmp_path / 'notes').glob('*.json'):  # the apps still running name their process there
        content = json.loads(path.read_text())
        if content and isinstance(content[0], int):
            try:
                os.kill(content[0], signal.SIGTERM if os.name == 'nt' else signal.SIGKILL)
            except (OSError, PermissionError):
                pass
    for proc in runs.procs:
        proc.kill()
        proc.wait(20)


def files_in(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob('*') if p.is_file()}


def names_in(folder: Path) -> list[str]:
    """Without a look inside: while a download runs, a file can be renamed between the two."""
    return [p.relative_to(folder).as_posix() for p in folder.rglob('*')]


def partial(folder: Path) -> list[str]:
    return [p for p in names_in(folder) if p.endswith(('.incomplete', '.part'))]


def test_killed_during_a_download_and_retried(runs, fake, tmp_path):
    fake.hold['d/b.bin'] = threading.Event()
    target = tmp_path / 'dl'
    app = runs.start('start', start=['download'], target=str(target))
    pid, *jobs = runs.note('start-started')
    assert jobs[0][3] == 'bob'
    until(lambda: partial(target) and all((target / f'd/{n}.txt').exists() for n in 'ac')
          and sum(p.endswith('.metadata') for p in names_in(target)) == 2)  # the library's notes, written after them
    until(lambda: runs.list() and runs.list()[0]['user'] == 'bob')
    runs.kill(app, pid)
    (item,) = runs.list()
    assert item['status'] == 'running' and partial(target)  # as the crash left it
    fake.hold.pop('d/b.bin').set()
    before = {name: (target / name).stat().st_mtime_ns for name in ('d/a.txt', 'd/c.txt')}
    asked = len(fake.requests)

    app = runs.start('retry', retry='Download', target=str(target))
    assert runs.note('retry-found') == [['Download 0', 'interrupted', True, 'bob']]
    _pid, jobs, said = runs.note('retry-retried')
    assert [j[:3] for j in jobs] == [['Download 0', 'done', False]] and said[-1] == f'Saved to {target}'
    there = {k: v for k, v in files_in(target).items() if not k.startswith('.cache')}
    assert there == fake.files['u/m'] and not partial(target)
    assert before == {name: (target / name).stat().st_mtime_ns for name in before}  # finished files are kept
    assert not [p for m, p in fake.requests[asked:] if m == 'GET' and p.endswith(('a.txt', 'c.txt'))]
    until(lambda: runs.list() == [])
    assert TOKEN not in runs.text()


def test_closed_during_an_upload_and_retried_as_another_account_and_then_as_the_same(runs, fake, tmp_path):
    fake.hold['preupload'] = threading.Event()
    (tmp_path / 'new.txt').write_bytes(b'hello')
    app = runs.start('start', start=['upload'], file=str(tmp_path / 'new.txt'))
    pid, *_ = runs.note('start-started')
    assert fake.held.wait(60)
    if os.name == 'nt':
        runs.kill(app, pid)  # there is no signal that closes it
    else:
        os.kill(pid, signal.SIGTERM)  # as Ctrl+C and Quit: a clean end
        app.wait(20)
        assert [(i['status'], i['user']) for i in runs.list()] == [('interrupted', 'bob')]
    fake.hold.pop('preupload').set()
    assert not fake.commits

    runs.token(OTHER)
    app = runs.start('retry-other', retry='Upload')
    pid, jobs, said = runs.note('retry-other-retried')
    assert jobs == [['Upload 0', 'interrupted', True, 'bob']] and not fake.commits
    assert 'This ran as bob, and you are signed in as eve now.' in said[-1]
    runs.kill(app, pid)

    runs.token(TOKEN)
    runs.start('retry-same', retry='Upload')
    _pid, jobs, said = runs.note('retry-same-retried')
    assert [j[1] for j in jobs] == ['done'] and said[-1] == 'Uploaded 1 file(s) to u/m'
    assert len(fake.commits) == 1 and fake.committed()['x/new.txt'] == b'hello'
    until(lambda: runs.list() == [])


def test_nothing_starts_by_itself_and_a_second_copy_leaves_the_first_alone(runs, fake, tmp_path):
    fake.hold['preupload'] = threading.Event()
    (tmp_path / 'new.txt').write_bytes(b'hello')
    first = runs.start('start', start=['upload'] * 5, file=str(tmp_path / 'new.txt'))
    pid, *_ = runs.note('start-started')
    until(lambda: [i['status'] for i in runs.list()].count('running') == 3)
    runs.start('look-second', late=1, file=str(tmp_path / 'new.txt'))
    other, *jobs = runs.note('look-second-found')
    assert jobs == [] and other != pid
    until(lambda: sum(p.endswith('/preupload/main') for _m, p in fake.requests) >= 3)
    statuses = sorted(i['status'] for i in runs.list())
    assert statuses == ['queued', 'queued', 'running', 'running', 'running']  # nothing of the second one's in it

    runs.kill(first, pid)  # now the second one takes over, and starts none of them
    jobs = runs.note('look-second-later')
    assert sorted(j[:2] for j in jobs[1:]) == [[f'Upload {n}', 'interrupted'] for n in range(5)]
    until(lambda: sorted(i['title'] for i in runs.list()) == [*(f'Upload {n}' for n in range(5)), 'Upload 9'])
    assert not fake.commits
