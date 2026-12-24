"""1.19.0: the app is closed while jobs wait. The real app (``main.main``), closed the way Quit does it."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KINDS = ('delete', 'move', 'rename', 'copy', 'sync down', 'upload')

APP = """
import asyncio, atexit, sys, threading, time
from nicegui import app
from rulz_hf_manager import main, transfers
from rulz_hf_manager.jobs import JobCancelled, manager

KINDS = sys.argv[2].split(',')
quit_at = []


noting = threading.Lock()  # on Windows, two that append at the same moment can write over each other


def note(text):
    with noting, open(sys.argv[1], 'a') as f:
        f.write(text + '\\n')


class Child:  # stands for a transfer's process
    def __init__(self):
        self.stop = threading.Event()
        self.cancel = self.stop.set


def execute(spec, job, tmp):
    child = Child()
    with transfers._lock:
        transfers._children.add(child)
    child.stop.wait(30)
    note('stopped')
    note('after %.1f' % (time.monotonic() - quit_at[0]))
    with transfers._lock:  # last: the app waits for this, and may be gone a moment later
        transfers._children.discard(child)
    raise JobCancelled


def later():  # a click that comes while the app closes
    manager.submit('late', lambda job: note('RAN late'), dropped=lambda: note('cleared late'))


async def scenario():
    spec = transfers.make('sync_up', 'bucket', 'u/b', None, plan_file='/plan')
    transfers.execute = execute
    running = [manager.submit(f'transfer {i}', lambda job: transfers.run(spec, job), stoppable=True) for i in range(3)]
    while len(transfers._children) < 3:
        await asyncio.sleep(0.02)
    for kind in KINDS:
        manager.submit(kind, lambda job, k=kind: (note('RAN ' + k), time.sleep(1)), stoppable=kind == 'upload',
                       dropped=lambda k=kind: (time.sleep(0.3), note('cleared ' + k)))
    await asyncio.sleep(1 if sys.argv[4] == 'open' else 0.2)
    note('waiting %d' % sum(j.status == 'queued' for j in manager.jobs))
    app.on_shutdown(later)
    note('first ' + app._shutdown_handlers[0].__qualname__)
    atexit.register(lambda: note('end ' + ' '.join(sorted({j.status for j in manager.jobs}))))
    quit_at.append(time.monotonic())
    main._quit_server()

if sys.argv[4] == 'open':  # a big file on its way to the browser
    import urllib.request
    from fastapi.responses import StreamingResponse

    @app.get('/slow')
    def slow():
        def body():
            for _ in range(30):
                yield b'x' * 1000
                time.sleep(0.5)
        return StreamingResponse(body())

    def fetch():
        time.sleep(0.1)
        while True:
            try:
                urllib.request.urlopen('http://127.0.0.1:%s/slow' % sys.argv[3]).read()
                return
            except urllib.error.URLError:
                time.sleep(0.05)
            except Exception:  # cut off
                return
    app.on_startup(lambda: threading.Thread(target=fetch, daemon=True).start())

app.on_startup(scenario)
main.main(['--no-browser', '--port', sys.argv[3]])
"""


@pytest.mark.parametrize('request_open', ['', 'open'])
def test_no_waiting_job_starts_while_the_app_closes(tmp_path, request_open):
    (tmp_path / 'app.py').write_text(APP)
    out = tmp_path / 'notes.txt'
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PYTEST', 'NICEGUI'))}
    began = time.monotonic()
    done = subprocess.run([sys.executable, str(tmp_path / 'app.py'), str(out), ','.join(KINDS), str(port),
                           request_open],
                          cwd=tmp_path, env={**env, 'PYTHONPATH': str(ROOT)}, capture_output=True, text=True, timeout=60)
    notes = out.read_text().splitlines()
    # Before the pages' own hooks, which can take a while: one deletes zips of many GB.
    assert notes[:2] == [f'waiting {len(KINDS)}', 'first JobManager.close'], done.stderr
    assert not [n for n in notes if n.startswith('RAN')]
    assert sorted(n for n in notes if n.startswith('cleared')) == sorted(f'cleared {k}' for k in (*KINDS, 'late'))
    assert notes.count('stopped') == 3 and notes[-1] == 'end cancelled', ' / '.join(notes)
    assert done.returncode == 0 and (request_open or 'Traceback' not in done.stderr), done.stderr
    # not only when the open request has ended by itself (15 s)
    assert max(float(n.split()[1]) for n in notes if n.startswith('after')) < (5 if request_open else 3), notes
    assert time.monotonic() - began < 20  # the transfers' stand-ins would go on for 30 s


def test_the_app_registers_the_clean_end(monkeypatch):
    from nicegui import app, ui

    from rulz_hf_manager import config, main
    from rulz_hf_manager.jobs import manager
    from rulz_hf_manager.ui import browser, dashboard, settings_page, theme, vast_page  # noqa: F401  (own hooks)
    hooks: list = []
    monkeypatch.setattr(app, 'on_shutdown', hooks.append)
    monkeypatch.setattr(app, 'on_startup', lambda fn: None)
    monkeypatch.setattr(app, 'add_middleware', lambda *a, **kw: None)
    monkeypatch.setattr(ui, 'run', lambda **kw: None)
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(main, 'choose_port', lambda port, *a: ('start', port))
    monkeypatch.setattr(main, '_port_free', lambda host, port: True)
    main.main(['--no-browser'])
    assert hooks[0] == manager.close
