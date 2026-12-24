"""Audit 2026-12, second round: start-windows.bat itself, run by cmd.exe from a copy in a folder with a space.

pip and the tray program are stand-ins, so nothing is downloaded and no icon appears. Each copy gets a small venv which
borrows the libraries of the Python running the tests."""
import contextlib
import http.client
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_optimizer import APP_NAME, __version__

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='start-windows.bat needs cmd.exe')

APP = Path(__file__).resolve().parents[1]
STARTED = f'{APP_NAME} {__version__}'  # what --version prints

TRAY = '''import json, os, sys
with open("tray.tmp", "w", encoding="utf-8") as fh:
    json.dump(sys.argv[1:], fh)
os.replace("tray.tmp", "tray.json")
'''
PIP = '''import os, pathlib, shutil, sys
here = pathlib.Path(__file__).resolve().parents[1]
if sys.argv[1:] == ["--version"]:  # the start file only looks whether pip is there
    sys.exit(0)
with open(here / "pip-calls.txt", "a", encoding="utf-8") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\\n")
if (here / "offline").exists():
    sys.exit(1)
if "-r" in sys.argv:
    for old in here.glob("nicegui-*.dist-info"):
        shutil.rmtree(old)
'''


def kill_tree(proc):
    if proc.poll() is None:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True, timeout=20)
        with contextlib.suppress(OSError):
            proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=20)


def make_venv(folder, version_info=None):
    """A venv without pip; version_info makes its Python claim to be that version."""
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(folder)], check=True, capture_output=True,
                   stdin=subprocess.DEVNULL, timeout=120)
    site = folder / 'Lib' / 'site-packages'
    if version_info:
        (site / 'claims.pth').write_text(f'import sys; sys.version_info = {version_info!r}\n', encoding='utf-8')
    return site


class Copy:
    def __init__(self, tmp):
        self.tmp, self.app = tmp, tmp / 'my app'
        shutil.copytree(APP, self.app, ignore=shutil.ignore_patterns('tests', 'docs', 'logs', '.venv*', '__pycache__', '.git'))
        (self.app / 'rulz_tray.py').write_text(TRAY, encoding='utf-8')
        self.venv = self.app / '.venv'
        self.config = tmp / 'config'
        self.python_dir = Path(sys.executable).parent

    def add_venv(self, version_info=None):
        site = make_venv(self.venv, version_info)
        libs = [p for p in sys.path if p and 'site-packages' in p.lower() and Path(p).is_dir()]
        (site / 'borrowed.pth').write_text('\n'.join(libs) + '\n', encoding='utf-8')
        (site / 'pystray.py').write_text('', encoding='utf-8')
        (site / 'pip').mkdir()
        (site / 'pip' / '__init__.py').write_text('', encoding='utf-8')
        (site / 'pip' / '__main__.py').write_text(PIP, encoding='utf-8')
        self.site = site
        return site

    def old_nicegui(self):
        info = self.site / 'nicegui-2.0.0.dist-info'
        info.mkdir()
        (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: nicegui\nVersion: 2.0.0\n', encoding='utf-8')
        return info

    def pip_calls(self):
        path = self.site / 'pip-calls.txt'
        return path.read_text(encoding='utf-8').splitlines() if path.exists() else []

    def tray_args(self, wait):
        """The tray's command line, or None when it was not started (looked for during `wait` seconds)."""
        path, end = self.app / 'tray.json', time.monotonic() + wait
        while True:
            if path.exists():
                return json.loads(path.read_text(encoding='utf-8'))
            if time.monotonic() > end:
                return None
            time.sleep(0.1)

    @contextlib.contextmanager
    def started(self, args):
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('RULZ_', 'PYTHON', 'PIP_', 'PYTEST_', 'NICEGUI_'))
               and k.upper() not in ('PATH', 'VIRTUAL_ENV')}
        system = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32'
        # without C:\Windows, where the py launcher lives: the bat then takes the python of our choice
        env.update(PATH=f'{self.python_dir};{system}', RULZ_OPT_CONFIG_DIR=str(self.config), RULZ_BACKGROUND='1',
                   PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
        self.output = self.tmp / 'output.txt'
        with open(self.output, 'wb') as out:  # a file: a pipe would stay open as long as the tray lives
            proc = subprocess.Popen(f'cmd.exe /d /s /c ""{self.app / "start-windows.bat"}" {args}"', cwd=str(self.tmp), env=env,
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
            try:
                yield proc
            finally:
                kill_tree(proc)

    def text(self):
        return self.output.read_text(encoding='utf-8', errors='replace')

    def run(self, args, timeout=120):
        with self.started(args) as proc:
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pytest.fail(f'start-windows.bat did not end: {self.text()[-1500:]}')
        return self.text()


@pytest.fixture
def copy(tmp_path):
    return Copy(tmp_path)


def test_a_console_start_with_good_libraries(copy):
    copy.add_venv()
    text = copy.run('--console --version')
    assert STARTED in text, text
    assert copy.pip_calls() == [] and copy.tray_args(0) is None


def test_old_libraries_are_updated(copy):
    copy.add_venv()
    info = copy.old_nicegui()
    text = copy.run('--console --version')
    assert STARTED in text, text
    assert any('-r requirements.txt' in call for call in copy.pip_calls()) and not info.exists()


def test_offline_it_starts_with_old_libraries_but_not_with_broken_ones(copy):
    site = copy.add_venv()
    copy.old_nicegui()
    (site / 'offline').write_text('', encoding='utf-8')
    text = copy.run('--console --version')
    assert copy.pip_calls() and STARTED in text, text
    (site / 'nicegui.py').write_text('raise ImportError("broken")\n', encoding='utf-8')
    text = copy.run('--console --version')
    assert STARTED not in text, text


@pytest.mark.parametrize('old_venv', [False, True])
def test_a_too_old_python_is_refused(copy, old_venv):
    old = (3, 10, 12, 'final', 0)
    if old_venv:
        copy.add_venv(old)
    make_venv(copy.tmp / 'old python', old)
    copy.python_dir = copy.tmp / 'old python' / 'Scripts'
    text = copy.run('--console --version')
    assert '3.11' in text and STARTED not in text, text
    assert copy.venv.exists() is old_venv  # none is made, and none deleted without a replacement
    assert not old_venv or copy.pip_calls() == []


def test_a_venv_of_an_old_python_is_made_again(copy):
    site = copy.add_venv((3, 10, 12, 'final', 0))
    copy.run('--console --version', timeout=300)  # the real pip has no index here: the install itself fails
    assert (copy.venv / 'Scripts' / 'python.exe').is_file()
    assert not (site / 'claims.pth').exists() and not (site / 'borrowed.pth').exists()


@pytest.mark.parametrize('args, host, port', [
    ('', None, '8775'),
    ('--host 0.0.0.0 --port 9123', None, '9123'),
    ('"--host=LOCALHOST" "--port=9124"', None, '9124'),
    ('--host 127.0.0.1', '192.0.2.7', '8775'),  # the option wins over the saved address
])
def test_the_tray_is_used_for_an_address_it_can_reach(copy, args, host, port):
    copy.add_venv()
    if host:
        copy.config.mkdir()
        (copy.config / 'settings.json').write_text(json.dumps({'host': host}), encoding='utf-8')
    text = copy.run(args)
    argv = copy.tray_args(60)
    assert argv is not None, text
    ours, app_args = argv[:argv.index('--')], argv[argv.index('--') + 1:]
    assert ours[ours.index('--port') + 1] == port
    assert app_args[1:3] == ['-m', 'rulz_optimizer']


@pytest.mark.parametrize('args, host', [
    ('--host 192.0.2.7', None), ('--host=192.0.2.7', None), ('"--host=192.0.2.7"', None), ('--host ::1', None),
    ('--host [::1] --port 9125', None), ('', '192.0.2.7'), ('', '::'),
])
def test_another_address_runs_in_the_console(copy, args, host):
    copy.add_venv()
    if host:
        copy.config.mkdir()
        (copy.config / 'settings.json').write_text(json.dumps({'host': host}), encoding='utf-8')
    text = copy.run(f'{args} --version')
    assert STARTED in text, text  # the app itself ran here, and not behind the tray
    assert copy.tray_args(0) is None


@pytest.mark.parametrize('port', ['abc', '87x5', '-1'])
def test_a_port_that_is_no_number_is_said_in_the_console(copy, port):
    copy.add_venv()
    text = copy.run(f'--port {port}')
    assert 'port' in text and 'usage:' in text, text  # the app's own message, and not a tray that ends without a word
    assert copy.tray_args(0) is None


def test_a_venv_left_without_pip_gets_one(copy):
    """A first start closed while the environment was being made."""
    copy.add_venv()
    copy.old_nicegui()
    shutil.move(copy.venv / 'Lib' / 'site-packages' / 'pip.py', copy.app / 'pip-stand-in.py')
    (copy.venv / 'Lib' / 'site-packages' / 'ensurepip.py').write_text(
        'raise SystemExit("not used: the standard library comes first")\n', encoding='utf-8')
    text = copy.run('--version')
    assert (copy.venv / 'Lib' / 'site-packages' / 'pip' / '__init__.py').is_file(), text


def test_the_trainer_opened_from_here_outlives_this_app(tmp_path):
    """Quit in the tray icon menu ends everything this app started: the trainer's WebUI must not be part of that."""
    root = tmp_path / 'my trainer & co'
    root.mkdir()
    (root / 'webui.py').write_text('import os, time\nopen("pid.tmp", "w").write(str(os.getpid()))\n'
                                   'os.replace("pid.tmp", "pid.txt")\ntime.sleep(60)\n', encoding='utf-8')
    (root / 'run_webui.bat').write_text(f'@echo off\r\n"{sys.executable}" webui.py\r\n', encoding='ascii')
    app = subprocess.Popen([sys.executable, '-c', f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(APP)!r})
from rulz_optimizer import bridge
bridge.webui_running = lambda port=0: False
print(bridge.open_webui(bridge.TrainerInstall(Path({str(root)!r}), Path(sys.executable), None)), flush=True)
time.sleep(60)
"""], stdout=subprocess.PIPE, text=True, encoding='utf-8')
    pid = None
    try:
        assert 'Starting' in app.stdout.readline()
        end = time.monotonic() + 30
        while not (root / 'pid.txt').exists():
            assert time.monotonic() < end, 'run_webui.bat was not started'
            time.sleep(0.1)
        pid = (root / 'pid.txt').read_text()
        time.sleep(1)
        kill_tree(app)
        time.sleep(1)
        found = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
        assert pid in found, 'the WebUI ended with this app'
    finally:
        kill_tree(app)
        if pid:
            subprocess.run(['taskkill', '/F', '/T', '/PID', pid], capture_output=True, timeout=20)


def test_the_app_answers_when_started_by_the_bat(copy):
    copy.add_venv()
    host = '127.0.0.2'  # this PC, but not where the tray looks
    with socket.socket() as s:
        s.bind((host, 0))
        port = s.getsockname()[1]

    def ping():
        conn = http.client.HTTPConnection(host, port, timeout=10)
        try:
            conn.request('GET', '/api/rulz-ping')
            return json.loads(conn.getresponse().read())
        finally:
            conn.close()

    with copy.started(f'--host {host} --port {port} --no-browser') as proc:
        end, answer = time.monotonic() + 120, None
        while answer is None:
            assert proc.poll() is None and time.monotonic() < end, copy.text()[-1500:]
            try:
                answer = ping()
            except (OSError, ValueError, http.client.HTTPException):
                time.sleep(0.3)
    assert answer == {'app': APP_NAME, 'version': __version__}


def test_the_tray_asks_this_pc_and_not_the_proxy():
    """In a process of its own: Windows' proxy settings and urllib's cached opener are read there from the start."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"busy": true, "what": "x", "urls": []}'
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as closed:  # bound but not listening: a proxy which refuses
        closed.bind(('127.0.0.1', 0))
        env = {k: v for k, v in os.environ.items() if k.upper() not in ('NO_PROXY', 'HTTP_PROXY', 'ALL_PROXY')}
        env.update(HTTP_PROXY=f'http://127.0.0.1:{closed.getsockname()[1]}', PYTHONDONTWRITEBYTECODE='1')
        code = ('import json, sys, rulz_tray as t; p = int(sys.argv[1]); print(json.dumps([t.is_our_app(p, 10), '
                't.fetch_status(p, 10)["busy"], t.http_answers(t.local_url(p), 10)]))')
        try:
            done = subprocess.run([sys.executable, '-c', code, str(server.server_address[1])], cwd=str(APP), env=env,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [True, True, True]
