"""Audit 2026-12, second round: settings, start-up, the tray's questions to the app, and the Linux start file.

The Windows start file has its own tests in test_audit_2026_12_r2_windows.py (they need cmd.exe)."""
import asyncio
import contextlib
import http.server
import importlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import tomllib
import urllib.request
from importlib import metadata
from pathlib import Path

import pytest
from nicegui.testing.user_simulation import user_simulation

import rulz_tray
from rulz_optimizer import bridge, export, recommend, runs, settings
from rulz_optimizer import main as app_main
from rulz_optimizer.knowledge import load
from rulz_optimizer.trainer_keys import MODEL_KEYS
from rulz_optimizer.ui import common, theme

APP = Path(__file__).resolve().parents[1]
TRAINER = APP.parent / 'RulzTrainer'
NO_USER = '~no_such_user_x9/data'


@pytest.fixture(autouse=True)
def cfg_dir(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    for name in ('RULZ_STRICT_PORT', 'RULZ_BACKGROUND'):
        monkeypatch.delenv(name, raising=False)
    settings.reset()
    yield tmp_path / 'cfg'
    settings.reset()


def store(cfg_dir, **values):
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / 'settings.json').write_text(json.dumps({'look_chosen': True, **values}), encoding='utf-8')
    settings.reset()


def open_page(monkeypatch):
    """Load the main page the way a browser does; fails when the page build raises (HTTP 500 in the real app)."""
    monkeypatch.setattr(runs, 'default_roots', lambda trainer: [])

    async def scenario():
        async with user_simulation(root=common.build_main_page) as user:
            await user.open('/')

    asyncio.run(scenario())


# ---------------------------------------------------------------------------------------------------------------------
# shell-1: settings.json cannot be written
# ---------------------------------------------------------------------------------------------------------------------

def _locked(*_args, **_kwargs):
    raise PermissionError(13, 'held by another program')


def test_the_page_opens_when_settings_cannot_be_written(cfg_dir, monkeypatch):
    store(cfg_dir, trainer_dir=str(cfg_dir / 'none'))
    monkeypatch.setattr(settings.os, 'replace', _locked)
    open_page(monkeypatch)


def test_the_first_page_with_the_look_question_opens_too(cfg_dir, monkeypatch):
    store(cfg_dir, trainer_dir=str(cfg_dir / 'none'), look_chosen=False)
    monkeypatch.setattr(settings.os, 'replace', _locked)
    open_page(monkeypatch)


def test_what_the_app_remembers_by_itself_never_raises_but_save_does(cfg_dir, monkeypatch):
    settings.get()
    monkeypatch.setattr(theme.app.config, 'dark', True, raising=False)
    monkeypatch.setattr(settings.os, 'replace', _locked)
    settings.remember('model', 'krea2')
    theme.save_look(True)
    assert settings.get().last['model'] == 'krea2' and settings.get().dark_mode == 'light'  # kept for this session
    with pytest.raises(OSError):  # the Settings tab's own Save has to know
        settings.save()
    assert not list(cfg_dir.glob('*.tmp'))


def test_an_unchanged_choice_is_not_written_again(cfg_dir):
    settings.remember('model', 'krea2')
    path = settings.settings_path()
    path.unlink()
    settings.remember('model', 'krea2')
    assert not path.exists()
    settings.remember('model', 'other')
    assert json.loads(path.read_text(encoding='utf-8'))['last'] == {'model': 'other'}


# ---------------------------------------------------------------------------------------------------------------------
# shell-2 and shell-12: values in settings.json which must not break the page
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('values', [
    {'trainer_dir': NO_USER}, {'export_dir': NO_USER}, {'run_roots': [NO_USER]}, {'run_roots': [5, None, ['x']]},
    {'last': {'model': ['x']}}, {'last': {'folders': 7}}, {'last': {'folders': [7]}}, {'last': {'vram_gb': 'much'}},
    {'last': {'base_config': 3}}, {'last': {'trigger': {}}}, {'last': {'goal': 'gone', 'focus': 'gone', 'target': 'gone'}},
], ids=str)
def test_the_page_opens_with_odd_settings(cfg_dir, monkeypatch, values):
    store(cfg_dir, **{'trainer_dir': str(cfg_dir / 'none'), **values})
    open_page(monkeypatch)
    common.run_roots()


def test_a_folder_of_an_unknown_user_is_just_not_found(cfg_dir):
    store(cfg_dir, export_dir=NO_USER, run_roots=[NO_USER])
    assert settings.get().effective_export_dir().name == 'data'
    settings.get().export_dir = ''
    settings.get().trainer_dir = NO_USER
    assert settings.get().effective_export_dir().name == 'configs'
    assert bridge.install_from(Path(NO_USER)) is None
    assert [p.name for p in common.parse_folders(NO_USER)] == ['data']
    assert [p.name for p in common.run_roots(NO_USER)][-2:] == ['data', 'data']


def test_good_entries_next_to_bad_ones_are_kept(cfg_dir):
    store(cfg_dir, run_roots=[5, 'D:/runs'], last={'model': ['x'], 'goal': 'quick', 'vram_gb': 24, 'folders': [1, 'a']})
    s = settings.get()
    assert s.run_roots == ['D:/runs']
    assert s.last == {'goal': 'quick', 'vram_gb': 24, 'folders': ['a']}


# ---------------------------------------------------------------------------------------------------------------------
# shell-3 and shell-4: a proxy set for this PC is not asked for 127.0.0.1
# ---------------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def http_server(answer):
    """A local web server; answer(path) -> (status, body)."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = answer(self.path)
            self.send_response(status)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


@pytest.fixture(params=[502, 200])
def proxy(request, monkeypatch):
    """http_proxy points at a proxy which answers everything itself (an error, or a page of its own)."""
    with http_server(lambda path: (request.param, b'<html>proxy</html>')) as port:
        for name in ('no_proxy', 'NO_PROXY', 'HTTP_PROXY', 'all_proxy', 'ALL_PROXY'):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv('http_proxy', f'http://127.0.0.1:{port}')
        monkeypatch.setattr(urllib.request, '_opener', None)  # urlopen keeps the proxies of its first use
        yield port


def _our_app(path):
    if path == app_main.PING_PATH:
        return 200, json.dumps({'app': app_main.APP_NAME}).encode()
    if path == rulz_tray.STATUS_PATH:
        return 200, json.dumps({'busy': True, 'what': 'x', 'urls': []}).encode()
    return 404, b''


def test_the_running_app_is_found_past_a_proxy(proxy):
    with http_server(_our_app) as port:
        assert app_main._already_running(port) is True
        assert rulz_tray.is_our_app(port) is True
        assert rulz_tray.fetch_status(port)['busy'] is True
        assert rulz_tray.http_answers(rulz_tray.local_url(port, '/missing')) is True  # any status is an answer


def test_a_free_port_is_free_past_a_proxy(proxy):
    port = free_port()
    assert rulz_tray.http_answers(rulz_tray.local_url(port, rulz_tray.STATUS_PATH), 1.0) is False
    assert rulz_tray.is_our_app(port) is False
    assert bridge.webui_running(port) is False


def test_the_trainer_webui_is_found_past_a_proxy(proxy):
    with http_server(lambda path: (200, b'ok')) as port:
        assert bridge.webui_running(port) is True


# ---------------------------------------------------------------------------------------------------------------------
# shell-5 and shell-6: library versions and the Python version
# ---------------------------------------------------------------------------------------------------------------------

def _depcheck():
    return importlib.import_module('rulz_optimizer.depcheck')


def test_depcheck_looks_at_versions():
    depcheck = _depcheck()
    lines = depcheck.read_requirements()
    have = {'nicegui': '4.2.0', 'pyyaml': '6.0.2', 'pillow': '13.0.0'}
    assert depcheck.problem(lines, have.get, lambda: True) is None  # pystray is optional
    for name, version in (('nicegui', '3.9.1'), ('nicegui', '2.24.0'), ('nicegui', '5.0'), ('nicegui', None),
                          ('nicegui', '4.0.0rc1'), ('pillow', '9.5.0'), ('pillow', '12.3.0'), ('pyyaml', '5.4.1')):
        assert depcheck.problem(lines, {**have, name: version}.get, lambda: True), (name, version)
    assert depcheck.problem(lines, have.get, lambda: False)  # installed, but broken


def test_the_stated_python_is_enough_for_nicegui():
    stated = tomllib.loads((APP / 'pyproject.toml').read_text(encoding='utf-8'))['project']['requires-python']

    def lower(spec):
        return tuple(int(n) for n in re.search(r'>=\s*(\d+)\.(\d+)', spec).groups())

    assert lower(stated) >= lower(metadata.metadata('nicegui')['Requires-Python'])


posix = pytest.mark.skipif(sys.platform == 'win32' or not shutil.which('bash'), reason='needs bash and symlinks')

_FAKE_PYTHON = '''#!/bin/bash
# stands in for {name}: Python {version}; what it was asked to run goes to a log
echo "{name}: $*" >> "{log}"
case "$*" in
  -V) echo "Python {version}" ;;
  "-m venv "*) mkdir -p "$3/bin"; cp "{fresh}" "$3/bin/python"; echo new > "$3/made" ;;
  "-m pip --version") [ ! -e "{libs}/no-pip" ] ;;
  "-m ensurepip --upgrade") rm -f "{libs}/no-pip" ;;
  "-m pip install --upgrade pip") exit {pip} ;;
  "-m pip install -r requirements.txt") exit {pip} ;;
  "-m rulz_optimizer.depcheck") PYTHONPATH="{libs}" exec "{python}" "$@" ;;
  "-c import sys;"*) PYTHONPATH="{libs}" exec "{python}" -c "import sys; sys.version_info = {info}; $2" ;;
  "-c "*) PYTHONPATH="{libs}" exec "{python}" "$@" ;;
esac
'''


class LinuxStart:
    """A copy of start-linux.sh and the package, with stand-ins for Python and pip."""

    def __init__(self, tmp):
        self.app, self.log, self.libs = tmp / 'my app', tmp / 'log.txt', tmp / 'libs'
        self.app.mkdir()
        self.libs.mkdir()
        for name in ('start-linux.sh', 'requirements.txt'):
            shutil.copy(APP / name, self.app / name)
        shutil.copytree(APP / 'rulz_optimizer', self.app / 'rulz_optimizer', ignore=shutil.ignore_patterns('__pycache__'))
        self.venv = self.app / '.venv-linux'

    def python(self, path, version, pip=0):
        path.parent.mkdir(parents=True, exist_ok=True)
        info = tuple(int(n) for n in version.split('.')) + ('final', 0)
        name = 'venv' if self.venv in path.parents or path.name == 'fresh' else 'system'
        path.write_text(_FAKE_PYTHON.format(name=name, version=version, info=info, log=self.log, libs=self.libs, pip=pip,
                                            fresh=self.app.parent / 'fresh', python=sys.executable), encoding='utf-8')
        path.chmod(0o755)
        return path

    def installed_nicegui(self, version):
        info = self.libs / f'nicegui-{version}.dist-info'
        info.mkdir()
        (info / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: nicegui\nVersion: {version}\n', encoding='utf-8')

    def run(self, python):
        env = {**os.environ, 'PYTHON': str(python), 'PYTHONDONTWRITEBYTECODE': '1'}
        done = subprocess.run(['bash', str(self.app / 'start-linux.sh'), '--no-browser'], cwd=str(self.app.parent), env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        lines = self.log.read_text(encoding='utf-8').splitlines() if self.log.exists() else []
        return done, lines


@posix
def test_linux_start_updates_old_libraries(tmp_path):
    start = LinuxStart(tmp_path)
    start.installed_nicegui('3.9.0')
    start.python(start.venv / 'bin' / 'python', '3.12.1')
    done, lines = start.run(start.python(tmp_path / 'py', '3.12.1'))
    assert done.returncode == 0, done.stderr
    assert 'venv: -m pip install -r requirements.txt' in lines
    assert lines[-1] == 'venv: -m rulz_optimizer --no-browser'


@posix
def test_linux_start_leaves_good_libraries_alone_and_starts_offline_with_old_ones(tmp_path):
    good = LinuxStart(tmp_path)
    good.python(good.venv / 'bin' / 'python', '3.12.1', pip=1)
    done, lines = good.run(good.python(tmp_path / 'py', '3.12.1'))
    assert done.returncode == 0 and not any('pip' in line for line in lines)
    good.installed_nicegui('3.9.0')  # now too old, and pip cannot reach anything
    done, lines = good.run(tmp_path / 'py')
    assert done.returncode == 0 and lines[-1] == 'venv: -m rulz_optimizer --no-browser'
    (good.libs / 'nicegui.py').write_text('raise ImportError("broken")', encoding='utf-8')
    good.log.unlink()
    done, lines = good.run(tmp_path / 'py')
    assert done.returncode != 0 and 'venv: -m rulz_optimizer --no-browser' not in lines


@posix
@pytest.mark.parametrize('old_venv', [False, True])
def test_linux_start_refuses_an_old_python(tmp_path, old_venv):
    start = LinuxStart(tmp_path)
    if old_venv:
        start.python(start.venv / 'bin' / 'python', '3.10.12')
    done, lines = start.run(start.python(tmp_path / 'py', '3.10.12'))
    assert done.returncode != 0
    assert not any('-m venv' in line or 'pip' in line or line.endswith('-m rulz_optimizer --no-browser') for line in lines)
    assert start.venv.exists() is old_venv  # nothing half-made, and nothing deleted without a replacement


@posix
def test_linux_start_remakes_a_venv_of_an_old_python(tmp_path):
    start = LinuxStart(tmp_path)
    start.python(start.venv / 'bin' / 'python', '3.10.12')
    start.python(tmp_path / 'fresh', '3.13.0')
    done, lines = start.run(start.python(tmp_path / 'py', '3.13.0'))
    assert done.returncode == 0, done.stderr
    assert (start.venv / 'made').exists()
    assert lines[-1] == 'venv: -m rulz_optimizer --no-browser'


# ---------------------------------------------------------------------------------------------------------------------
# shell-7 and shell-11: listen address and port
# ---------------------------------------------------------------------------------------------------------------------

class Reached(Exception):
    """main() went on to start the server."""


@pytest.fixture
def no_server(monkeypatch):
    def stop(*_args, **_kwargs):
        raise Reached
    monkeypatch.setattr(app_main.hostcheck, 'install', stop)


@contextlib.contextmanager
def busy_port_near_the_end(first=65507):
    with contextlib.ExitStack() as stack:
        for port in range(65535, first - 1, -1):
            s = stack.enter_context(contextlib.closing(socket.socket()))
            try:
                s.bind(('127.0.0.1', port))
            except OSError:
                continue
            s.listen()
            yield port
            return
        pytest.skip('no port near 65535 can be opened here')


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('host', ['192.0.2.1', 'no-such-host.invalid'])  # an address no PC has; a name nobody has
def test_an_address_this_pc_does_not_have_is_refused_at_once(monkeypatch, capsys, no_server, strict, host):
    asked = []
    monkeypatch.setattr(app_main, '_already_running', lambda *a, **k: asked.append(a) or False)
    if strict:
        monkeypatch.setenv('RULZ_STRICT_PORT', '1')
    real = socket.socket.bind
    if host.endswith('.invalid'):  # no DNS question from a test
        def bind(self, address):
            if address[0] == host:
                raise socket.gaierror(socket.EAI_NONAME, 'unknown name')
            return real(self, address)
        monkeypatch.setattr(socket, 'socket', type('S', (socket.socket,), {'bind': bind}))
    with pytest.raises(SystemExit) as end:
        app_main.main(['--no-browser', '--host', host, '--port', str(8775)])
    assert end.value.code not in (0, None)
    assert not asked  # no port was taken for busy
    assert host in capsys.readouterr().err


def test_a_busy_port_near_the_end_of_the_range(monkeypatch, no_server):
    monkeypatch.setattr(app_main, '_already_running', lambda *a, **k: False)
    with busy_port_near_the_end() as port:
        argv = ['--no-browser', '--host', '127.0.0.1', '--port', str(port)]
        with pytest.raises(Reached):
            app_main.main(argv)
        monkeypatch.setenv('RULZ_STRICT_PORT', '1')
        with pytest.raises(SystemExit) as end:
            app_main.main(argv)
        assert end.value.code == 1


@pytest.mark.parametrize('port', ['70000', '-1', '65536', 'x'])
def test_a_port_that_is_none_is_a_usage_error(no_server, port):
    with pytest.raises(SystemExit) as end:
        app_main.main(['--no-browser', f'--port={port}'])
    assert end.value.code == 2


@pytest.mark.parametrize('port, used', [(True, 8775), (70000, 8775), (-5, 8775), (65535, 65535), (9000, 9000)])
def test_a_saved_port_that_is_none_falls_back(cfg_dir, port, used):
    store(cfg_dir, port=port)
    assert settings.get().port == used and type(settings.get().port) is int


# ---------------------------------------------------------------------------------------------------------------------
# shell-9 and shell-10
# ---------------------------------------------------------------------------------------------------------------------

def test_newer_model_settings_of_a_base_config_are_kept():
    rec = recommend.recommend(load(APP / 'knowledge'), 'krea2', None, recommend.Goals())
    cfg = export.build_config(rec, 'job', {'nvfp4_fused_lora': True, 'nvfp4_stabilizer_rank': 32})
    assert cfg.get('nvfp4_fused_lora') is True and cfg.get('nvfp4_stabilizer_rank') == 32


@pytest.mark.skipif(not (TRAINER / 'rulztrainer' / 'config.py').is_file(), reason='the trainer is not next to this app')
def test_every_quantisation_setting_of_the_trainer_is_known():
    text = (TRAINER / 'rulztrainer' / 'config.py').read_text(encoding='utf-8')
    body = text[text.index('class TrainConfig'):]
    names = set(re.findall(r'^    ((?:int8|nvfp4)_\w+)\s*:', body, re.M))
    assert names and names <= set(MODEL_KEYS)


def test_a_copy_to_comfyui_counts_as_busy(monkeypatch):
    seen = []

    async def now(fn, *args, **kwargs):
        seen.append(common.rulz_status()['busy'])
        return {'ok': True}

    monkeypatch.setattr(common.run, 'io_bound', now)
    assert asyncio.run(common.io(bridge.comfy_copy, None, Path('a'), 'b', 'new')) == {'ok': True}
    assert seen == [True] and common.rulz_status()['busy'] is False


def test_a_choice_that_could_not_be_written_is_written_next_time(cfg_dir, monkeypatch):
    real = settings.os.replace
    def locked(*_args):
        raise PermissionError('in use')
    monkeypatch.setattr(settings.os, 'replace', locked)
    settings.remember('model', 'krea2')
    monkeypatch.setattr(settings.os, 'replace', real)
    settings.remember('model', 'krea2')
    settings.reset()
    assert settings.get().last['model'] == 'krea2'
