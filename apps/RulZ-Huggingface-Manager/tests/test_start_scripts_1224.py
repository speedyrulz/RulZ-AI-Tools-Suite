"""The start scripts themselves, run from a copy of the app in a folder with a space in its name (2026-12-23 audit).

pip and the tray program are stand-ins: nothing is downloaded and no icon appears. Each copy gets a small virtual
environment that borrows the libraries of the Python running the tests."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rulz_hf_manager import APP_NAME, __version__

APP = Path(__file__).resolve().parents[1]
WIN = sys.platform == 'win32'
STARTED = f'{APP_NAME} {__version__}'  # what --version prints
OLD = (3, 10, 12, 'final', 0)

windows = pytest.mark.skipif(not WIN, reason='start-windows.bat needs cmd.exe')
pytestmark = pytest.mark.skipif(not WIN and not shutil.which('bash'), reason='needs cmd.exe or bash')

TRAY = '''import json, os, sys
with open("tray.tmp", "w", encoding="utf-8") as fh:
    json.dump(sys.argv[1:], fh)
os.replace("tray.tmp", "tray.json")
'''
PIP = '''import pathlib, shutil, sys
here = pathlib.Path(__file__).resolve().parents[1]
with open(here / "pip-calls.txt", "a", encoding="utf-8") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\\n")
if (here / "offline").exists():
    sys.exit(1)
if "-r" in sys.argv:
    for old in here.glob("nicegui-*.dist-info"):
        shutil.rmtree(old)
'''


def make_venv(folder: Path, claims=None) -> Path:
    """A virtual environment without pip; ``claims``: the version its Python says it is. Returns its site-packages."""
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(folder)], check=True, capture_output=True,
                   stdin=subprocess.DEVNULL, timeout=120)
    site = folder / 'Lib' / 'site-packages' if WIN else next((folder / 'lib').glob('python*')) / 'site-packages'
    if claims:
        (site / 'claims.pth').write_text(f'import sys; sys.version_info = {claims!r}\n', encoding='utf-8')
    return site


def kill_tree(proc) -> None:
    if proc.poll() is None:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            if WIN:
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True, timeout=20)
        with contextlib.suppress(OSError):
            proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=20)


class Copy:
    def __init__(self, tmp: Path) -> None:
        self.tmp, self.app = tmp, tmp / 'my app'
        shutil.copytree(APP, self.app, ignore=shutil.ignore_patterns(
            'tests', 'docs', 'logs', '.venv*', '__pycache__', '.pytest_cache', '.nicegui'))
        (self.app / 'rulz_tray.py').write_text(TRAY, encoding='utf-8')
        self.venv = self.app / ('.venv' if WIN else '.venv-linux')
        self.config, self.python = tmp / 'config', Path(sys.executable)

    def add_venv(self, claims=None, pip=True) -> Path:
        site = self.site = make_venv(self.venv, claims)
        libs = [p for p in sys.path if p and 'site-packages' in p.lower() and Path(p).is_dir()]
        (site / 'borrowed.pth').write_text('\n'.join(libs) + '\n', encoding='utf-8')
        (site / 'pystray.py').write_text('', encoding='utf-8')
        (site / 'PIL').mkdir()
        (site / 'PIL' / '__init__.py').write_text('', encoding='utf-8')
        (site / 'pip').mkdir()
        (site / 'pip' / '__init__.py').write_text('' if pip else 'raise ImportError("half-made")\n', encoding='utf-8')
        (site / 'pip' / '__main__.py').write_text(PIP, encoding='utf-8')
        return site

    def old_nicegui(self) -> None:
        info = self.site / 'nicegui-4.0.0.dist-info'
        info.mkdir()
        (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: nicegui\nVersion: 4.0.0\n', encoding='utf-8')

    def pip_calls(self) -> list[str]:
        path = self.site / 'pip-calls.txt'
        return path.read_text(encoding='utf-8').splitlines() if path.exists() else []

    def tray_args(self, wait: float):
        """The tray's command line, or None when it was not started (looked for during ``wait`` seconds)."""
        path, end = self.app / 'tray.json', time.monotonic() + wait
        while not path.exists():
            if time.monotonic() > end:
                return None
            time.sleep(0.1)
        return json.loads(path.read_text(encoding='utf-8'))

    def saved(self, **values) -> None:
        self.config.mkdir()
        (self.config / 'settings.json').write_text(json.dumps(values), encoding='utf-8')

    def run(self, args: str = '', timeout: float = 120) -> str:
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith(('RULZ_', 'PYTHON', 'PIP_', 'PYTEST_', 'NICEGUI_'))
               and k.upper() not in ('PATH', 'VIRTUAL_ENV')}
        env.update(RULZ_HF_CONFIG_DIR=str(self.config), RULZ_BACKGROUND='1', PYTHONUNBUFFERED='1', PIP_NO_INDEX='1',
                   PYTHONIOENCODING='utf-8', PIP_DISABLE_PIP_VERSION_CHECK='1', PATH=os.environ['PATH'])
        if WIN:
            # Without C:\Windows, where the py launcher lives: the script then takes the Python of our choice.
            env['PATH'] = f'{self.python.parent};{Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32"}'
            command = f'cmd.exe /d /s /c ""{self.app / "start-windows.bat"}" {args}"'
        else:
            env['PYTHON'] = str(self.python)
            command = ['bash', str(self.app / 'start-linux.sh'), *args.replace('--console', '').split()]
        output = self.tmp / 'output.txt'
        with open(output, 'wb') as out:  # a file: a pipe would stay open as long as the tray lives
            proc = subprocess.Popen(command, cwd=str(self.tmp), env=env, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pytest.fail('The start script did not end: ' + output.read_text(encoding='utf-8', errors='replace')[-1500:])
            finally:
                kill_tree(proc)
        return output.read_text(encoding='utf-8', errors='replace')


@pytest.fixture
def copy(tmp_path):
    return Copy(tmp_path)


# ---------------------------------------------------------------- both scripts

def test_good_libraries_are_left_alone(copy):
    copy.add_venv()
    text = copy.run('--console --version')
    assert STARTED in text, text
    assert copy.pip_calls() == [] and copy.tray_args(0) is None


def test_old_libraries_are_updated(copy):
    copy.add_venv()
    copy.old_nicegui()
    text = copy.run('--console --version')
    assert STARTED in text, text
    assert any('-r requirements.txt' in c for c in copy.pip_calls())


def test_offline_it_starts_with_old_libraries_but_not_with_broken_ones(copy):
    site = copy.add_venv()
    copy.old_nicegui()
    (site / 'offline').write_text('', encoding='utf-8')
    text = copy.run('--console --version')
    assert copy.pip_calls() and STARTED in text and 'could not be updated' in text, text
    (site / 'nicegui.py').write_text('raise ImportError("broken")\n', encoding='utf-8')
    text = copy.run('--console --version')
    assert STARTED not in text, text


@pytest.mark.parametrize('old_venv', [False, True])
def test_a_too_old_python_is_refused_and_nothing_is_deleted(copy, old_venv):
    if old_venv:
        copy.add_venv(OLD)
        copy.old_nicegui()
    make_venv(copy.tmp / 'old python', OLD)
    copy.python = copy.tmp / 'old python' / ('Scripts/python.exe' if WIN else 'bin/python')
    text = copy.run('--console --version')
    assert '3.11' in text and STARTED not in text, text
    assert copy.venv.exists() is old_venv


@pytest.mark.parametrize('why', ['old Python', 'half-made', 'its Python is gone'])
def test_an_unusable_environment_is_made_again(copy, why):
    site = copy.add_venv(OLD if why == 'old Python' else None, pip=why != 'half-made')
    copy.old_nicegui()
    if why == 'its Python is gone':
        exe = copy.venv / ('Scripts/python.exe' if WIN else 'bin/python')
        exe.unlink()
    copy.run('--console --version', timeout=300)  # the real pip has no index here: the install itself fails
    assert (copy.venv / ('Scripts/python.exe' if WIN else 'bin/python')).is_file()
    assert not (site / 'borrowed.pth').exists()


# ---------------------------------------------------------------- Windows: the tray or this window

@windows
@pytest.mark.parametrize('args, host, port', [
    ('', None, '8765'), ('--host 0.0.0.0 --port 9123', None, '9123'), ('"--host=LOCALHOST" "--port=9124"', None, '9124'),
    ('--host 127.0.0.1', '192.0.2.7', '8765'),  # the option wins over the saved address
])
def test_the_tray_is_used_for_an_address_it_can_reach(copy, args, host, port):
    copy.add_venv()
    if host:
        copy.saved(host=host)
    text = copy.run(args)
    argv = copy.tray_args(60)
    assert argv is not None, text
    ours, app_args = argv[:argv.index('--')], argv[argv.index('--') + 1:]
    assert ours[ours.index('--port') + 1] == port and app_args[1:3] == ['-m', 'rulz_hf_manager']


@windows
@pytest.mark.parametrize('args', ['--version', '--help', '-h'])
def test_what_only_prints_is_shown_in_this_window(copy, args):
    copy.add_venv()
    text = copy.run(args)
    assert (STARTED if args == '--version' else 'usage:') in text, text
    assert copy.tray_args(0) is None


@windows
@pytest.mark.parametrize('args', ['--port abc', '"--port=abc"', '--port 12x'])
def test_a_port_that_is_no_number_is_named_in_this_window(copy, args):
    copy.add_venv()
    text = copy.run(args)
    assert 'invalid int value' in text and copy.tray_args(0) is None, text


@windows
@pytest.mark.parametrize('args, host', [('--host 192.0.2.7', None), ('"--host=192.0.2.7"', None), ('', '192.0.2.7')])
def test_an_address_the_tray_cannot_reach_runs_in_this_window(copy, args, host):
    copy.add_venv()
    if host:
        copy.saved(host=host)
    text = copy.run(args)
    assert 'the tray icon only works with' in text and 'Cannot listen on 192.0.2.7' in text, text
    assert copy.tray_args(0) is None
