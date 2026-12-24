"""0.13.5: the launcher of this system, run for real with a venv of its own: an install that is complete starts the app
without pip, and one that lacks something runs pip (a stand-in here that fails, as without internet: no test installs
anything)."""
import os
import shutil
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path

import pytest

import rulz_model_library

APP = Path(__file__).resolve().parents[1]
WIN = sys.platform.startswith('win')


@pytest.fixture
def copy(tmp_path):
    """The app without its tests, and a venv that has nothing in it yet but a pip that only leaves a note."""
    app = tmp_path / 'the app'
    app.mkdir()
    shutil.copytree(APP / 'rulz_model_library', app / 'rulz_model_library', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('requirements.txt', 'start-linux.sh', 'start-windows.bat'):
        shutil.copy(APP / name, app / name)
    env = app / ('.venv' if WIN else '.venv-linux')
    venv.create(env, with_pip=False)
    site = env / 'Lib' / 'site-packages' if WIN else next((env / 'lib').glob('python*/site-packages'))
    (site / 'pip').mkdir()
    (site / 'pip' / '__init__.py').write_text('')
    (site / 'pip' / '__main__.py').write_text(
        'import sys\n'
        'if sys.argv[1:] == ["--version"]:\n    sys.exit(0)\n'  # pip itself is fine: the launcher keeps this environment
        f'open({str(tmp_path / "pip.txt")!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")\nsys.exit(1)\n')
    return app, site


def start(app):
    command = ['cmd', '/c', str(app / 'start-windows.bat'), '--console', '--version'] if WIN else \
        ['bash', str(app / 'start-linux.sh'), '--version']
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, cwd=app,
                          env={k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'VIRTUAL_ENV')})


def test_the_launcher_runs_pip_only_when_something_is_missing(copy, tmp_path):
    app, site = copy
    done = start(app)
    assert done.returncode == 1 and rulz_model_library.__version__ not in done.stdout
    asked = (tmp_path / 'pip.txt').read_text().splitlines()
    assert 'install -r requirements.txt' in asked

    (tmp_path / 'pip.txt').unlink()
    paths = {sysconfig.get_paths()['purelib'], sysconfig.get_paths()['platlib']}
    (site / 'here.pth').write_text('\n'.join(sorted(paths)) + '\n')  # the libraries this test runs with
    done = start(app)
    assert done.returncode == 0
    assert rulz_model_library.__version__ in done.stdout, done.stdout + done.stderr
    assert not (tmp_path / 'pip.txt').exists() and 'Installing' not in done.stdout

    # another version than asked for, and pip cannot help: the app starts with what is there
    (app / 'requirements.txt').write_text('nicegui>=99\n')
    done = start(app)
    assert 'install -r requirements.txt' in (tmp_path / 'pip.txt').read_text()
    assert done.returncode == 0 and 'starting with the installed ones' in done.stdout
    assert rulz_model_library.__version__ in done.stdout
