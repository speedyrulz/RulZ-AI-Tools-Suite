"""Keeps every test away from the user's own profile: settings, Hugging Face login, vast.ai key, ssh files.

The environment is set here, at the top, before anything imports huggingface_hub or the app: huggingface_hub reads
HF_HOME and the token path when it is imported, so a fixture would come too late for those."""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(tempfile.mkdtemp(prefix='rulz-hf-tests-'))
atexit.register(shutil.rmtree, _ROOT, ignore_errors=True)

for _name in ('hf_home', 'xdg', 'home', 'appdata', 'localappdata', 'config'):
    (_ROOT / _name).mkdir()
os.environ['HF_HOME'] = str(_ROOT / 'hf_home')
os.environ['HF_TOKEN_PATH'] = str(_ROOT / 'hf_home' / 'token')
os.environ['XDG_CONFIG_HOME'] = str(_ROOT / 'xdg')
os.environ['HOME'] = str(_ROOT / 'home')
os.environ['USERPROFILE'] = str(_ROOT / 'home')
os.environ['APPDATA'] = str(_ROOT / 'appdata')
os.environ['LOCALAPPDATA'] = str(_ROOT / 'localappdata')
os.environ['RULZ_HF_CONFIG_DIR'] = str(_ROOT / 'config')
for _name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'VAST_API_KEY',
              'HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HF_XET_CACHE', 'HF_ENDPOINT'):  # caches would leave HF_HOME
    os.environ.pop(_name, None)

TEST_ROOT = _ROOT


@pytest.fixture(autouse=True)
def own_config_dir(monkeypatch, tmp_path):
    """Each test gets its own settings folder: whatever the app writes there (ssh known-hosts files...) stays in it."""
    monkeypatch.setenv('RULZ_HF_CONFIG_DIR', str(tmp_path / 'rulz-config'))


@pytest.fixture(autouse=True)
def nothing_remembered(monkeypatch, tmp_path):
    """What the app remembers for speed starts empty in each test, and the start-up check writes no stamp into the
    Python that runs the tests."""
    app = str(Path(__file__).resolve().parents[1])
    if app not in sys.path:
        sys.path.insert(0, app)
    from rulz_hf_manager import depcheck, hub, jobs, repo_guard, vast
    from rulz_hf_manager.ui import follows
    monkeypatch.setattr(depcheck, 'STAMP', tmp_path / 'depcheck-stamp')
    hub._listings_changed()
    vast._jobs_shared.clear()
    follows._following.clear()
    follows._asking = None
    jobs.manager.store._follows.clear()
    jobs.manager.store._over.clear()
    for name in ('_purges', '_writes', '_ended_badly', '_names', '_closed'):
        monkeypatch.setattr(repo_guard, name, type(getattr(repo_guard, name))())
    monkeypatch.setattr(repo_guard, 'on_change', None)


@pytest.fixture(autouse=True)
def transfers_in_process(monkeypatch):
    """A transfer runs in this process, where the tests' fakes are, and not in a child of its own. (The tests of the
    child put ``transfers.in_child`` back.)"""
    from rulz_hf_manager import transfers
    monkeypatch.setattr(transfers, 'execute', transfers.perform)


@pytest.fixture(autouse=True)
def no_vast_key_files(monkeypatch):
    """No vastai CLI key file is ever read. HOME is moved above, but in WSL ``_key_files`` also looks in the Windows
    home (``windows_home_in_wsl``), which holds the owner's real key: a test that reached the real list_instances would
    call vast.ai with it."""
    app = str(Path(__file__).resolve().parents[1])
    if app not in sys.path:
        sys.path.insert(0, app)
    from rulz_hf_manager import vast
    monkeypatch.setattr(vast, '_key_files', lambda: [])
