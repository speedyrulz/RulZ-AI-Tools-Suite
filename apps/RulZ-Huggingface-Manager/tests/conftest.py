"""Keeps every test away from the user's own profile: settings, Hugging Face login, vast.ai key, ssh files.

The environment is set here, at the top, before anything imports huggingface_hub or the app: huggingface_hub reads
HF_HOME and the token path when it is imported, so a fixture would come too late for those."""

from __future__ import annotations

import atexit
import os
import shutil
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
