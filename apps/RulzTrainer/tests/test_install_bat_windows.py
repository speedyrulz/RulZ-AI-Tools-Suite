"""install.bat run for real, with a stand-in pip that only writes down what it was asked (Windows only: cmd.exe)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="install.bat needs cmd.exe")


def _install(tmp_path: Path, *args: str) -> list[list[str]]:
    app, stubs, log = tmp_path / "app", tmp_path / "stubs", tmp_path / "pip.jsonl"
    (app / "scripts").mkdir(parents=True)
    (stubs / "pip").mkdir(parents=True)
    shutil.copy(ROOT / "install.bat", app)
    shutil.copy(ROOT / "scripts" / "torch_index.py", app / "scripts")
    (app / "scripts" / "fix_onnxruntime.py").write_text("")
    (app / "requirements.txt").write_text("")
    (stubs / "pip" / "__init__.py").write_text("")
    (stubs / "pip" / "__main__.py").write_text(
        "import json, os, sys\n"
        "with open(os.environ['PIP_LOG'], 'a') as f:\n    f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(app / "venv")], check=True)
    env = {**os.environ, "PYTHONPATH": str(stubs), "PIP_LOG": str(log)}
    out = subprocess.run(["cmd.exe", "/c", str(app / "install.bat"), *args], env=env, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    return [json.loads(x) for x in log.read_text().splitlines()]


def test_a_named_index_replaces_the_installed_build(tmp_path):
    url = "https://download.pytorch.org/whl/cu128"
    torch = [c for c in _install(tmp_path, url) if "torch>=2.9" in c]
    assert torch == [["install", "--upgrade", "--force-reinstall", "torch>=2.9", "torchvision", "--index-url", url]]


def test_without_an_index_nothing_is_forced(tmp_path):
    torch = [c for c in _install(tmp_path) if "torch>=2.9" in c]
    assert len(torch) == 1 and torch[0][:4] == ["install", "--upgrade", "torch>=2.9", "torchvision"]
    assert torch[0][5].startswith("https://download.pytorch.org/whl/")
