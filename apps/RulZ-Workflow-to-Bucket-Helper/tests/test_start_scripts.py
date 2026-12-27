"""setup.bat (Windows) and run.sh (Linux) on an environment whose making was cut off."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).parents[1]
WINDOWS = os.name == "nt"


def setup(tmp_path, **env):
    """Run this system's setup in a copy of the app that needs no packages, so nothing is downloaded."""
    app = tmp_path / "app"
    app.mkdir(exist_ok=True)
    shutil.copy(APP / ("setup.bat" if WINDOWS else "run.sh"), app)
    (app / "requirements.txt").write_text("# nothing\n")
    cmd = ["cmd", "/d", "/c", "setup.bat"] if WINDOWS else ["bash", "run.sh", "--setup"]
    e = {k: v for k, v in os.environ.items() if k != "WF2BUCKET_VENV"}
    return subprocess.run(cmd, cwd=app, env={**e, **env}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)


def test_an_environment_without_pip_is_repaired(tmp_path):
    # the window was closed while the environment was made: Python was there, pip was not, and every start failed
    venv = tmp_path / "app" / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    r = setup(tmp_path, **({} if WINDOWS else {"WF2BUCKET_VENV": str(venv)}))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no working pip" in r.stdout and "Setup done." in r.stdout
    python = venv / ("Scripts/python.exe" if WINDOWS else "bin/python")
    assert subprocess.run([python, "-m", "pip", "--version"], capture_output=True).returncode == 0
    assert "no working pip" not in setup(tmp_path, **({} if WINDOWS else {"WF2BUCKET_VENV": str(venv)})).stdout


@pytest.mark.skipif(WINDOWS, reason="run.sh is the Linux starter")
def test_an_environment_that_cannot_be_repaired_is_made_again_unless_the_user_chose_the_folder(tmp_path):
    def broken(venv):
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("#!/bin/sh\nexit 1\n")
        (venv / "bin" / "python").chmod(0o755)
        (venv / "mine.txt").write_text("keep")
        return venv
    chosen = broken(tmp_path / "chosen")
    r = setup(tmp_path, WF2BUCKET_VENV=str(chosen))
    assert r.returncode == 1 and "Delete that folder" in r.stderr and (chosen / "mine.txt").exists()
    own = broken(tmp_path / "home" / ".venvs" / "comfy-wf2bucket")
    r = setup(tmp_path, HOME=str(tmp_path / "home"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (own / "mine.txt").exists() and (own / "bin" / "pip").exists()
