"""The fixes of December 2026 that depend on Windows itself, tried with the real thing (skipped elsewhere)."""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from conftest import ROOT
from rulz_comfy_launcher import detached, gpus
from rulz_comfy_launcher.model import ConfigStore, Profile

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")


def _hold(path):
    """Open the file so that nobody else can read, write or rename it. Returns the function that lets go."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = ctypes.c_void_p
    handle = kernel32.CreateFileW(ctypes.c_wchar_p(str(path)), 0x80000000, 0, None, 3, 0, None)
    assert handle not in (None, ctypes.c_void_p(-1).value)
    return lambda: kernel32.CloseHandle(ctypes.c_void_p(handle))


def _saved(path):
    store = ConfigStore(path)
    store.profiles = [Profile(name="A"), Profile(name="B")]
    store.save()
    return path.read_bytes()


def test_a_config_locked_for_a_moment_is_read(tmp_path):
    path = tmp_path / "config.json"
    _saved(path)
    timer = threading.Timer(0.3, _hold(path))
    timer.start()
    store = ConfigStore(path)
    store.load()
    timer.join()
    assert [p.name for p in store.profiles] == ["A", "B"] and store.load_error == ""


def test_a_config_that_stays_locked_is_left_alone(tmp_path):
    path = tmp_path / "config.json"
    before = _saved(path)
    let_go = _hold(path)
    store = ConfigStore(path)
    try:
        store.load()
        with pytest.raises(OSError, match="not overwritten"):
            store.save()
    finally:
        let_go()
    with pytest.raises(OSError, match="not overwritten"):
        store.save()
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_a_planted_nvidia_smi_is_not_found(tmp_path, monkeypatch):
    (tmp_path / "nvidia-smi.exe").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    assert shutil.which("nvidia-smi")          # a plain lookup finds one (the planted one comes first)
    found = gpus.find_nvidia_smi()
    assert found == "" or (os.path.isabs(found) and Path(found).parent != tmp_path)


def test_the_exit_code_of_a_real_process_is_read_signed():
    proc = subprocess.Popen([sys.executable, "-c", "import os; os._exit(-1)"])
    proc.wait(30)
    assert proc.poll() == 0xFFFFFFFF

    class Server:
        _win_exit, _popen, _handle = None, proc, None
    assert detached.DetachedInstance._windows_exit(Server()) == -1


def test_a_failed_start_from_source_shows_a_box(tmp_path):
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.is_file():
        pytest.skip("no pythonw.exe")
    shutil.copy(ROOT / "main.pyw", tmp_path / "main.pyw")
    package = tmp_path / "rulz_comfy_launcher"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "app.py").write_text("import a_module_that_is_not_installed\n")
    # The real pythonw runs the real main.pyw; only Windows' MessageBoxW is replaced, so no box lands on the desktop.
    (tmp_path / "run.py").write_text(
        "import ctypes, json, runpy\n"
        "def box(*args):\n"
        "    with open('box.json', 'w', encoding='utf-8') as out:\n"
        "        json.dump(args, out)\n"
        "ctypes.windll.user32.MessageBoxW = box\n"
        "runpy.run_path('main.pyw', run_name='__main__')\n", encoding="utf-8")
    assert subprocess.run([str(pythonw), "run.py"], cwd=tmp_path, timeout=30).returncode == 1
    owner, text, title, flags = json.loads((tmp_path / "box.json").read_text(encoding="utf-8"))
    assert (owner, title, flags) == (None, "RulZ ComfyUI Launcher", 0x10)   # the error icon
    assert "a_module_that_is_not_installed" in text
