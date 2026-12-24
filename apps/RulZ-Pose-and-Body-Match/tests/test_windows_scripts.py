"""install.bat and build.ps1, run for real on Windows with stand-ins: small fake wheels instead of
PyTorch (no download, no index) and a fake PyInstaller. Nothing is installed outside tmp_path."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="runs Windows scripts")
APP = Path(__file__).resolve().parents[1]
NTSTATUS = -1073741819  # what a crash in a DLL leaves in ERRORLEVEL


def _wheel(folder: Path, name: str, version: str, code: str) -> None:
    folder.mkdir(exist_ok=True)
    info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(folder / f"{name}-{version}-py3-none-any.whl", "w") as z:
        z.writestr(f"{name}/__init__.py", code)
        z.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        z.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        z.writestr(f"{info}/RECORD", "")


def _torch(version: str) -> str:
    return (f"__version__ = '{version}+cu130'\n"
            "class version: cuda = '13.0'\n"
            "class cuda: is_available = staticmethod(lambda: False)\n")


@pytest.fixture
def installer(tmp_path):
    """run(*args) -> (exit code, output): install.bat in its own folder. It ends at requirements.txt,
    which names a package that does not exist, so it never gets past the PyTorch part."""
    app, wheels = tmp_path / "app & more", tmp_path / "wheels"
    app.mkdir()
    shutil.copy(APP / "install.bat", app)
    (app / "requirements.txt").write_text("no-such-package-posematch\n", encoding="ascii")
    for version in ("2.10.0", "2.16.0"):
        _wheel(wheels, "torch", version, _torch(version))
    _wheel(wheels, "torchvision", "0.25.0", "")

    def run(*args, path=os.environ["PATH"]):
        env = dict(os.environ, PATH=path, PIP_NO_INDEX="1", PIP_FIND_LINKS=str(wheels), PIP_DISABLE_PIP_VERSION_CHECK="1",
                   POSEMATCH_NO_PAUSE="1")
        done = subprocess.run(["cmd", "/d", "/c", "install.bat", *args], cwd=app, env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=300)
        return done.returncode, done.stdout + done.stderr

    run.app = app
    run.python = app / ".venv" / "Scripts" / "python.exe"
    return run


def _installed(python: Path) -> str:
    code = "import importlib.metadata as m; print(m.version('torch'))"
    return subprocess.run([python, "-c", code], capture_output=True, text=True).stdout.strip()


def test_install_repairs_pip_and_keeps_pytorch_in_range(installer):
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", installer.app / ".venv"], check=True)
    marker = installer.app / ".venv" / "kept.txt"
    marker.write_text("x")
    code, out = installer()
    assert "has no working pip" in out and marker.exists(), out  # repaired, not built again
    assert _installed(installer.python) == "2.10.0", out  # not 2.16, though it is there
    assert "no-such-package-posematch" in out and code != 0
    assert not list(installer.app.glob("2.16*")), "the < in the range was read as a redirect"

    code, out = installer()  # again: kept
    assert "already installed; skipping the PyTorch download" in out, out
    code, out = installer("https://example.invalid/whl")  # a given index: installed again
    assert "Successfully installed torch-2.10.0" in out, out

    # a PyTorch that crashes while it is imported is not "already installed"
    init = next((installer.app / ".venv").rglob("site-packages/torch/__init__.py"))
    init.write_text(f"import os\nos._exit({NTSTATUS})\n", encoding="ascii")
    code, out = installer()
    assert "skipping the PyTorch download" not in out, out


def _report_version(venv: Path, major: int, minor: int) -> None:
    """From now on the Python of this venv says that it is another version (venv --clear undoes it)."""
    (venv / "Lib" / "site-packages" / "sitecustomize.py").write_text(
        "import collections, sys\n"
        "fake = collections.namedtuple('version_info', 'major minor micro releaselevel serial')\n"
        f"sys.version_info = fake({major}, {minor}, 0, 'final', 0)\n", encoding="ascii")


def test_install_rebuilds_a_venv_of_an_unsupported_python(installer):
    venv = installer.app / ".venv"
    subprocess.run([sys.executable, "-m", "venv", venv], check=True)  # its pip works: only the version is wrong
    _report_version(venv, 3, 15)
    marker = venv / "old.txt"
    marker.write_text("x")
    code, out = installer()
    assert "building .venv again" in out and not marker.exists(), out
    assert _installed(installer.python) == "2.10.0", out  # the new one was used


def test_install_takes_only_a_supported_python(installer, tmp_path):
    other = tmp_path / "other"  # the only Python on PATH; without C:\Windows there is no real py launcher
    subprocess.run([sys.executable, "-m", "venv", other], check=True)
    path = f"{other / 'Scripts'};{os.path.join(os.environ['SystemRoot'], 'System32')}"
    for minor in (11, 15):
        _report_version(other, 3, minor)
        code, out = installer(path=path)
        assert code == 1 and "Python 3.12, 3.13 or 3.14 was not found" in out, out
        assert not (installer.app / ".venv").exists(), out
    (other / "Lib" / "site-packages" / "sitecustomize.py").unlink()

    # now with a py launcher that has 3.13 (really the Python of this test) and nothing else
    log = tmp_path / "py.log"
    _wheel(tmp_path / "launcher", "fakepy", "1.0", (
        "import os, subprocess, sys\n"
        "def main():\n"
        f"    with open({str(log)!r}, 'a') as f: f.write(' '.join(sys.argv[1:]) + '\\n')\n"
        "    if sys.argv[1] != '-3.13': return 103\n"
        "    os.environ.pop('__PYVENV_LAUNCHER__', None)\n"
        f"    return subprocess.call([{sys.executable!r}, *sys.argv[2:]])\n"))
    wheel = next((tmp_path / "launcher").glob("*.whl"))
    with zipfile.ZipFile(wheel, "a") as z:
        z.writestr("fakepy-1.0.dist-info/entry_points.txt", "[console_scripts]\npy = fakepy:main\n")
    subprocess.run([other / "Scripts" / "python.exe", "-m", "pip", "install", "--no-index", wheel], check=True)
    _report_version(other, 3, 15)
    code, out = installer(path=path)
    calls = log.read_text().splitlines()
    assert "-3.13 -m venv --clear .venv" in calls and not any(c.startswith("-3.14") for c in calls), (calls, out)
    assert _installed(installer.python) == "2.10.0", out


@pytest.fixture
def builder(tmp_path):
    """run(pyinstaller=, check=) -> (exit code, output): build.ps1 with a fake PyInstaller that ends
    with one exit code and a built program whose self-check ends with the other."""
    app = tmp_path / "app"
    (app / "packaging").mkdir(parents=True)
    (app / "packaging" / "posematch.spec").write_text("", encoding="ascii")
    shutil.copy(APP / "build.ps1", app)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", app / ".venv"], check=True)
    package = app / ".venv" / "Lib" / "site-packages" / "PyInstaller"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="ascii")
    (package / "__main__.py").write_text(
        "import os, shutil, sys\n"
        "from pathlib import Path\n"
        "stage = Path(sys.argv[sys.argv.index('--distpath') + 1]) / 'RulZ Pose and Body Match'\n"
        "stage.mkdir(parents=True)\n"
        "venv = Path(sys.prefix)\n"
        "for name in ('RulZ Pose and Body Match.exe', 'posematch.exe'):\n"
        "    shutil.copy(venv / 'Scripts' / 'python.exe', stage / name)\n"
        "shutil.copy(venv / 'pyvenv.cfg', stage)\n"
        "sys.exit(int(os.environ['FAKE_PYINSTALLER']))\n", encoding="ascii")
    # `posematch.exe self-check` is that python.exe running this file from the app folder
    (app / "self-check").write_text("import os, sys\nsys.exit(int(os.environ['FAKE_CHECK']))\n", encoding="ascii")

    def run(pyinstaller=0, check=0):
        env = dict(os.environ, FAKE_PYINSTALLER=str(pyinstaller), FAKE_CHECK=str(check))
        done = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "build.ps1"], cwd=app, env=env,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=300)
        return done.returncode, " ".join((done.stdout + done.stderr).split())

    return run


def test_build_stops_at_the_step_that_failed(builder):
    code, out = builder()
    assert code == 0 and "Built:" in out, out
    code, out = builder(pyinstaller=3)
    assert code != 0 and "Packaging failed" in out and "Built:" not in out, out
    code, out = builder(check=5)
    assert code != 0 and "exit code 5" in out and "Built:" not in out, out


def test_a_library_on_a_network_path_opens(tmp_path):
    from posematch.library import add_sources, connect_readonly

    data = tmp_path / "da ta"
    add_sources(data, "L", [tmp_path])
    drive, rest = os.path.splitdrive(str(data))
    shared = Path(f"\\\\localhost\\{drive[0]}${rest}")
    if not shared.exists():
        pytest.skip("this account cannot open its own drive over the network")
    connect_readonly(shared).close()
