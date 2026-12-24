"""The install scripts and run_webui.bat, really run in a copy of the app folder: install.bat on Windows, install.sh
elsewhere. pip, torch and gguf are stand-ins on PYTHONPATH (nothing is downloaded), and git gets a small local repository
in place of llama.cpp's."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
SCRIPT = "install.bat" if WINDOWS else "install.sh"
VENV_PY = "venv/Scripts/python.exe" if WINDOWS else "venv/bin/python"
CONVERTERS = ("convert_lora_to_gguf.py", "convert_hf_to_gguf.py")

pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="needs git")

PIP = '''
import os, pathlib, sys
args = sys.argv[1:]
with open(os.environ["PIP_LOG"], "a", encoding="utf-8") as f:
    f.write(" ".join(args) + "\\n")
if args == ["--version"]:  # whether the venv has a pip of its own
    sys.exit(0 if any(pathlib.Path(sys.prefix).glob("**/site-packages/pip/__init__.py")) else 1)
if "-e" in args:
    sys.exit(0 if pathlib.Path(args[-1]).is_dir() else 1)
'''
TORCH = '''
class version: cuda = "13.0"
class cuda:
    is_available = staticmethod(lambda: False)
    device_count = staticmethod(lambda: 0)
__version__ = "2.16.0+cu130"
'''
GGUF = '''
import os
if os.environ.get("NO_GGUF"):
    raise ImportError("its folder is gone")
'''


def git(*args, cwd):
    out = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=cwd, check=True,
                         capture_output=True, text=True)
    return out.stdout.strip()


def repo(folder: Path, text: str) -> str:
    (folder / "gguf-py").mkdir(parents=True)
    for name in CONVERTERS:
        (folder / name).write_text(text, encoding="utf-8")
    (folder / "gguf-py" / "pyproject.toml").write_text("", encoding="utf-8")
    git("init", "-q", cwd=folder)
    git("add", ".", cwd=folder)
    git("commit", "-q", "-m", "x", cwd=folder)
    return git("rev-parse", "HEAD", cwd=folder)


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """An app folder with the real script (only the pinned commit differs), and a venv that has no pip."""
    root = tmp_path_factory.mktemp("install")
    app = root / "app folder"  # (a space, as in many Windows paths)
    app.mkdir()
    sha = repo(root / "upstream", "new")
    text = (APP / SCRIPT).read_bytes()
    assert text.count(b"d141011c25781519123be51019441cd710260cb2") == 1
    (app / SCRIPT).write_bytes(text.replace(b"d141011c25781519123be51019441cd710260cb2", sha.encode()))
    (app / SCRIPT).chmod(0o755)
    shutil.copy(APP / "requirements.txt", app)
    stubs = root / "stubs"
    (stubs / "pip").mkdir(parents=True)
    (stubs / "pip" / "__init__.py").write_text("", encoding="utf-8")
    (stubs / "pip" / "__main__.py").write_text(PIP, encoding="utf-8")
    (stubs / "torch.py").write_text(TORCH, encoding="utf-8")
    (stubs / "gguf.py").write_text(GGUF, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(app / "venv")], check=True)
    return {"root": root, "app": app, "stubs": stubs}


def without(program: str, tmp_path: Path) -> str:
    """A PATH on which `program` is not found and everything else is."""
    keep = []
    for i, d in enumerate(d for d in os.environ["PATH"].split(os.pathsep) if d and Path(d).is_dir()):
        if not any(Path(d).glob(f"{program}*")):
            keep.append(d)
        elif not WINDOWS:  # /usr/bin holds everything else too: the same folder without the program
            tools = tmp_path / f"bin{i}"
            tools.mkdir()
            for exe in Path(d).iterdir():
                if not exe.name.startswith(program):
                    (tools / exe.name).symlink_to(exe)
            keep.append(str(tools))
    return os.pathsep.join(keep)


def install(box, *, online=True, path=None, **env):
    log = box["root"] / "pip.log"
    log.write_text("", encoding="utf-8")
    source = box["root"] / ("upstream" if online else "unreachable")
    env = {**os.environ, "PATH": path or os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
           "PYTHONPATH": str(box["stubs"]), "PIP_LOG": str(log), "PYTHONDONTWRITEBYTECODE": "1",
           "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"url.{source.as_uri()}.insteadOf",
           "GIT_CONFIG_VALUE_0": "https://github.com/ggml-org/llama.cpp", **env}
    script = box["app"] / SCRIPT
    done = subprocess.run(["cmd", "/c", str(script)] if WINDOWS else ["bash", str(script)], env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=600)
    return done.returncode, done.stdout + done.stderr, log.read_text(encoding="utf-8")


def old_checkout(box) -> Path:
    llama = box["app"] / "llama.cpp"
    remove(llama)
    repo(llama, "old")
    return llama


def remove(folder: Path):
    def writable(func, path, _exc):  # git's object files are read-only, which Windows refuses to delete
        os.chmod(path, 0o700)
        func(path)

    if folder.exists():
        shutil.rmtree(folder, onexc=writable)


def leftovers(box):
    return [p.name for p in box["app"].iterdir() if p.name.startswith("llama.cpp.")]


def test_a_venv_without_pip_is_repaired_and_llama_cpp_is_downloaded(box):
    remove(box["app"] / "llama.cpp")
    code, out, pip = install(box)
    assert code == 0 and "Install complete" in out, out
    assert "no working pip: repairing it" in out
    assert any((box["app"] / "venv").glob("**/site-packages/pip/__init__.py"))
    assert "install --upgrade pip wheel setuptools" in pip
    assert (box["app"] / "llama.cpp" / CONVERTERS[0]).read_text(encoding="utf-8") == "new" and not leftovers(box)
    assert "gguf-py" in pip and "install gguf" not in pip
    code, out, _ = install(box, online=False)  # up to date: no download is needed, and nothing is repaired
    assert code == 0 and "repairing" not in out and "could not be updated" not in out, out


def test_a_failed_update_keeps_the_llama_cpp_that_works(box):
    llama = old_checkout(box)
    code, out, pip = install(box, online=False)
    assert code == 0 and "keeping the version that is here" in out, out
    assert (llama / CONVERTERS[0]).read_text(encoding="utf-8") == "old" and not leftovers(box)
    assert "gguf-py" in pip  # gguf is still installed from that folder


def test_an_update_replaces_the_old_llama_cpp(box):
    llama = old_checkout(box)
    code, out, _ = install(box)
    assert code == 0, out
    assert (llama / CONVERTERS[0]).read_text(encoding="utf-8") == "new" and not leftovers(box)


def test_without_git_a_working_llama_cpp_is_kept(box, tmp_path):
    llama = old_checkout(box)
    code, out, _ = install(box, path=without("git", tmp_path))
    assert code == 0 and "git was not found" in out and "keeping the one that is here" in out, out
    assert (llama / CONVERTERS[0]).is_file()


def test_the_pypi_gguf_is_forced_when_the_installed_one_does_not_import(box):
    remove(box["app"] / "llama.cpp")
    code, out, pip = install(box, online=False, NO_GGUF="1")
    assert code == 0 and "GGUF export needs a llama.cpp folder" in out, out
    assert "install gguf\n" in pip and "--force-reinstall --no-deps gguf" in pip
    assert not (box["app"] / "llama.cpp").exists() and not leftovers(box)
    _, _, pip = install(box, online=False)
    assert "--force-reinstall" not in pip


def test_a_missing_python_is_named(box, tmp_path):
    venv, aside = box["app"] / "venv", box["app"] / "venv-aside"
    venv.rename(aside)
    try:
        code, out, _ = install(box, path=without("python", tmp_path))
    finally:
        aside.rename(venv)
    assert code == 1 and "Python 3.12 or newer" in out, out


@pytest.mark.skipif(not WINDOWS, reason="run_webui.bat needs Windows")
def test_run_webui_bat_checks_the_port(box):
    app = box["app"]
    shutil.copy(APP / "run_webui.bat", app)
    (app / "webui.py").write_text("import sys\nprint('ARGS', sys.argv[1:])\n", encoding="utf-8")
    assert (app / VENV_PY).is_file()

    def run(*args):
        done = subprocess.run(["cmd", "/c", str(app / "run_webui.bat"), *args], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=120)
        return done.returncode, done.stdout + done.stderr

    for bad in ("abc", "-console", "78x90"):
        code, out = run(bad)
        assert code == 1 and "The port must be a number" in out and "ARGS" not in out, out
    code, out = run("7999", "--console")
    assert code == 0 and "ARGS ['--port', '7999', '--open']" in out, out
    code, out = run("--console")
    assert code == 0 and "ARGS ['--port', '7890', '--open']" in out, out
