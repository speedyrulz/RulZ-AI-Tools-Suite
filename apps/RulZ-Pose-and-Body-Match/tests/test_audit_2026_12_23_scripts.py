"""Audit of 2026-12-23: the installer's Python range, the documents of the built folder, and where
nvidia-smi is looked for."""

from __future__ import annotations

import ast
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from posematch import gpu

APP = Path(__file__).resolve().parents[1]
_REAL_SMI = gpu._nvidia_smi_csv  # the conftest guard replaces it in every test


# -- install.bat: Python 3.12 to 3.14 (onnxruntime-gpu has no wheel for a newer one) ------------


def test_the_installers_python_range():
    text = (APP / "install.bat").read_text(encoding="ascii")
    checks = re.findall(r'"import sys; sys\.exit\((.+version_info.+)\)"', text)
    assert len(checks) == 2  # the Python on PATH and the one of an existing .venv
    for check in checks:
        accepted = [v for v in ((3, 11, 9), (3, 12, 0), (3, 12, 9), (3, 13, 1), (3, 14, 9), (3, 15, 0), (4, 0, 0))
                    if eval(check, {"sys": SimpleNamespace(version_info=v)}) == 0]
        assert accepted == [(3, 12, 0), (3, 12, 9), (3, 13, 1), (3, 14, 9)]
    assert "for %%V in (3.12 3.13 3.14) do" in text
    assert "py -3 " not in text  # it would take the newest Python
    assert 'requires-python = ">=3.12,<3.15"' in (APP / "pyproject.toml").read_text(encoding="utf-8")


def test_the_installer_checks_the_version_of_an_existing_venv_before_its_pip():
    text = (APP / "install.bat").read_text(encoding="ascii")
    check = text.index('".venv\\Scripts\\python.exe" -c "import sys; sys.exit(')
    assert text.index("PY_BASE=python") < check < text.index('".venv\\Scripts\\python.exe" -m pip')


# -- packaging/posematch.spec ------------------------------------------------------------------


def test_the_built_folder_gets_the_apps_own_license():
    text = (APP / "packaging" / "posematch.spec").read_text(encoding="utf-8")
    documents = ast.literal_eval(re.search(r"^for document in (\(.*\)):$", text, re.M)[1])
    assert set(documents) == {"README.md", "LICENSE", "LOGO-NOTICE.md", "THIRD_PARTY_NOTICES.md"}
    assert all((APP / name).is_file() for name in documents)


# -- nvidia-smi: never from the current folder ---------------------------------------------------


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A made-up Windows PC whose current folder holds a planted nvidia-smi.exe."""
    pictures = tmp_path / "pictures"
    pictures.mkdir()
    (pictures / "nvidia-smi.exe").write_bytes(b"")
    monkeypatch.chdir(pictures)
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "Program Files"))
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(tmp_path / "tools")]))

    def find() -> str:
        with monkeypatch.context() as m:
            m.setattr(os, "name", "nt")
            return gpu._nvidia_smi_path()

    return tmp_path, find


def test_nvidia_smi_is_found_by_its_full_path(pc):
    root, find = pc
    system32 = root / "Windows" / "System32" / "nvidia-smi.exe"
    assert find() == str(system32)  # none installed: this path, not the planted file
    old = root / "Program Files" / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
    for exe in (root / "tools" / "nvidia-smi.exe", old, system32):  # each one goes before the last
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"")
        assert find() == str(exe)


def test_nvidia_smi_starts_what_was_found(monkeypatch):
    started = []

    def run(cmd, **kwargs):
        started.append(cmd[0])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(gpu, "_nvidia_smi_path", lambda: "/full/path/nvidia-smi")
    _REAL_SMI()
    assert started == ["/full/path/nvidia-smi"]


@pytest.mark.skipif(os.name == "nt", reason="the other systems")
def test_nvidia_smi_keeps_its_plain_name_elsewhere():
    assert gpu._nvidia_smi_path() == "nvidia-smi"


def test_the_build_takes_the_compiled_operators_of_torchvision():
    """torchvision 0.29 renamed _C to _C_stable, which PyInstaller's hook does not know: without this
    line the built app cannot run the NLF model. The names are those of the Windows wheels."""
    spec = (APP / "packaging" / "posematch.spec").read_text(encoding="utf-8")
    start = spec.index("vision_dist = distribution('torchvision')")
    lines = spec[start:spec.index("\n\n", start)]

    class Dist:
        files = [PurePosixPath(f"torchvision/{name}") for name in (
            "_C_stable.pyd", "_C.pyd", "image_stable.pyd", "zlib.dll", "__init__.py", "ops/_C.py")]
        locate_file = staticmethod(lambda f: f"site/{f}")

    scope = {"distribution": lambda name: Dist, "binaries": []}
    exec(lines, scope)
    assert scope["binaries"] == [
        ("site/torchvision/_C_stable.pyd", "torchvision"), ("site/torchvision/_C.pyd", "torchvision")]
