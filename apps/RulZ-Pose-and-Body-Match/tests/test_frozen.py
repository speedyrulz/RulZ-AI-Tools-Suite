"""posematch.frozen: which exe is running, what each one dispatches to, the worker command of a
frozen build, the models folder and the setup wording. No PyInstaller needed."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import pytest

from posematch import frozen
from posematch.engine import rtmw3d
from posematch.engine.worker_client import EngineWorker
from posematch.ui.errors import HostError
from posematch.engine.errors import EngineLoadError


@pytest.mark.parametrize("path, role", [
    (r"C:\app\posematch.exe", "console"),
    (r"C:\app\POSEMATCH.EXE", "console"),
    ("/opt/app/posematch", "console"),
    (r"C:\app\RulZ Pose and Body Match.exe", "window"),
    (r"C:\Python312\python.exe", "window"),
])
def test_exe_role_from_the_file_name(path, role):
    assert frozen.exe_role(path) == role


def test_window_exe_runs_the_window_with_the_arguments(monkeypatch):
    seen = {}
    fake = types.ModuleType("posematch.ui.app")

    def fake_main(argv=None):
        seen["argv"] = argv
        return 7

    fake.main = fake_main
    monkeypatch.setitem(sys.modules, "posematch.ui.app", fake)
    assert frozen.main(["--theme", "dark"], executable=r"C:\x\RulZ Pose and Body Match.exe") == 7
    assert seen["argv"] == ["--theme", "dark"]


def test_console_exe_dispatch(monkeypatch):
    calls = []
    cli = types.ModuleType("posematch.__main__")
    cli.main = lambda argv=None: calls.append(("cli", list(argv))) or 3
    monkeypatch.setitem(sys.modules, "posematch.__main__", cli)
    setup = types.ModuleType("posematch.modelfiles")
    setup.main = lambda argv=None: calls.append(("setup", list(argv))) or 4
    monkeypatch.setitem(sys.modules, "posematch.modelfiles", setup)
    import posematch

    monkeypatch.setattr(posematch, "modelfiles", setup, raising=False)
    monkeypatch.setattr(frozen, "run_self_check", lambda: calls.append(("self", None)) or 5)
    monkeypatch.setattr(frozen, "_run_worker", lambda: calls.append(("worker", None)) or 6)
    exe = r"C:\x\posematch.exe"
    assert frozen.main(["worker"], executable=exe) == 6
    assert frozen.main(["setup-models", "--check", "--yes"], executable=exe) == 4
    assert frozen.main(["self-check"], executable=exe) == 5
    assert frozen.main(["library", "list"], executable=exe) == 3
    assert calls == [
        ("worker", None), ("setup", ["--check", "--yes"]), ("self", None), ("cli", ["library", "list"]),
    ]


def test_worker_command_unfrozen_is_unchanged():
    w = EngineWorker("fake", "cpu")
    assert w._worker_command() == [sys.executable, "-m", "posematch.engine.worker"]
    w2 = EngineWorker("fake", "cpu", python="other.exe")
    assert w2._worker_command() == ["other.exe", "-m", "posematch.engine.worker"]


def test_worker_command_frozen_uses_the_console_exe(monkeypatch, tmp_path):
    app = tmp_path / "RulZ Pose and Body Match.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(app))
    w = EngineWorker("fake", "cpu")
    assert w._worker_command() == [str(tmp_path.resolve() / "posematch.exe"), "worker"]
    explicit = EngineWorker("fake", "cpu", python="py.exe")
    assert explicit._worker_command() == ["py.exe", "-m", "posematch.engine.worker"]


def test_models_root(monkeypatch, tmp_path):
    monkeypatch.delenv("POSEMATCH_MODELS_DIR", raising=False)
    assert rtmw3d._default_models_root() == rtmw3d._REPO_ROOT / "models"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "posematch.exe"))
    assert rtmw3d._default_models_root() == tmp_path.resolve() / "models"
    monkeypatch.setenv("POSEMATCH_MODELS_DIR", str(tmp_path / "elsewhere"))
    assert rtmw3d._default_models_root() == tmp_path / "elsewhere"


def test_load_failed_message_names_the_setup_step(monkeypatch, tmp_path):
    from posematch.ui import errors

    monkeypatch.setattr(errors, "_APP_FOLDER", tmp_path)  # a folder without Setup models.bat
    exc = EngineLoadError("FileNotFoundError", "model missing", "nlf-l")
    text = HostError.from_exception(exc).message
    assert "run python -m posematch.modelfiles" in text and "model missing" in text
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    text = HostError.from_exception(exc).message
    assert "run Setup models.cmd in the app folder" in text and "model missing" in text


def test_load_failed_message_names_the_bat_in_a_source_install(monkeypatch, tmp_path):
    from posematch.ui import errors

    exc = EngineLoadError("FileNotFoundError", "model missing", "nlf-l")
    monkeypatch.setattr(errors, "_APP_FOLDER", tmp_path)
    assert "run python -m posematch.modelfiles" in HostError.from_exception(exc).message
    (tmp_path / "Setup models.bat").write_text("@echo off")
    text = HostError.from_exception(exc).message
    assert "run Setup models.bat in the app folder" in text and "model missing" in text
    monkeypatch.setattr(sys, "frozen", True, raising=False)  # the frozen wording is unchanged
    assert "run Setup models.cmd in the app folder" in HostError.from_exception(exc).message


def test_the_source_install_has_its_bat_files():
    from posematch.ui import errors

    assert (errors._APP_FOLDER / "Setup models.bat").is_file()
    assert (errors._APP_FOLDER / "install.bat").is_file()


def test_worker_command_swaps_pythonw_for_python(monkeypatch, tmp_path):
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    (scripts / "python.exe").write_bytes(b"")
    (scripts / "pythonw.exe").write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(scripts / "pythonw.exe"))
    monkeypatch.setattr("posematch.engine.worker_client.os.name", "nt")
    w = EngineWorker("fake", "cpu")
    assert w._worker_command() == [str(scripts / "python.exe"), "-m", "posematch.engine.worker"]
    explicit = EngineWorker("fake", "cpu", python=str(scripts / "pythonw.exe"))
    assert explicit._worker_command()[0] == str(scripts / "pythonw.exe")  # an explicit python wins


def test_self_check_fake_worker_round_trip(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    out = io.StringIO()
    code = frozen.run_self_check(out)
    text = out.getvalue()
    assert "worker" in text and "Models:" in text
    # numpy, the worker round trip and the models folder line work in the dev environment
    assert "ok    numpy" in text and "ok    worker" in text
    assert code in (0, 1)
