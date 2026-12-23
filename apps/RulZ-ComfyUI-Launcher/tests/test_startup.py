"""Tests for the Start-with-Windows module (no real shortcut is made unless RCL_REAL_SHORTCUT_TEST=1)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rulz_comfy_launcher import startup

DEFAULT = Path(r"C:\Users\x\AppData\Roaming\RulZ\config.json")
OTHER = Path(r"C:\Data\My Configs\second.json")


@pytest.fixture(autouse=True)
def nothing_read_yet(monkeypatch):
    monkeypatch.setattr(startup, "_last_read", None)


def test_name_default():
    assert startup.shortcut_name(DEFAULT, DEFAULT) == "RulZ ComfyUI Launcher.lnk"


def test_name_default_is_case_insensitive():
    assert startup.shortcut_name(Path(str(DEFAULT).upper()), DEFAULT) == "RulZ ComfyUI Launcher.lnk"


def test_name_other_has_stable_digest():
    name = startup.shortcut_name(OTHER, DEFAULT)
    assert name.startswith("RulZ ComfyUI Launcher (") and name.endswith(").lnk")
    assert name == startup.shortcut_name(OTHER, DEFAULT)
    assert name == startup.shortcut_name(Path(str(OTHER).upper()), DEFAULT)
    digest = name.split("(")[1].split(")")[0]
    assert len(digest) == 8 and all(c in "0123456789abcdef" for c in digest)
    assert name != startup.shortcut_name(Path(r"C:\Data\other.json"), DEFAULT)


def test_launch_target_frozen(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\Apps\Launcher\Launcher.exe")
    program, base, folder = startup.launch_target()
    assert program == r"C:\Apps\Launcher\Launcher.exe"
    assert base == []
    assert folder == r"C:\Apps\Launcher"


def test_launch_target_source_prefers_pythonw(monkeypatch, tmp_path):
    monkeypatch.delattr(sys, "frozen", raising=False)
    (tmp_path / "python.exe").write_text("")
    (tmp_path / "pythonw.exe").write_text("")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    program, base, folder = startup.launch_target()
    assert program == str(tmp_path / "pythonw.exe")
    assert base == [str(Path(folder) / "main.pyw")]
    assert (Path(folder) / "main.pyw").is_file()


def test_launch_target_source_falls_back_to_python(monkeypatch, tmp_path):
    monkeypatch.delattr(sys, "frozen", raising=False)
    (tmp_path / "python.exe").write_text("")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    assert startup.launch_target()[0] == str(tmp_path / "python.exe")


def test_args_default_frozen(monkeypatch):
    monkeypatch.setattr(startup, "launch_target", lambda: (r"C:\a\L.exe", [], r"C:\a"))
    assert startup.shortcut_args(DEFAULT, DEFAULT) == ["--minimized", "--autostart"]


def test_args_other_config_and_source(monkeypatch):
    monkeypatch.setattr(
        startup, "launch_target", lambda: (r"C:\py\pythonw.exe", [r"C:\My App\main.pyw"], r"C:\My App")
    )
    args = startup.shortcut_args(OTHER, DEFAULT)
    assert args == [r"C:\My App\main.pyw", "--minimized", "--autostart", "--config", str(OTHER)]
    line = subprocess.list2cmdline(args)
    assert '"C:\\My App\\main.pyw"' in line and '"C:\\Data\\My Configs\\second.json"' in line


@pytest.fixture
def fake_startup(monkeypatch, tmp_path):
    folder = tmp_path / "Startup"
    monkeypatch.setattr(startup, "startup_folder", lambda: folder)
    monkeypatch.setattr(
        startup, "launch_target", lambda: (r"C:\My App\pythonw.exe", [r"C:\My App\main.pyw"], r"C:\My App")
    )
    return folder


def test_create_passes_paths_only_through_environment(fake_startup, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        (fake_startup / startup.shortcut_name(OTHER, DEFAULT)).write_text("lnk")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(startup.subprocess, "run", fake_run)
    startup.create_shortcut(OTHER, DEFAULT)
    cmd, kw = seen["cmd"], seen["kw"]
    assert cmd[0] == startup.POWERSHELL_EXE and "-NoProfile" in cmd and "-NonInteractive" in cmd
    text = " ".join(cmd)
    for secret in ("My App", "second.json", "Startup", "pythonw", "main.pyw"):
        assert secret not in text
    env = kw["env"]
    assert env["RCL_LNK"].endswith(startup.shortcut_name(OTHER, DEFAULT))
    assert env["RCL_TARGET"] == r"C:\My App\pythonw.exe"
    assert env["RCL_DIR"] == r"C:\My App"
    assert '"C:\\My App\\main.pyw"' in env["RCL_ARGS"] and "--autostart" in env["RCL_ARGS"]
    assert '"C:\\Data\\My Configs\\second.json"' in env["RCL_ARGS"]
    assert kw["creationflags"] == 0x08000000
    assert kw["timeout"] == 15


def test_create_error_on_nonzero_exit(fake_startup, monkeypatch):
    monkeypatch.setattr(
        startup.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout=b"", stderr=b"Access is denied"),
    )
    with pytest.raises(startup.StartupError, match="Access is denied"):
        startup.create_shortcut(DEFAULT, DEFAULT)


def test_create_error_on_timeout_and_missing_powershell(fake_startup, monkeypatch):
    def timeout(*a, **k):
        raise subprocess.TimeoutExpired("powershell.exe", 15)

    monkeypatch.setattr(startup.subprocess, "run", timeout)
    with pytest.raises(startup.StartupError):
        startup.create_shortcut(DEFAULT, DEFAULT)

    def missing(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(startup.subprocess, "run", missing)
    with pytest.raises(startup.StartupError):
        startup.create_shortcut(DEFAULT, DEFAULT)


def test_create_error_when_file_not_written(fake_startup, monkeypatch):
    monkeypatch.setattr(
        startup.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
    )
    with pytest.raises(startup.StartupError):
        startup.create_shortcut(DEFAULT, DEFAULT)


def test_remove_missing_is_fine_and_existing_is_deleted(fake_startup):
    startup.remove_shortcut(DEFAULT, DEFAULT)
    fake_startup.mkdir(parents=True)
    lnk = fake_startup / startup.shortcut_name(DEFAULT, DEFAULT)
    lnk.write_text("x")
    startup.remove_shortcut(DEFAULT, DEFAULT)
    assert not lnk.exists()


def _state_with_target(fake_startup, monkeypatch, target: bytes, code: int = 0):
    fake_startup.mkdir(parents=True, exist_ok=True)
    (fake_startup / startup.shortcut_name(DEFAULT, DEFAULT)).write_text("x")
    seen = {}

    def fake_run(cmd, **kw):
        seen["env"] = kw["env"]
        return SimpleNamespace(returncode=code, stdout=target, stderr=b"")

    monkeypatch.setattr(startup.subprocess, "run", fake_run)
    return seen


def test_state_off(fake_startup):
    assert startup.shortcut_state(DEFAULT, DEFAULT) == "off"


GOOD_ARGS = b'"C:\\My App\\main.pyw" --minimized --autostart'


def test_state_on_ignores_case_and_slashes(fake_startup, monkeypatch):
    seen = _state_with_target(fake_startup, monkeypatch,
                              b"c:/my app/PYTHONW.exe\n" + GOOD_ARGS + b"\nc:/MY APP\r\n")
    assert startup.shortcut_state(DEFAULT, DEFAULT) == "on"
    assert seen["env"]["RCL_LNK"].endswith("RulZ ComfyUI Launcher.lnk")


@pytest.mark.parametrize("text", [
    b"C:\\My App\\pythonw.exe\n\"C:\\Other\\evil.pyw\" --minimized --autostart\nC:\\My App",   # other arguments
    b"C:\\My App\\pythonw.exe\n" + GOOD_ARGS + b" --config x.json\nC:\\My App",         # extra --config
    b"C:\\My App\\pythonw.exe\n" + GOOD_ARGS + b"\nC:\\Elsewhere",                       # other folder
    b"C:\\My App\\pythonw.exe",                                                          # old reader output
])
def test_state_other_unless_target_arguments_and_folder_all_match(fake_startup, monkeypatch, text):
    """C4 item 12: the same program with other arguments is someone else's shortcut."""
    _state_with_target(fake_startup, monkeypatch, text)
    assert startup.shortcut_state(DEFAULT, DEFAULT) == "other"


def test_name_digest_uses_the_normal_form_of_the_path():
    """C4 item 12: one config file, however its path is written, has one shortcut name."""
    assert startup.shortcut_name(Path(r"C:/Data/My Configs/x/../second.json"), DEFAULT) == \
        startup.shortcut_name(OTHER, DEFAULT)


def test_state_other(fake_startup, monkeypatch):
    _state_with_target(fake_startup, monkeypatch, rb"C:\Old Copy\pythonw.exe")
    assert startup.shortcut_state(DEFAULT, DEFAULT) == "other"


def test_state_other_when_unreadable(fake_startup, monkeypatch):
    _state_with_target(fake_startup, monkeypatch, b"", code=1)
    assert startup.shortcut_state(DEFAULT, DEFAULT) == "other"


def test_startup_folder_returns_a_path():
    assert isinstance(startup.startup_folder(), Path)


def test_startup_folder_fallback(monkeypatch):
    monkeypatch.setattr(startup.ctypes, "windll", None, raising=False)
    monkeypatch.setenv("APPDATA", r"C:\Roam")
    assert startup.startup_folder() == Path(r"C:\Roam\Microsoft\Windows\Start Menu\Programs\Startup")


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_wait_for_wsl_succeeds_after_retries():
    c = _Clock()
    codes = iter([1, 1, 0])
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return SimpleNamespace(returncode=next(codes))

    assert startup.wait_for_wsl(120, run=run, sleep=c.sleep, clock=c.clock) is True
    assert len(calls) == 3 and len(c.sleeps) == 2
    assert calls[0][0] == [startup.WSL_EXE, "-e", "true"]
    assert calls[0][1]["timeout"] == 30 and calls[0][1]["creationflags"] == 0x08000000


def test_wait_for_wsl_times_out():
    c = _Clock()
    calls = []

    def run(cmd, **kw):
        calls.append(1)
        return SimpleNamespace(returncode=1)

    assert startup.wait_for_wsl(10, run=run, sleep=c.sleep, clock=c.clock) is False
    assert len(calls) >= 2 and c.now <= 10 + 1e-9


def test_system_programs_have_full_paths():
    """C4 item 14: never a powershell.exe or wsl.exe from the working folder or PATH."""
    if sys.platform == "win32":
        assert os.path.isabs(startup.WSL_EXE) and startup.WSL_EXE.lower().endswith(r"system32\wsl.exe")
        assert os.path.isabs(startup.POWERSHELL_EXE)
        assert startup.POWERSHELL_EXE.lower().endswith(r"system32\windowspowershell\v1.0\powershell.exe")
    from rulz_comfy_launcher import wsl
    assert wsl.WSL_EXE == startup.WSL_EXE


def test_wait_for_wsl_asks_every_distro_and_needs_all():
    """C4 item 13: each checked configuration's distro must answer, not only the default one."""
    c = _Clock()
    answers = {"Ubuntu-24.04": [1, 0], "": [0]}
    calls = []

    def run(cmd, **kw):
        distro = cmd[cmd.index("-d") + 1] if "-d" in cmd else ""
        calls.append(distro)
        return SimpleNamespace(returncode=answers[distro].pop(0))

    assert startup.wait_for_wsl(120, run=run, sleep=c.sleep, clock=c.clock,
                                distros=["Ubuntu-24.04", "", "Ubuntu-24.04"]) is True
    assert calls == ["Ubuntu-24.04", "", "Ubuntu-24.04"]   # the default answered at once and is not asked again


def test_wait_for_wsl_fails_when_one_distro_never_answers_and_starts_no_try_after_the_deadline():
    c = _Clock()
    calls = []

    def run(cmd, **kw):
        calls.append(c.now)
        c.now += 4.0          # each try takes time
        return SimpleNamespace(returncode=0 if "-d" not in cmd else 1)

    assert startup.wait_for_wsl(10, run=run, sleep=c.sleep, clock=c.clock, distros=["", "Gone"]) is False
    assert all(t < 10 for t in calls)


def test_wait_for_wsl_survives_exceptions():
    c = _Clock()
    state = {"n": 0}

    def run(cmd, **kw):
        state["n"] += 1
        if state["n"] == 1:
            raise subprocess.TimeoutExpired("wsl.exe", 30)
        if state["n"] == 2:
            raise FileNotFoundError
        return SimpleNamespace(returncode=0)

    assert startup.wait_for_wsl(60, run=run, sleep=c.sleep, clock=c.clock) is True


@pytest.mark.skipif(os.environ.get("RCL_REAL_SHORTCUT_TEST") != "1", reason="set RCL_REAL_SHORTCUT_TEST=1")
def test_real_shortcut_roundtrip(monkeypatch, tmp_path):
    folder = tmp_path / "Startup Test"
    monkeypatch.setattr(startup, "startup_folder", lambda: folder)
    startup.create_shortcut(OTHER, DEFAULT)
    assert startup.shortcut_state(OTHER, DEFAULT) == "on"
    assert (folder / startup.shortcut_name(OTHER, DEFAULT)).exists()
    startup.remove_shortcut(OTHER, DEFAULT)
    assert startup.shortcut_state(OTHER, DEFAULT) == "off"
