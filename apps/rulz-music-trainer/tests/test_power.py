"""rulzmusic/power.py: the after-queue actions. Nothing here runs a real sleep, hibernate, shutdown or user command:
every test is a dry run or fakes subprocess.Popen."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rulzmusic import power  # noqa: E402


@pytest.fixture(autouse=True)
def dry_env(monkeypatch):
    monkeypatch.setenv("RULZMUSIC_POWER_DRY_RUN", "1")


@pytest.fixture
def no_popen(monkeypatch):
    calls = []

    def fake(*a, **k):
        calls.append((a, k))
        raise AssertionError("nothing may be started")

    monkeypatch.setattr(subprocess, "Popen", fake)
    return calls


def test_the_actions_and_their_labels():
    assert power.ACTIONS == ("nothing", "sleep", "hibernate", "shutdown", "command")
    assert set(power.LABELS) == set(power.ACTIONS)
    assert set(power.VERBS) == set(power.ACTIONS) - {"nothing"}


def test_command_for_windows():
    assert power.command_for("shutdown", "win32") == ["shutdown", "/s", "/t", "0"]
    assert power.command_for("hibernate", "win32") == ["shutdown", "/h"]
    sleep = power.command_for("sleep", "win32")
    assert sleep[:3] == ["powershell", "-NoProfile", "-Command"] and "SetSuspendState('Suspend'" in sleep[3]
    assert power.command_for("nothing", "win32") is None and power.command_for("command", "win32") is None


def test_command_for_linux_and_mac():
    for plat in ("linux", "darwin"):
        assert power.command_for("sleep", plat) == ["systemctl", "suspend"]
        assert power.command_for("hibernate", plat) == ["systemctl", "hibernate"]
        assert power.command_for("shutdown", plat) == ["systemctl", "poweroff"]
        assert power.command_for("bogus", plat) is None


@pytest.mark.parametrize("value", ["1", "true", "YES", " yes "])
def test_the_dry_run_variable_accepts_one_true_yes(monkeypatch, value):
    monkeypatch.setenv("RULZMUSIC_POWER_DRY_RUN", value)
    assert power.dry_run_enabled()
    monkeypatch.setenv("RULZMUSIC_POWER_DRY_RUN", "0")
    assert not power.dry_run_enabled()
    monkeypatch.delenv("RULZMUSIC_POWER_DRY_RUN")
    assert not power.dry_run_enabled()


@pytest.mark.parametrize("action", ["sleep", "hibernate", "shutdown"])
def test_a_dry_run_starts_nothing(no_popen, action):
    ok, what = power.run(action, platform="win32")  # dry run from the environment
    assert ok and what.startswith("dry run: ")
    assert no_popen == []


def test_a_dry_run_of_the_users_command_starts_nothing(no_popen):
    ok, what = power.run("command", "backup.bat now")
    assert (ok, what) == (True, "dry run: backup.bat now")
    assert no_popen == []


def test_an_empty_command_is_refused_even_when_not_a_dry_run(no_popen):
    for text in ("", "   ", None):
        ok, what = power.run("command", text, dry_run=False)
        assert not ok and what == "No command was set."
    assert no_popen == []


def test_nothing_and_unknown_actions_do_nothing(no_popen):
    assert power.run("nothing", dry_run=False) == (False, "Nothing to do.")
    assert power.run("explode", dry_run=False) == (False, "Unknown action: explode")
    assert no_popen == []


def test_a_real_run_calls_popen_with_the_argument_list(monkeypatch):
    seen = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: seen.append((a, k)))
    ok, what = power.run("shutdown", dry_run=False, platform="win32")
    assert ok and what == "shutdown /s /t ..."  # first three arguments, then "..."
    assert seen == [((["shutdown", "/s", "/t", "0"],), {})]
    ok, _ = power.run("command", " echo hi ", dry_run=False)
    assert ok and seen[-1] == (("echo hi",), {"shell": True})


def test_a_failed_os_command_returns_the_error_text_and_raises_nothing(monkeypatch):
    def boom(*a, **k):
        raise OSError("access denied")

    monkeypatch.setattr(subprocess, "Popen", boom)
    ok, what = power.run("hibernate", dry_run=False, platform="win32")
    assert not ok and "access denied" in what
    ok, what = power.run("command", "x", dry_run=False)
    assert not ok and "access denied" in what
