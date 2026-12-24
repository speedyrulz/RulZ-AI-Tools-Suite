"""Shared fixtures. UI tests use offscreen Qt; no tests start WSL or use GPUs."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Qt's offscreen platform on Windows finds no fonts by itself (every letter becomes a box, so
# widths mean nothing). Point it at the system fonts before any QApplication exists.
if os.name == "nt" and not os.environ.get("QT_QPA_FONTDIR") and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ["QT_QPA_FONTDIR"] = r"C:\Windows\Fonts"


def _find_bash() -> str | None:
    """A real bash (Git Bash on Windows), never the WSL launcher (System32 or WindowsApps
    bash.exe), so no test ever starts WSL."""
    candidates = []
    found = shutil.which("bash")
    if found:
        candidates.append(found)
    if os.name == "nt":
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"),
                     r"C:\Program Files"):
            if base:
                candidates.append(os.path.join(base, "Git", "bin", "bash.exe"))
                candidates.append(os.path.join(base, "Git", "usr", "bin", "bash.exe"))
    for path in candidates:
        low = path.lower()
        if os.name == "nt" and ("\\system32\\" in low or "\\windowsapps\\" in low):
            continue
        if os.path.isfile(path):
            return path
    return None


BASH = _find_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="no bash on PATH (Git Bash)")


def run_bash(args: list[str], script: str, timeout: float = 20) -> subprocess.CompletedProcess:
    """Run bash with the script on stdin; returns text output (UTF-8)."""
    return subprocess.run([BASH, *args], input=script.encode("utf-8"),
                          capture_output=True, timeout=timeout)


@pytest.fixture
def bash():
    if BASH is None:
        pytest.skip("no bash on PATH (Git Bash)")
    return run_bash


@pytest.fixture(scope="session")
def catalog():
    from rulz_comfy_launcher.options import builtin_catalog
    return builtin_catalog()


@pytest.fixture(autouse=True)
def _no_real_port_probe_or_gpu_reading(monkeypatch):
    """The unattended checks look at a local port and may run nvidia-smi. No test may do either for real
    (a live ComfyUI can answer on 127.0.0.1:8188): defaults here, which a test's own fakes replace."""
    try:
        from rulz_comfy_launcher.ui import main_window
    except Exception:   # noqa: BLE001 - tests that do not need Qt still run
        return
    monkeypatch.setattr(main_window, "probe_port", lambda port, timeout=0.3: False)
    monkeypatch.setattr(main_window, "read_gpus_once", lambda timeout_seconds=5.0: None)


class _Done:
    """A reading that has finished (see ``_no_real_drive_check``)."""

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass


@pytest.fixture(autouse=True)
def _no_real_drive_check(monkeypatch):
    """The drive and folder check asks WSL or Windows before every start. No test may: it gets no answer,
    at once and in the calling thread. A test of the check puts its own fakes in its place."""
    try:
        from rulz_comfy_launcher.ui import drive_check
    except Exception:   # noqa: BLE001 - tests that do not need Qt still run
        return
    monkeypatch.setattr(drive_check, "read_drives", lambda requests, timeout_seconds: "")
    monkeypatch.setattr(drive_check, "spawn", lambda work: work() or _Done())


@pytest.fixture(autouse=True)
def _not_background(monkeypatch):
    """Claude's shell sets RULZ_BACKGROUND=1; the app's window tests expect the normal show/raise."""
    monkeypatch.delenv("RULZ_BACKGROUND", raising=False)
