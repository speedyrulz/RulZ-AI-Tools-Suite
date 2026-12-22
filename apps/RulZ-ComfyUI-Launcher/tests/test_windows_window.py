"""Configurations that run on Windows, in the window and the editor: the fields shown, keep-running left
alone, the RAM bar's source, the start at sign-in without a WSL wait, the option list read from the
install's own Python. Offscreen; no WSL, GPU or ComfyUI."""
from __future__ import annotations

import sys
import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Signal
from PySide6.QtWidgets import QApplication

import ui_support
from rulz_comfy_launcher.model import BACKEND_WINDOWS, BACKEND_WSL, Profile
from rulz_comfy_launcher.ui import main_window
from rulz_comfy_launcher.ui.profile_editor import KEEP_RUNNING_WSL_ONLY
from rulz_comfy_launcher.wslmem import MemInfo

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows paths, a Windows venv layout and Python")

GB = 1024 * 1024
FINE = MemInfo(64 * GB, 40 * GB)
LOW = MemInfo(64 * GB, int(3.1 * GB))


class FakeRamMonitor(QObject):
    updated = Signal(object)
    unavailable = Signal(str)

    def __init__(self, job=None, interval_seconds=5, parent=None):
        super().__init__(parent)
        self.running = False
        self.last = None
        self.last_age = None
        self.started: list[tuple] = []
        self.stops = 0

    def start(self, *args):
        self.running = True
        self.started.append(args)

    def stop(self):
        self.running = False
        self.stops += 1


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    windows = []
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window, "WinMemoryMonitor", FakeRamMonitor)
    reads = {"wsl": FINE, "windows": FINE, "wsl_count": 0}

    def wsl_read(distro="", user="", timeout_seconds=5.0):
        reads["wsl_count"] += 1
        return reads["wsl"]

    monkeypatch.setattr(main_window.wslmem, "read_once", wsl_read)
    monkeypatch.setattr(main_window.winmem, "read_once", lambda: reads["windows"])
    bash_calls = []

    def run_bash(*args, **kwargs):
        # Only calls made for the windows built here: an instance left over from an earlier test file may
        # still run its own timer through the same (patched) module.
        if any(kwargs.get("parent") is window for window in windows):
            bash_calls.append(args)
        return ui_support._NeverFinishes()

    monkeypatch.setattr(main_window.wsl, "run_bash", run_bash)

    def build(profiles=None, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.show()
        qapp.processEvents()
        windows.append(window)
        return window

    build.reads = reads
    build.bash_calls = bash_calls
    yield build
    for window in windows:
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def fake_install(root, venv=True):
    folder = root / "ComfyUI"
    (folder / "comfy").mkdir(parents=True)
    (folder / "main.py").write_text("print('fake')\n", encoding="utf-8")
    if venv:
        (folder / "venv" / "Scripts").mkdir(parents=True)
        (folder / "venv" / "Scripts" / "python.exe").write_bytes(b"")
    return folder


def win_profile(folder, **kw):
    return Profile(name=kw.pop("name", "Win"), backend=BACKEND_WINDOWS, comfy_dir=str(folder), python="",
                   port=kw.pop("port", 8288), **kw)


# ---------------------------------------------------------------- the editor
def test_editor_shows_the_fields_of_a_windows_configuration(make, tmp_path):
    folder = fake_install(tmp_path)
    profile = win_profile(folder, keep_running=True)
    window = make([Profile(name="Wsl", port=8188), profile])
    window._select_profile(profile)
    ed = window.editor
    assert ed.backend.currentData() == BACKEND_WINDOWS
    for hidden in (ed.distro, ed.distro_label, ed.user, ed.user_label, ed.pre_commands, ed.pre_commands_label,
                   ed.env.importer, ed.keep_running_hint):
        assert hidden.isHidden()
    assert not ed.browse.isHidden()
    assert not ed.keep_running.isEnabled() and ed.keep_running.toolTip() == KEEP_RUNNING_WSL_ONLY
    assert ed.keep_running.isChecked()   # the saved choice is shown as it is, and kept
    assert ed.env_card.title_label.text() == "Environment" and "%NAME%" in ed.env_hint.text()
    assert ed.preview_label.text() == "This is what will run"
    assert ed.python.placeholderText() == "found automatically"
    found = str(folder / "venv" / "Scripts" / "python.exe")
    assert ed.python_found.text() == f"Found: {found}" and not ed.python_found.isHidden()
    assert found in ed.preview.toPlainText() and "main.py --port 8288" in ed.preview.toPlainText()
    # Editing another field leaves keep_running alone.
    ed.name.setText("Win 2")
    assert profile.name == "Win 2" and profile.keep_running is True

    window._select_profile(window.store.profiles[0])
    for shown in (ed.distro, ed.user, ed.pre_commands, ed.env.importer, ed.keep_running_hint):
        assert not shown.isHidden()
    assert ed.browse.isHidden() and ed.python_found.isHidden() and ed.keep_running.isEnabled()
    assert ed.env_card.title_label.text() == "Environment inside WSL"


def test_switching_runs_in_clears_and_restores_the_wsl_defaults(make):
    profile = Profile(name="P", port=8188)
    window = make([profile])
    window._select_profile(profile)
    ed = window.editor
    ed.backend.setCurrentIndex(ed.backend.findData(BACKEND_WINDOWS))
    assert profile.backend == BACKEND_WINDOWS and profile.comfy_dir == "" and profile.python == ""
    assert ed.python_found.text() == "Not found yet: set the ComfyUI folder."
    ed.comfy_dir.setText("D:\\Mine")
    ed.backend.setCurrentIndex(ed.backend.findData(BACKEND_WSL))
    assert profile.backend == BACKEND_WSL
    assert profile.comfy_dir == "D:\\Mine" and profile.python == "venv/bin/python"   # typed text stays


def test_network_folders_are_not_looked_up_while_typing(make, monkeypatch):
    from rulz_comfy_launcher import winlaunch
    profile = win_profile("\\\\nas\\ai\\ComfyUI")
    window = make([profile])
    monkeypatch.setattr(winlaunch, "python_for", lambda *a, **k: pytest.fail("a network folder was looked up"))
    window._select_profile(profile)
    window.editor.name.setText("Renamed")
    assert window.editor.python_found.text().startswith("On a network folder")
    assert "python.exe main.py --port 8288" in window.editor.preview.toPlainText()


def test_import_from_bashrc_does_nothing_for_windows(make, tmp_path):
    profile = win_profile(fake_install(tmp_path))
    window = make([profile])
    window._select_profile(profile)
    window._import_env()
    assert make.bash_calls == []


def test_new_configuration_copies_where_it_runs(make, tmp_path):
    profile = win_profile(fake_install(tmp_path))
    window = make([profile])
    window._select_profile(profile)
    window._new_profile()
    new = window.store.profiles[-1]
    assert new is not profile and new.is_windows and new.comfy_dir == profile.comfy_dir


# ---------------------------------------------------------------- the list line
def test_list_line_says_windows(make, tmp_path):
    profile = win_profile(fake_install(tmp_path))
    window = make([Profile(name="Wsl", port=8188), profile])
    assert "Windows" in window._rows[profile.id].sub.text()
    assert "Windows" not in window._rows[window.store.profiles[0].id].sub.text()


# ---------------------------------------------------------------- RAM
def test_ram_bar_reads_windows_only_without_wsl_servers(make, tmp_path, monkeypatch):
    win = win_profile(fake_install(tmp_path))
    wsl = Profile(name="Wsl", port=8188, distro="Ubuntu-24.04", user="jeff")
    window = make([wsl, win])
    active = []
    monkeypatch.setattr(window.manager, "active_profiles", lambda: list(active))
    active[:] = [win]
    window._sync_ram_monitor()
    assert window.win_ram_monitor.running and not window.ram_monitor.running
    assert window.ram_bar.title == "RAM"
    active[:] = [win, wsl]
    window._sync_ram_monitor()
    assert window.ram_monitor.running and not window.win_ram_monitor.running
    assert window.ram_monitor.started[-1] == ("Ubuntu-24.04", "jeff") and window.ram_bar.title == "WSL RAM"
    active[:] = []
    window._sync_ram_monitor()
    assert not window.ram_monitor.running and not window.win_ram_monitor.running


def test_low_windows_ram_warns_without_wsl(make, tmp_path):
    win = win_profile(fake_install(tmp_path))
    window = make([win])
    make.reads["windows"] = LOW
    text = window._ram_warning(win)
    assert text.startswith("Windows has only 3.1 of 64.0 GB RAM available")
    assert make.reads["wsl_count"] == 0
    problems = window._unattended_problems(win)
    assert any(p.startswith("Windows has only") for p in problems)


# ---------------------------------------------------------------- least used GPU
def test_least_used_gpu_is_picked_before_a_windows_start(make, tmp_path, monkeypatch, catalog):
    from rulz_comfy_launcher import control, winlaunch
    from rulz_comfy_launcher.model import GPU_LEAST, GPU_SELECT

    folder = fake_install(tmp_path)
    profile = win_profile(folder, gpu_mode=GPU_LEAST)
    gpus = ui_support.sample_gpus()
    window = make([profile], gpus=gpus)
    handed = []
    monkeypatch.setattr(window.manager, "start", lambda p, c, t=10: handed.append(p) or True)
    result = window.start_unattended([profile], control.SOURCE_RCL)
    assert handed, result
    snap = handed[0]
    assert snap.is_windows and snap.gpu_mode == GPU_SELECT and len(snap.gpus) == 1
    card = next(g for g in gpus if g.uuid == snap.gpus[0].uuid)   # the card the existing rule picked
    smi = "".join(f"{g.index}, {g.uuid}, {g.name}\n" for g in gpus)
    plan = winlaunch.plan_start(snap, catalog, {}, port_busy=lambda h, p: False, gpu_query=lambda: (True, smi))
    assert plan.exit_code == 0 and plan.argv[-2:] == ["--cuda-device", str(card.index)]
    assert plan.lines[0] == f"GPU {card.index} (PCI bus order): {card.name}"


# ---------------------------------------------------------------- the start at sign-in
def test_sign_in_with_only_windows_configurations_does_not_wait_for_wsl(make, tmp_path, monkeypatch, qapp):
    win = win_profile(fake_install(tmp_path), checked=True)
    window = make([win, Profile(name="Off", port=8188, checked=False)], settings={"autostart_checked": True})
    window.autostart_requested = True
    started = []
    monkeypatch.setattr(main_window._WslWaiter, "start", lambda self: pytest.fail("WSL was waited for"))
    monkeypatch.setattr(window, "start_unattended",
                        lambda profiles, source: started.append([p.name for p in profiles]) or
                        main_window.StartResult())
    window.begin_autostart()
    assert window._autostart_waiter is None
    deadline = time.monotonic() + 2
    while not started and time.monotonic() < deadline:
        qapp.processEvents()
    assert started == [["Win"]]


def test_sign_in_when_wsl_does_not_answer_still_starts_windows(make, tmp_path, monkeypatch):
    win = win_profile(fake_install(tmp_path), checked=True)
    wsl = Profile(name="Wsl", port=8188, checked=True, distro="Ubuntu-24.04")
    window = make([win, wsl], settings={"autostart_checked": True})
    window.autostart_requested = True
    started = []
    monkeypatch.setattr(main_window._WslWaiter, "start", lambda self: None)
    monkeypatch.setattr(window, "start_unattended",
                        lambda profiles, source: started.append([p.name for p in profiles]) or
                        main_window.StartResult())
    window.begin_autostart()
    assert window._autostart_waiter.distros == ["Ubuntu-24.04"]
    window._on_autostart_wsl(False)
    assert started == [["Win"]]
    assert "WSL configurations were not started" in window.statusBar().currentMessage()


# ---------------------------------------------------------------- the option list
def test_catalog_key_of_windows_is_separate_and_wsl_unchanged():
    wsl = Profile(distro="Ubuntu-24.04", user="jeff", comfy_dir="/home/jeff/ComfyUI")
    assert main_window.MainWindow._catalog_key(wsl) == "Ubuntu-24.04|jeff|/home/jeff/ComfyUI|venv/bin/python"
    win = Profile(backend=BACKEND_WINDOWS, comfy_dir="C:\\ComfyUI", python="")
    assert main_window.MainWindow._catalog_key(win) == "<windows>|C:\\ComfyUI|"


def test_options_without_python_fail_without_wsl(make, tmp_path, monkeypatch, qapp):
    profile = win_profile(fake_install(tmp_path, venv=False))
    window = make([profile])
    seen = []
    monkeypatch.setattr(window, "_on_catalog", lambda *a: seen.append(a))
    window._request_catalog(profile, True)
    qapp.processEvents()
    assert make.bash_calls == [] and len(seen) == 1
    key, by_user, code, out, err, name = seen[0]
    assert key.startswith("<windows>|") and code == -1 and err.startswith("Python was not found.")


@pytest.mark.skipif(sys.platform != "win32", reason="runs a Windows Python")
def test_options_are_read_from_the_install_python(make, tmp_path, monkeypatch, qapp):
    folder = fake_install(tmp_path, venv=False)
    (folder / "comfy" / "__init__.py").write_text("", encoding="utf-8")
    (folder / "comfy" / "cli_args.py").write_text(
        "import argparse\nparser = argparse.ArgumentParser()\n"
        "parser.add_argument('--fake-only-option', type=int, default=3, help='made up')\n", encoding="utf-8")
    (folder / "comfyui_version.py").write_text("__version__ = '9.9.9'\n", encoding="utf-8")
    profile = win_profile(folder)
    profile.python = sys.executable   # a real Python, given as the override
    window = make([profile])
    seen = []
    real = window._on_catalog

    def record(*args):
        seen.append(args)
        real(*args)

    monkeypatch.setattr(window, "_on_catalog", record)
    window._request_catalog(profile, False)
    deadline = time.monotonic() + 30
    while not seen and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    assert seen and seen[0][2] == 0, seen
    catalog = window.catalogs[window._catalog_key(profile)]
    assert catalog.version == "9.9.9" and "--fake-only-option" in [o.name for o in catalog.options]
    assert make.bash_calls == []


# ---------------------------------------------------------------- wsl.exe -l only for WSL configurations
@pytest.fixture
def distro_lists(monkeypatch):
    """Every ``wsl -l -q`` the window starts (make_window's stub makes a ui_support._NeverFinishes for it)."""
    made = []

    class Counted(QObject):
        finished = Signal(int, str, str)

        def __init__(self, parent=None):
            super().__init__(parent)
            if parent is not None:
                made.append(self)

    monkeypatch.setattr(ui_support, "_NeverFinishes", Counted)
    return made


def test_no_wsl_exe_at_start_when_every_configuration_runs_on_windows(make, tmp_path, distro_lists):
    window = make([win_profile(fake_install(tmp_path))])
    assert distro_lists == []
    window._new_profile()                  # a copy of a Windows configuration: still Windows
    window._select_profile(window.store.profiles[0])
    assert distro_lists == []
    # Switching "Runs in" to WSL asks once; later WSL configurations do not ask again.
    ed = window.editor
    ed.backend.setCurrentIndex(ed.backend.findData(BACKEND_WSL))
    assert [c.parent() for c in distro_lists] == [window]
    distro_lists[0].finished.emit(0, "Ubuntu-24.04\nDebian\n", "")
    assert [ed.distro.itemData(i) for i in range(ed.distro.count())] == ["", "Ubuntu-24.04", "Debian"]
    window._new_profile()
    window._select_profile(window.store.profiles[1])
    assert len(distro_lists) == 1


def test_selecting_a_wsl_configuration_asks_for_the_distros_once(make, tmp_path, distro_lists):
    win = win_profile(fake_install(tmp_path))
    wsl_profile = Profile(name="Wsl", port=8188)
    window = make([win])
    window.store.profiles.append(wsl_profile)   # as if added since: the start did not ask
    assert distro_lists == []
    window._select_profile(wsl_profile)
    assert len(distro_lists) == 1
    window._select_profile(win)
    window._select_profile(wsl_profile)
    assert len(distro_lists) == 1


def test_a_wsl_configuration_lists_the_distros_at_start_as_before(make, tmp_path, distro_lists):
    win = win_profile(fake_install(tmp_path))
    window = make([win, Profile(name="Wsl", port=8188)], settings={"last_profile": win.id})
    assert window.editor.profile() is win          # a Windows one is shown; the list is read anyway
    assert [c.parent() for c in distro_lists] == [window]
    distro_lists[0].finished.emit(0, "Ubuntu-24.04\n", "")
    window._select_profile(window.store.profiles[1])
    ed = window.editor
    assert [ed.distro.itemData(i) for i in range(ed.distro.count())] == ["", "Ubuntu-24.04"]
    assert len(distro_lists) == 1
