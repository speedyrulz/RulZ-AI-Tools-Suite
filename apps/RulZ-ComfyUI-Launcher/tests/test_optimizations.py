"""2.2.2: work that was done again and again for nothing, and objects that were never let go."""
from __future__ import annotations

import copy
import ctypes
import gc
import json
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject
from PySide6.QtNetwork import QLocalSocket, QTcpSocket
from PySide6.QtWidgets import QApplication, QDialog

from rulz_comfy_launcher import detachedrun, winlaunch, winmem
from rulz_comfy_launcher.instance import InstanceManager
from rulz_comfy_launcher.model import BACKEND_WINDOWS, GPU_SELECT, GpuRef, OptionState, Profile
from rulz_comfy_launcher.options import builtin_catalog
from rulz_comfy_launcher.ui import main_window, theme
from rulz_comfy_launcher.ui.options_panel import OptionsPanel
from rulz_comfy_launcher.ui.ram_bar import RamBar
from rulz_comfy_launcher.ui.widgets import GpuSelector, LogView
from rulz_comfy_launcher.wslmem import MemInfo
from test_detached import BOOT, _msys, _stat_line
from test_httpcontrol import connect as http_connect
from test_ipc import Client, cleanup, make_server  # noqa: F401
from ui_support import close_window, make_window, sample_gpus


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _flush():
    for _ in range(3):
        QCoreApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()


def _until(check, tries=400):
    for _ in range(tries):
        QCoreApplication.processEvents()
        if check():
            return True
        threading.Event().wait(0.005)
    return check()


# -- Windows' memory ----------------------------------------------------------------
def _pointer_types() -> int:
    """How many structure types ctypes keeps for POINTER() (newer Pythons keep them on the type itself)."""
    cache = getattr(ctypes, "_pointer_type_cache", ())
    return len(cache) if hasattr(cache, "__len__") else 0


def _structure_types() -> int:
    gc.collect()
    return sum(1 for cls in ctypes.Structure.__subclasses__() if "MemoryStatus" in cls.__name__)


def test_memory_readings_keep_nothing(monkeypatch):
    class Call:
        def __call__(self, ref):
            ref._obj.ullTotalPhys, ref._obj.ullAvailPhys = 64 << 30, 40 << 30
            return 1

    class Dll:
        def __init__(self, *_a, **_k):
            self.GlobalMemoryStatusEx = Call()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", Dll, raising=False)
    winmem._status_call.cache_clear()
    try:
        assert winmem.read_once() == MemInfo(64 << 20, 40 << 20)
        pointers, structures = _pointer_types(), _structure_types()
        for _ in range(20):
            winmem.read_once()
        assert _pointer_types() == pointers and _structure_types() == structures == 1
    finally:
        winmem._status_call.cache_clear()


@pytest.mark.skipif(sys.platform != "win32", reason="GlobalMemoryStatusEx")
def test_the_real_windows_memory_is_read_again_and_again():
    winmem._status_call.cache_clear()
    first = winmem.read_once()
    assert first is not None and first.total_kb > 1024 * 1024 and 0 < first.available_kb <= first.total_kb
    pointers = _pointer_types()
    for _ in range(50):
        again = winmem.read_once()
        assert again is not None and again.total_kb == first.total_kb
    assert _pointer_types() == pointers


# -- things that stayed until the launcher closed --------------------------------------
@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    made = make_window(tmp_path, monkeypatch, [
        Profile(name="a", port=18990, gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa", "x")]),
        Profile(name="b", port=18991)], sample_gpus())
    yield made
    close_window(made)
    _flush()


@pytest.mark.parametrize("accept", [False, True])
def test_preferences_are_let_go(window, monkeypatch, accept):
    code = QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected
    monkeypatch.setattr(main_window.PreferencesDialog, "exec", lambda self: code)
    monkeypatch.setattr(window, "_startup_state", lambda: "off")
    for _ in range(3):
        window._open_preferences()
    _flush()
    assert window.findChildren(main_window.PreferencesDialog) == []


def test_a_deleted_configuration_is_forgotten(window, monkeypatch):
    monkeypatch.setattr(window, "_confirm", lambda *a, **k: True)
    profile = window._current
    window.manager._make_instance(profile.id, False)
    window.manager._auto_times[profile.id] = [1.0]
    window._delete_profile()
    assert window.manager.instance(profile.id) is None
    assert profile.id not in window.manager._auto_times


def test_a_busy_configuration_is_not_forgotten(qapp, monkeypatch):
    manager = InstanceManager()
    inst = manager._make_instance("x", False)
    monkeypatch.setattr(manager, "is_busy", lambda _id: True)
    manager.forget("x")
    assert manager.instance("x") is inst


def _wrappers(kind) -> int:
    gc.collect()
    return sum(1 for thing in gc.get_objects() if type(thing) is kind)


@pytest.mark.parametrize("room", [8, 0])   # 0: every connection is refused
def test_rcl_connections_are_let_go(qapp, room):
    server = make_server(lambda request: {}, max_connections=room)
    before = None
    for turn in range(8):
        client = Client(server.name)
        client.send(b'RCL1 {"cmd": "status"}\n')
        assert _until(lambda: client.closed and server.open_connections() == 0)
        _flush()
        if turn == 1:
            before = _wrappers(QLocalSocket)
    assert _wrappers(QLocalSocket) - before == 6   # the test's own clients, one for each turn


@pytest.mark.parametrize("room", [8, 0])
def test_http_connections_are_let_go(qapp, room):
    from rulz_comfy_launcher.httpcontrol import HttpControlService

    service = HttpControlService(lambda request: {}, max_connections=room)
    assert service.start(0), service.error
    seen = []
    service._server.newConnection.connect(lambda: seen.append(1))
    try:
        for turn in range(8):
            sock = http_connect(service.port)
            assert _until(lambda: len(seen) == turn + 1)
            sock.close()
            assert _until(lambda: service.open_connections() == 0)
            _flush()
        assert _wrappers(QTcpSocket) == 0
    finally:
        service.stop()
        service.deleteLater()
        _flush()


# -- work done again for the same result -----------------------------------------------
def test_gpu_load_alone_does_not_make_the_preview_again(window, monkeypatch):
    calls = []
    monkeypatch.setattr(window, "_refresh_preview", lambda: calls.append(1))
    cards = sample_gpus()
    window._on_gpus()
    calls.clear()
    for load in range(5):
        window.gpu_monitor._gpus = [replace(card, utilization=load) for card in cards]
        window._on_gpus()
    assert calls == []
    window.gpu_monitor._gpus = cards[1:]
    window._on_gpus()
    assert calls == [1]


def test_python_is_looked_for_once_per_edit(qapp, tmp_path, monkeypatch):
    profile = Profile(name="w", port=18992, backend=BACKEND_WINDOWS, comfy_dir="C:\\ComfyUI", python="")
    window = make_window(tmp_path, monkeypatch, [profile])
    looked = []

    def python_for(p, *_a):
        looked.append(p.comfy_dir)
        return winlaunch.PythonChoice(p.comfy_dir + "\\venv\\Scripts\\python.exe", False, ())

    monkeypatch.setattr(winlaunch, "python_for", python_for)
    try:
        window.editor.comfy_dir.setText("C:\\Other")
        assert looked == ["C:\\Other"]
        assert "C:\\Other\\venv" in window.editor.preview.toPlainText()
        other = profile.clone("other")
        other.comfy_dir = "C:\\Third"
        assert window.editor.python_choice(other) is None
    finally:
        close_window(window)
        _flush()


def test_a_theme_switch_takes_the_old_style_sheet_off_first(qapp, monkeypatch):
    theme.apply_theme(qapp, theme.DARK)
    seen = []
    real = QApplication.setStyleSheet
    monkeypatch.setattr(QApplication, "setStyleSheet", lambda self, text: (seen.append(text), real(self, text)))
    theme.apply_theme(qapp, theme.LIGHT)
    assert seen == ["", theme.stylesheet()] and qapp.styleSheet() == theme.stylesheet()
    theme.apply_theme(qapp, theme.DARK)


def test_equal_option_lists_keep_the_rows(qapp, monkeypatch):
    panel = OptionsPanel()
    first = builtin_catalog()
    second = copy.deepcopy(first)
    second.version = "9.9.9"
    panel.set_options({"--lowvram": OptionState(True, "")}, first)
    builds = []
    real = panel._build
    monkeypatch.setattr(panel, "_build", lambda: (builds.append(1), real()))
    options = {"--novram": OptionState(True, "")}
    panel.set_options(options, second)
    assert builds == [] and panel._built_catalog is second and "9.9.9" in panel.source_label.text()
    assert panel._is_on("--novram") and not panel._is_on("--lowvram")
    third = copy.deepcopy(second)
    third.groups = []
    panel.set_options(options, third)   # the groups decide which ticks exclude each other
    assert builds == [1]
    panel.deleteLater()


def test_an_unknown_option_keeps_its_value(qapp):
    """The same unknown option, once as a flag and once with a value: the second needs a value field."""
    panel = OptionsPanel()
    first = builtin_catalog()
    for catalog in (first, copy.deepcopy(first)):   # one install, two installs with equal lists
        panel.set_options({"--foo": OptionState(True, "")}, first)
        options = {"--foo": OptionState(True, "bar")}
        panel.set_options(options, catalog)
        row = panel._rows["--foo"]
        row.check.setChecked(False)
        row.check.setChecked(True)
        assert options == {"--foo": OptionState(True, "bar")}
    panel.deleteLater()


def test_an_opened_section_stays_open_for_an_equal_list(qapp):
    panel = OptionsPanel()
    first = builtin_catalog()
    panel.set_options({}, first)
    section = next(iter(panel._sections.values()))
    section.set_expanded(True)
    panel.set_options({}, copy.deepcopy(first))
    assert section.is_expanded() and next(iter(panel._sections.values())) is section
    panel.deleteLater()


def test_the_preview_shows_a_python_that_appears_later(qapp, tmp_path, monkeypatch):
    profile = Profile(name="w", port=18992, backend=BACKEND_WINDOWS, comfy_dir="C:\\ComfyUI", python="",
                      gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa", "x")])
    found = [""]
    monkeypatch.setattr(winlaunch, "python_for", lambda *a: winlaunch.PythonChoice(found[0], False, ()))
    window = make_window(tmp_path, monkeypatch, [profile], sample_gpus())
    try:
        window._on_gpus()
        for path, refresh in (("C:\\one\\python.exe", window._on_gpus),
                              ("C:\\two\\python.exe", window.editor.options.changed.emit)):
            found[0] = path
            refresh()
            assert path in window.editor.preview.toPlainText()
    finally:
        close_window(window)
        _flush()


def test_a_search_makes_its_rows_while_the_page_is_hidden(qapp, monkeypatch):
    panel = OptionsPanel()
    panel.set_options({}, builtin_catalog())
    panel.show()
    seen = []
    real = panel._ensure_built
    monkeypatch.setattr(panel, "_ensure_built", lambda c: (seen.append(panel._host.isVisible()), real(c)))
    panel.search.setText("vram")
    assert seen and not any(seen) and panel._host.isVisible() and "--lowvram" in panel._rows
    panel.hide()
    panel.search.setText("")
    panel.only_enabled.setChecked(True)
    assert not panel._host.isHidden()
    panel.deleteLater()


def test_the_page_is_not_hidden_under_the_focus(qapp):
    panel = OptionsPanel()
    panel.set_options({"--lowvram": OptionState(True, "")}, builtin_catalog())
    panel.show()
    panel.activateWindow()
    row = panel._rows["--lowvram"]
    row.check.setFocus()
    if not _until(lambda: QApplication.focusWidget() is row.check, 50):
        pytest.skip("no keyboard focus here")
    hidden = []

    class Watch(QObject):
        def eventFilter(self, _obj, event):
            if event.type() == QEvent.Type.Hide:
                hidden.append(1)
            return False

    watch = Watch()
    panel._host.installEventFilter(watch)
    panel.search.setText("vram")
    assert hidden == [] and QApplication.focusWidget() is row.check
    panel.deleteLater()


def test_the_ram_bar_restyles_only_for_another_colour(qapp):
    bar = RamBar()
    bar.set_info(MemInfo(1000, 600), 10)
    changes = []

    class Watch(QObject):
        def eventFilter(self, _obj, event):
            if event.type() == QEvent.Type.StyleChange:
                changes.append(1)
            return False

    watch = Watch()
    bar._bar.installEventFilter(watch)
    bar.set_info(MemInfo(1000, 500), 10)
    assert changes == [] and bar._bar.value() == 50
    bar.set_info(MemInfo(1000, 50), 10)
    assert changes and "low" in bar._text.text()


def test_the_match_count_follows_the_log(qapp, monkeypatch):
    log = LogView(max_lines=3)
    log.feed("one\ntwo\n")
    reads = []
    real = LogView._plain_pieces
    monkeypatch.setattr(LogView, "_plain_pieces", lambda self: (reads.append(1), real(self))[1])
    assert [log.count_matches("ONE"), log.count_matches("one")] == [1, 1] and len(reads) == 1
    assert log.count_matches("two") == 1
    log.feed("one ")
    assert log.count_matches("one") == 2
    log.feed("\nx\ny\nz\n")   # the old lines drop out
    assert log.count_matches("one") == 0
    log.clear()
    assert log.count_matches("z") == 0


def test_the_gpu_rows_stay_for_the_same_cards(qapp):
    selector = GpuSelector()
    selector.set_gpus(sample_gpus())
    one = Profile(gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa", "A")])
    two = Profile(gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-bbbb", "B"), GpuRef("GPU-aaaa", "A")])
    selector.set_profile(one)
    row = selector._rows["GPU-aaaa"]["check"]
    selector.set_profile(two)
    assert selector._rows["GPU-aaaa"]["check"] is row
    assert [r["check"].isChecked() for r in selector._rows.values()] == [True, True]
    assert selector._rows["GPU-bbbb"]["primary"].isChecked()
    selector.set_profile(one)
    assert [r["check"].isChecked() for r in selector._rows.values()] == [True, False]
    assert [g.uuid for g in two.gpus] == ["GPU-bbbb", "GPU-aaaa"] and len(one.gpus) == 1   # only shown
    selector.set_profile(Profile(gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-gone", "Old")]))
    assert "GPU-gone" in selector._rows
    selector.set_profile(one)
    assert "GPU-gone" not in selector._rows
    selector.set_profile(None)
    assert not any(r["check"].isChecked() for r in selector._rows.values())


def test_an_unchanged_record_is_not_written_again(tmp_path, monkeypatch):
    records = detachedrun.DetachedRecords(tmp_path / "x.detached.json")
    records.put("p", {"pid": 0, "start": ""})
    saves = []
    real = records.save

    def save():
        saves.append(1)
        real()

    monkeypatch.setattr(records, "save", save)
    records.update("p", pid=7, start="9")
    records.update("p", pid=7, start="9")
    assert len(saves) == 1
    records.update("p", boot_id="")   # a field the record does not have yet
    assert len(saves) == 2


def test_a_record_that_was_not_saved_is_tried_again(tmp_path, monkeypatch):
    records = detachedrun.DetachedRecords(tmp_path / "x.detached.json")
    records.put("p", {"pid": 0})
    real = detachedrun.write_private_file

    def full(*_a):
        raise OSError("disk full")

    monkeypatch.setattr(detachedrun, "write_private_file", full)
    with pytest.raises(OSError):
        records.update("p", pid=7)
    monkeypatch.setattr(detachedrun, "write_private_file", real)
    records.update("p", pid=7)
    assert json.loads(records.path.read_text(encoding="utf-8"))["servers"]["p"]["pid"] == 7


# -- the helper that watches a detached server ----------------------------------------
def test_the_watching_loop_starts_only_sleep():
    script = detachedrun.build_helper_script("/tmp/x", "0123456789", None, 321, "98765", BOOT)
    watch = script[script.index("rcl_same()"):script.index("kill ")]
    assert "sed" not in watch and "cut" not in watch and "$(" not in watch


@pytest.mark.parametrize("name", ["python3", "a) S 1 2 (b) c", "* ? ["])
def test_the_helper_sees_its_server_end(bash, tmp_path, name):
    """The real helper script against a fake /proc: it waits while the start time is the same."""
    proc, folder = tmp_path / "proc" / "321", tmp_path / "run"
    proc.mkdir(parents=True)
    folder.mkdir()
    (folder / detachedrun.LOG_NAME).write_bytes(b"line\n")
    (tmp_path / "boot_id").write_bytes((BOOT + "\n").encode())
    stat = _stat_line(321, "98765").replace("python3", name)
    (proc / "stat").write_bytes(stat.encode())
    script = detachedrun.build_helper_script(_msys(folder), "0123456789", None, 321, "98765", BOOT)
    script = script.replace("/proc/sys/kernel/random/boot_id", _msys(tmp_path / "boot_id"))
    script = script.replace("/proc/", _msys(tmp_path / "proc") + "/")
    # Two rounds with the same process, then another one has its number.
    script = script.replace("; do rcl_pause 0.25; done", "; do echo round >&2; RCL_I=$((RCL_I + 1)); "
                            f"[ \"$RCL_I\" = 2 ] && echo '{_stat_line(321, '11111').strip()}' "
                            f"> '{_msys(proc / 'stat')}'; done")
    result = bash([], script)
    lines = result.stderr.decode().split("\n")
    assert lines.count("round") == 2 and "rcl-end 0123456789" in lines


def test_the_helper_ends_at_once_for_a_process_that_is_gone(bash, tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / detachedrun.LOG_NAME).write_bytes(b"line\n")
    (tmp_path / "boot_id").write_bytes((BOOT + "\n").encode())
    script = detachedrun.build_helper_script(_msys(folder), "0123456789", None, 321, "98765", BOOT)
    script = script.replace("/proc/sys/kernel/random/boot_id", _msys(tmp_path / "boot_id"))
    script = script.replace("/proc/", _msys(tmp_path) + "/none/")
    script = script.replace("; do rcl_pause 0.25; done", "; do echo round >&2; exit 3; done")
    err = bash([], script).stderr.decode()
    assert "rcl-end 0123456789" in err and "round" not in err and "No such file" not in err


# -- rcl ------------------------------------------------------------------------------
def test_rcl_does_not_load_the_model():
    code = ("import sys, rulz_comfy_launcher.rcl; "
            "print([m for m in sys.modules if m == 'rulz_comfy_launcher.model' or m.startswith('PySide6')])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          cwd=Path(__file__).resolve().parent.parent)
    assert done.stdout.strip() == "[]", done.stderr
