"""Three small flaws: the GPU text in the status bar was cut with several cards, "WSL RAM: no reading" showed
on a PC without WSL configurations, and "Runs in: Windows" left an empty cell in the ComfyUI install card.
Offscreen; no WSL, GPU or ComfyUI."""
from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QApplication, QScrollArea

import ui_support
from rulz_comfy_launcher import winlaunch
from rulz_comfy_launcher.gpus import GpuInfo
from rulz_comfy_launcher.model import BACKEND_WINDOWS, BACKEND_WSL, Profile
from rulz_comfy_launcher.ui import main_window
from rulz_comfy_launcher.wslmem import MemInfo

GB = 1024 * 1024
FINE = MemInfo(64 * GB, 40 * GB)
LONGEST = MemInfo(1024 * GB, 1000 * GB)   # "1000.0 / 1024.0 GB free", with "(last reading)" when idle

NAMES = ["NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "NVIDIA GeForce RTX 5090",
         "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA GeForce RTX 4090"]


def cards(count, used=97894, load=100, temperature=100):
    return [GpuInfo(i, f"GPU-{i}", NAMES[i], f"0:{i}", used, 98304, load, temperature) for i in range(count)]


class FakeRamMonitor(QObject):
    updated = Signal(object)
    unavailable = Signal(str)

    def __init__(self, job=None, interval_seconds=5, parent=None):
        super().__init__(parent)
        self.running = False
        self.last = self.last_age = None
        self.starts = 0

    def start(self, *args):
        self.running = True
        self.starts += 1

    def stop(self):
        self.running = False


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    windows = []
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window, "WinMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window.wsl, "run_bash", lambda *a, **k: ui_support._NeverFinishes())
    monkeypatch.setattr(winlaunch, "find_python",
                        lambda *a, **k: winlaunch.PythonChoice("C:\\C\\venv\\Scripts\\python.exe", False, ()))

    def build(profiles=None, width=1280, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.show()
        resize(window, width)
        windows.append(window)
        return window

    yield build
    for window in windows:
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def pump():
    for _ in range(3):
        QApplication.processEvents()
        # the event loop also deletes what deleteLater() left, which processEvents() alone does not
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def resize(window, width):
    window.resize(width, 860)
    pump()


def show_gpus(window, gpus):
    window.gpu_monitor._gpus = gpus
    window._on_gpus()
    pump()


def win(name="Win", port=8188):
    return Profile(name=name, port=port, backend=BACKEND_WINDOWS, comfy_dir="C:\\C")


def wsl_config(name="Linux", port=8190):
    return Profile(name=name, port=port)


# -- the GPU text in the status bar --------------------------------------------------------------------------

def assert_nothing_cut(window, gpus):
    strip = window.gpu_strip
    previous = 0
    for gpu in gpus:
        label = strip._items[gpu.uuid][0]
        text = label.text()
        assert label.isVisible()
        assert label.width() >= label.fontMetrics().horizontalAdvance(text), (window.width(), text)
        assert previous <= label.x() and label.geometry().right() < strip.width(), (window.width(), text)
        previous = label.geometry().right()
        assert text.startswith((f"GPU {gpu.index} ", f"{gpu.index}: "))
        assert f"{gpu.memory_used / 1024:.1f}" in text and f"{gpu.memory_total / 1024:.0f}" in text
        assert f"{gpu.utilization}%" in text and f"{gpu.temperature}°C" in text
        # screen readers get the whole line, whatever is shown
        assert gpu.short_name in label.accessibleName()
        assert gpu.short_name in text or gpu.short_name in label.toolTip()


@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [1100, 1280, 1920])
def test_every_card_keeps_its_numbers(make, count, width):
    window = make([wsl_config()], width=width, gpus=cards(count))
    show_gpus(window, cards(count))
    window.ram_bar.set_info(LONGEST, 10)
    window.ram_bar.set_idle()
    pump()
    assert window.width() == width and window.minimumWidth() == 1100
    assert window.minimumSizeHint().width() <= 1100
    assert window.ram_bar.width() >= window.ram_bar.sizeHint().width()
    assert_nothing_cut(window, cards(count))


def test_the_text_comes_back_when_there_is_room_again(make):
    window = make([wsl_config()], width=1920, gpus=cards(1))
    show_gpus(window, cards(1))
    label, bar = window.gpu_strip._items["GPU-0"]
    full = label.text()
    assert bar.isVisible() and "Blackwell" in full and not label.toolTip()
    show_gpus(window, cards(4))                          # more cards: shorter
    assert_nothing_cut(window, cards(4))
    assert not window.gpu_strip._items["GPU-0"][1].isVisible()
    show_gpus(window, cards(1))                          # fewer: full again
    assert window.gpu_strip._items["GPU-0"][0].text() == full
    show_gpus(window, cards(3))
    resize(window, 1100)
    short = window.gpu_strip._items["GPU-0"][0].text()
    assert_nothing_cut(window, cards(3))
    resize(window, 3000)
    assert window.gpu_strip._items["GPU-0"][0].text() != short
    assert "Blackwell" in window.gpu_strip._items["GPU-0"][0].text() and window.gpu_strip._items["GPU-0"][1].isVisible()


@pytest.mark.parametrize("width", range(1100, 1941, 70))
def test_a_new_reading_alone_does_not_change_the_step(make, width):
    window = make([wsl_config()], width=width, gpus=cards(3))
    steps = set()
    for used, load, temperature in ((97894, 100, 100), (512, 3, 34), (10240, 10, 99), (97894, 100, 100)):
        show_gpus(window, cards(3, used, load, temperature))
        steps.add((window.gpu_strip._step, window.gpu_strip._items["GPU-0"][1].isVisible()))
        assert_nothing_cut(window, cards(3, used, load, temperature))
    assert len(steps) == 1


# -- the RAM readout without WSL -----------------------------------------------------------------------------

def test_no_wsl_configuration_no_readout_until_a_reading(make):
    window = make([win()])
    assert not window.ram_bar.isVisible() and window.ram_bar.title == "RAM"
    assert window.ram_monitor.starts == window.win_ram_monitor.starts == 0
    window.ram_bar.set_info(FINE, 10)
    assert window.ram_bar.isVisible()
    window._sync_ram_monitor()                           # nothing runs: the reading stays, marked as old
    assert window.ram_bar.isVisible() and "(last reading)" in window.ram_bar._text.text()


def test_the_readout_follows_the_configurations(make, monkeypatch):
    window = make([win()])
    window._new_profile()
    added = window._current
    added.backend = BACKEND_WSL
    window.editor.set_profile(added)
    window._on_profile_edited()
    assert window.ram_bar.isVisible() and window.ram_bar.title == "WSL RAM"
    window.editor.backend.setCurrentIndex(window.editor.backend.findData(BACKEND_WINDOWS))
    assert not window.ram_bar.isVisible()
    window.editor.backend.setCurrentIndex(window.editor.backend.findData(BACKEND_WSL))
    assert window.ram_bar.isVisible()
    window._duplicate_profile()
    monkeypatch.setattr(window, "_confirm", lambda *a, **k: True)
    window._delete_profile()
    assert window.ram_bar.isVisible()                    # one WSL configuration is left
    window._select_profile(added)
    window._delete_profile()
    assert not window.ram_bar.isVisible()
    assert window.ram_monitor.starts == window.win_ram_monitor.starts == 0


def test_with_a_wsl_configuration_the_readout_is_as_before(make):
    window = make([win(), wsl_config()])
    assert window.ram_bar.isVisible() and window.ram_bar.title == "WSL RAM"
    assert window.ram_bar._text.text() == "no reading"


def test_a_first_reading_during_a_status_message_waits_for_it(make):
    window = make([win()])
    window.statusBar().showMessage("Saved")
    window.ram_bar.set_info(FINE, 10)
    pump()
    assert not window.ram_bar.isVisible()                # not drawn over the message
    window.statusBar().clearMessage()
    assert window.ram_bar.isVisible()
    window.statusBar().showMessage("Saved")
    window.statusBar().clearMessage()
    assert window.ram_bar.isVisible()


def test_a_hidden_readout_stays_hidden_after_a_status_message(make):
    window = make([win()])
    window.statusBar().showMessage("Saved")
    window.statusBar().clearMessage()
    assert not window.ram_bar.isVisible()


# -- the ComfyUI install card --------------------------------------------------------------------------------

def shown_cells(editor):
    """{row: {column: widget}} of the visible labels and fields above "Found:"."""
    cells: dict[int, dict[int, object]] = {}
    grid = editor._grid if hasattr(editor, "_grid") else editor.name.parentWidget().layout().itemAt(1).layout()
    for index in range(grid.count()):
        row, column, _, span = grid.getItemPosition(index)
        widget = grid.itemAt(index).widget()
        if 1 <= row <= 4 and widget.isVisible():
            for offset in range(span):
                cells.setdefault(row, {})[column + offset] = widget
    return cells


def tab_order(editor):
    fields = {editor.name: "name", editor.port: "port", editor.distro: "distro", editor.listen: "listen",
              editor.comfy_dir: "folder", editor.browse: "browse", editor.user: "user", editor.python: "python"}
    widget, seen = editor.name, []
    while True:
        if widget in fields and widget.isVisible() and widget.focusPolicy() & Qt.FocusPolicy.TabFocus:
            seen.append(fields[widget])
        widget = widget.nextInFocusChain()
        if widget is editor.name:
            return seen


@pytest.mark.parametrize("width", [1100, 1280, 1920])
def test_no_empty_cell_in_either_mode(make, width):
    window = make([win()], width=width)
    editor = window.editor
    for backend, order in ((BACKEND_WINDOWS, ["name", "port", "listen", "folder", "browse", "python"]),
                           (BACKEND_WSL, ["name", "port", "distro", "listen", "folder", "user", "python"]),
                           (BACKEND_WINDOWS, ["name", "port", "listen", "folder", "browse", "python"])):
        editor.backend.setCurrentIndex(editor.backend.findData(backend))
        pump()
        cells = shown_cells(editor)
        assert cells and all(sorted(row) == [0, 1, 2, 3] for row in cells.values()), {
            r: sorted(c) for r, c in cells.items()}
        assert tab_order(editor) == order
        assert editor.listen_label.buddy() is editor.listen and editor.folder_label.text() == "ComfyUI folder"
        # reading order: rows downwards, left to right
        boxes = [(w.mapTo(editor, w.rect().topLeft()).y() // 30, w.mapTo(editor, w.rect().topLeft()).x(), n)
                 for n, w in (("name", editor.name), ("port", editor.port), ("listen", editor.listen),
                              ("folder", editor.comfy_dir), ("python", editor.python))]
        assert [n for *_, n in sorted(boxes)] == ["name", "port", "listen", "folder", "python"]


def test_browse_stays_in_view_at_the_smallest_width(make):
    window = make([win()], width=1100, gpus=cards(2)[1:])   # an ordinary card name
    show_gpus(window, cards(2)[1:])
    scroll = window.editor.findChild(QScrollArea)
    browse = window.editor.browse
    assert browse.mapTo(scroll.viewport(), browse.rect().topRight()).x() < scroll.viewport().width()


def test_a_fluttering_ram_reading_does_not_flip_the_step(make):
    """Around the warning level the RAM text gains and loses ", low"; around 10 GB free it gains a digit."""
    window = make([wsl_config()], width=1100, gpus=cards(3))
    show_gpus(window, cards(3))
    readings = [MemInfo(64 * GB, int(free * GB)) for free in (10.0, 9.9)]
    flipped = []
    for width in range(1100, 1941, 3):
        resize(window, width)
        for limit in (10, 90):                           # not low / low
            seen = []
            for info in readings * 2 + [readings[0]]:
                for warn in (limit, 90 if limit == 10 else 10):
                    window.ram_bar.set_info(info, warn)
                    pump()
                    seen.append(window.gpu_strip._step)
            if seen[2:6] != seen[6:10]:
                flipped.append((width, seen))
            elif len(set(seen[2:])) != 1:
                flipped.append((width, seen))
    assert not flipped, flipped[:3]
    assert_nothing_cut(window, cards(3))


def test_an_old_wsl_reading_goes_with_the_last_wsl_configuration(make, monkeypatch):
    window = make([win(), wsl_config()])
    window.ram_bar.set_info(FINE, 10)
    window._sync_ram_monitor()
    assert window.ram_bar.isVisible() and "(last reading)" in window.ram_bar._text.text()
    monkeypatch.setattr(window, "_confirm", lambda *a, **k: True)
    window._select_profile(window.store.profiles[1])
    window._delete_profile()
    assert not window.ram_bar.isVisible() and window.ram_bar.title == "RAM"
