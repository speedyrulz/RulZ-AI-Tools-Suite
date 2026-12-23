"""The slowdowns left over from the speed audit of 2026-12 (0.3.5): removing a library and closing
the old engine do not hold up the window."""

from __future__ import annotations

import threading

from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.engine.runner import InProcessRunner
from posematch.library import add_sources
from posematch.ui import library_panel
from posematch.ui.engine_host import EngineHost
from posematch.ui.main_window import REMOVING_BUSY_NOTE
from qtutil import pump, settle
from test_ui_flow import build, create_library, reference_folder, windows  # noqa: F401 - fixtures


class SlowRemove:
    """remove_library that waits for a gate, as it does with a large library."""

    def __init__(self, monkeypatch):
        self.gate, self.entered, self.threads = threading.Event(), threading.Event(), []
        self.real = library_panel.remove_library
        monkeypatch.setattr(library_panel, "remove_library", self)

    def __call__(self, *args):
        self.threads.append(threading.current_thread())
        self.entered.set()
        assert self.gate.wait(30)
        return self.real(*args)


def test_a_library_is_removed_in_the_background(qapp, tmp_path, monkeypatch, build):  # noqa: F811
    window = build()
    panel = window.library_panel
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    slow = SlowRemove(monkeypatch)
    panel._remove_library("Poses")  # returns at once
    assert slow.entered.wait(10) and slow.threads != [threading.current_thread()]
    assert panel.removing and panel.current_library() == "Poses" and "Removing" in panel.summary.text()
    for button in (panel.new_button, panel.add_button, panel.remove_library_button, panel.analyse_button,
                   panel.more_button, panel.combo):
        assert not button.isEnabled()
    panel._remove_library("Poses")  # a second one does nothing
    window._start_index("Poses")
    assert not panel.is_running() and window.note.toolTip() == REMOVING_BUSY_NOTE
    window._clear_results()
    assert not window.clearing
    window.open_settings()
    slow.gate.set()
    pump(qapp, lambda: not panel.removing, what="the removal")
    assert len(slow.threads) == 1 and panel.current_library() is None and panel.new_button.isEnabled()
    assert panel.summary.isHidden() and window.settings.last_library is None


def test_closing_the_window_waits_for_the_removal(qapp, tmp_path, monkeypatch, build):  # noqa: F811
    window = build()
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    slow = SlowRemove(monkeypatch)
    window.library_panel._remove_library("Poses")
    assert slow.entered.wait(10)
    threading.Timer(0.2, slow.gate.set).start()
    window.close()
    assert not slow.threads[0].is_alive() and not window.library_panel.removing
    settle(qapp)  # its answer arrives after the end and changes nothing
    from posematch.library.store import list_libraries
    assert list_libraries(window.data_dir) == []


class SlowClose(InProcessRunner):
    """A runner that may be closed from any thread and takes until the gate to close."""

    safe_to_stop_from_any_thread = True

    def __init__(self, gate):
        super().__init__(FakeEngine(), "cpu")
        self.gate, self.closers, self.done = gate, [], threading.Event()

    def close(self):
        if not self.closers:
            self.closers.append(threading.current_thread())
            assert self.gate.wait(30)
            super().close()
            self.done.set()


def test_the_old_engine_is_closed_in_the_background_and_before_the_new_one_starts(qapp, tmp_path):
    gate, made = threading.Event(), []

    def factory(_name, _device, _idle):
        made.append(SlowClose(gate))
        if len(made) == 2:
            assert made[0].done.is_set()  # two models never need the card's memory at once
        return made[-1]

    host = EngineHost(tmp_path / "data", "fake", "cpu", factory=factory)
    try:
        answers = []
        host.input_ready.connect(lambda token, _found: answers.append(token))
        image = make_fake_image(tmp_path / "q.png", 20)
        host.search(1, image)
        pump(qapp, lambda: answers == [1], what="the first search")
        host.set_engine("fake", "cpu", 5)  # returns while the old one is still closing
        assert not made[0].done.is_set() and host.status == "not loaded"
        host.search(2, image)
        settle(qapp, 0.3)
        assert len(made) == 1 and answers == [1]
        assert made[0].closers != [threading.current_thread()]
        gate.set()
        pump(qapp, lambda: answers == [1, 2], what="the search on the new engine")
        assert len(made) == 2 and host._closing == []
    finally:
        gate.set()
        host.shutdown()
    assert made[1].done.is_set()


def test_shutdown_waits_for_the_old_engine_and_starts_no_new_one(qapp, tmp_path):
    gate, made = threading.Event(), []
    host = EngineHost(tmp_path / "data", "fake", "cpu",
                      factory=lambda *_a: made.append(SlowClose(gate)) or made[-1])
    image = make_fake_image(tmp_path / "q.png", 20)
    host.search(1, image)
    pump(qapp, lambda: host.status == "loaded", what="the first engine")
    host.set_engine("fake", "cpu", 5)
    host.search(2, image)
    settle(qapp, 0.1)
    threading.Timer(0.2, gate.set).start()
    host.shutdown()
    assert made[0].done.is_set() and len(made) == 1 and not host._engine_thread.is_alive()
