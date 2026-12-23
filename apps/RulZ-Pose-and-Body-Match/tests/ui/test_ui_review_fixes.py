"""Review fixes for the window (B3): stale replies, unload while busy, fresh reference sets, an
off-thread preview, the settings dialog and the CPU-only engine."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QImage

from posematch.contract import Person
from posematch.engine.errors import WorkerStopped
from posematch.engine.fake import make_fake_image
from posematch.ui import engine_host, input_panel
from posematch.ui import settings as settings_module
from posematch.ui.app import create_window
from posematch.ui.input_panel import ImageView, InputPanel
from posematch.ui.main_window import MainWindow
from posematch.ui import theme
from qtutil import pump, settle
from test_ui_flow import (  # noqa: F401  (fixtures and helpers)
    CARDS, analyse, build, create_library, ready, reference_folder, search, windows,
)


class BlockingRunner:
    """A runner that can be stopped from another thread: every analyse waits until unload()
    (or close()) and then raises WorkerStopped, like an EngineWorker whose engine was unloaded."""

    engine_id = "fake-v1"
    has_joint_conf = True
    load_s = None
    is_loaded = False
    safe_to_stop_from_any_thread = True

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.stopped = threading.Event()

    def analyse_file(self, path, **kwargs):
        self.entered.set()
        self.stopped.wait(30)
        raise WorkerStopped("unloaded")

    def unload(self) -> None:
        self.stopped.set()

    def close(self) -> None:
        self.stopped.set()


# -- 2. a ranking asked for before a new input is never shown beside it -----------------------


def test_old_ranking_is_not_shown_beside_a_new_input(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "a.png", 30))
    gate, calls = threading.Event(), []
    real = engine_host.rank_references

    def slow(refset, query, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            assert gate.wait(30)
        return real(refset, query, **kwargs)

    monkeypatch.setattr(engine_host, "rank_references", slow)
    shown = []
    real_set = window.results.set_result
    monkeypatch.setattr(window.results, "set_result", lambda r: (shown.append(window._analysis is not None), real_set(r))[1])
    window._request_score()  # a score is in flight (blocked)
    pump(qapp, lambda: calls, what="the score to start")
    window.engines[0].delay = 0.6  # the new input takes a while to analyse
    window.input_panel.use_path(str(make_fake_image(tmp_path / "b.png", -50)))
    gate.set()  # the old ranking is finished now, while the new input is still analysed
    settle(qapp, 0.3)
    assert window._analysis is None and shown == []  # nothing of the old ranking is on screen
    pump(qapp, lambda: window.results.model.rowCount() > 0, what="the new results")
    assert shown == [True]


# -- 3. a reference set read for a library that was removed is never used ----------------------


def test_reference_set_of_a_removed_library_is_not_used(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "a.png", 30))
    gate, loading = threading.Event(), []
    real = engine_host.load_reference_set

    def slow(*args, **kwargs):
        loading.append(1)
        result = real(*args, **kwargs)  # read while the library still exists
        assert gate.wait(30)
        return result

    monkeypatch.setattr(engine_host, "load_reference_set", slow)
    window._reload_and_rescore()  # the set is being read
    pump(qapp, lambda: loading, what="the reading to start")
    scored = []
    real_score = window.host.score
    monkeypatch.setattr(window.host, "score", lambda *a, **k: (scored.append(1), real_score(*a, **k))[1])
    window.library_panel._remove_library("Poses")  # the last library goes while its set loads
    pump(qapp, lambda: not window.library_panel.removing, what="the removal")
    assert window.library_panel.current_library() is None
    gate.set()
    settle(qapp, 0.5)
    assert window._refset is None and scored == []


# -- 4. Unload now while loading or analysing ----------------------------------------------------


def test_unload_now_ends_a_search_that_is_loading(qapp, tmp_path, build):
    runner = BlockingRunner()
    window = build(factory=lambda n, d, i: runner)
    assert not window.unload_button.isEnabled()
    window.input_panel.use_path(str(make_fake_image(tmp_path / "q.png", 20)))
    pump(qapp, lambda: runner.entered.is_set() and window.unload_button.isEnabled(), what="the busy engine")
    window.unload_button.click()
    text = "The engine was unloaded before the search finished. Choose the image again to search."
    pump(qapp, lambda: window.input_panel.status.text() == text, what="the stopped message")
    assert window.message_dialog is None and window.vram_dialog is None  # not an error
    pump(qapp, lambda: not window.unload_button.isEnabled(), what="the button to go off again")


def test_unload_now_ends_an_index_run(qapp, tmp_path, build):
    runner = BlockingRunner()
    window = build(factory=lambda n, d, i: runner)
    create_library(qapp, window, reference_folder(tmp_path))
    panel = window.library_panel
    panel.analyse_button.click()
    pump(qapp, lambda: runner.entered.is_set() and window.unload_button.isEnabled(), what="the busy engine")
    window.unload_button.click()
    pump(qapp, lambda: not panel._running and panel.summary.isVisible(), what="the run to end")
    assert "Stopped early" in panel.summary.text()
    assert window.message_dialog is None and not panel.message.isVisibleTo(panel)


# -- 5. every new search reads the library's saved results again ---------------------------------


def test_a_deleted_reference_file_is_not_matched_by_the_next_search(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "a.png", 30))
    assert "ref_arm.png" in [Path(e.path).name for e in window.results.model.entries()]
    (tmp_path / "refs" / "ref_arm.png").unlink()
    window.results.clear()
    search(qapp, window, make_fake_image(tmp_path / "b.png", 40))
    names = [Path(e.path).name for e in window.results.model.entries()]
    assert names and "ref_arm.png" not in names


def test_sliders_and_person_clicks_reuse_the_loaded_set(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "a.png", 30))
    loads = []
    real = window.host.load_references
    monkeypatch.setattr(window.host, "load_references", lambda *a, **k: (loads.append(1), real(*a, **k))[1])
    window.controls.pose_slider.setValue(80)  # re-scores with the loaded set
    window._request_score()
    settle(qapp, 0.2)
    assert window.results.model.rowCount() > 0
    assert loads == []


# -- 7. the preview is decoded off the UI thread -------------------------------------------------


def test_a_newer_inputs_preview_is_not_replaced_by_an_older_slow_decode(qapp, tmp_path, monkeypatch):
    slow = make_fake_image(tmp_path / "slow.png", 10)
    fast = make_fake_image(tmp_path / "fast.png", 20)

    def fake_decode(path):
        if "slow" in path:
            time.sleep(0.6)
            return QImage(30, 40, QImage.Format.Format_RGB32), 30, 40
        return QImage(50, 60, QImage.Format.Format_RGB32), 50, 60

    monkeypatch.setattr(input_panel, "decode_preview", fake_decode)
    panel = InputPanel(tmp_path)
    chosen = []
    panel.input_chosen.connect(chosen.append)
    start = time.monotonic()
    panel.use_path(str(slow))
    panel.use_path(str(fast))
    assert time.monotonic() - start < 0.4 and len(chosen) == 2  # nothing waits for a decode
    pump(qapp, lambda: panel.image_view.hasImage(), what="the preview")
    settle(qapp, 1.0)  # the slow decode finishes now
    assert panel.image_view.source_size() == (50, 60)
    panel.deleteLater()


def test_the_preview_fills_the_drop_zone(qapp, tmp_path):
    """The image takes the whole drop zone, not the third left between the prompt's two stretches
    (a small preview makes it hard to click one of several people)."""
    image = tmp_path / "tall.png"
    picture = QImage(400, 600, QImage.Format.Format_RGB32)
    picture.fill(0)
    assert picture.save(str(image))
    panel = InputPanel(tmp_path)
    panel.resize(400, 600)
    panel.show()
    panel.use_path(str(image))
    pump(qapp, lambda: panel.image_view.hasImage(), what="the preview")
    settle(qapp, 0.2)
    zone, view = panel.drop_zone.height(), panel.image_view.height()
    assert view >= 0.8 * (zone - 32), (view, zone)  # 16 px margins top and bottom
    panel.clear_image()
    settle(qapp, 0.2)
    assert panel.drop_zone.prompt.isVisible() and not panel.image_view.isVisible()
    panel.close()
    panel.deleteLater()


def test_a_large_preview_is_scaled_down_but_keeps_the_original_size(qapp, tmp_path):
    big = tmp_path / "big.png"
    image = QImage(4100, 300, QImage.Format.Format_RGB32)
    image.fill(0)
    assert image.save(str(big))
    preview, width, height = input_panel.decode_preview(str(big))
    assert (width, height) == (4100, 300)
    assert max(preview.width(), preview.height()) == input_panel.PREVIEW_MAX


def test_skeleton_lands_on_the_same_pixel_with_a_downscaled_preview(qapp):
    joints = np.full((17, 2), (100.0, 200.0), dtype=np.float32)
    person = Person(
        joints3d=np.zeros((17, 3), dtype=np.float32), conf=np.ones(17, dtype=np.float32),
        joints2d=joints, bbox=(80.0, 150.0, 120.0, 250.0), det_score=1.0,
    )
    spots = []
    for preview_size in ((200, 400), (100, 200)):  # full size, then a half-size preview of the same image
        view = ImageView()
        view.resize(400, 400)
        view.setPreview(QImage(*preview_size, QImage.Format.Format_RGB32), (200, 400))
        view.setPeople([person], 0)
        shot = view.grab().toImage()
        spots.append(shot.pixelColor(200, 200).name())
    accent = theme.colour("accent").name()
    assert spots[0] == spots[1] == accent


# -- 8. the settings dialog starts from what is running --------------------------------------------


def test_apply_with_only_the_theme_changed_keeps_the_running_cpu_engine(qapp, tmp_path, windows):
    data = tmp_path / "data"
    settings_module.save(settings_module.Settings(engine="nlf-l", device="NVIDIA GeForce RTX 4060 Ti"), data)
    window = create_window(
        ["--engine", "rtmw3d-x", "--device", "cpu", "--data-dir", str(data)],
        runner_factory=lambda n, d, i: None,
    )
    windows.append(window)
    window._card_lister = lambda: list(CARDS)
    window.show()
    made = []
    real = window.host.set_engine
    window.host.set_engine = lambda *a: (made.append(a), real(*a))[1]
    window.open_settings()
    dialog = window.settings_dialog
    assert dialog.selected_engine() == "rtmw3d-x" and not dialog.card_combo.isEnabled()
    dialog.theme_combo.setCurrentIndex(dialog.theme_combo.findData("light"))
    dialog.apply_button.click()
    assert made == []  # the engine was not switched
    assert (window.engine, window.device, window.host.engine_name) == ("rtmw3d-x", "cpu", "rtmw3d-x")
    saved = json.loads((data / "settings.json").read_text(encoding="utf-8"))
    assert saved["theme"] == "light"
    assert (saved["engine"], saved["device"]) == ("nlf-l", "NVIDIA GeForce RTX 4060 Ti")  # command line is not saved


def test_changing_only_the_idle_minutes_keeps_the_running_engine_and_saves_only_that(qapp, tmp_path, windows):
    data = tmp_path / "data"
    settings_module.save(settings_module.Settings(engine="nlf-l", device="NVIDIA GeForce RTX 4060 Ti"), data)
    window = create_window(["--engine", "rtmw3d-x", "--device", "cpu", "--data-dir", str(data)],
                           runner_factory=lambda n, d, i: None)
    windows.append(window)
    window.open_settings()
    window.settings_dialog.idle_spin.setValue(11)
    window.settings_dialog.apply_button.click()
    assert (window.engine, window.device, window.idle_minutes) == ("rtmw3d-x", "cpu", 11)
    saved = json.loads((data / "settings.json").read_text(encoding="utf-8"))
    assert saved["idle_minutes"] == 11 and (saved["engine"], saved["device"]) == ("nlf-l", "NVIDIA GeForce RTX 4060 Ti")


# -- 9. RTMW3D-x always runs on the CPU ---------------------------------------------------------------


def test_cpu_only_engine_ignores_the_saved_card(qapp, tmp_path, windows):
    data = tmp_path / "data"
    settings_module.save(settings_module.Settings(engine="nlf-l", device="NVIDIA GeForce RTX 4060 Ti"), data)
    window = create_window(["--engine", "rtmw3d-x", "--data-dir", str(data)], runner_factory=lambda n, d, i: None)
    windows.append(window)
    assert window.device == "cpu" and window.host.device == "cpu"
    assert not [w for w in window.warnings if "--device" in w]  # no card was given: nothing to warn about


def test_cpu_only_engine_warns_when_a_card_is_given(qapp, tmp_path, windows):
    window = create_window(
        ["--engine", "rtmw3d-x", "--device", "NVIDIA GeForce RTX 4060 Ti", "--data-dir", str(tmp_path / "data")],
        runner_factory=lambda n, d, i: None,
    )
    windows.append(window)
    assert window.device == "cpu" and window.host.device == "cpu"
    assert any("--device" in w and "CPU" in w for w in window.warnings)


def test_a_card_engine_keeps_its_card(qapp, tmp_path, windows):
    window = create_window(
        ["--engine", "nlf-l", "--device", "NVIDIA GeForce RTX 4060 Ti", "--data-dir", str(tmp_path / "data")],
        runner_factory=lambda n, d, i: None,
    )
    windows.append(window)
    assert window.device == "NVIDIA GeForce RTX 4060 Ti" and not window.warnings


# -- B4 3. the CPU-only rule covers every built-in engine ------------------------------------------


def test_every_built_in_engine_has_a_device_need(monkeypatch):
    from posematch.engine import registry
    from posematch.ui.dialogs import CARD_ENGINES, CPU_ONLY_ENGINES

    monkeypatch.delenv(registry.EXTRA_ENGINES_ENV, raising=False)
    names = set(registry.engine_names()) - {"fake"}
    assert names == set(CPU_ONLY_ENGINES) | set(CARD_ENGINES) and not (CPU_ONLY_ENGINES & CARD_ENGINES)


def test_flip_engine_runs_on_the_cpu_and_warns_when_a_card_is_given(qapp, tmp_path, windows):
    data = tmp_path / "data"
    settings_module.save(settings_module.Settings(engine="nlf-l", device="NVIDIA GeForce RTX 4060 Ti"), data)
    window = create_window(["--engine", "rtmw3d-x-flip", "--data-dir", str(data)], runner_factory=lambda n, d, i: None)
    windows.append(window)
    assert window.device == "cpu" and window.host.device == "cpu" and not window.warnings
    other = create_window(
        ["--engine", "rtmw3d-x-flip", "--device", "NVIDIA GeForce RTX 4060 Ti", "--data-dir", str(data)],
        runner_factory=lambda n, d, i: None,
    )
    windows.append(other)
    assert other.device == "cpu" and any("--device" in w for w in other.warnings)


def test_switching_to_a_cpu_only_engine_uses_cpu_whatever_card_is_given(qapp, tmp_path, build):
    window = build()
    window._apply_engine("rtmw3d-x-flip", "NVIDIA GeForce RTX 4060 Ti", 5)  # settings result or "Use <card>"
    assert window.device == "cpu" and window.host.device == "cpu"
    window._use_card("NVIDIA GeForce RTX 5060 Ti", None)
    assert window.device == "cpu" and window.host.device == "cpu"


# -- B4 4. one preview decode at a time --------------------------------------------------------------


def test_quick_picks_decode_at_most_the_one_in_progress_and_the_last(qapp, tmp_path, monkeypatch):
    decoded = []

    def slow_decode(path):
        decoded.append(Path(path).name)
        time.sleep(0.4)
        return QImage(50, 60, QImage.Format.Format_RGB32), 50, 60

    monkeypatch.setattr(input_panel, "decode_preview", slow_decode)
    panel = InputPanel(tmp_path)
    paths = [str(make_fake_image(tmp_path / f"p{i}.png", 10 * i)) for i in range(5)]
    for path in paths:
        panel.use_path(path)
    pump(qapp, lambda: panel.image_view.hasImage(), what="the last preview")
    settle(qapp, 0.5)
    assert decoded[-1] == "p4.png" and len(decoded) <= 2
    assert panel.image_view.source_size() == (50, 60)
    panel._jobs.close()
    panel.deleteLater()
    settle(qapp, 0.2)
    assert panel._jobs._thread is not None and not panel._jobs._thread.is_alive()