"""The panels end to end, offscreen: a library built and analysed through the panel, an input
searched, the grid, the controls, the dialogs, paste, and closing. The engine is the fake engine
in an InProcessRunner through an injected factory; the card lister is injected too."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QMimeData, QPoint, Qt, QUrl
from PySide6.QtGui import QColor, QGuiApplication, QImage
from PySide6.QtTest import QTest

from posematch import gpu
from posematch.engine.errors import EngineLoadError, NotEnoughVramError
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.engine.runner import InProcessRunner
from posematch.gpu import Card
from posematch.library import DataLock, list_libraries
from posematch.library.rank import GroupEntry, RankedEntry, RankResult
from posematch.ui import inputs
from posematch.ui import settings as settings_module
from posematch.ui.main_window import MainWindow
from posematch.ui.results import ResultsPanel
from qtutil import pump, settle

CARDS = [
    Card(0, "NVIDIA GeForce RTX 5060 Ti", "GPU-a", 15000, 16311),
    Card(1, "NVIDIA GeForce RTX 4060 Ti", "GPU-b", 8000, 8188),
]


class SlowFake(FakeEngine):
    def __init__(self, delay: float = 0.0) -> None:
        super().__init__()
        self.delay = delay

    def analyse(self, image_rgb, boxes=None):
        import time

        if self.delay:
            time.sleep(self.delay)
        return super().analyse(image_rgb, boxes)


class VramRunner:
    engine_id = "fake-v1"
    has_joint_conf = True
    load_s = None
    is_loaded = False

    def analyse_file(self, path, **kwargs):
        raise NotEnoughVramError(
            "no room", phase="load", card_name="NVIDIA GeForce RTX 4060 Ti", free_mib=1000, need_mib=3072,
            cards=[("NVIDIA GeForce RTX 4060 Ti", 1000), ("NVIDIA GeForce RTX 5060 Ti", 15000)],
        )

    def close(self):
        pass


@pytest.fixture
def windows():
    made: list[MainWindow] = []
    yield made
    for w in made:
        w.close()
        if w.quit_dialog is not None:  # a test left a batch's picks unsaved: answer the question
            w.quit_dialog.confirm_button.click()
        assert not w.host._engine_thread.is_alive() and not w.host._score_thread.is_alive()
    # Delete the windows for real: a closed window that lives on is re-styled by every theme switch
    # in every later test, which makes the whole session slow.
    for w in made:
        w.deleteLater()
    made.clear()
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()


@pytest.fixture
def build(qapp, tmp_path, windows):
    """build(...) -> window. The data folder is tmp_path/data."""

    def make(engines=None, factory=None, card_lister=None, settings=None, engine="fake", device="cpu"):
        data = tmp_path / "data"
        engines = list(engines or [SlowFake()])
        runners = []

        def default_factory(name, dev, idle_s):
            eng = engines[min(len(runners), len(engines) - 1)]
            runners.append(eng)
            return InProcessRunner(eng, dev)

        loaded = settings or settings_module.Settings(engine=engine, device=device)
        window = MainWindow(
            data, loaded, engine=engine, device=device, runner_factory=factory or default_factory,
            card_lister=card_lister or (lambda: list(CARDS)),
        )
        window.engines = engines
        windows.append(window)
        window.show()
        qapp.processEvents()
        return window

    return make


def reference_folder(tmp_path: Path, extra=True) -> Path:
    folder = tmp_path / "refs"
    for name, yaw, kw in (
        ("ref_m60.png", -60, {}), ("ref_m30.png", -30, {}), ("ref_a_p30.png", 30, {}),
        ("ref_p60.png", 60, {}), ("ref_arm.png", 30, {"raised_arm": True}),
    ):
        make_fake_image(folder / name, yaw, **kw)
    if extra:
        make_fake_image(folder / "nobody.png", 0, no_person=True)
        (folder / "broken.png").write_bytes(b"not an image at all")
    return folder


def create_library(qapp, window: MainWindow, folder: Path, name: str = "Poses") -> None:
    panel = window.library_panel
    panel.open_new_dialog()
    dialog = panel.dialog
    dialog.name_edit.setText(name)
    assert dialog.add_path(folder)
    dialog.create_button.click()
    pump(qapp, lambda: panel.current_library() == name, what="the new library")


def analyse(qapp, window: MainWindow) -> None:
    panel = window.library_panel
    panel.analyse_button.click()
    pump(qapp, lambda: not panel._running and panel.summary.isVisible(), what="the analysis")


def search(qapp, window: MainWindow, image: Path, rows: bool = True) -> None:
    window.input_panel.use_path(str(image))
    if rows:
        pump(qapp, lambda: window.results.model.rowCount() > 0, what="the results")


@pytest.fixture
def ready(qapp, tmp_path, build):
    """A window with an analysed library and nothing searched yet."""
    window = build()
    create_library(qapp, window, reference_folder(tmp_path))
    analyse(qapp, window)
    return window


# -- the whole flow -----------------------------------------------------------------------------


def test_end_to_end_library_analyse_search(qapp, tmp_path, ready):
    window = ready
    info = list_libraries(window.data_dir)[0]
    assert info.members == 7 and info.valid_by_engine["fake-v1"] == 7  # an unreadable file is a valid (final) result too
    assert "of 7 analysed for FAKE" in window.library_panel.info.text()
    assert "Analysed now: 5 with a person, 1 without, 1 unreadable" in window.library_panel.summary.text()

    query = make_fake_image(tmp_path / "query.png", 30)
    search(qapp, window, query)
    names = [Path(e.path).name for e in window.results.model.entries()]
    assert names[0] in ("ref_a_p30.png", "ref_arm.png")
    assert names[0] == "ref_a_p30.png"  # the identical pose is best
    assert window.results.model.entries()[0].total > 99
    assert len(names) == 5
    assert window.input_panel.status.text() == "1 person found"
    assert window.input_panel.image_view.selected() == 0
    assert window.results.stack.currentIndex() == 1
    window.grab()  # paints every visible cell, which reads their thumbnails


def test_slider_resorts_without_a_new_engine_call(qapp, tmp_path, ready):
    window = ready
    engine = window.engines[0]
    got = []
    window.host.ranked.connect(lambda token, result: got.append(result))
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30, raised_arm=True))
    pump(qapp, lambda: got, what="the first ranking")
    calls, loads = engine.analyse_calls, window.results.cache.loads
    window.grab()
    first_order = [e.path for e in window.results.model.entries()]

    n = len(got)
    window.controls.facing_slider.setValue(0)  # pose only
    pump(qapp, lambda: len(got) > n, what="the re-score")
    window.controls.pose_slider.setValue(10)
    pump(qapp, lambda: len(got) > n + 1, what="the second re-score")
    settle(qapp)
    assert engine.analyse_calls == calls  # arithmetic only: no engine call
    assert window.results._result.settings["facing_weight"] == 0.0 or window.results._result.settings["pose_weight"] == 10.0
    window.grab()
    assert window.results.cache.loads - loads <= len(window.results.model.entries())  # nothing re-read twice
    cached = window.results.cache.loads
    window.controls.pose_slider.setValue(100)
    pump(qapp, lambda: len(got) > n + 2, what="the third re-score")
    window.grab()
    assert window.results.cache.loads == cached  # thumbnails stay cached across a re-score
    assert set(first_order) == {e.path for e in window.results.model.entries()}


def test_both_sliders_at_zero_keep_the_last_valid_pair(qapp, build):
    window = build()
    c = window.controls
    c.pose_slider.setValue(0)
    assert (c.pose_slider.value(), c.facing_slider.value()) == (0, 50)
    c.facing_slider.setValue(0)
    assert (c.pose_slider.value(), c.facing_slider.value()) == (0, 50)  # refused: the last valid pair
    assert not c.hint.isHidden()
    c.facing_slider.setValue(20)
    assert c.hint.isHidden() and c.weights().facing == 20.0


def test_min_score_and_top_n_filter_the_grid(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    everything = list(window.results.model.entries())
    window.controls.top_n_spin.setValue(2)
    assert window.results.model.rowCount() == 2
    window.controls.top_n_spin.setValue(200)
    cut = int(everything[1].total)
    window.controls.min_score_spin.setValue(cut)
    assert window.results.model.rowCount() == len([e for e in everything if e.total >= cut])
    assert window.results.model.rowCount() < len(everything) or cut <= min(e.total for e in everything)
    assert window.controls._save_timer.isActive()  # saved after a short pause


def test_no_match_message_and_empty_state(qapp):
    panel = ResultsPanel()
    assert "Drop an image" in panel.empty.text()
    entries = [RankedEntry("a.png", "a", 40.0, 40.0, 40.0, 0.0, False, 10, False, None, None, 1, None),
               RankedEntry("b.png", "b", 30.0, 30.0, 30.0, 0.0, True, 12, False, None, None, 1, None)]
    panel.set_result(RankResult("L", "fake-v1", {}, 2, 2, 0.0, ranked=entries))
    panel.set_filters(90, 200)
    assert panel.stack.currentIndex() == 0 and panel.empty.text() == "No match at or above 90"
    panel.set_filters(0, 200)
    assert panel.stack.currentIndex() == 1 and panel.model.rowCount() == 2


def test_group_chips_show_no_person_and_unreadable_files(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    results = window.results
    assert results.group_keys() == ["unreadable", "no_person"]
    chips = results._chips
    assert chips["matches"].count() == 5 and chips["unreadable"].count() == 1 and chips["no_person"].count() == 1
    assert results.chip_widget.isVisibleTo(results)
    chips["unreadable"].click()
    assert results.stack.currentIndex() == 2
    assert results.group_table.rowCount() == 1
    assert results.group_table.item(0, 0).text() == "broken.png"
    assert results.group_table.item(0, 2).text()  # the stored error text
    chips["no_person"].click()
    assert results.group_table.item(0, 0).text() == "nobody.png"
    chips["matches"].click()
    assert results.stack.currentIndex() == 1


def test_stop_then_analyse_again_completes(qapp, tmp_path, build):
    window = build([SlowFake(delay=0.04)])
    folder = tmp_path / "many"
    for i in range(10):
        make_fake_image(folder / f"m{i}.png", -80 + 16 * i)
    create_library(qapp, window, folder, "Many")
    panel = window.library_panel
    panel.analyse_button.click()
    assert panel.stop_button.isVisibleTo(panel) and not panel.new_button.isEnabled()  # edits are off during a run
    pump(qapp, lambda: panel.current_file.text() != "", what="the first image")
    assert "%" in panel.progress.label() and panel.progress.withPercent()
    panel.stop_button.click()
    pump(qapp, lambda: not panel._running, what="the stop")
    assert "Stopped early" in panel.summary.text() and "Analyse" in panel.summary.text()
    done = list_libraries(window.data_dir)[0].valid_by_engine.get("fake-v1", 0)
    assert 0 < done < 10
    panel.summary.setVisible(False)
    panel.analyse_button.click()
    pump(qapp, lambda: not panel._running and panel.summary.isVisible(), what="the resumed run")
    assert "Stopped" not in panel.summary.text()
    assert list_libraries(window.data_dir)[0].valid_by_engine["fake-v1"] == 10
    assert panel.new_button.isEnabled()


def test_clicking_the_other_person_scores_again(qapp, tmp_path, ready):
    window = ready
    got = []
    window.host.ranked.connect(lambda token, result: got.append(token))
    search(qapp, window, make_fake_image(tmp_path / "two.png", 30, second_person=True))
    pump(qapp, lambda: got, what="the first ranking")
    assert window.input_panel.status.text() == (
        "2 people found; click one to match, or press Tab until the picture is outlined and use the Left and Right "
        "keys")
    assert window._person == 0
    view = window.input_panel.image_view
    pump(qapp, view.hasImage, what="the preview")
    other = window._analysis.people[1]
    cx, cy = (other.bbox[0] + other.bbox[2]) / 2, (other.bbox[1] + other.bbox[3]) / 2
    rect = view.fit_rect()
    scale = rect.width() / 96
    pos = QPoint(round(rect.left() + cx * scale), round(rect.top() + cy * scale))
    n = len(got)
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pos)
    assert window._person == 1 and view.selected() == 1
    pump(qapp, lambda: len(got) > n, what="the new ranking")
    # clicking where nobody is changes nothing
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))
    assert window._person == 1


def test_result_hooks_for_the_next_tasks(qapp, tmp_path, ready, monkeypatch):
    window = ready
    monkeypatch.setattr("posematch.ui.results.QMenu.popup", lambda menu, pos: None)
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    window.grab()
    grid = window.results.grid
    index = window.results.model.index(0)
    activated, asked = [], []
    window.results.result_activated.connect(activated.append)
    window.results.context_menu_requested.connect(lambda entry, menu: asked.append((entry, menu)))
    grid.activated.emit(index)  # a double-click or Enter
    assert activated and Path(activated[0].path).name == "ref_a_p30.png"
    window.results._on_context_menu(grid.visualRect(index).center())
    assert asked and not asked[0][1].isEmpty()  # the window's hand-over actions were added


# -- paste -----------------------------------------------------------------------------------


def test_leftover_pasted_images_are_removed_at_start(qapp, tmp_path, build):
    old = inputs.inputs_dir(tmp_path / "data")
    old.mkdir(parents=True)
    (old / "pasted-4000000000-1.png").write_bytes(b"old")  # a pid that is not running
    build()
    assert not (old / "pasted-4000000000-1.png").exists()


def test_pasted_image_is_saved_under_inputs_and_deleted_on_close(qapp, tmp_path, build):
    window = build()
    image = QImage(96, 144, QImage.Format.Format_RGB32)
    image.fill(QColor(90, 0, 0))
    QGuiApplication.clipboard().setImage(image)
    window.input_panel.paste()
    path = Path(window._input_path)
    assert path.parent == inputs.inputs_dir(window.data_dir) and path.is_file() and path.suffix == ".png"
    pump(qapp, lambda: not window._searching, what="the search")
    window.close()
    assert not path.exists() and not inputs.inputs_dir(window.data_dir).exists()


def test_clipboard_file_url_is_used_as_it_is(qapp, tmp_path, build):
    window = build()
    image = make_fake_image(tmp_path / "somewhere" / "photo.png", 10)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(image))])
    QGuiApplication.clipboard().setMimeData(mime)
    window.input_panel.paste()
    assert Path(window._input_path) == image
    assert not inputs.inputs_dir(window.data_dir).exists()  # nothing was copied
    pump(qapp, lambda: not window._searching, what="the search")


def test_drop_takes_one_supported_image(qapp, tmp_path, build):
    window = build()
    panel = window.input_panel
    text = tmp_path / "notes.txt"
    text.write_text("x")
    panel._on_dropped([str(text)])
    assert "not a supported image" in panel.status.text() and window._input_path is None
    image = make_fake_image(tmp_path / "a.png", 0)
    panel._on_dropped([str(text), str(image)])
    assert Path(window._input_path) == image
    pump(qapp, lambda: not window._searching, what="the search")


def test_browse_uses_an_open_dialog_not_a_nested_loop(qapp, tmp_path, build):
    window = build()
    image = make_fake_image(tmp_path / "pick.png", 0)
    window.input_panel.browse()
    dialog = window.input_panel.file_dialog
    assert dialog is not None and dialog.isVisible()
    dialog.fileSelected.emit(str(image))
    assert Path(window._input_path) == image
    dialog.close()
    pump(qapp, lambda: not window._searching, what="the search")


# -- errors ------------------------------------------------------------------------------------


def test_not_enough_vram_opens_the_dialog_and_use_other_card_switches(qapp, tmp_path, build, monkeypatch):
    calls = []
    made = []

    def factory(name, device, idle_s):
        made.append(device)
        return VramRunner() if len(made) == 1 else InProcessRunner(FakeEngine(), device)

    window = build(factory=factory, engine="fake", device="NVIDIA GeForce RTX 4060 Ti")
    real = window.host.set_engine
    monkeypatch.setattr(window.host, "set_engine", lambda *a: (calls.append(a), real(*a))[1])
    window.input_panel.use_path(str(make_fake_image(tmp_path / "q.png", 20)))
    pump(qapp, lambda: window.vram_dialog is not None, what="the VRAM dialog")
    dialog = window.vram_dialog
    assert "1000" in dialog.error.message and "3072" in dialog.error.message
    assert list(dialog.card_buttons) == ["NVIDIA GeForce RTX 5060 Ti"]  # the card that failed is not offered
    assert dialog.cancel_button.text() == "Cancel"
    dialog.card_buttons["NVIDIA GeForce RTX 5060 Ti"].click()
    assert calls == [("fake", "NVIDIA GeForce RTX 5060 Ti", 5)]
    assert window.device == "NVIDIA GeForce RTX 5060 Ti" and window.settings.device == "NVIDIA GeForce RTX 5060 Ti"
    pump(qapp, lambda: window.input_panel.status.text() == "1 person found", what="the repeated search")
    assert window.input_panel.image_view.selected() == 0


def test_vram_cancel_closes_without_switching(qapp, tmp_path, build):
    window = build(factory=lambda n, d, i: VramRunner())
    window.input_panel.use_path(str(make_fake_image(tmp_path / "q.png", 20)))
    pump(qapp, lambda: window.vram_dialog is not None, what="the VRAM dialog")
    window.vram_dialog.cancel_button.click()
    assert window.device == "cpu"
    assert "Not enough video memory" in window.input_panel.status.text()


def test_lock_held_says_another_analysis_is_running(qapp, tmp_path, ready):
    panel = ready.library_panel
    with DataLock(ready.data_dir):
        panel.analyse_button.click()
        pump(qapp, lambda: panel.message.isVisibleTo(panel), what="the message")
    assert "another analysis is running" in panel.message.text().lower()
    assert not panel._running and panel.analyse_button.isVisibleTo(panel)


def test_load_failure_shows_a_message_not_a_traceback(qapp, tmp_path, build):
    class Broken:
        engine_id = "fake-v1"
        has_joint_conf = True
        load_s = None
        is_loaded = False

        def analyse_file(self, path, **kwargs):
            raise EngineLoadError("ValueError", "model file is damaged")

        def close(self):
            pass

    window = build(factory=lambda n, d, i: Broken())
    window.input_panel.use_path(str(make_fake_image(tmp_path / "q.png", 20)))
    pump(qapp, lambda: window.message_dialog is not None, what="the message")
    assert "could not be loaded" in window.message_dialog.title_label.text()
    assert "Traceback" not in window.message_dialog.message.text()


# -- library editing -------------------------------------------------------------------------


def test_library_dialog_shows_errors_and_remove_asks_first(qapp, tmp_path, build):
    window = build()
    panel = window.library_panel
    panel.open_new_dialog()
    dialog = panel.dialog
    dialog.create_button.click()
    assert "name" in dialog.error_label.text().lower()
    dialog.name_edit.setText("X")
    assert not dialog.add_path(tmp_path / "does-not-exist")
    assert "no such file" in dialog.error_label.text()
    notes = tmp_path / "n.txt"
    notes.write_text("x")
    assert not dialog.add_path(notes)
    assert "not a supported image" in dialog.error_label.text()
    dialog.reject()

    folder = reference_folder(tmp_path, extra=False)
    create_library(qapp, window, folder)
    assert panel.sources.count() == 1
    panel.confirm_remove_library()
    confirm = panel.dialog
    assert "image files are" in confirm.message.text() and "not touched" in confirm.message.text()
    confirm.cancel_button.click()
    assert panel.current_library() == "Poses"
    panel.confirm_remove_library()
    panel.dialog.confirm_button.click()
    pump(qapp, lambda: not panel.removing, what="the removal")
    assert panel.current_library() is None
    assert (folder / "ref_a_p30.png").exists()  # the image files are untouched


def test_add_and_remove_a_source(qapp, tmp_path, build):
    window = build()
    panel = window.library_panel
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    extra = make_fake_image(tmp_path / "more" / "one.png", 80)
    panel.open_add_dialog()
    panel.dialog.add_path(extra)
    panel.dialog.create_button.click()
    assert panel.sources.count() == 2
    panel.sources.setCurrentRow(1)
    assert panel.remove_source_button.isEnabled()
    panel.remove_source_button.click()
    assert panel.sources.count() == 1


def test_other_engine_hint(qapp, tmp_path, ready):
    panel = ready.library_panel
    assert panel.hint.isHidden()
    panel.set_engine("other-engine-v1", "fake")
    assert not panel.hint.isHidden() and "another engine" in panel.hint.text()
    assert "0 of 7 analysed" in panel.info.text()


def test_last_library_is_remembered(qapp, tmp_path, ready):
    data = json.loads((ready.data_dir / "settings.json").read_text(encoding="utf-8"))
    assert data["last_library"] == "Poses"


# -- engine and settings -------------------------------------------------------------------------


def test_engine_change_clears_the_results_and_searches_again(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    engine = window.engines[0]
    calls = engine.analyse_calls
    window._use_card(CARDS[1].name, None)  # another card: a new engine (a new idle time alone is not)
    assert window._analysis is None and window.results.model.rowCount() == 0  # nothing of the old engine stays
    pump(qapp, lambda: window.results.model.rowCount() > 0, what="the new results")
    assert engine.analyse_calls == calls + 1  # the input was analysed again
    assert window.device == CARDS[1].name


def test_settings_dialog_applies_and_saves(qapp, tmp_path, build, monkeypatch):
    window = build()
    calls = []
    real = window.host.set_engine
    monkeypatch.setattr(window.host, "set_engine", lambda *a: (calls.append(a), real(*a))[1])
    window.open_settings()
    dialog = window.settings_dialog
    pump(qapp, lambda: not dialog.cards_pending(), what="the cards")  # listed in a thread
    assert [c.name for c in dialog.cards] == [c.name for c in CARDS]
    assert "4060" in dialog.card_combo.currentData()  # the default card
    assert "15,000 MiB free" in dialog.card_combo.itemText(0)
    dialog.engine_combo.setCurrentIndex(dialog.engine_combo.findData("rtmw3d-x"))
    assert not dialog.card_combo.isEnabled()  # CPU only
    dialog.idle_spin.setValue(12)
    dialog.theme_combo.setCurrentIndex(dialog.theme_combo.findData("light"))
    dialog.apply_button.click()
    assert calls == [("rtmw3d-x", "cpu", 12)]
    saved = json.loads((window.data_dir / "settings.json").read_text(encoding="utf-8"))
    assert (saved["engine"], saved["device"], saved["idle_minutes"], saved["theme"]) == ("rtmw3d-x", "cpu", 12, "light")
    assert window.mode == "light" and window.host.engine_id.startswith("rtmw3d")


def test_failing_card_lister_is_shown_and_the_saved_name_kept(qapp, tmp_path, build):
    def broken():
        raise gpu.GpuError("nvidia-smi was not found: is an NVIDIA driver installed?")

    window = build(card_lister=broken)
    window.open_settings()
    dialog = window.settings_dialog
    pump(qapp, lambda: not dialog.cards_pending(), what="the cards")  # listed in a thread
    assert "nvidia-smi was not found" in dialog.card_note.text() and not dialog.card_note.isHidden()
    # the saved card name is kept when the engine needs a card
    window.settings.device = "RTX 4060 Ti"
    window.open_settings()
    dialog = window.settings_dialog
    pump(qapp, lambda: not dialog.cards_pending(), what="the cards")
    assert dialog.values()["device"] == "RTX 4060 Ti"
    # even an unexpected error type is shown, not raised
    window.card_lister = None
    window._card_lister = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    window.open_settings()
    dialog = window.settings_dialog
    pump(qapp, lambda: not dialog.cards_pending(), what="the cards")
    assert "boom" in dialog.card_note.text()


# -- the top bar and closing ------------------------------------------------------------------------


def test_badge_follows_the_engine_status_and_unload_button(qapp, tmp_path, build):
    window = build()
    assert window.engine_badge.text() == "FAKE · cpu · not loaded".replace("cpu", "CPU")
    assert not window.unload_button.isEnabled()
    window.input_panel.use_path(str(make_fake_image(tmp_path / "q.png", 20)))
    pump(qapp, lambda: window.host.status == "loaded" and not window._searching, what="a loaded engine")
    assert window.engine_badge.text().endswith("loaded") and window.engine_badge.tone() == "ok"
    assert window.unload_button.isEnabled()
    window.unload_button.click()
    pump(qapp, lambda: window.host.status == "not loaded", what="the unload", timeout=10)
    window.host.poll_status()
    assert window.engine_badge.tone() == "neutral" and not window.unload_button.isEnabled()


def test_closing_the_window_joins_the_threads(qapp, tmp_path, build):
    window = build()
    window.input_panel.use_path(str(make_fake_image(tmp_path / "q.png", 20)))
    pump(qapp, lambda: not window._searching, what="the search")
    window.close()
    assert not window.host._engine_thread.is_alive() and not window.host._score_thread.is_alive()


def test_both_themes_paint_the_filled_window(qapp, tmp_path, ready):
    search(qapp, ready, make_fake_image(tmp_path / "query.png", 30))
    for mode in ("light", "dark"):
        ready.set_theme(mode, save=False)
        assert not ready.grab().isNull()


# -- the compare view and the hand-over, joined in the window -----------------------------------


def _open(qapp, window, entry):
    window.results.result_activated.emit(entry)
    assert window.compare is not None and window.compare.isVisible()
    return window.compare


def _mirrored_entry(window):
    entries = [e for e in window.results.model.entries() if e.mirrored]
    assert entries, "the fake library has a mirrored match for a query facing 30 degrees"
    return entries[0]


def test_opening_a_result_shows_the_same_score_in_the_compare_view(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30, raised_arm=True))
    entry = window.results.model.entries()[0]
    compare = _open(qapp, window, entry)
    assert compare.current_entry() is entry
    score = compare.current_score()
    assert score is not None and abs(score.total - entry.total) < 0.01 and score.mirrored == entry.mirrored
    # Enter or a double-click activates once (the grid used to send it twice)
    shown = []
    window.results.result_activated.connect(shown.append)
    window.results.grid.activated.emit(window.results.model.index(0))
    assert len(shown) == 1


def test_sliders_and_the_input_person_score_the_compare_view_again(qapp, tmp_path, ready):
    from posematch.scoring import score_pair

    window = ready
    search(qapp, window, make_fake_image(tmp_path / "two.png", 30, raised_arm=True, second_person=True))
    entry = next(e for e in window.results.model.entries() if not e.mirrored and e.total < 99)
    compare = _open(qapp, window, entry)
    window.controls.facing_slider.setValue(0)  # pose only
    ref = compare._ref_people[compare.reference_pick()]
    want = score_pair(window._analysis.people[0], ref, window.controls.weights(), window.controls.allow_mirror(),
                      has_joint_conf=True)
    assert abs(compare.current_score().total - want.total) < 1e-6
    window._on_person_clicked(1)  # the other input person
    want = score_pair(window._analysis.people[1], ref, window.controls.weights(), window.controls.allow_mirror(),
                      has_joint_conf=True)
    assert abs(compare.current_score().total - want.total) < 1e-6


def test_a_new_input_clears_the_compare_view(qapp, tmp_path, ready):
    from posematch.ui.main_window import COMPARE_CLEARED

    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    compare = _open(qapp, window, window.results.model.entries()[0])
    window.input_panel.use_path(str(make_fake_image(tmp_path / "other.png", -60)))
    assert compare.current_entry() is None and compare.current_score() is None
    assert compare.message.text() == COMPARE_CLEARED
    pump(qapp, lambda: not window._searching, what="the search")


def test_the_grid_menu_holds_the_handover_actions_and_the_note_shows(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    window.grab()
    shown = []
    monkeypatch.setattr("posematch.ui.results.QMenu.popup", lambda menu, pos: shown.append(menu))
    grid = window.results.grid
    window.results._on_context_menu(grid.visualRect(window.results.model.index(0)).center())
    assert shown
    texts = [a.text() for a in shown[0].actions() if not a.isSeparator()]
    assert texts[:3] == ["Copy image", "Copy path", "Open folder"]
    next(a for a in shown[0].actions() if a.text() == "Copy path").trigger()
    entry = window.results.model.entries()[0]
    assert QGuiApplication.clipboard().text() == entry.path
    assert window.note.text() == "Copied the path" and window._note_timer.isActive()


def test_the_grid_drags_the_original_file(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    entry = window.results.model.entries()[0]
    mime = window.results.drag_mime_provider(entry)
    assert [u.toLocalFile() for u in mime.urls()] == [QUrl.fromLocalFile(entry.path).toLocalFile()]


def test_a_flipped_drag_from_the_compare_view_is_the_flipped_copy(qapp, tmp_path, ready):
    from posematch.ui import handover

    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    entry = _mirrored_entry(window)
    compare = _open(qapp, window, entry)
    assert compare.is_flipped()  # on by default for a mirrored match, so the copy is started at once
    pump(qapp, lambda: window.flipped_copies.get(entry.path) is not None, what="the flipped copy")
    flipped = window.flipped_copies.get(entry.path)
    assert flipped.parent == handover.handover_dir(window.data_dir)
    mime = compare.drag_mime_provider(entry, True)
    assert [Path(u.toLocalFile()) for u in mime.urls()] == [flipped]
    mime = compare.drag_mime_provider(entry, False)  # the flipped view switched off: the original
    assert [u.toLocalFile() for u in mime.urls()] == [QUrl.fromLocalFile(entry.path).toLocalFile()]
    window.close()
    assert not flipped.exists() and not handover.handover_dir(window.data_dir).exists()


def test_a_flipped_drag_before_the_copy_is_ready_says_so(qapp, tmp_path, ready, monkeypatch):
    from posematch.ui.main_window import FLIP_NOT_READY

    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    entry = _mirrored_entry(window)
    asked = []
    monkeypatch.setattr(window.flipped_copies, "get", lambda path: None)
    monkeypatch.setattr(window.flipped_copies, "request", asked.append)
    compare = _open(qapp, window, entry)
    assert compare.drag_mime_provider(entry, True) is None
    assert compare.status_note.text() == FLIP_NOT_READY and asked[-1] == entry.path
    window._on_flipped_ready(entry.path, "x.png")
    assert compare.status_note.text() == "The flipped copy is ready to drag."


def test_an_old_flipped_note_does_not_show_on_the_next_result(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    entries = window.results.model.entries()
    a = _mirrored_entry(window)
    b = next(e for e in entries if e.path != a.path)
    monkeypatch.setattr(window.flipped_copies, "get", lambda path: None)
    monkeypatch.setattr(window.flipped_copies, "request", lambda path: None)
    compare = _open(qapp, window, a)
    assert compare.drag_mime_provider(a, True) is None and window._drag_waiting == a.path
    _open(qapp, window, b)
    assert window._drag_waiting is None and compare.status_note.text() == ""
    window._on_flipped_ready(a.path, "x.png")  # A's copy arrives late
    assert compare.status_note.text() == ""
    window._on_flipped_failed(a.path, "boom")
    assert compare.status_note.text() == ""
    # even if A were still waited for, its note never shows on B
    window._drag_waiting = a.path
    window._on_flipped_ready(a.path, "x.png")
    assert compare.status_note.text() == ""


def test_a_note_from_the_compare_menu_follows_its_result(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    entries = window.results.model.entries()
    a, b = entries[0], next(e for e in entries if e.path != entries[0].path)
    compare = _open(qapp, window, a)
    shown = []
    monkeypatch.setattr("posematch.ui.compare.QMenu.popup", lambda menu, pos: shown.append(menu))
    from posematch.ui import handover

    started, release = threading.Event(), threading.Event()
    real = handover.shutil.copyfileobj

    def slow(*args, **kw):
        started.set()
        release.wait(10)
        return real(*args, **kw)

    monkeypatch.setattr(handover.shutil, "copyfileobj", slow)
    dest = tmp_path / "dest"
    dest.mkdir()
    window.settings.save_to_dir = str(dest)
    compare._on_context_menu(compare.reference_view.rect().center())
    menu_a = shown[-1]
    next(x for x in menu_a.actions() if x.text().startswith("Save copy to dest")).trigger()
    assert started.wait(10)
    _open(qapp, window, b)  # B is shown while A's save is still running
    assert compare.status_note.text() == ""
    release.set()
    pump(qapp, lambda: bool(window.note.text()), what="the top-bar note")
    assert window.note.text().startswith("Saved as") and compare.status_note.text() == ""
    # for the result that is still shown, the note goes under the compare view
    window.note.setText("")
    compare._on_context_menu(compare.reference_view.rect().center())
    monkeypatch.setattr(handover.shutil, "copyfileobj", real)
    next(x for x in shown[-1].actions() if x.text() == "Copy path").trigger()
    assert compare.status_note.text() == "Copied the path" and window.note.text() == ""


def test_closing_the_window_waits_for_running_saves(qapp, tmp_path, build, monkeypatch):
    from posematch.ui import handover

    calls = []
    real = handover.wait_for_jobs
    monkeypatch.setattr(handover, "wait_for_jobs", lambda timeout: (calls.append(timeout), real(timeout))[1])
    window = build()
    window.close()
    assert calls == [60.0]


def test_the_compare_menu_offers_the_flipped_copy_first(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    compare = _open(qapp, window, _mirrored_entry(window))
    shown = []
    monkeypatch.setattr("posematch.ui.compare.QMenu.popup", lambda menu, pos: shown.append(menu))
    compare._on_context_menu(compare.reference_view.rect().center())
    assert shown and shown[0].actions()[0].text() == "Copy flipped image"


def test_leftover_flipped_copies_are_removed_at_start(qapp, tmp_path, build):
    from posematch.ui import handover

    old = handover.handover_dir(tmp_path / "data")
    old.mkdir(parents=True)
    (old / "flipped-4000000000-1.png").write_bytes(b"old")  # a pid that is not running
    build()
    assert not (old / "flipped-4000000000-1.png").exists()
