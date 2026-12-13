"""The window opens and closes offscreen; the theme switch is live and remembered."""

import json

import pytest
from PySide6.QtGui import QPalette

from posematch.ui import app as ui_app
from posematch.ui import theme
from posematch.ui.main_window import MIN_SIZE, WINDOW_TITLE, MainWindow


def _window(tmp_path, *extra):
    return ui_app.create_window(["--data-dir", str(tmp_path), *extra])


def _bg(window):
    return window.palette().color(QPalette.ColorRole.Window).name()


def test_window_opens_and_closes(qapp, tmp_path):
    window = _window(tmp_path)
    window.show()
    qapp.processEvents()
    assert isinstance(window, MainWindow)
    assert window.windowTitle() == WINDOW_TITLE == "RulZ Pose and Body Match"
    assert (window.minimumWidth(), window.minimumHeight()) == MIN_SIZE == (1100, 700)
    assert window.title_label.text() == "Pose and Body Match"
    assert window.mark.pixmap() is not None and not window.mark.pixmap().isNull()
    assert window.engine_badge.text() == "NLF · Automatic card · not loaded"
    assert not window.grab().isNull()
    assert window.close()
    assert not (tmp_path / "settings.json").exists()  # opening writes nothing


def test_top_bar_is_48px_with_its_controls(qapp, tmp_path):
    window = _window(tmp_path)
    window.show()
    bar = window.centralWidget().findChild(type(window.centralWidget()), "topBar")
    assert bar.height() == 48
    assert window.unload_button.label() == "Unload now"
    assert window.settings_button.label() == "Settings"
    assert not window.unload_button.isEnabled()  # nothing loaded yet
    window.close()


def test_no_control_shows_a_focus_ring_at_startup(qapp, tmp_path):
    window = _window(tmp_path)
    window.show()
    qapp.processEvents()
    from posematch.ui.widgets import _Pressable

    for button in window.findChildren(_Pressable):
        assert not getattr(button, "_kbd_focus", False)
    window.close()


def test_theme_switch_restyles_a_live_window_and_saves(qapp, tmp_path):
    window = _window(tmp_path)
    window.show()
    assert window.mode == "dark" and _bg(window) == theme.qcolor(theme.COLOR_TOKENS["bg"]["dark"]).name()
    assert window.theme_button.iconName() == "sun"
    mark_dark = window.mark.pixmap().toImage()

    window.theme_button.click()
    qapp.processEvents()
    assert window.mode == "light" and theme.mode() == "light"
    assert _bg(window) == theme.qcolor(theme.COLOR_TOKENS["bg"]["light"]).name()
    assert window.theme_button.iconName() == "moon"
    assert window.mark.pixmap().toImage() != mark_dark  # the light mark file
    assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["theme"] == "light"
    assert not window.grab().isNull()

    window.theme_button.click()
    assert window.mode == "dark" and theme.mode() == "dark"
    assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["theme"] == "dark"
    window.close()


def test_saved_theme_is_used_on_the_next_start(qapp, tmp_path):
    first = _window(tmp_path)
    first.toggle_theme()
    first.close()
    second = _window(tmp_path)
    assert second.mode == "light" and theme.mode() == "light"
    second.close()


def test_command_line_values_apply_to_this_run_and_are_not_saved(qapp, tmp_path):
    window = _window(tmp_path, "--engine", "rtmw3d-x", "--device", "cpu", "--theme", "light")
    window.show()
    assert (window.engine, window.device, window.mode) == ("rtmw3d-x", "cpu", "light")
    assert theme.mode() == "light"
    assert window.engine_badge.text() == "RTMW3D · CPU · not loaded"
    window.close()
    assert not (tmp_path / "settings.json").exists()
    assert window.settings.engine == "nlf-l" and window.settings.device == "auto"


def test_toggling_saves_the_theme_but_not_the_overrides(qapp, tmp_path):
    window = _window(tmp_path, "--engine", "rtmw3d-x", "--device", "cpu", "--theme", "light")
    window.toggle_theme()  # light -> dark, remembered
    window.close()
    data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert data["theme"] == "dark"
    assert data["engine"] == "nlf-l" and data["device"] == "auto"


def test_broken_settings_file_still_opens_with_a_warning(qapp, tmp_path):
    (tmp_path / "settings.json").write_text("{oops", encoding="utf-8")
    window = _window(tmp_path)
    assert window.warnings and window.mode == "dark"
    window.close()
    # The broken file is kept under another name (so no later save overwrites it), never lost.
    copies = list(tmp_path.glob("settings.json.corrupt-*"))
    assert len(copies) == 1 and copies[0].read_text(encoding="utf-8") == "{oops"
    assert copies[0].name in " ".join(window.warnings)


def test_bad_theme_argument_is_refused(qapp, tmp_path):
    with pytest.raises(SystemExit):
        _window(tmp_path, "--theme", "purple")


def test_default_data_dir_is_never_reached_by_tests(qapp):
    with pytest.raises(AssertionError):
        ui_app.create_window([])
