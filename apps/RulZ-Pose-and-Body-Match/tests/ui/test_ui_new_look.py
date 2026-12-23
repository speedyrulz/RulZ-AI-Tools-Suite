"""The new look (a preview in 0.2.0): Try the new UI and Back to the old UI switch live and keep
everything the window holds; the rail, the page header, the controls bar, the side panels, the
toast, the compare header and the page size."""

from __future__ import annotations

import json

from posematch.engine.fake import make_fake_image
from posematch.ui import handover, theme
from posematch.ui import settings as settings_module
from posematch.ui.new.layout import NewLayout
from posematch.ui.new.side import HelpSection, SettingsSection
from posematch.ui.old.layout import OldLayout
from qtutil import pump
from test_ui_flow import SlowFake, create_library, search  # the helpers
from test_ui_flow import build, ready, windows  # noqa: F401 - the fixtures, used by name


def saved(window) -> dict:
    return json.loads((window.data_dir / "settings.json").read_text(encoding="utf-8"))


def test_the_old_look_is_the_default_and_has_try_the_new_ui(qapp, build):
    window = build()
    assert isinstance(window.ui, OldLayout) and not theme.NEW_LOOK
    assert window.try_new_button.isVisibleTo(window)
    assert theme.CONTROL_MD == 36  # the old look's sizes, unchanged


def test_try_the_new_ui_switches_live_and_keeps_everything(qapp, tmp_path, ready):
    window = ready
    query = make_fake_image(tmp_path / "query.png", 30)
    search(qapp, window, query)
    window.controls.pose_slider.setValue(70)
    window.controls.min_score_spin.setValue(5)
    rows = window.results.model.rowCount()
    panels = (window.input_panel, window.library_panel, window.controls, window.results)
    window.open_compare(window.results.model.entries()[0])
    compare = window.compare

    window.try_new_button.click()
    qapp.processEvents()
    assert isinstance(window.ui, NewLayout) and theme.NEW_LOOK
    assert saved(window)["ui"] == "new"
    assert (window.input_panel, window.library_panel, window.controls, window.results) == panels
    assert window.results.model.rowCount() == rows
    assert window.controls.pose_slider.value() == 70 and window.controls.min_score_spin.value() == 5
    assert window._input_path == str(query) and window.library_panel.current_library() == "Poses"
    assert window.compare is compare and compare.header.isVisibleTo(compare)
    assert compare.header_name.text() == compare.windowTitle()
    # the new look's frame and sizes
    assert theme.CONTROL_MD == round(48 * 0.9)
    assert window.ui.rail.width() == round(72 * 0.9)
    assert window.unload_button.isVisibleTo(window) and window.engine_badge.isVisibleTo(window)
    assert "shown of" in window.ui.subtitle.text()
    assert window.controls.min_score_stepper.plus_button.isVisibleTo(window)
    assert not window.library_panel.remove_library_button.isVisibleTo(window)
    assert window.library_panel.more_button.isVisibleTo(window)

    # Back to the old UI, from the settings panel
    window.open_settings()
    section = window.ui.side_section
    assert isinstance(section, SettingsSection) and window.settings_dialog is section
    section.old_ui_button.click()
    qapp.processEvents()
    assert isinstance(window.ui, OldLayout) and not theme.NEW_LOOK
    assert "ui" not in saved(window)  # the default is not written
    assert window.settings_dialog is None
    assert window.results.model.rowCount() == rows and window.controls.pose_slider.value() == 70
    assert not compare.header.isVisibleTo(compare) and compare.total_label.isVisibleTo(compare)
    assert window.library_panel.remove_library_button.isVisibleTo(window)
    assert theme.CONTROL_MD == 36


def test_the_window_opens_in_the_saved_look_and_page_size(qapp, build):
    settings = settings_module.Settings(engine="fake", device="cpu", ui="new", page_size=100)
    window = build(settings=settings)
    assert isinstance(window.ui, NewLayout) and theme.NEW_LOOK and theme.PAGE == 100
    assert theme.CONTROL_MD == 48


def test_page_size_applies_live_and_is_saved_only_when_not_90(qapp, build):
    window = build()
    window.switch_look(True)
    window.open_settings()
    section = window.ui.side_section
    section.page_stepper.plus_button.click()
    assert theme.PAGE == 95 and window.settings.page_size == 95
    assert saved(window)["page_size"] == 95
    assert window.ui.rail.width() == round(72 * 0.95)
    section.page_spin.setValue(88)  # snapped to a 5% step
    assert section.page_spin.value() == 90 and theme.PAGE == 90
    assert "page_size" not in saved(window)
    section.page_spin.setValue(110)
    assert theme.CONTROL_MD == round(48 * 1.1)
    assert not section.page_stepper.plus_button.isEnabled()  # at the top of the range


def test_the_settings_panel_applies_and_stays_open(qapp, build):
    window = build()
    window.switch_look(True)
    window.open_settings()
    section = window.ui.side_section
    assert window.ui.side.isVisibleTo(window) and not section.theme_combo.isVisibleTo(section)
    section.idle_spin.setValue(window.idle_minutes + 1)
    section.apply_button.click()
    assert window.settings.idle_minutes == section.idle_spin.value()
    assert window.ui.side_section is section and section.changed() == {}
    section.light_switch.click()
    assert window.mode == theme.LIGHT and saved(window)["theme"] == theme.LIGHT
    window.theme_button.click()  # from the rail: the switch follows
    assert window.mode == theme.DARK and not section.light_switch.isChecked()
    window.settings_button.click()  # the rail's Settings again closes the panel
    assert window.ui.side_section is None and not window.ui.side.isVisibleTo(window)


def test_help_opens_as_a_side_panel(qapp, build):
    window = build()
    window.switch_look(True)
    window.ui.help_button.click()
    assert isinstance(window.ui.side_section, HelpSection) and window.ui.side_title.text() == "Help"
    window.ui.side_close.click()
    assert window.ui.side_section is None


def test_a_note_comes_up_as_a_toast(qapp, build):
    window = build()
    window.switch_look(True)
    window.show_note("muted", "Copied the image")
    assert window.ui.toast.isVisibleTo(window) and window.note.text() == "Copied the image"
    window._clear_note()
    assert not window.ui.toast.isVisibleTo(window)
    window.show_note("error", "Could not open the folder")
    assert window.ui.toast_icon.iconName() == "alert-triangle"


def test_steppers_and_the_library_menu(qapp, ready):
    window = ready
    window.switch_look(True)
    spin = window.controls.min_score_spin
    spin.setValue(0)
    assert not window.controls.min_score_stepper.minus_button.isEnabled()
    window.controls.min_score_stepper.plus_button.click()
    assert spin.value() == 1 and window.controls.min_score_stepper.minus_button.isEnabled()
    window.library_panel.open_more_menu()
    menu = window.library_panel.more_menu
    assert [a.text() for a in menu.actions()] == ["Remove library…"] and menu.actions()[0].isEnabled()
    menu.close()


def test_the_analysis_ring_follows_a_run_across_a_switch(qapp, tmp_path, build):
    window = build([SlowFake(delay=0.03)])
    folder = tmp_path / "many"
    for i in range(8):
        make_fake_image(folder / f"m{i}.png", -80 + 20 * i)
    create_library(qapp, window, folder, "Many")
    window.library_panel.analyse_button.click()
    window.switch_look(True)
    assert window.ui.ring.isVisibleTo(window)  # a running analysis shows at once in the new frame
    pump(qapp, lambda: not window.library_panel._running, what="the analysis")
    assert not window.ui.ring.isVisibleTo(window)
    assert window.library_panel.summary.isVisible()


def test_the_compare_header_buttons_run_the_hand_over_actions(qapp, tmp_path, ready, monkeypatch):
    window = ready
    window.switch_look(True)
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    opened = []
    monkeypatch.setattr(handover, "open_folder", lambda path: (opened.append(path), True)[1])
    entry = window.results.model.entries()[0]
    window.open_compare(entry)
    compare = window.compare
    pump(qapp, lambda: compare.current_score() is not None, what="the score")
    assert compare.header_score.text().isdigit()
    compare.open_button.click()
    assert opened == [entry.path]
