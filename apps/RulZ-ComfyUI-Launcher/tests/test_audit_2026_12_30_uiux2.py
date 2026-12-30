"""The second UI/UX pass of 2026-12-30: number boxes that show their value, Tab in the order on screen, a focus
ring on the tabs, contrast, names for screen readers and plainer words. Offscreen Qt; no WSL, GPU or sockets."""
from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFontMetrics, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QPushButton, QScrollArea, QStyle, QStyleOptionButton, QStylePainter

from rulz_comfy_launcher import alerts
from rulz_comfy_launcher.model import GPU_SELECT, Profile
from rulz_comfy_launcher.ui import theme, main_window
from rulz_comfy_launcher.ui.alerts_ui import AlertsDialog, PhoneAlerts
from rulz_comfy_launcher.ui.widgets import fit_spin
from test_audit_2026_12_27_uiux import spoken
from test_render_guard import rig  # noqa: F401
from test_control import FakePoller, qapp, two_cards  # noqa: F401
from ui_support import close_window, make_window, sample_gpus

MODES = (theme.DARK, theme.LIGHT)


def two_profiles():
    return [Profile(name="First", port=8188, checked=True, restart_on_crash=True, idle_stop_minutes=1440),
            Profile(name="Second", port=8189)]


def shown(qapp, window, size=(1280, 860)):
    window.resize(*size)
    window.show()
    window.activateWindow()
    for _ in range(3):
        qapp.processEvents()


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    built = []

    def make(mode=theme.DARK, profiles=None, gpus=None, **kwargs):
        theme.apply_theme(qapp, mode)
        w = make_window(tmp_path, monkeypatch, profiles=profiles or two_profiles(), gpus=gpus,
                        settings={"theme": mode})
        w._request_catalog = lambda *a, **k: None
        built.append(w)
        shown(qapp, w, **kwargs)
        return w

    yield make
    for w in built:
        close_window(w)
    theme.apply_theme(qapp, theme.DARK)


def tab(qapp, start, presses, key=Qt.Key.Key_Tab):
    start.setFocus()
    seen = []
    for _ in range(presses):
        QTest.keyClick(qapp.focusWidget(), key)
        seen.append(qapp.focusWidget())
    return seen


def rows(w):
    return [w._rows[p.id] for p in w.store.profiles]


def row_controls(w):
    return [control for row in rows(w) for control in (row.check, row.button)]


def luminance(colour: QColor) -> float:
    def part(v):
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * part(colour.redF()) + 0.7152 * part(colour.greenF()) + 0.0722 * part(colour.blueF())


def contrast(a: QColor, b: QColor) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


# -- S1 -------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_the_number_boxes_of_a_configuration_show_their_value(window, mode):
    w = window(mode)
    editor = w.editor
    for spin in (editor.restart_max_tries, editor.restart_window_minutes, editor.idle_stop_minutes):
        widest = QFontMetrics(spin.font()).horizontalAdvance(str(spin.maximum()))
        margins = spin.lineEdit().textMargins()
        assert spin.lineEdit().width() - margins.left() - margins.right() >= widest, spin.value()


@pytest.mark.parametrize("size", [10, 14, 20])
def test_a_number_box_is_as_wide_as_its_font_needs(qapp, window, size):
    w = window()
    spin = w.editor.idle_stop_minutes
    w.editor.idle_stop.setChecked(True)
    spin.setStyleSheet(f"font-size: {size}pt;")
    fit_spin(spin)
    qapp.processEvents()
    margins = spin.lineEdit().textMargins()
    assert spin.lineEdit().width() - margins.left() - margins.right() >= spin.fontMetrics().horizontalAdvance("1440")


# -- S2 -------------------------------------------------------------------------
def test_tab_goes_from_the_list_to_its_rows_then_start_checked(qapp, window):
    w = window()
    seen = tab(qapp, w.list, 5)
    assert seen == [*row_controls(w), w.start_checked]
    assert tab(qapp, w.start_checked, 5, Qt.Key.Key_Backtab) == [*reversed(row_controls(w)), w.list]


def test_the_order_holds_after_new_move_and_delete(qapp, window, monkeypatch):
    w = window()
    w._new_profile()
    w._move_profile(1)
    w._move_profile(-1)
    w._move_profile(-1)
    expected = [*row_controls(w), w.start_checked]
    assert tab(qapp, w.list, len(expected)) == expected
    monkeypatch.setattr(w, "_confirm", lambda *a, **k: True)
    w._delete_profile()
    expected = [*row_controls(w), w.start_checked]
    assert tab(qapp, w.list, len(expected)) == expected


def test_tab_from_an_opened_group_goes_into_its_options(qapp, window):
    w = window()
    panel = w.editor.options
    names = list(panel._sections)
    for name in (names[1], names[0]):   # the later group first
        panel._sections[name].set_expanded(True)
    qapp.processEvents()
    for name in (names[0], names[1]):
        first = panel._section_rows[name][0]
        assert tab(qapp, panel._sections[name].button, 1) == [first.check]
    last = panel._section_rows[names[0]][-1]
    end = last.check if not (last.edit or last.combo) or not last.check.isChecked() else (last.edit or last.combo)
    assert tab(qapp, end, 1) == [panel._sections[names[1]].button]


def test_the_groups_stay_in_place_when_the_option_list_is_read_again(qapp, window, catalog):
    w = window()
    panel = w.editor.options
    panel._catalog = None
    panel._section_specs.clear()
    panel.set_catalog(catalog)
    qapp.processEvents()
    headers = [section.button for section in panel._sections.values()]
    assert tab(qapp, panel.refresh_button, len(headers)) == headers


def test_tab_reaches_gpu_rows_that_appear_after_the_window(qapp, window):
    w = window(profiles=[Profile(name="First", port=8188, gpu_mode=GPU_SELECT)])
    selector = w.editor.gpus
    selector.set_gpus(sample_gpus())
    qapp.processEvents()
    first = next(iter(selector._rows.values()))["check"]
    assert tab(qapp, selector._mode_buttons[GPU_SELECT], 1) == [first]


# -- S3 -------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_a_focused_tab_has_an_accent_ring(qapp, window, mode):
    w = window(mode)
    bar = w.tabs.tabBar()

    def red_pixels_at_the_top():
        rect = bar.tabRect(bar.currentIndex())
        image = bar.grab(rect).toImage()
        accent = QColor(theme.C["accent"])
        return sum(image.pixelColor(x, 0) == accent or image.pixelColor(x, 1) == accent
                   for x in range(image.width()))

    w.setFocus()
    qapp.processEvents()
    assert red_pixels_at_the_top() == 0
    size = bar.tabRect(0).size()
    bar.setFocus()
    qapp.processEvents()
    assert red_pixels_at_the_top() > bar.tabRect(bar.currentIndex()).width() / 2
    assert bar.tabRect(0).size() == size   # the ring takes no room from the layout


# -- S4 -------------------------------------------------------------------------
def over(colour: str, ground: QColor) -> QColor:
    """A token colour, perhaps translucent, painted on the ground."""
    top = _parse(colour)
    a = top.alphaF()
    return QColor.fromRgbF(*(top_part * a + under * (1 - a) for top_part, under in (
        (top.redF(), ground.redF()), (top.greenF(), ground.greenF()), (top.blueF(), ground.blueF()))))


def _parse(colour: str) -> QColor:
    if colour.startswith("rgba"):
        r, g, b, a = (float(x) for x in colour[5:-1].split(","))
        return QColor(int(r), int(g), int(b), round(a * 255))
    return QColor(colour)


@pytest.mark.parametrize("mode", MODES)
def test_the_second_line_of_a_row_can_be_read_when_selected_or_hovered(window, mode):
    w = window(mode)
    sub = rows(w)[0].sub
    sub.ensurePolished()
    text = sub.palette().color(sub.foregroundRole())
    panel = QColor(theme.C["panel"])
    for ground in ("accent-soft", "hover"):
        assert contrast(text, over(theme.C[ground], panel)) >= 4.5, ground


# -- S5 to S8 -------------------------------------------------------------------
def test_fields_and_buttons_have_names(qapp, window):
    w = window()
    e = w.editor
    named = {e.restart_max_tries: "At most this many restarts", e.restart_window_minutes: "Restarts in this many minutes",
             e.idle_stop_minutes: "Stop when idle for this many minutes", e.extra_args: "Extra arguments",
             e.pre_commands: "Commands to run first", e.preview: "Command preview",
             e.env.table: "Environment variables", w.list: "Configurations", e.options.search: "Search options"}
    for widget, name in named.items():
        assert spoken(widget) == name
    assert [spoken(row.button) for row in rows(w)] == ["Start First", "Start Second"]
    assert spoken(w.log_search.previous_button) == "Previous match"
    assert spoken(w.log_search.next_button) == "Next match"
    for section in e.options._sections.values():
        section.set_expanded(True)
    qapp.processEvents()
    for name, row in e.options._rows.items():
        field = row.edit or row.combo
        if field is not None:
            assert spoken(field) == f"Value for {name}"


def test_a_row_that_is_stopping_says_what_force_does(rig):  # noqa: F811
    profile = Profile(name="First", port=8188)
    r = rig([profile])
    inst = r.start(profile)
    row = r.w._rows[profile.id]
    assert spoken(row.button) == f"Stop {profile.name}"
    assert row.button.toolTip() == "Stop this server"
    assert spoken(row.pending.cancel) == f"Cancel, {profile.name}"
    inst.stop()
    assert spoken(row.button) == f"Force stop {profile.name}"


# -- S9 -------------------------------------------------------------------------
def test_tab_does_not_stop_on_the_settings_page_itself(window):
    w = window()
    assert w.editor.findChild(QScrollArea).focusPolicy() == Qt.FocusPolicy.NoFocus


# -- S10 ------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_white_on_a_hovered_primary_button_can_be_read(qapp, window, mode):
    theme.apply_theme(qapp, mode)
    button = QPushButton("      ")
    button.setProperty("primary", True)
    button.resize(120, 36)
    button.ensurePolished()
    try:
        option = QStyleOptionButton()
        button.initStyleOption(option)
        option.state |= QStyle.StateFlag.State_MouseOver
        picture = QPixmap(button.size())
        painter = QStylePainter(picture, button)
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)
        painter.end()
        ground = picture.toImage().pixelColor(10, 18)
        assert ground != QColor(theme.C["accent"])   # it is the hover colour that was sampled
        assert contrast(QColor("#ffffff"), ground) >= 4.5, ground.name()
    finally:
        button.deleteLater()
        theme.apply_theme(qapp, theme.DARK)


# -- S11 ------------------------------------------------------------------------
def test_the_empty_token_field_shows_its_whole_hint(qapp, window, tmp_path):
    w = window()
    dialog = main_window.PreferencesDialog(w.store.settings, w, control_service=w.control_http,
                                           token_file=tmp_path / "no-token")
    try:
        dialog.show()
        qapp.processEvents()
        field = dialog.token_field
        assert QFontMetrics(field.font()).horizontalAdvance(field.placeholderText()) <= field.width() - 20
    finally:
        dialog.deleteLater()


def test_a_token_that_cannot_be_read_is_not_called_missing(qapp, window, tmp_path, monkeypatch):
    w = window()

    def locked(path):
        raise PermissionError("locked")

    monkeypatch.setattr(main_window.httpcontrol, "read_token", locked)
    dialog = main_window.PreferencesDialog(w.store.settings, w, control_service=w.control_http,
                                           token_file=tmp_path / "token")
    assert dialog.token_field.placeholderText() == "Not readable"
    dialog.deleteLater()


# -- S12, S13, S14 --------------------------------------------------------------
def test_an_empty_log_speaks_of_this_configuration(window):
    w = window()
    assert w._empty_log.text() == "This configuration has not been started yet."


def test_python_not_found_is_said_once(window, tmp_path):
    w = window(profiles=[Profile(name="Win", port=8188, backend="windows", comfy_dir=str(tmp_path), python="")])
    text = w.editor.python_found.text()
    assert text.startswith("Python was not found. Looked for ")


def test_a_running_server_is_called_a_server(rig, monkeypatch):  # noqa: F811
    said = []

    def run(box):
        said.append(box.text() + " " + box.informativeText())
        return 0

    monkeypatch.setattr(main_window.QMessageBox, "exec", run)
    profile = Profile(name="First", port=8188)
    r = rig([profile])
    r.start(profile)
    r.w.close()
    assert said and said[0].startswith("1 ComfyUI server is still running. ")
    assert "instance" not in said[0].lower()
    dialog = main_window.PreferencesDialog(r.w.store.settings, r.w)
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert "Log lines kept per server" in labels
    r.w.ram_bar.set_info(None, 10)
    assert "instance" not in r.w.ram_bar.toolTip()
    dialog.deleteLater()


# -- S15 ------------------------------------------------------------------------
def test_phone_alerts_opens_without_a_ring_and_tab_goes_to_the_channel(qapp, window):
    w = window()
    dialog = AlertsDialog(w.phone, w)
    try:
        dialog.show()
        dialog.activateWindow()
        for _ in range(3):
            qapp.processEvents()
        assert qapp.focusWidget() is dialog
        QTest.keyClick(dialog, Qt.Key.Key_Tab)
        assert qapp.focusWidget() is dialog.picker
    finally:
        dialog.close()
        dialog.deleteLater()


# -- R1, R2 ---------------------------------------------------------------------
def test_a_full_list_of_alert_channels_says_why_add_is_off(window):
    w = window()
    dialog = AlertsDialog(w.phone, w)
    assert dialog.add_button.toolTip() == ""
    for _ in range(alerts.MAX_CHANNELS):
        dialog._add()
    assert not dialog.add_button.isEnabled()
    assert dialog.add_button.toolTip() == f"You can have up to {alerts.MAX_CHANNELS} channels."
    dialog._remove()
    assert dialog.add_button.toolTip() == ""
    dialog.deleteLater()


@pytest.mark.parametrize("found, question", [
    ([("A", "1")], "Add this variable to 'First'?\nA variable with the same name is replaced."),
    ([("A", "1"), ("B", "2")], "Add these 2 variables to 'First'?\nVariables with the same name are replaced."),
])
def test_the_import_question_counts_its_variables(window, monkeypatch, found, question):
    w = window()
    asked = []
    monkeypatch.setattr(main_window, "parse_env_dump", lambda out: ({}, {"A": "1"}))
    monkeypatch.setattr(main_window, "diff_shell_env", lambda base, inter: found)
    monkeypatch.setattr(w, "_confirm", lambda title, text, *a, **k: asked.append(text) or False)
    w._on_env(w.store.profiles[0], 0, "x", "")
    assert asked and asked[0].startswith(question)
