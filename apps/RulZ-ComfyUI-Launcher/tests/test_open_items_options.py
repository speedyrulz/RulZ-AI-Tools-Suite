"""Open items O1 (rows are built when their section is needed) and O2 (no application-wide event filter).
Offscreen Qt; no WSL, GPU or sockets."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMessageBox, QProxyStyle, QPushButton,
                               QVBoxLayout)

from rulz_comfy_launcher.model import OptionState, Profile
from rulz_comfy_launcher.options import builtin_catalog
from rulz_comfy_launcher.ui import theme
from rulz_comfy_launcher.ui.options_panel import OptionsPanel
from rulz_comfy_launcher.ui.profile_editor import ProfileEditor


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, theme.DARK)
    return app


@pytest.fixture
def panel(qapp):
    widget = OptionsPanel()
    widget.resize(900, 800)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def _category(catalog, name):
    return catalog.get(name).category


# ---------------------------------------------------------------- O1: rows are built when needed
def test_o1_collapsed_sections_build_no_rows(panel):
    catalog = builtin_catalog()
    options = {"--fp16-vae": OptionState(enabled=True)}
    panel.set_options(options, catalog)
    total = len(list(catalog.visible()))
    precision = [s.name for s in catalog.visible() if s.category == "Precision"]
    assert total > 100
    assert sorted(panel._rows) == sorted(precision)          # only the section with an option on
    assert panel._sections["Precision"].is_expanded()
    assert not panel._sections["Attention"].is_expanded()
    assert panel._rows["--fp16-vae"].is_on()


def test_o1_opening_a_section_builds_its_rows_with_the_profiles_state(panel):
    catalog = builtin_catalog()
    options = {"--vram-headroom": OptionState(enabled=False, value="2.5")}
    panel.set_options(options, catalog)
    assert "--vram-headroom" not in panel._rows
    panel._sections["Memory and VRAM"].set_expanded(True)     # what the user's click does
    row = panel._rows["--vram-headroom"]
    assert row.state() == OptionState(enabled=False, value="2.5")
    assert row.isEnabled()


def test_o1_badges_count_options_that_are_on(panel):
    catalog = builtin_catalog()
    options = {"--fp16-vae": OptionState(enabled=True), "--force-fp32": OptionState(enabled=True),
               "--lowvram": OptionState(enabled=True), "--cpu": OptionState(enabled=False, value="x")}
    panel.set_options(options, catalog)
    assert "2 on" in panel._sections["Precision"].button.text()
    assert "1 on" in panel._sections["Memory and VRAM"].button.text()
    assert panel._sections["Attention"].button.text().strip() == "Attention"   # no badge
    # a row edited later keeps the badge right
    panel._rows["--fp16-vae"].check.setChecked(False)
    assert "1 on" in panel._sections["Precision"].button.text()


def test_o1_search_finds_options_in_collapsed_sections(panel):
    catalog = builtin_catalog()
    panel.set_options({}, catalog)
    assert panel._rows == {}
    panel.search.setText("sage")
    expected = {s.name for s in catalog.visible() if "sage" in (s.name + " " + s.help).lower()}
    assert expected
    shown = {name for name, row in panel._rows.items() if row.isVisibleTo(panel)}
    assert shown == expected
    for category in {_category(catalog, name) for name in expected}:
        assert panel._sections[category].is_expanded() and panel._sections[category].isVisibleTo(panel)
    others = [c for c, s in panel._sections.items() if c not in {_category(catalog, n) for n in expected}]
    assert others and all(not panel._sections[c].isVisibleTo(panel) for c in others)
    assert not panel.empty_label.isVisibleTo(panel)
    panel.search.setText("")
    assert all(row.isVisibleTo(panel) for row in panel._rows.values())
    assert all(panel._sections[c].isVisibleTo(panel) for c in panel._sections)
    panel.search.setText("no option has this text")
    assert panel.empty_label.isVisibleTo(panel)


def test_o1_only_enabled_hides_sections_without_building_them(panel):
    catalog = builtin_catalog()
    panel.set_options({"--lowvram": OptionState(enabled=True)}, catalog)
    panel.only_enabled.setChecked(True)
    assert sorted(panel._rows) == sorted(s.name for s in catalog.visible() if s.category == "Memory and VRAM")
    visible = [n for n, r in panel._rows.items() if r.isVisibleTo(panel)]
    assert visible == ["--lowvram"]
    assert [c for c, s in panel._sections.items() if s.isVisibleTo(panel)] == ["Memory and VRAM"]


def test_o1_edits_write_into_the_profiles_options_in_place(panel):
    catalog = builtin_catalog()
    options: dict[str, OptionState] = {}
    changes = []
    panel.changed.connect(lambda: changes.append(1))
    panel.set_options(options, catalog)
    panel._sections["Attention"].set_expanded(True)
    row = panel._rows["--use-sage-attention"]
    row.check.setChecked(True)
    assert panel._options is options
    assert options["--use-sage-attention"].enabled and changes
    other = panel._rows["--use-flash-attention"]
    other.check.setChecked(True)                               # same exclusive group
    assert not options.get("--use-sage-attention") and options["--use-flash-attention"].enabled
    assert not row.is_on()
    assert "1 on" in panel._sections["Attention"].button.text()


def test_o1_exclusive_options_switch_each_other_off(panel):
    catalog = builtin_catalog()
    options = {"--lowvram": OptionState(enabled=True)}
    panel.set_options(options, catalog)
    panel._rows["--gpu-only"].check.setChecked(True)
    assert "--lowvram" not in options and options["--gpu-only"].enabled
    assert not panel._rows["--lowvram"].is_on()
    assert "1 on" in panel._sections["Memory and VRAM"].button.text()


def test_o1_fast_path_updates_built_rows_and_builds_what_turns_on(panel):
    catalog = builtin_catalog()
    first = {"--fp16-vae": OptionState(enabled=True)}
    second = {"--lowvram": OptionState(enabled=True), "--use-sage-attention": OptionState(enabled=True)}
    panel.set_options(first, catalog)
    built = panel._rows["--fp16-vae"]
    panel.set_options(second, catalog)                         # same option list: no rebuild
    assert panel._rows["--fp16-vae"] is built and not built.is_on()
    assert not panel._sections["Precision"].is_expanded()
    assert panel._rows["--lowvram"].is_on() and panel._rows["--use-sage-attention"].is_on()
    assert panel._sections["Attention"].is_expanded()
    panel.set_options(None, catalog)
    assert all(not r.isEnabled() and not r.is_on() for r in panel._rows.values())
    assert not any(s.is_expanded() for s in panel._sections.values())


def test_o1_unknown_option_rows_are_built(panel):
    catalog = builtin_catalog()
    panel.set_options({"--no-such-option-xyz": OptionState(enabled=True)}, catalog)
    assert panel._rows["--no-such-option-xyz"].is_on()
    assert panel._sections[panel._spec_category["--no-such-option-xyz"]].is_expanded()


def test_o1_profile_editor_set_profile_builds_only_what_is_shown(qapp):
    catalog = builtin_catalog()
    editor = ProfileEditor()
    editor.resize(1000, 900)
    editor.show()
    qapp.processEvents()
    try:
        profile = Profile(name="A", port=8188, comfy_dir="~/a", python="venv/bin/python",
                          options={"--lowvram": OptionState(enabled=True)})
        editor.set_profile(profile, catalog)
        assert 0 < len(editor.options._rows) < 30
        assert editor.options._rows["--lowvram"].is_on()
        editor.options._rows["--lowvram"].check.setChecked(False)
        assert "--lowvram" not in profile.options              # written to the profile itself
    finally:
        editor.close()
        editor.deleteLater()
        qapp.processEvents()


# ---------------------------------------------------------------- O2: no application-wide event filter
def test_o2_no_python_filter_on_the_application(qapp):
    assert not hasattr(qapp, "_rulz_tab_focus")
    assert isinstance(qapp._rulz_style, QProxyStyle)


def test_o2_style_polish_runs_with_the_style_sheet_active(qapp):
    """The app style sheet wraps the style; its polish must still reach ours."""
    assert qapp.styleSheet()
    dialog = QDialog()
    button = QPushButton("Go", dialog)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    box = QMessageBox()
    box.setText("x")
    ok = box.addButton("Go", QMessageBox.ButtonRole.AcceptRole)
    try:
        dialog.show()
        box.show()
        qapp.processEvents()
        assert button.focusPolicy() == Qt.FocusPolicy.TabFocus
        assert ok.focusPolicy() == Qt.FocusPolicy.TabFocus and ok.property("primary") is True
    finally:
        dialog.close()
        box.close()


def test_o2_buttons_take_tab_focus_and_keep_explicit_roles(qapp):
    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    buttons = QDialogButtonBox()
    save = buttons.addButton("Save", QDialogButtonBox.ButtonRole.AcceptRole)
    drop = buttons.addButton("Drop", QDialogButtonBox.ButtonRole.DestructiveRole)
    yes = buttons.addButton("Yes", QDialogButtonBox.ButtonRole.YesRole)
    theme.set_role(yes, primary=False)                         # set on purpose: stays as it is
    plain = QPushButton("Plain")
    layout.addWidget(buttons)
    layout.addWidget(plain)
    try:
        dialog.show()
        qapp.processEvents()
        for button in (save, drop, yes, plain):
            assert button.focusPolicy() == Qt.FocusPolicy.TabFocus, button.text()
        assert save.property("primary") is True
        assert drop.property("primary") is None
        assert yes.property("primary") is False
        assert plain.property("primary") is None
    finally:
        dialog.close()


def test_o2_dialog_buttons_are_fitted_on_every_show(qapp, monkeypatch):
    fits = []
    original = theme.fit_dialog_buttons
    monkeypatch.setattr(theme, "fit_dialog_buttons", lambda d: (fits.append(d), original(d))[1])
    box = QMessageBox()
    box.setText("x")
    box.addButton("A quite long button label", QMessageBox.ButtonRole.AcceptRole)
    plain = QPushButton("Plain")
    try:
        box.show()
        box.hide()
        box.show()
        assert fits == [box, box]                              # once per show, nothing else
        plain.show()
        plain.hide()
        assert fits == [box, box]
    finally:
        box.close()
        plain.close()


def test_o2_switching_the_theme_keeps_one_style_and_the_behaviour(qapp):
    style = qapp._rulz_style
    try:
        theme.apply_theme(qapp, theme.LIGHT)
        theme.apply_theme(qapp, theme.DARK)
        assert qapp._rulz_style is style
        box = QMessageBox()
        box.setText("x")
        keep = box.addButton("Keep", QMessageBox.ButtonRole.AcceptRole)
        box.show()
        qapp.processEvents()
        assert keep.property("primary") is True and keep.focusPolicy() == Qt.FocusPolicy.TabFocus
        box.close()
    finally:
        theme.apply_theme(qapp, theme.DARK)
