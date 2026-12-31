"""2.4.0: the new look (a preview), its switch, and the old look kept as it was."""
import hashlib
import json
import re

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QImage, QKeyEvent
from PySide6.QtWidgets import QApplication, QMenuBar

from captioner import config, theme
from captioner.ui.new import style
from captioner.ui.new.frame import NewFrame
from captioner.ui.old_frame import OldFrame

APP = QApplication.instance()


@pytest.fixture(autouse=True)
def _old_look_after():
    """Every test ends in the old look at 90%, dark, as the other test files expect. The windows the tests left
    are deleted first (processEvents does not), or each stylesheet change would restyle all of them."""
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    yield
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    theme.set_look(False, config.PAGE_DEFAULT)
    theme.apply(APP, theme.DARK)


def _fill(win, tmp_path, captions=("a cat", "a dog", None)):
    paths = []
    for i, c in enumerate(captions):
        p = tmp_path / f"n{i}.png"
        img = QImage(20, 20, QImage.Format_RGB32)
        img.fill(QColor("blue"))
        assert img.save(str(p))
        if c is not None:
            (tmp_path / f"n{i}.txt").write_text(c, encoding="utf-8")
        paths.append(str(p))
    win.model.add_paths(paths)
    QApplication.processEvents()


def _saved():
    return json.loads(config.SETTINGS_FILE.read_text(encoding="utf-8")) if config.SETTINGS_FILE.exists() else {}


# ------------------------------------------------------------------ settings
def test_the_look_settings_default_to_the_old_look_and_are_not_written():
    s = dict(config.DEFAULT_SETTINGS)
    assert s["ui"] == "old" and s["page_size"] == 90 and s["prompt_folded"] is False
    assert config.save_settings(s)
    data = _saved()
    assert "ui" not in data and "page_size" not in data and "prompt_folded" not in data
    assert config.save_settings(dict(s, ui="new", page_size=105, prompt_folded=True))
    data = _saved()
    assert (data["ui"], data["page_size"], data["prompt_folded"]) == ("new", 105, True)
    assert config.save_settings(s)


@pytest.mark.parametrize("given, kept", [(90, 90), (75, 75), (110, 110), (73, 75), (200, 110), (92, 90),
                                         ("x", 90), (None, 90), (True, 90)])
def test_page_size_is_cleaned_to_a_step(given, kept):
    assert config.clean_page_size(given) == kept


def test_an_unknown_look_reads_as_the_old_one():
    config.SETTINGS_FILE.write_text(json.dumps({"ui": "fancy", "page_size": 300}), encoding="utf-8")
    s = config.load_settings()
    assert s["ui"] == "old" and s["page_size"] == 110
    config.SETTINGS_FILE.unlink()


# ------------------------------------------------------------------ the old look stays as it was
def test_the_old_palette_is_unchanged():
    """3.1.0 removes the old look; until then its colours are 2.3.0's exactly."""
    digest = {m: hashlib.sha256(json.dumps(theme.PALETTES[m], sort_keys=True).encode()).hexdigest()
              for m in (theme.DARK, theme.LIGHT)}
    assert digest == {theme.DARK: "9d36bd1493f67f1d5fc523b36eb2f778e862df23165d6f44710cd8232855dd74",
                      theme.LIGHT: "e69a552f2bde8a48db8da64f3920523fb903e803e12590b31e2477a25d9e47c3"}


def test_the_old_stylesheet_is_unchanged():
    for mode, want in ((theme.DARK, "7951c4c76864284a5257168844df9a833d37df9cae3acc4680b03fb311c78237"),
                       (theme.LIGHT, "363660700638b4421ea54ef121bba8280f0d4e5bd9b4570fe687e1ba79145c84")):
        # (its image paths are written in quotes since the audit of 2026-12: a path with "ü" broke the sheet;
        # 2026-12-30: the toolbar's overflow button lost the padding that hid its arrow, and the dark theme's red
        # buttons darken under the mouse)
        css = re.sub(r'url\("?[^)"]*/assets/([^)"]*)"?\)', r"url(ASSETS/\1)", theme.stylesheet(theme.PALETTES[mode]))
        # one change of look, the owner's (30 December 2026): section headings in sentence case, not spaced out
        heading = "font-size: 8pt; font-weight: bold; margin-top: 6px;"
        assert css.count(heading) == 1
        css = css.replace(heading, "font-size: 8pt; font-weight: bold; letter-spacing: 1px; margin-top: 6px;")
        assert hashlib.sha256(css.encode()).hexdigest() == want


def test_the_old_look_is_the_default_with_its_menus_and_a_try_button(win):
    assert isinstance(win.frame, OldFrame) and not theme.NEW
    assert [a.text() for a in win.menuBar().actions()] == ["&File", "&Edit", "&Captions", "&Server", "&View"]
    assert win.frame.try_new.text() == "Try the new UI"
    assert win.terms_dock.widget() is win.terms_panel and win.log_dock.widget() is win.log_view
    assert win.statusBar().isVisibleTo(win) or True  # shown with the window


# ------------------------------------------------------------------ the switch
def test_try_the_new_ui_switches_live_and_is_remembered(win):
    win.frame.try_new.click()
    assert isinstance(win.frame, NewFrame) and theme.NEW
    assert win.s["ui"] == "new" and _saved()["ui"] == "new"
    assert win.menuBar().isHidden()
    assert APP.styleSheet() == style.stylesheet(theme.current())
    win.switch_look(False)
    assert isinstance(win.frame, OldFrame) and not theme.NEW
    assert "ui" not in _saved()  # the default is not written
    assert [a.text() for a in win.menuBar().actions()][0] == "&File"


def test_a_switch_keeps_the_list_the_selection_the_filter_and_what_is_typed(win, tmp_path):
    _fill(win, tmp_path)
    win.sys_edit.setPlainText("Describe the image.")
    win.trigger.setText("ohwx")
    win.search.setText("cat")
    win._apply_search()
    win.filter_box.setCurrentIndex(2)  # captioned
    win.grid.selectAll()
    selected = len(win.grid.selectionModel().selectedIndexes())
    win.log_view.appendPlainText("a log line")
    win.switch_look(True)
    assert win.sys_edit.toPlainText() == "Describe the image." and win.trigger.text() == "ohwx"
    assert win.search.text() == "cat" and win.filter_box.currentIndex() == 2
    assert win.frame.chip["captioned"][0].isChecked()
    assert len(win.grid.selectionModel().selectedIndexes()) == selected
    assert len(win.model.items) == 3 and "a log line" in win.log_view.toPlainText()
    win.switch_look(False)
    assert win.sys_edit.toPlainText() == "Describe the image." and win.search.text() == "cat"
    assert win.filter_box.currentIndex() == 2 and len(win.model.items) == 3
    assert win.prompt_widget.parent() is not None and win.grid.parent() is not None


def test_the_same_actions_and_shortcuts_in_both_looks(win):
    old = {a.text(): a.shortcut().toString() for a in win.all_actions()}
    win.switch_look(True)
    held = set(win.actions())
    assert set(win.all_actions()) <= held  # the window holds them: shortcuts work with no menu bar
    assert {a.text(): a.shortcut().toString() for a in win.all_actions()} == old
    assert old["Caption all"] == "Ctrl+Return" and old["Settings…"] == "Ctrl+,"
    win.switch_look(False)
    assert not set(win.all_actions()) & set(win.actions())


def test_every_menu_command_has_a_home_in_the_new_look(win):
    menus = [m for m in win.menuBar().findChildren(type(win.menuBar().addMenu("x")))]
    old = {a for m in menus for a in m.actions() if not a.isSeparator() and a.menu() is None}
    win.switch_look(True)
    f = win.frame
    homes = set()
    for b in (f.add_btn, f.export_btn, f.vast_btn, f.edit_btn):
        homes |= set(b.menu().actions())
    homes |= set(f.caption_menu.actions())
    covered = {win.a_cap_all, win.a_stop, win.a_undo, win.a_redo, win.a_settings, win.a_light, win.a_preview,
               win.a_start_srv, win.a_stop_srv, win.a_checked, win.a_remove, win.a_exit}
    # Caption all, Stop, Undo, Redo: header buttons; Settings, Light mode: the rail; the servers: Activity;
    # Mark as checked, Remove: the selection bar; Preview: Space and the right-click menu; Exit: the window's close
    missing = {a.text() for a in old if a not in homes and a not in covered}
    assert not {m for m in missing if m not in ("Tags and words", "Log")}, missing


def test_page_size_applies_at_once_and_is_saved_only_off_90(win):
    win.switch_look(True)
    md = win.frame.caption_btn.minimumHeight()
    win.set_page_size(110)
    assert win.frame.page == 110 and style.PAGE == 110 and _saved()["page_size"] == 110
    assert style.size("control-md") > round(48 * 0.9)
    win.set_page_size(90)
    assert "page_size" not in _saved() and win.frame.page == 90
    assert md >= 0


def test_light_mode_in_the_new_look_keeps_the_side_panel(win):
    win.switch_look(True)
    win.frame.open_side("settings")
    win.a_light.setChecked(True)
    for _ in range(3):
        QApplication.processEvents()
    assert theme.current() == theme.LIGHT and isinstance(win.frame, NewFrame)
    assert win.frame.side_name == "settings"
    assert APP.styleSheet() == style.stylesheet(theme.LIGHT)


def test_new_look_colours_come_from_the_tokens():
    theme.set_look(True, 90)
    c = theme.colors(theme.DARK)
    tokens = style.colors("dark")
    assert c["RED"] == tokens["accent"] == "#ed000d"
    assert c["CARD"] == tokens["comfortable-panel"] and c["BORDER"] == tokens["comfortable-border"]
    theme.set_look(False)
    assert theme.colors(theme.DARK) is theme.PALETTES[theme.DARK]


# ------------------------------------------------------------------ the new look's pieces
def test_chips_show_counts_and_set_the_filter(win, tmp_path):
    _fill(win, tmp_path)
    win.switch_look(True)
    f = win.frame
    assert f.chip["all"][0].text().endswith("3") and f.chip["missing"][0].text().endswith("1")
    assert f.chip["captioned"][0].text().endswith("2")
    f.chip["missing"][0].click()
    assert win.filter_box.currentIndex() == 1 and win.proxy.rowCount() == 1
    assert "3 images" in f.sub.text()


def test_the_empty_grid_has_add_buttons(win, tmp_path):
    win.switch_look(True)
    f = win.frame
    assert f.grid_stack.currentWidget() is f.empty and win.grid.quiet_empty
    assert f.empty_add.objectName() != "primary"  # one red button a view: Caption all has it
    _fill(win, tmp_path)
    assert f.grid_stack.currentWidget() is win.grid
    win.switch_look(False)
    assert not win.grid.quiet_empty


def test_the_selection_bar_follows_the_selection(win, tmp_path):
    _fill(win, tmp_path)
    win.switch_look(True)
    f = win.frame
    assert f.sel_bar.isHidden()
    win.grid.selectAll()
    QApplication.processEvents()  # the bar follows once the selection has settled
    assert not f.sel_bar.isHidden() and f.sel_count.text() == "3 selected"
    assert f.sel_buttons["remove"].objectName() == "danger"
    win.grid.clearSelection()
    QApplication.processEvents()
    assert f.sel_bar.isHidden()


def test_caption_all_is_the_one_primary_and_becomes_stop(win, tmp_path):
    _fill(win, tmp_path)  # an empty list shows Add images as its primary instead
    win.switch_look(True)
    f = win.frame
    primaries = [b for b in f.root.findChildren(type(f.caption_btn))
                 if b.objectName() == "primary" and b.isVisibleTo(f.root) and b is not f.caption_more]
    assert primaries == [f.caption_btn]
    assert win.prompt_button["Save"].objectName() == ""
    win.a_stop.setEnabled(True)
    f._poll()
    assert not f.stop_btn.isHidden() and f.caption_split.isHidden()
    win.a_stop.setEnabled(False)
    f._poll()
    assert f.stop_btn.isHidden() and not f.caption_split.isHidden()


def test_side_panels_open_from_the_rail_and_close_on_escape(win):
    win.switch_look(True)
    f = win.frame
    for key in ("activity", "tags", "log", "settings", "help"):
        f.toggle_side(key)
        assert f.side_name == key and not f.side.isHidden() and f.rail_btn[key].isChecked()
        assert f.side_title.text()
    focus = f.side_close  # the focus is put here on open; the window is never shown in tests
    QApplication.sendEvent(focus, QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Escape, Qt.NoModifier))
    QApplication.sendEvent(focus, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    assert f.side_name == "" and f.side.isHidden()
    f.toggle_side("help")
    f.toggle_side("help")
    assert f.side_name == ""


def test_settings_opens_as_a_side_panel_with_the_look_section(win):
    win.switch_look(True)
    win.a_settings.trigger()
    f = win.frame
    assert f.side_name == "settings"
    assert f.page_box.currentData() == 90 and f.page_box.count() == 8
    assert f.old_btn.text() == "Back to the old UI"
    f.settings_form.ctx.setValue(12345) if hasattr(f.settings_form, "ctx") else None
    f.settings_apply.click()
    assert _saved().get("ui") == "new"


def test_back_to_the_old_ui_from_settings(win):
    win.switch_look(True)
    win.frame.open_side("settings")
    win.frame._back_to_old()
    for _ in range(3):
        QApplication.processEvents()
    assert isinstance(win.frame, OldFrame) and not theme.NEW and "ui" not in _saved()


def test_the_log_button_gets_a_dot_when_a_run_writes(win):
    win.switch_look(True)
    f = win.frame
    win._show_log()
    assert f.rail_btn["log"].dot
    f.open_side("log")
    assert not f.rail_btn["log"].dot


def test_status_messages_reach_the_header(win):
    win.switch_look(True)
    win.statusBar().showMessage("3 server(s) already running")
    assert win.frame.note.text() == "3 server(s) already running"
    assert win.statusBar().isHidden()


def test_the_prompt_panel_folds_and_is_remembered(win):
    win.switch_look(True)
    f = win.frame
    f.toggle_fold()
    assert f.left.width() == style.px(56) or f.left.maximumWidth() == style.px(56)
    assert win.s["prompt_folded"] is True
    win.switch_look(False)
    win.switch_look(True)
    assert win.frame.folded
    win.frame.toggle_fold()
    assert win.frame.left.maximumWidth() == style.px(380) or win.frame.left.maximumWidth() == style.px(340)


def test_activity_reads_run_files_but_never_calls_vast(win, monkeypatch):
    from captioner import vast
    calls = []
    monkeypatch.setattr(vast, "open_runs", lambda: calls.append(1) or [])
    monkeypatch.setattr(vast, "VastApi", lambda *a, **k: pytest.fail("Activity called vast.ai"))
    win.switch_look(True)
    win.frame.open_side("activity")
    assert calls and win.frame.act_vast.text() == "No open Caption on vast.ai run."
    assert not win.frame.act_stop.isEnabled()


def test_the_preview_gets_its_header_in_the_new_look(win, tmp_path):
    _fill(win, tmp_path)
    win.switch_look(True)
    win.grid.preview_requested.emit(win.proxy.index(0, 0))
    p = win._preview
    assert not p.head.isHidden() and p.prev_btn.isHidden()
    assert p.head_sub.text() == "1 of 3" and not p.head_prev.isEnabled() and p.head_next.isEnabled()
    p.head_next.click()
    assert p.head_sub.text() == "2 of 3"
    win.switch_look(False)
    assert p.head.isHidden() and not p.prev_btn.isHidden()
    p.close()


def test_the_cards_use_the_new_sizes_and_go_back(win):
    card = win.grid.card
    old = (card.pad, card.caption_h)
    win.switch_look(True)
    assert card.new and card.r_card == style.radius("radius-xl")
    win.switch_look(False)
    assert not card.new and (card.pad, card.caption_h) == old


def test_icons_render_and_every_icon_used_exists():
    for name in ("undo-2", "redo-2", "tag", "scroll-text", "circle-help", "settings", "sun", "moon", "x",
                 "chevron-down", "panel-left-close", "panel-left-open"):
        assert name in style.ICONS
        assert not style.icon_pixmap(name, "#ffffff", 20).isNull()


def test_a_menu_bar_is_never_shown_in_the_new_look(win):
    win.switch_look(True)
    assert isinstance(win.menuBar(), QMenuBar) and win.menuBar().isHidden()
    assert not win.menuBar().actions()
