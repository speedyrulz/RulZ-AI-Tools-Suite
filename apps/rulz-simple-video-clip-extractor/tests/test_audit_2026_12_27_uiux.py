"""The UI audit of 2026-12-27: every control of the main window and of Distortion repair can be reached and worked with
the keyboard, has a name for a screen reader, and the player icons are seen in both themes.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
Needs no ffmpeg: no video is opened, and the controls are switched on by hand.
"""
import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PySide6.QtGui import QAccessible, QColor, QContextMenuEvent, QIcon, QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox, QMenu, QPushButton, QSlider, QWidget  # noqa: E402

from simplecut import app as appmod, cliplist, defaults, theme  # noqa: E402
from simplecut.cliplist import ClipEntry  # noqa: E402
from simplecut.repair.window import AdjustmentsWindow  # noqa: E402


@pytest.fixture(autouse=True)
def dark(tmp_path, monkeypatch):
    monkeypatch.setenv(defaults.SETTINGS_ENV, str(tmp_path / "settings.ini"))
    font, palette, sheet, mode = APP.font(), APP.palette(), APP.styleSheet(), theme.mode()
    theme.apply_mode(APP, theme.DARK)
    yield
    # as it was: other tests draw without the theme
    theme.set_mode(mode)
    APP.styleHints().unsetColorScheme()
    APP.setStyleSheet(sheet)
    APP.setPalette(palette)
    APP.setFont(font)


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setattr(appmod, "have_ffmpeg", lambda: True)     # (its message would wait for an answer)
    for name in ("clean_temp", "clean_store", "clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda *a, **k: 0)
    monkeypatch.setattr(appmod, "output_dir", lambda: None)
    w = appmod.MainWindow()
    w.played = []
    monkeypatch.setattr(w.play_timer, "start", lambda *a: None)
    w.b_play.clicked.disconnect()
    w.b_play.clicked.connect(lambda: w.played.append("button"))
    w.show()
    w._set_enabled(True)
    w._crop_panel_enabled(True)
    for b in w.findChildren(QPushButton):
        b.setEnabled(True)
    w.rb_scale.setChecked(True)
    w.sel_panel.show()
    w.activateWindow()
    w.view.setFocus()
    APP.processEvents()
    assert w.view.hasFocus()
    yield w
    w.close()
    w.deleteLater()
    APP.sendPostedEvents(w, QEvent.DeferredDelete)


@pytest.fixture
def repair():
    img = np.full((120, 160, 3), 200, np.uint8)
    img[::20] = 30
    w = AdjustmentsWindow(img)
    w.show()
    w.activateWindow()
    APP.processEvents()
    yield w
    if w.result is None:
        w.done(0)
    w.deleteLater()
    APP.sendPostedEvents(w, QEvent.DeferredDelete)


def spoken(widget):
    return QAccessible.queryAccessibleInterface(widget).text(QAccessible.Name)


def walk(start):
    """Every widget Tab goes through, from `start` until it is there again."""
    seen = []
    start.setFocus()
    while len(seen) < 200:
        QTest.keyClick(APP.focusWidget(), Qt.Key_Tab)
        if APP.focusWidget() is start:
            return seen
        seen.append(APP.focusWidget())
    raise AssertionError("Tab never came back")


def show_clips(w, n=3):
    w.clip_panel.set_clips([ClipEntry(float(i), i + 1.0) for i in range(n)])
    w.clip_panel.show()
    APP.processEvents()


# ------------------------------------------------------------------ the main window: Tab
def test_tab_reaches_every_control_and_comes_back_to_the_video(window):
    w = window
    show_clips(w)
    w.clip_panel.tree.topLevelItem(0).setSelected(True)
    for b in w.findChildren(QPushButton):
        b.setEnabled(True)      # (the choices above switched some off again)
    for hidden in (w.qx_cancel, w.sc_cancel, w.aspect_edit, w.model_rate):
        hidden.show()
    seen = walk(w.view)
    for name in ("aspect_combo aspect_edit rb_native out_w out_h len_sec len_frames model_combo model_rate b_clear "
                 "b_crop_reset b_match_clear b_repair_clear b_mute vol_slider b_loop qx_cancel sc_cancel b_play b_start "
                 "b_export b_quick b_frames b_add").split():
        assert getattr(w, name) in seen, name
    panel = w.clip_panel
    assert {panel.tree, panel.b_export, panel.b_remove, panel.b_clear} <= set(seen)
    assert [b.text() or b.toolTip() for b in w.findChildren(QPushButton) if b.isVisible() and b not in seen] == []
    assert [x for x in seen if not spoken(x)] == []


def test_a_click_still_leaves_the_keyboard_with_the_video(window):
    w = window
    assert all(b.focusPolicy() == Qt.ClickFocus | Qt.TabFocus for b in w._inputs)
    show_clips(w)
    for b in (w.b_loop, w.b_mute, w.b_play, w.clip_panel.b_clear):
        QTest.mouseClick(b, Qt.LeftButton)
        assert w.view.hasFocus(), b.toolTip()
    tree = w.clip_panel.tree
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, pos=tree.visualItemRect(tree.topLevelItem(1)).center())
    assert tree.topLevelItem(1).isSelected() and w.view.hasFocus()


def test_space_and_enter_press_the_button_that_has_the_focus(window, monkeypatch):
    w = window
    monkeypatch.setattr(w, "toggle_play", lambda: w.played.append("shortcut"))
    asked = []
    w.b_clear.clicked.disconnect()
    w.b_clear.clicked.connect(lambda: asked.append(1))
    w.b_clear.setFocus(Qt.TabFocusReason)
    for key in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
        QTest.keyClick(w.b_clear, key)
    assert asked == [1, 1, 1] and w.b_clear.hasFocus()
    QTest.keyClick(w.b_clear, Qt.Key_Escape)
    assert w.view.hasFocus()


def test_the_window_s_own_keys_still_work_on_the_video_and_on_a_button(window):
    """The keys a control needs are kept from the window's shortcuts only while that control has the focus."""
    w = window
    muted = w.b_mute.isChecked()
    QTest.keyClick(w.view, Qt.Key_M)
    assert w.b_mute.isChecked() is not muted
    w.b_clear.setFocus(Qt.TabFocusReason)
    QTest.keyClick(w.b_clear, Qt.Key_M)
    assert w.b_mute.isChecked() is muted


def test_the_volume_and_the_output_choice_take_the_arrow_keys(window):
    w = window
    w.vol_slider.setValue(50)
    w.vol_slider.setFocus(Qt.TabFocusReason)
    QTest.keyClick(w.vol_slider, Qt.Key_Right)
    assert w.vol_slider.value() == 51
    QTest.keyClick(w.vol_slider, Qt.Key_Home)
    assert w.vol_slider.value() == 0
    w.rb_scale.setFocus(Qt.TabFocusReason)
    QTest.keyClick(w.rb_scale, Qt.Key_Left)
    assert w.rb_native.isChecked() and w.rb_native.hasFocus()


def test_tab_out_of_a_box_goes_on_and_enter_goes_back_to_the_video(window):
    w = window
    w.len_sec.setFocus(Qt.TabFocusReason)
    QTest.keyClick(w.len_sec, Qt.Key_Tab)
    assert APP.focusWidget() is w.len_frames
    QTest.keyClick(w.len_frames, Qt.Key_Return)
    assert w.view.hasFocus()


def test_the_arrow_keys_go_through_the_aspects(window):
    w = window
    combo = w.aspect_combo
    combo.setCurrentIndex(0)
    combo.setFocus(Qt.TabFocusReason)
    QTest.keyClick(combo, Qt.Key_Down)
    QTest.keyClick(combo, Qt.Key_Down)
    assert combo.currentIndex() == 2 and combo.hasFocus()
    combo.setFocus(Qt.MouseFocusReason)
    w.view.setFocus()
    combo.setFocus(Qt.MouseFocusReason)     # picked with the mouse: back to the video, as before
    combo.activated.emit(1)
    assert w.view.hasFocus()


def test_custom_aspect_chosen_with_the_keyboard_goes_to_its_box(window):
    w = window
    combo = w.aspect_combo
    w.rb_native.setChecked(True)
    w.aspect_edit.clear()
    combo.setCurrentIndex(combo.findText("Custom…") - 1)
    combo.setFocus(Qt.TabFocusReason)
    QTest.keyClick(combo, Qt.Key_Down)
    assert combo.currentText() == "Custom…" and w.aspect_edit.hasFocus()
    QTest.keyClicks(w.aspect_edit, "2:1")
    QTest.keyClick(w.aspect_edit, Qt.Key_Return)
    assert w.view.aspect == 2 and w.view.hasFocus()


def test_tab_through_the_boxes_changes_nothing(window):
    """9:21 at height 1000 is 428 wide, and height 998 when that is worked out again from the width."""
    w = window
    w.aspect_combo.setCurrentText("Custom…")
    w.aspect_edit.setText("9:21")
    w.out_h.setValue(1000)

    def state():
        return (w.out_w.value(), w.out_h.value(), w.len_sec.value(), w.len_frames.value(), w.fixed_unit, w.view.aspect,
                w.aspect_edit.text(), w.status.currentMessage())
    before = state()
    assert before[:2] == (428, 1000)
    assert {w.aspect_edit, w.out_h, w.len_sec, w.len_frames} <= set(walk(w.view))
    assert state() == before


def test_the_video_gets_the_keyboard_when_the_focused_button_goes_away(window):
    w = window
    for b, gone in ((w.qx_cancel, w.qx_cancel.hide), (w.b_export, lambda: w.b_export.setEnabled(False))):
        b.show()
        b.setEnabled(True)
        b.setFocus(Qt.TabFocusReason)
        assert b.hasFocus()
        gone()
        APP.processEvents()
        QTest.qWait(10)
        assert w.view.hasFocus()


# ------------------------------------------------------------------ the clip list
def test_the_clip_list_works_with_the_keyboard(window, monkeypatch):
    w, panel = window, window.clip_panel
    panel.goRequested.disconnect()
    panel.removeRequested.disconnect()
    went, removed, menus = [], [], []
    panel.goRequested.connect(went.append)
    panel.removeRequested.connect(removed.append)
    show_clips(w, 40)
    entries, tree = list(panel._entries), panel.tree
    tree.setFocus(Qt.TabFocusReason)
    assert panel.selected() == entries[:1]      # (the row the keys start from is seen)
    QTest.keyClick(tree, Qt.Key_Down)
    QTest.keyClick(tree, Qt.Key_Return)
    assert went == [entries[1]]
    QTest.keyClick(tree, Qt.Key_End)
    assert panel.selected() == entries[-1:]

    class Menu(QMenu):
        def exec(self, pos):
            menus.append((self.actions()[0].text(), pos))
    monkeypatch.setattr(cliplist, "QMenu", Menu)
    APP.sendEvent(tree, QContextMenuEvent(QContextMenuEvent.Keyboard, QPoint(5, 5), tree.mapToGlobal(QPoint(5, 5))))
    row = tree.visualItemRect(tree.topLevelItem(39))
    assert menus == [("Go to clip", tree.viewport().mapToGlobal(row.center()))]
    assert panel.selected() == entries[-1:]
    QTest.keyClick(tree, Qt.Key_Delete)
    assert removed == [entries[-1:]]
    # the row is gone: the keys go on from its neighbour, and Delete alone takes nothing more
    panel.set_clips(entries[:-1])
    QTest.keyClick(tree, Qt.Key_Delete)
    QTest.keyClick(tree, Qt.Key_Return)
    assert len(removed) == 1 and len(went) == 1
    QTest.keyClick(tree, Qt.Key_Up)
    assert panel.selected() == entries[37:38]


# ------------------------------------------------------------------ icons and colours
def lum(c):
    f = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in (c.redF(), c.greenF(), c.blueF())]
    return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]


def contrast(button):
    """Between the button's own colour and the most different pixel of its icon, as they are drawn."""
    img = button.grab().toImage()
    mid = button.rect().center()
    back = lum(img.pixelColor(mid.x(), 5))
    size = button.iconSize()
    icon = [lum(img.pixelColor(x, y)) for x in range(mid.x() - size.width() // 2, mid.x() + size.width() // 2)
            for y in range(mid.y() - size.height() // 2, mid.y() + size.height() // 2)]
    return max((max(v, back) + 0.05) / (min(v, back) + 0.05) for v in icon)


@pytest.mark.parametrize("order", [(theme.DARK, theme.LIGHT), (theme.LIGHT, theme.DARK)])
def test_the_player_icons_are_seen_in_both_themes(window, order):
    w = window
    for mode in order:
        w.set_theme(mode)
        for muted in (False, True):
            w.b_mute.setChecked(muted)
            APP.processEvents()
            for name in ("b_start", "b_play", "b_end", "b_mute", "b_sel_start", "b_sel_end"):
                assert contrast(getattr(w, name)) >= 3, (mode, name, muted)
    for mode in order:      # playing, when the theme is changed
        w._set_player_icon(w.b_play, appmod.QStyle.SP_MediaPause)
        w.set_theme(mode)
        assert contrast(w.b_play) >= 3, mode


def test_a_disabled_player_icon_looks_disabled(window):
    pm = window.b_play.icon().pixmap(16, QIcon.Disabled)
    colours = {pm.toImage().pixelColor(x, y).name() for x in range(16) for y in range(16)
               if pm.toImage().pixelColor(x, y).alpha() == 255}
    assert colours == {QColor(theme.DIS_TEXT).name()}


def test_one_red_button(window):
    show_clips(window)
    assert [b for b in window.findChildren(QPushButton) if b.objectName() == "primary"] == [window.b_export]


def test_names_of_the_main_window(window):
    w = window
    names = {n: spoken(getattr(w, n)) for n in ("b_start", "b_play", "b_end", "b_mute", "vol_slider", "b_prev_scene",
                                               "len_sec", "len_frames", "aspect_combo", "out_w", "out_h")}
    assert names == {"b_start": "Go to start", "b_play": "Play", "b_end": "Go to end", "b_mute": "Mute",
                     "vol_slider": "Volume", "b_prev_scene": "Previous scene cut",
                     "len_sec": "Fixed length in seconds", "len_frames": "Fixed length in frames",
                     "aspect_combo": "Aspect", "out_w": "Output width", "out_h": "Output height"}


# ------------------------------------------------------------------ Distortion repair
def test_tab_reaches_the_buttons_of_distortion_repair(repair):
    w = repair
    assert w.focusWidget() is w.view            # (nothing is outlined when it opens)
    seen = walk(w.view)
    assert {w.b_save, w.b_cancel, w.b_compare, w.b_grid, w.b_load, w.b_save_file} <= set(seen)
    assert w.b_last.focusPolicy() == Qt.TabFocus    # (disabled: nothing was saved yet)


@pytest.mark.parametrize("key", [Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, "Ctrl+S"])
def test_distortion_repair_is_saved_with_the_keyboard(repair, key):
    w = repair
    slider = w.dock.panels["perspective"].intensity.slider
    slider.setFocus(Qt.TabFocusReason)
    QTest.keyClick(slider, Qt.Key_Left)
    assert w.is_modified()
    if key == "Ctrl+S":
        QTest.keyClick(slider, Qt.Key_S, Qt.ControlModifier)
    else:
        w.b_save.setFocus(Qt.TabFocusReason)
        QTest.keyClick(w.b_save, key)
    assert w.result is not None and w.result.perspective.intensity == 99 and not w.isVisible()


def test_enter_still_applies_the_canvas_tool(repair, monkeypatch):
    w, applied = repair, []
    w.dock.panels["perspective"].tools.buttons["verticals"].click()
    assert w.tool
    monkeypatch.setattr(w, "apply_tool", lambda: applied.append(1))
    QTest.keyClick(w.view, Qt.Key_Return)
    QTest.mouseClick(w.b_grid, Qt.LeftButton)       # (a click takes no focus: Enter is still the tool's)
    grid = w.b_grid.isChecked()
    QTest.keyClick(APP.focusWidget(), Qt.Key_Return)
    assert applied == [1, 1] and w.b_grid.isChecked() is grid


def test_a_held_enter_presses_a_button_of_distortion_repair_once(repair):
    w = repair
    w.b_grid.setFocus(Qt.TabFocusReason)
    grid = w.b_grid.isChecked()
    for held in (False, True, True, True):
        APP.sendEvent(w.b_grid, QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier, "\r", held))
    assert w.b_grid.isChecked() is not grid


def test_every_control_of_distortion_repair_has_a_name_of_its_own(repair):
    w = repair
    for panel in w.dock.panels.values():
        panel.expand.setChecked(True)
    controls = [x for x in w.findChildren(QWidget)
                if isinstance(x, (QAbstractButton, QAbstractSpinBox, QComboBox, QSlider)) and x.focusPolicy() & Qt.TabFocus]
    assert len(controls) > 60 and [x.toolTip() or type(x).__name__ for x in controls if not spoken(x)] == []
    heads = [spoken(x) for p in w.dock.panels.values() for x in (p.expand, p.switch, p.reset)]
    autos = [spoken(w.dock.panels[k].auto) for k in ("perspective", "horizon", "crop")]
    assert autos == ["Auto perspective", "Auto horizon", "Auto crop"]
    assert len(set(heads)) == len(heads) == 21 and "Reset Perspective" in heads
