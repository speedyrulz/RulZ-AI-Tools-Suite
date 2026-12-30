"""UI audit of 30 December 2026, second pass: what the rendered screens and the key walks showed. Each test is named
after its finding."""
import os

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QAccessible, QColor, QFontDatabase, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QCheckBox, QLabel, QMessageBox, QPushButton, QToolBar,
                               QWidget)

from captioner import bulk_dialog, config, edits, theme, vast
from captioner.folder_dialog import FolderSettingsDialog
from captioner.look_dialog import ChooseLookDialog
from captioner.rules_dialog import RemoveBannedDialog
from captioner.settings_dialog import SettingsDialog
from captioner.vast_dialog import VastDialog

APP = QApplication.instance()
MAIN = dict(system="s", user="u", prefix="", suffix="", trigger="")
OFFER = dict(gpu="RTX 4090", n=1, vram=24, total=24, dph=0.6, where="SE", reliability=0.99, down=800, cost=0.4,
             machine_id=7, host_id=1, favorite=False, inet_cost=0.01, hours=0.6)


@pytest.fixture(autouse=True)
def _old_look_after():
    """The look, the theme and the settings file are one per test session: put back what a test changed, or a later
    file meets the new look at 110 %."""
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    kept = config.SETTINGS_FILE.read_bytes() if config.SETTINGS_FILE.exists() else None
    yield
    for w in QApplication.topLevelWidgets():
        w.hide()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    theme.set_look(False, config.PAGE_DEFAULT)
    theme.apply(APP, theme.DARK)
    if kept is None:
        config.SETTINGS_FILE.unlink(missing_ok=True)
    else:
        config.SETTINGS_FILE.write_bytes(kept)


@pytest.fixture
def real_fonts():
    """CI's offscreen platform has no fonts of its own, and every text measures far too wide: a test of what fits
    needs Windows' own."""
    added = []
    if "Segoe UI" not in QFontDatabase.families():
        for name in ("segoeui.ttf", "segoeuib.ttf", "seguisb.ttf"):
            path = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", name)
            if os.path.exists(path):
                number = QFontDatabase.addApplicationFont(path)
                if number >= 0:  # the "minimal" platform takes none
                    added.append(number)
        if not added:
            pytest.skip("this platform takes no Windows fonts to measure with")
    yield
    for number in added:
        QFontDatabase.removeApplicationFont(number)


def _new_look(mode=theme.DARK, page=config.PAGE_DEFAULT):
    theme.set_look(True, page)
    theme.apply(APP, mode)


def _show(w, width=None, height=None):
    if width:
        w.resize(width, height)
    w.show()
    w.activateWindow()
    QTest.qWait(30)


def _fill(win, tmp_path, captions=("a cat", "a dog")):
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
    return paths


def _name(widget):
    return QAccessible.queryAccessibleInterface(widget).text(QAccessible.Name)


# ------------------------------------------------------------------ S1: the old look's toolbar
@pytest.mark.parametrize("width", [1280, 1400])
def test_s1_search_filter_and_try_the_new_ui_are_on_screen(real_fonts, win, width):
    theme.apply(APP, theme.DARK)
    _show(win, width, 800)
    for w in (win.filter_box, win.search, win.thumb_slider, win.frame.try_new, win.sort_box):
        assert w.isVisible(), w


def test_s1_the_overflow_button_of_a_toolbar_draws_its_arrow(win):
    theme.apply(APP, theme.DARK)
    _show(win, 640, 600)
    buttons = [b for bar in win.findChildren(QToolBar) for b in bar.findChildren(QWidget, "qt_toolbar_ext_button")
               if b.isVisible()]
    assert buttons
    for b in buttons:
        img = b.grab().toImage()
        assert len({img.pixel(x, y) for x in range(img.width()) for y in range(img.height())}) > 1


# ------------------------------------------------------------------ S2: Tab leaves a text box
def test_s2_tab_leaves_the_main_prompt_boxes(win):
    _show(win, 1400, 900)
    for box in (win.sys_edit, win.user_edit):
        box.setPlainText("x")
        box.setFocus()
        QTest.keyClick(box, Qt.Key_Tab)
        assert box.toPlainText() == "x" and not box.hasFocus()


def test_s2_tab_leaves_the_boxes_of_the_dialogs():
    d = SettingsDialog(config.load_settings())
    s = d.form
    f = FolderSettingsDialog({}, [(r"C:\pics\a", 2)], MAIN)
    for box in (s.urls, s.vsystem, s.vuser, f.edits["system"], f.edits["user"]):
        assert box.tabChangesFocus()


def test_s2_tab_leaves_the_compare_prompt_boxes():
    from captioner.compare_dialog import _PromptBox
    side = _PromptBox("A", [], ("s", "u"))
    assert side.system.tabChangesFocus() and side.user.tabChangesFocus()


# ------------------------------------------------------------------ S3: Enter applies, it does not close
def test_s3_enter_in_find_applies_and_the_dialog_stays():
    done = []
    d = bulk_dialog.BulkEditDialog(lambda scope: [(0, "a cat")], lambda ch, label: done.append(ch) or (1, [], 0),
                                   0, 1, edits.REPLACE)
    _show(d)
    d.find_box.setFocus()
    QTest.keyClicks(d.find_box, "cat")
    d.count()
    QTest.keyClick(d.find_box, Qt.Key_Return)
    assert done and d.isVisible()
    d.reject()


def test_s3_enter_in_remove_banned_words_removes():
    done = []
    d = RemoveBannedDialog(lambda scope: [(0, "a cat, watermark")], lambda ch, label: done.append(ch) or (1, [], 0),
                          0, 1, ["watermark"])
    _show(d)
    d.r_shown.setFocus()
    QTest.keyClick(d.r_shown, Qt.Key_Return)
    assert done and d.isVisible()
    d.reject()


# ------------------------------------------------------------------ S4, M4: places that exist in the look in use
def test_s4_the_new_look_names_no_menu_of_the_old_one(win):
    def after_a_failed_save():
        d = bulk_dialog.BulkEditDialog(lambda scope: [(0, "a cat")], lambda ch, label: (0, ["no"], 0), 0, 1,
                                       edits.REPLACE)
        d.find_box.setText("cat")
        d.run()
        return d.note.text()

    def intro():
        d = SettingsDialog(config.load_settings())
        return " ".join(x.text() for x in d.findChildren(QLabel))

    assert "View ▸ Log" in after_a_failed_save() and "Show ▸ Needs review" in intro()
    win.switch_look(True)
    note = after_a_failed_save()
    assert "Log panel" in note and "▸" not in note
    assert "▸" not in intro() and "Review chip" in intro()


# ------------------------------------------------------------------ S5: no overlapping fields
@pytest.mark.parametrize("new", [False, True])
def test_s5_folder_settings_cannot_be_smaller_than_its_contents(new):
    _new_look() if new else theme.apply(APP, theme.DARK)
    long = "C:\\pictures\\" + "a long folder name\\" * 12 + "set"
    d = FolderSettingsDialog({}, [(long, 2)], MAIN)
    _show(d, 820, 560)
    rects = [(w.mapTo(d, w.rect().topLeft()).y(), w.height()) for w in
             (d.edits["system"], d.edits["user"], d.edits["prefix"])]
    for (top, height), (next_top, _h) in zip(rects, rects[1:]):
        assert top + height <= next_top
    d.hide()


# ------------------------------------------------------------------ S6, S10, S15, M2: the vast.ai window
def _vast(rows=None):
    d = VastDialog({"vast_api_key": "test"}, 2, 6)
    _show(d, 980, 720)
    if rows:
        d._searched(rows, [], vast.MODELS[0], "", "")
        QTest.qWait(30)
    return d


@pytest.mark.parametrize("new", [False, True])
def test_s6_the_offers_table_shows_several_rows_with_their_buttons_whole(new):
    _new_look() if new else theme.apply(APP, theme.DARK)
    d = _vast([dict(OFFER, machine_id=i) for i in range(8)])
    row = d.table.rowHeight(0)
    assert d.table.viewport().height() >= 4 * row
    button = d.table.cellWidget(0, d.table.columnCount() - 1)
    assert button.height() <= row
    assert d.height() <= 720


def test_s10_the_row_buttons_say_what_they_do_and_to_which_offer():
    d = _vast([OFFER, dict(OFFER, gpu="RTX 3090", favorite=True, machine_id=8)])
    last = d.table.columnCount() - 1
    assert _name(d.table.cellWidget(0, last - 1)) == "Favorite, RTX 4090, $0.600/h"
    assert _name(d.table.cellWidget(1, last - 1)) == "Remove favorite, RTX 3090, $0.600/h"
    assert _name(d.table.cellWidget(0, last)) == "Ignore, RTX 4090, $0.600/h"


def test_s15_the_greyed_out_rent_button_has_its_reason_beside_it():
    d = _vast()
    assert not d.rent_btn.isEnabled() and d.search_note.text() == "Search offers, then pick one to rent."
    d._searched([OFFER], [], vast.MODELS[0], "", "")
    assert d.search_note.text() == "1 offer holds the whole model on GPU. Pick one to rent."


def test_m2_save_key_is_not_the_default_and_enter_in_the_key_field_saves():
    d = _vast()
    assert [b.text() for b in d.findChildren(QPushButton) if b.isDefault()] == []
    d.hf_token.setFocus()
    QTest.keyClick(d.hf_token, Qt.Key_Return)
    assert d.isVisible()
    d.key_edit.setFocus()
    QTest.keyClicks(d.key_edit, "made-up")
    QTest.keyClick(d.key_edit, Qt.Key_Return)
    assert d.saved_key == "made-up" and d.isVisible()
    d.reject()


def test_m2_enter_still_presses_the_button_that_has_the_focus(monkeypatch):
    d = _vast([OFFER])
    searched, asked = [], []
    monkeypatch.setattr(d, "search", lambda: searched.append(1))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a: asked.append(a) or QMessageBox.No))
    d.search_btn.clicked.disconnect()
    d.search_btn.clicked.connect(lambda: searched.append(1))
    d.search_btn.setFocus(Qt.TabFocusReason)
    QTest.keyClick(d.search_btn, Qt.Key_Return)
    assert searched == [1]
    d.table.selectRow(0)
    d.hf_token.setFocus()
    QTest.keyClick(d.hf_token, Qt.Key_Return)
    assert not asked and d.isVisible()  # Enter in a field never rents
    d.rent_btn.setFocus(Qt.TabFocusReason)
    QTest.keyClick(d.rent_btn, Qt.Key_Return)
    assert len(asked) == 1
    d.reject()


# ------------------------------------------------------------------ S7: a long folder path in Export
def test_s7_a_long_folder_path_keeps_its_end_and_has_a_tooltip(win, tmp_path):
    folder = tmp_path / ("a_very_long_folder_name_" * 4) / "holiday"
    folder.mkdir(parents=True)
    _fill(win, folder)
    win.export_dataset()
    table = win._export_dlg.table
    assert table.textElideMode() == Qt.ElideMiddle and not table.wordWrap()
    assert table.item(0, 0).toolTip() == table.item(0, 0).text()
    win._export_dlg.close()


# ------------------------------------------------------------------ S8: a status in words
def test_s8_the_status_is_in_the_tooltip_and_on_the_card(win, tmp_path):
    from captioner.model import BUSY, ERROR, IDLE, QUEUED
    _fill(win, tmp_path, ("a cat",))
    _show(win, 1400, 900)
    index = win.model.index(0)
    for status, word in ((ERROR, "Failed"), (QUEUED, "Queued"), (BUSY, "In progress")):
        win.model.set_statuses([0], IDLE)
        before = win.grid.grab().toImage()
        win.model.set_statuses([0], status)
        assert word in win.model.data(index, Qt.ToolTipRole)
        assert word.lower() in win.model.data(index, Qt.AccessibleTextRole)
        assert win.grid.card.status_word(status) == word and win.grid.grab().toImage() != before


# ------------------------------------------------------------------ S9, R4: names for a screen reader
def test_s9_every_override_box_and_browse_button_has_its_own_name():
    d = FolderSettingsDialog({}, [(r"C:\pics\a", 2)], MAIN)
    names = [_name(c) for c in d.findChildren(QCheckBox)]
    assert len(set(names)) == 5 and all(n.startswith("Override") for n in names)
    s = SettingsDialog(config.load_settings())
    names = [_name(b) for b in s.findChildren(QPushButton) if b.text() == "Browse…"]
    assert len(names) == 3 == len(set(names)) and all(n.startswith("Browse") for n in names)


def test_r4_the_look_cards_say_their_name_and_which_is_picked():
    d = ChooseLookDialog()
    dark, light = d.cards[theme.DARK], d.cards[theme.LIGHT]
    assert (_name(dark), _name(light)) == ("Dark", "Light")
    assert (dark.accessibleDescription(), light.accessibleDescription()) == ("Selected", "")
    d._pick(theme.LIGHT)
    assert (dark.accessibleDescription(), light.accessibleDescription()) == ("", "Selected")
    d.reject()


# ------------------------------------------------------------------ S11, M1: the new look's empty list
def test_s11_no_ring_at_start_with_an_empty_list(win):
    win.switch_look(True)
    _show(win, 1400, 900)
    win.frame._start_focus()
    focus = QApplication.focusWidget()
    assert focus is None or not win.frame.rail.isAncestorOf(focus)


def test_m1_the_empty_state_has_one_primary_button(win):
    win.switch_look(True)
    red = [b.text() for b in (win.frame.caption_btn, win.frame.empty_add, win.frame.empty_folder)
           if b.objectName() == "primary"]
    assert len(red) == 1


def test_s17_the_empty_state_says_that_clips_can_be_dropped(win):
    win.switch_look(True)
    text = " ".join(x.text() for x in win.frame.empty.findChildren(QLabel))
    assert "video clips" in text and "next to its file" in text


# ------------------------------------------------------------------ S12, S13, S14, M3: the drawing
def test_s12_hovering_a_primary_button_in_the_dark_darkens_it():
    for new in (False, True):
        _new_look() if new else theme.apply(APP, theme.DARK)
        css = APP.styleSheet()
        for rule in css.split("}"):
            if "#primary:hover" in rule:
                assert "#cd010c" in rule and "#ff2633" not in rule
    theme.set_look(False)
    theme.apply(APP, theme.LIGHT)
    assert "#cd010c" not in APP.styleSheet()


@pytest.mark.parametrize("page", [75, 90, 110])
def test_s13_the_new_look_slider_handle_is_whole_and_round(win, page):
    win.s["page_size"] = page
    _new_look(page=page)
    win.switch_look(True)
    _show(win, 1400, 900)
    from captioner.ui.new import style
    thumb = style.px(20)
    assert win.thumb_slider.height() >= thumb + 4
    assert f"border-radius: {(thumb + 4) // 2}px" in APP.styleSheet().split("QSlider::handle:horizontal {")[1].split("}")[0]


def test_s14_the_counting_mode_can_be_read_in_full(real_fonts, win):
    win.switch_look(True)
    _show(win, 1400, 900)
    win.frame.open_side("tags")
    QTest.qWait(30)
    box = win.terms_panel.mode_box
    assert box.width() >= box.sizeHint().width()


def test_m3_a_spin_box_value_is_not_against_its_border():
    _new_look()
    d = _vast()
    assert all(s.lineEdit().textMargins().left() >= 8 for s in (d.slots, d.ctx, d.cap))


# ------------------------------------------------------------------ S16, R5: sentence case
def test_s16_commands_are_in_sentence_case(win):
    texts = {a.text() for a in win.all_actions()}
    assert {"Add images…", "Add folder…", "Remove selected", "Clear list", "Caption all", "Caption selected",
            "Start servers", "Stop servers", "Find and replace…", "Add text to captions…"} <= texts
    assert win.prompt_button["Save As…"].text() == "Save as…"
    d = bulk_dialog.BulkEditDialog(lambda s: [], lambda c, label: None, 0, 0, edits.REPLACE)
    assert d.windowTitle() == "Edit captions"


# ------------------------------------------------------------------ R1, R3: typed folder prompts
def _folders():
    return FolderSettingsDialog({}, [(r"C:\pics\a", 2), (r"C:\pics\b", 1)], MAIN)


def test_r1_unticking_override_and_ticking_it_again_keeps_the_text():
    d = _folders()
    d.checks["system"].setChecked(True)
    d.edits["system"].setPlainText("typed")
    d.checks["system"].setChecked(False)
    assert d.edits["system"].toPlainText() == "s"
    d.checks["system"].setChecked(True)
    assert d.edits["system"].toPlainText() == "typed"
    assert "typed" in str(d.result_table())


def test_r3_esc_asks_before_typed_folder_settings_are_dropped(monkeypatch):
    d = _folders()
    answers, asked = [False, True], []
    monkeypatch.setattr(d, "_ask_discard", lambda: asked.append(1) or answers.pop(0))
    _show(d)
    d.checks["system"].setChecked(True)
    d.edits["system"].setPlainText("typed")
    d.edits["system"].setFocus()
    QTest.keyClick(d.edits["system"], Qt.Key_Escape)
    assert asked == [1] and d.isVisible() and d.edits["system"].toPlainText() == "typed"
    d.close()
    assert asked == [1, 1] and not d.isVisible()


def test_r3_nothing_changed_closes_without_a_question(monkeypatch):
    d = _folders()
    monkeypatch.setattr(d, "_ask_discard", lambda: pytest.fail("asked"))
    _show(d)
    QTest.keyClick(d, Qt.Key_Escape)
    assert not d.isVisible()


def test_r3_the_question_keeps_editing_unless_discard_is_pressed(monkeypatch):
    d = _folders()
    seen = {}

    def answer(box):
        seen.update(title=box.windowTitle(), default=box.defaultButton().text(), esc=box.escapeButton().text())
        return 0
    monkeypatch.setattr(QMessageBox, "exec", answer)
    assert d._ask_discard() is False
    assert seen == {"title": "Discard your changes?", "default": "Keep editing", "esc": "Keep editing"}


# ------------------------------------------------------------------ R2: quitting during an export
def test_r2_quitting_during_an_export_asks_and_no_keeps_it(win, monkeypatch):
    class Running:
        aborted = False

        def _running(self):
            return True

        def abort(self):
            self.aborted = True
    export = win._export_dlg = Running()
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda p, title, text, b, default: asked.append((text, default)) or default))
    assert not win.close() and not export.aborted
    assert asked == [("A dataset export is running. Quit anyway?", QMessageBox.No)]
    win._export_dlg = None


# ------------------------------------------------------------------ R6: one and several
def test_r6_one_image_is_not_called_images(win, tmp_path):
    _fill(win, tmp_path, ("a cat",))
    assert win.stats.text().startswith("1 image · ")


@pytest.mark.parametrize("n, word", [(0, "0 captions"), (1, "1 caption"), (1234, "1,234 captions")])
def test_r6_the_plural_helper(n, word):
    assert theme.plural(n, "caption") == word


def test_n1_counts_are_said_without_a_bracketed_s():
    d = RemoveBannedDialog(lambda scope: [(0, "a cat")], lambda ch, label: (1, [], 0), 1, 2, ["watermark"])
    assert [d.r_selected.text(), d.r_shown.text()] == ["The 1 selected image", "All 2 images shown in the grid"]
    from captioner import check
    text = "a grey cat sleeping on the warm wooden floor near a tall window in soft afternoon light"
    found = check.review([check.inspect(text)] * 2)
    assert ("duplicate", "the same caption as 1 other image") in found[0]
