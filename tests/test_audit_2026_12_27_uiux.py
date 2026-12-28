"""UI audit of 27 December 2026: Enter never answers Yes to a question that costs money or loses something, and the
"Choose your look" cards show the keyboard focus (findings 1 and 5)."""
import ast
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from captioner import config, main_window
from captioner.look_dialog import ChooseLookDialog

APP = Path(main_window.__file__).parent
HARMLESS = {"Compare prompts", "Put back the settings"}  # nothing is lost that cannot be made again


def test_1_every_question_that_loses_something_has_no_as_its_default():
    seen, bad = set(), []
    for file in sorted(APP.rglob("*.py")):
        for n in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if not (isinstance(n, ast.Call) and ast.unparse(n.func) == "QMessageBox.question"):
                continue
            title = ast.unparse(n.args[1]).strip("'")
            seen.add(title)
            if title not in HARMLESS and [ast.unparse(a) for a in n.args[4:5]] != ["QMessageBox.No"]:
                bad.append(f"{file.name}:{n.lineno} {title}")
    assert bad == []
    assert {"Rent on vast.ai", "Destroy instance", "Delete prompt", "Clear captions", "Quit", "Stop servers",
            "Forget this run", "Clear list", "Save prompt", "Discard the typed caption?"} <= seen


def test_1_enter_does_not_delete_a_prompt(win, monkeypatch):
    asked = []

    def enter(parent, title, text, buttons=None, default=None):
        """What Enter answers: the default button, and Yes when the call names none (Qt picks the first)."""
        asked.append(text)
        return default or QMessageBox.Yes
    monkeypatch.setattr(QMessageBox, "question", staticmethod(enter))
    monkeypatch.setattr(config, "save_prompts", lambda prompts: True)
    before = list(win.prompts)
    assert before and win.prompt_combo.currentIndex() >= 0
    win.delete_prompt()
    assert win.prompts == before and "cannot be undone" in asked[0]


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_5_a_look_card_shows_the_focus_that_tab_gave_it(mode):
    dlg = ChooseLookDialog()
    try:
        dlg.show()
        dlg.activateWindow()
        QApplication.processEvents()
        card = dlg.cards[mode]
        for other in dlg.cards.values():
            other.clearFocus()
        off = card.grab().toImage()
        card.setFocus(Qt.OtherFocusReason)  # as the dialog does when it opens: no ring at the start
        assert card.hasFocus() and card.grab().toImage() == off
        card.clearFocus()
        card.setFocus(Qt.TabFocusReason)
        assert card.grab().toImage() != off
        card.clearFocus()
        assert card.grab().toImage() == off
    finally:
        dlg.reject()
        dlg.deleteLater()
