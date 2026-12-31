"""The look points of 30 December 2026: headings in sentence case, in both looks."""

import re
from pathlib import Path

import captioner

APP = Path(captioner.__file__).parent


def test_no_heading_is_typed_in_capitals():
    for path in APP.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        found = re.findall(r'(?:QLabel|_section|_head\.setText)\(\s*"([A-Z][A-Z ,()]{2,})"', text)
        assert not found, f"{path.name}: {found}"


def test_the_words_of_the_headings():
    window = (APP / "main_window.py").read_text(encoding="utf-8")
    for words in ("Saved prompts", "System prompt", "User message (sent with each image)", "Output"):
        assert f'self._section("{words}")' in window
    preview = (APP / "prompt_dialogs.py").read_text(encoding="utf-8")
    for words in ("System prompt", "User message", "Caption prefix", "Caption suffix", "Second system prompt",
                  "Second user message"):
        assert f'("{words}", ' in preview


def test_a_section_heading_is_not_spaced_out():
    rule = re.search(r"QLabel#section \{\{(.*?)\}\}", (APP / "theme.py").read_text(encoding="utf-8")).group(1)
    assert "letter-spacing" not in rule
