"""The look points of 30 December 2026: the classic page's small headings, group names and tile captions are in sentence
case. Capitals are only for the brand label."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402


def test_small_headings_are_not_drawn_in_capitals():
    for name in ("rz-subhead", "rz-nav-title", "rz-tile-label"):
        rules = re.findall(rf"^\.{name} \{{([^}}]*)\}}", webui.THEME_CSS, re.M)
        assert rules, name
        assert not any("uppercase" in r or "letter-spacing" in r for r in rules), name
    assert "text-transform: uppercase" not in webui.THEME_CSS


def test_a_race_image_heading_starts_with_a_capital():
    # generation_label stays lower case ("step 240, sample 2"): it is also read mid-sentence
    source = Path(webui.__file__).read_text(encoding="utf-8")
    assert 'ui.label(title[:1].upper() + title[1:]).classes("rz-subhead")' in source
    assert 'ui.label(generation_label(step, rest)).classes("rz-subhead")' not in source
