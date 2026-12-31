"""The look points of 30 December 2026: headings in sentence case."""

from pathlib import Path

import rulz_optimizer


def test_the_new_looks_style_sheet_has_no_capitals():
    style = Path(rulz_optimizer.__file__).parent / "ui" / "new" / "style.py"
    assert "text-transform: uppercase" not in style.read_text(encoding="utf-8")  # "Recent runs", in the rail
