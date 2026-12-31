"""The look points of 30 December 2026: headings and table heads in sentence case."""

from __future__ import annotations

import re
from pathlib import Path

from rulz_hf_manager.ui import theme

UI = Path(theme.__file__).parent


def test_no_heading_is_drawn_in_capitals() -> None:
    for path in UI.rglob('*.py'):
        classes = re.findall(r"\.classes\('([^']*)'", path.read_text(encoding='utf-8'))
        assert not [c for c in classes if 'uppercase' in c.split() or 'tracking-wider' in c.split()], path.name


def test_capitals_in_the_old_looks_style_sheet_are_the_brand_label_only() -> None:
    assert theme.CSS.count('text-transform: uppercase') == 1  # .rz-wordmark
    head = re.search(r'\.q-table thead tr th \{([^}]*)\}', theme.CSS).group(1)
    assert 'uppercase' not in head and 'letter-spacing' not in head


def test_the_new_looks_style_sheet_has_no_capitals() -> None:
    assert 'text-transform: uppercase' not in (UI / 'new' / 'style.py').read_text(encoding='utf-8')  # "Pinned", in the rail


def test_the_commit_id_column_reads_as_an_abbreviation() -> None:
    assert "'label': 'ID', 'field': 'short'" in (UI / 'browser.py').read_text(encoding='utf-8')
