"""No page scrolls sideways in a 390px window: what was too wide there carries a rule that lets it break, wrap or get
narrower. (The widths themselves were measured in a browser; these tests keep the real pages and the rules together.)"""

from __future__ import annotations

import asyncio
import re

from nicegui import ui

from rulz_hf_manager import config, vast
from rulz_hf_manager.ui import settings_page, theme, vast_page
from test_audit_1213_ui import (Browse, Hub, Page, fresh_settings, fresh_warnings, repo_rows)  # noqa: F401

PHONE = '@media (max-width: 599px)'


def rules(sheet: str) -> dict[str, str]:
    """{selector: declarations} of the flat rules in ``sheet``."""
    sheet = re.sub(r'/\*.*?\*/', '', sheet, flags=re.S)
    return {selector.strip(): body.strip() for selector, body in re.findall(r'([^{}]+)\{([^{}]*)\}', sheet)}


def at_phone_width() -> dict[str, str]:
    """The rules that count in a phone-wide window only, so that they cannot change a desktop."""
    assert PHONE in theme.FIXES_CSS
    block = theme.FIXES_CSS.split(PHONE)[1].split('\n}')[0]
    return rules(block.split('{', 1)[1])


def row_of(element) -> ui.element:
    return element.parent_slot.parent


def test_the_type_filter_gets_narrower_on_a_phone(monkeypatch):
    page = Hub(monkeypatch, repo_rows())

    async def main():
        await page.open_hub()
        toggle = page.find(ui.toggle)[0]
        assert 'rz-kind-toggle' in toggle.classes
        assert 'padding-left: 8px' in at_phone_width()['.rz-kind-toggle:not(.rz-type-chips) .q-btn']
    asyncio.run(main())


def test_the_branch_box_gives_way_on_a_phone(monkeypatch):
    page = Browse(monkeypatch, [])

    async def main():
        await page.open_browser()
        branch = page.find(ui.select, lambda s: s.props.get('label') == 'Branch')[0]
        assert 'rz-repo-actions' in row_of(branch).classes
        phone = at_phone_width()
        assert 'max-width: 100%' in phone['.row.rz-repo-actions']
        assert 'min-width: 0' in phone['.row.rz-repo-actions > .q-select']
    asyncio.run(main())


def test_the_command_prompt_buttons_take_a_second_line_on_a_phone(monkeypatch):
    page = Page(monkeypatch, '/t-open-points-vast')
    monkeypatch.setattr(vast, 'list_instances', lambda: [])
    config.get().vast_conn = None

    async def main():
        await page.open(vast_page.vast_page)
        button = page.find(ui.button, lambda b: b.text == 'Open terminal')[0]
        assert 'rz-prompt-head' in row_of(button).classes
        assert 'flex-wrap: wrap' in at_phone_width()['.row.rz-prompt-head']
    asyncio.run(main())


def test_long_paths_on_settings_can_break(monkeypatch):
    page = Page(monkeypatch, '/t-open-points-settings')

    async def main():
        await page.open(settings_page.settings_page)
        path = str(config.settings_path())
        label = page.find(ui.label, lambda e: e.text == f'Settings file: {path}')[0]
        token = page.find(ui.markdown, lambda e: path in e.content)[0]
        assert 'rz-breaks' in label.classes and 'rz-breaks' in token.classes
        assert 'overflow-wrap: anywhere' in rules(theme.FIXES_CSS.split(PHONE)[0])['.rz-breaks, .rz-breaks code']
        host = page.find(ui.select, lambda s: s.props.get('label') == 'Listen on')[0]
        # its fixed width is wider than a phone: it may be no wider than its row, and the row no wider than the card
        assert 'max-w-full' in host.classes and 'w-full' in row_of(host).classes
    asyncio.run(main())
