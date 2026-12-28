"""UI audit of 27 December 2026: the keyboard and screen reader fixes (findings 2, 4, 5, 6 and 10)."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest
from nicegui import Client, ui

from rulz_hf_manager import config, hub
from rulz_hf_manager.ui import common, settings_page, theme
from test_audit_1213_ui import Browse, Page, fresh_settings, fresh_warnings, own_slot  # noqa: F401
from test_open_items_191 import open_picker

UI = Path(common.__file__).parent
KEYS = ('role="button"', 'tabindex="0"', '@keydown.enter=', '@keydown.space.prevent=')

def unnamed_icon_buttons(folder: Path) -> list[str]:
    """Every ui.button without a text that no aria-label is given, in its own statement or the one after it."""
    out = []
    for file in sorted(folder.rglob('*.py')):
        source = file.read_text(encoding='utf-8')
        tree = ast.parse(source)
        for parent in ast.walk(tree):
            for body in (getattr(parent, name, None) for name in ('body', 'orelse', 'finalbody')):
                for i, stmt in enumerate(body if isinstance(body, list) else ()):
                    heads = [w.context_expr for w in stmt.items] if isinstance(stmt, ast.With) else [stmt]
                    if hasattr(stmt, 'body') and not isinstance(stmt, ast.With):
                        continue  # its own statements are looked at one by one
                    for call in (n for h in heads for n in ast.walk(h) if isinstance(n, ast.Call)):
                        if ast.unparse(call.func) != 'ui.button' or call.args:
                            continue
                        near = heads + body[i + 1:i + 3]
                        if not any('aria-label' in (ast.get_source_segment(source, n) or '') for n in near):
                            out.append(f'{file.name}:{call.lineno}')
    return out


def folder_page(monkeypatch) -> Browse:
    return Browse(monkeypatch, [hub.Entry('sub', True, raw=object()), hub.Entry('a.txt', False, size=1, raw=object())])


def test_2_a_folder_in_the_file_browser_opens_with_the_keyboard(monkeypatch):
    page = folder_page(monkeypatch)

    async def main():
        await page.open_browser()
        slot = page.table.slots['body-cell-name'].template
        assert all(k in slot for k in KEYS) and slot.count("'open_entry'") == 1
    asyncio.run(main())


def test_2_a_folder_in_the_picker_opens_with_the_keyboard(monkeypatch):
    page = Page(monkeypatch, '/t-uiux-picker')

    async def main():
        task, dialog, table, _ = await open_picker(page, monkeypatch, lambda *a, **k: [])
        assert all(k in table.slots['body-cell-name'].template for k in KEYS)
        dialog.submit(None)
        await task
    asyncio.run(main())
    source = (UI / 'vast_page.py').read_text(encoding='utf-8')  # the same slot, for a folder on the instance
    assert all(k in source for k in KEYS)


def test_4_buttons_and_tick_boxes_have_a_focus_ring():
    """Quasar's .no-outline has outline: 0 !important: only an !important rule in the first layer beats it."""
    css = theme.FOCUS_CSS
    assert css.strip().startswith('@layer theme') and '.no-outline:focus-visible' in css
    assert css.count('!important') == 4 and '--rz-zoom' in css and '#FFFFFF' in css


def test_5_the_look_can_be_chosen_with_the_keyboard(monkeypatch):
    page = Page(monkeypatch, '/t-uiux-look')

    async def main():
        page.client = Client(ui.page(page.path))
        with page.client:
            theme.choose_look(theme.PageLook())
        cards = [c for c in page.dialogs()[0].descendants() if isinstance(c, ui.column) and 'rz-look' in c.classes]
        assert [(c.props['role'], str(c.props['tabindex']), c.props['aria-checked']) for c in cards] == [
            ('radio', '0', 'true'), ('radio', '0', 'false')]
        for card, key in ((cards[1], 'keydown.enter'), (cards[0], 'keydown.space.prevent')):
            handler = next(x for x in card._event_listeners.values() if x.type == key).handler
            with own_slot(card):
                handler(None)
            assert [c.props['aria-checked'] for c in cards] == ['true' if c is card else 'false' for c in cards]
    asyncio.run(main())


def test_6_every_icon_button_has_a_name():
    assert unnamed_icon_buttons(UI) == []


@pytest.mark.parametrize('name', ['browser.py', 'dashboard.py'])
def test_6_every_icon_button_of_a_row_has_a_name(name):
    parts = (UI / name).read_text(encoding='utf-8').split('<q-btn')[1:]
    assert parts and not [p[:80] for p in parts if 'aria-label' not in p.split('</q-btn>')[0]]


def test_6_a_rows_tick_box_says_which_row(monkeypatch):
    page = folder_page(monkeypatch)

    async def main():
        await page.open_browser()
        slot = page.table.slots['body-selection'].template
        assert "'Tick ' + (props.row.name" in slot and 'v-model="props.selected"' in slot
    asyncio.run(main())


def test_10_only_one_save_and_test_is_the_main_button(monkeypatch):
    page = Page(monkeypatch, '/t-uiux-settings')
    monkeypatch.setattr(config.get(), 'look_chosen', True)

    async def main():
        await page.open(settings_page.settings_page)
        main_btn, upload_btn = page.find(ui.button, lambda b: b.text == 'Save & test')
        assert 'outline' not in main_btn.props and upload_btn.props.get('outline')
    asyncio.run(main())
