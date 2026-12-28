"""UI audit of 27 December 2026: the keyboard and screen reader fixes (findings 3, 4, 6 and 8)."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import app_page, theme
from test_030_review_ui import FilterLibrary, fire
from test_030_wiring_ui import WiringLibrary, click, select
from test_060_ui import all_buttons, find_button
from test_ui_actions import WIN_KEY, _page

UI = Path(app_page.__file__).parent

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


def run(body: Any, lib: Any) -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, lib)
            body(h['page'], h['page'].library_tab)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_3_a_file_name_is_a_button_that_leaves_the_event_to_the_row() -> None:
    def body(_page: Any, tab: Any) -> None:
        slot = tab._table.slots['body-cell-name'].template
        assert '<button type="button"' in slot and '{{ props.row.name }}' in slot
        assert '@click' not in slot and '$emit' not in slot  # its click goes on to rowClick: once, not twice

    run(body, WiringLibrary())


def test_3_the_pictures_open_with_the_keyboard() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h, page = await select(user, WiringLibrary())
            tab, opened = page.library_tab, []
            tab._open_big = lambda key, n, rev: opened.append((key, n))
            with tab._detail_box:
                tab._pictures({'key': WIN_KEY}, [{'n': 0, 'source': 'local'}, {'n': 1, 'source': 'run'}])
            big, small = [e for e in tab._detail_box.descendants() if isinstance(e, ui.image)][-2:]
            for img in (big, small):
                assert img.props['role'] == 'button' and str(img.props['tabindex']) == '0' and img.props['aria-label']
            fire(big, 'keydown.enter')
            fire(small, 'keydown.space.prevent')
            assert opened == [(WIN_KEY, 0), (WIN_KEY, 1)]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_3_a_biggest_file_on_the_space_tab_opens_with_enter() -> None:
    def body(page: Any, _tab: Any) -> None:
        space, opened = page.space_tab, []
        space.on_inspect = opened.append
        with page.library_tab._detail_box as box:
            space._biggest_card([{'key': WIN_KEY, 'name': 'huge.safetensors'}])
        link = next(e for e in box.descendants() if isinstance(e, ui.label) and e.text == 'huge.safetensors')
        assert link.props['role'] == 'link' and str(link.props['tabindex']) == '0'
        fire(link, 'keydown.enter')
        assert opened == [WIN_KEY]

    run(body, WiringLibrary())


def test_4_buttons_and_tick_boxes_have_a_focus_ring():
    """Quasar's .no-outline has outline: 0 !important: only an !important rule in the first layer beats it."""
    css = theme.FOCUS_CSS
    assert css.strip().startswith('@layer theme') and '.no-outline:focus-visible' in css
    assert css.count('!important') == 4 and '--rz-zoom' in css and '#FFFFFF' in css
    # as in the old look since 0.11.1: the pinned sheet is not where it is
    assert css not in theme.CSS


def test_6_every_icon_button_has_a_name() -> None:
    assert unnamed_icon_buttons(UI) == []


@pytest.mark.parametrize('box, attr', [('_source_box', 'kind'), ('_flags_box', 'flag'), ('_flags_box', 'linked_only'),
                                       ('_flags_box', 'favourites_only')])
def test_8_a_pressed_chip_stays_and_shows_its_state(box: str, attr: str) -> None:
    """A new button in its place would take the keyboard focus away."""
    def body(_page: Any, tab: Any) -> None:
        def pressed() -> list[str]:
            return [b.text for b in chips if b.props.get('aria-pressed') == 'true']

        chips = [b for b in all_buttons(getattr(tab, box)) if 'rz-chip' in b.classes]
        chip = next(b for b in chips if attr == 'kind' and b.text.startswith('LoRA') or attr == 'flag' and '(' in b.text
                    or attr == 'linked_only' and b.text == 'From a RulZ run'
                    or attr == 'favourites_only' and b.text.startswith('Favourites'))
        assert pressed() == [] and 'rz-on' not in chip.classes
        for on in (True, False, True):
            click(chip)
            assert bool(getattr(tab, attr)) is on and not chip.is_deleted
            assert chips == [b for b in all_buttons(getattr(tab, box)) if 'rz-chip' in b.classes]
            assert pressed() == ([chip.text] if on else []) and ('rz-on' in chip.classes) is on
            clear = [b for b in all_buttons(tab._flags_box) if b.text == 'Clear filters']
            assert len(clear) == on
        assert all_buttons(tab._flags_box)[-1] is clear[0]
        click(find_button(tab._flags_box, 'Clear filters'))
        assert not getattr(tab, attr) and 'Clear filters' not in [b.text for b in all_buttons(tab._flags_box)]

    run(body, FilterLibrary())
