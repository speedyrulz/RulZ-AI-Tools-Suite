"""0.2.2: the search waits until typing stops (P8), and "Clear filters" clears every filter and shows up (B14)."""

from __future__ import annotations

import asyncio
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui.actions import DEBOUNCE_SECONDS
from test_ui_actions import _page
from test_ui_pages import FakeLibrary

BASE = 'FLUX.2 Klein 9B'
WAIT = DEBOUNCE_SECONDS + 0.4


class CountingLibrary(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self.searches: list[str] = []

    def view_version(self) -> tuple:
        return (1,)  # nothing changes: the page's status poll reads nothing

    def files(self, search: str = '', *a: Any, **k: Any) -> list[dict[str, Any]]:
        self.searches.append(search)
        return super().files(search, *a, **k)


def search_box(h: dict[str, Any]) -> Any:
    return next(e for e in h['client'].elements.values()
                if isinstance(e, ui.input) and 'Search models' in (e.props.get('placeholder') or ''))


def clear_buttons(page: Any) -> list[Any]:
    return [el for el in page.library_tab._chips_box.descendants()
            if isinstance(el, ui.button) and el.text == 'Clear filters']


def test_four_quick_keystrokes_filter_once_with_the_final_text() -> None:
    async def _run() -> None:
        lib = CountingLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            before = len(lib.searches)
            for text in ('f', 'fl', 'flu', 'flux'):
                search_box(h).value = text  # the box's own change handler runs
                await asyncio.sleep(0.05)
            assert len(lib.searches) == before  # nothing yet: the user may still be typing
            await asyncio.sleep(WAIT)
            assert lib.searches[before:] == ['flux']
            assert page.library_tab.search == 'flux'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_one_keystroke_then_the_wait_applies_the_search() -> None:
    async def _run() -> None:
        lib = CountingLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page._on_search('style')  # called directly, as a benchmark does
            await asyncio.sleep(WAIT)
            assert page.library_tab.search == 'style'
            assert {r['name'] for r in page.library_tab._table.rows} == \
                {'style_v1.safetensors', 'style_v1_copy.safetensors'}
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_enter_and_an_empty_box_apply_at_once() -> None:
    async def _run() -> None:
        lib = CountingLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            before = len(lib.searches)
            search_box(h).value = 'broken'
            h['page']._search_now()  # Enter
            assert page.library_tab.search == 'broken'
            assert len(page.library_tab._table.rows) == 1
            await asyncio.sleep(WAIT)
            assert lib.searches[before:] == ['broken']  # the wait that was cancelled did not run again
            search_box(h).value = ''
            assert page.library_tab.search == ''  # clearing the box is immediate
            assert len(page.library_tab._table.rows) == 3
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_clear_filters_shows_after_picking_a_base_model_and_clears_it() -> None:
    async def _run() -> None:
        lib = CountingLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            tab = page.library_tab
            assert clear_buttons(page) == []
            tab._set_base_model(BASE)
            assert len(tab._table.rows) == 2
            assert len(clear_buttons(page)) == 1
            tab._clear_filters()
            assert tab.base_model == '' and len(tab._table.rows) == 3
            assert clear_buttons(page) == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_clear_filters_empties_the_search_box_too() -> None:
    async def _run() -> None:
        lib = CountingLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            tab = page.library_tab
            search_box(h).value = 'style'
            h['page']._search_now()
            assert tab.search == 'style'
            assert len(clear_buttons(page)) == 1  # a search alone is a filter
            tab._clear_filters()
            assert (search_box(h).value or '') == ''
            assert tab.search == '' and len(tab._table.rows) == 3
            assert clear_buttons(page) == []
            await asyncio.sleep(WAIT)
            assert tab.search == ''
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
