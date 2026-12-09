"""0.2.2 (P1/B15): a status tick while hashing updates the progress strip only; parts redraw when their data changed."""

from __future__ import annotations

import asyncio
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from test_ui_actions import _page
from test_ui_pages import FakeLibrary

SELECTED = 'wsl:/home/user/ComfyUI/models/loras/style_v1.safetensors'
BASE = 'FLUX.2 Klein 9B'


class VersionedLibrary(FakeLibrary):
    """The fake Library plus `view_version()`, and counters for the readers a redraw needs."""

    def __init__(self) -> None:
        super().__init__()
        self.version = 1
        self.reads = {'files': 0, 'facets': 0, 'file': 0, 'totals': 0}

    def view_version(self) -> tuple:
        return (self.version,)

    def files(self, *a: Any, **k: Any) -> list[dict[str, Any]]:
        self.reads['files'] += 1
        return super().files(*a, **k)

    def facets(self) -> dict[str, dict[str, int]]:
        self.reads['facets'] += 1
        return super().facets()

    def file(self, key: str) -> dict[str, Any] | None:
        self.reads['file'] += 1
        return super().file(key)

    def totals(self) -> dict[str, int]:
        self.reads['totals'] += 1
        return super().totals()


def base_model_select(page: Any) -> Any:
    for el in page.library_tab._chips_box.descendants():
        if isinstance(el, ui.select) and BASE in (el.options if isinstance(el.options, dict) else list(el.options)):
            return el
    raise AssertionError('no base model select')


def detail_children(page: Any) -> list[Any]:
    return list(page.library_tab._detail_box.default_slot.children)


def chip_labels(page: Any) -> list[str]:
    return [el.text for el in page.library_tab._chips_box.descendants() if isinstance(el, ui.button)]


def hashing(lib: VersionedLibrary) -> None:
    lib._hash.update(running=True, paused=False, current='broken.gguf', done_bytes=1_000_000,
                     total_bytes=4_294_967_296, queue=1)


def test_ticks_while_hashing_touch_only_the_progress_strip() -> None:
    async def _run() -> None:
        lib = VersionedLibrary()
        hashing(lib)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page, client = h['page'], h['client']
            page.library_tab.select_file(SELECTED)
            sel = base_model_select(page)
            children = detail_children(page)
            ids = set(client.elements)
            progress = page._progress_sub.text
            for _ in range(5):
                lib._hash['done_bytes'] += 50_000_000
                page.poll_status()
            assert set(client.elements) == ids, 'a tick created or removed elements'
            assert base_model_select(page) is sel and sel.id in client.elements
            assert detail_children(page) == children
            assert all(c.id in client.elements for c in children)
            assert page._progress_sub.text != progress
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_unchanged_view_version_reads_nothing_from_the_library() -> None:
    async def _run() -> None:
        lib = VersionedLibrary()
        hashing(lib)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.library_tab.select_file(SELECTED)
            page.poll_status()
            before = dict(lib.reads)
            for _ in range(4):
                lib._hash['done_bytes'] += 10_000_000
                page.poll_status()
            assert lib.reads == before
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_new_duplicate_flag_on_another_row_updates_table_and_chips_but_not_the_detail_panel() -> None:
    async def _run() -> None:
        lib = VersionedLibrary()
        hashing(lib)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page, client = h['page'], h['client']
            page.library_tab.select_file(SELECTED)
            page.poll_status()
            children = detail_children(page)
            assert 'Duplicate (2)' in chip_labels(page)
            other = lib._records[2]
            other['flags'] = list(other['flags']) + ['duplicate']
            lib.version += 1
            lib._hash['done_bytes'] += 10_000_000
            page.poll_status()
            row = next(r for r in page.library_tab._table.rows if r['key'] == other['key'])
            assert 'Duplicate' in row['flags_display']
            assert 'Duplicate (3)' in chip_labels(page)
            assert detail_children(page) == children, 'the detail panel was rebuilt for another row'
            assert all(c.id in client.elements for c in children)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_selected_row_changing_redraws_the_detail_panel_and_the_base_model_select_stays() -> None:
    async def _run() -> None:
        lib = VersionedLibrary()
        hashing(lib)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.library_tab.select_file(SELECTED)
            page.poll_status()
            sel = base_model_select(page)
            children = detail_children(page)
            lib._records[0]['meta'] = dict(lib._records[0]['meta'], ss_new_key='1')
            lib.version += 1
            page.poll_status()
            assert detail_children(page) != children
            assert base_model_select(page) is sel  # its options did not change
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_an_explicit_refresh_still_redraws_everything() -> None:
    async def _run() -> None:
        lib = VersionedLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.library_tab.select_file(SELECTED)
            sel = base_model_select(page)
            children = detail_children(page)
            page.library_tab.refresh()
            assert base_model_select(page) is not sel
            assert detail_children(page) != children
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
