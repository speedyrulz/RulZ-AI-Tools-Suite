"""0.21.0 in the page, both looks, with the real Library: the ticks of the Library table, the bar under it, tagging
and favouriting the ticked files, and Move to Holding through the batch dialog."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from rulz_model_library.ui import actions, batch_dialog, library_tab, theme
from test_030_f10_ui import Toasts
from test_030_wiring_ui import click
from test_060_ui import all_buttons, find_button, labels
from test_090_ui import until
from test_fileops_service import no_real_detection  # noqa: F401
from test_ui_actions import _page
from test_ui_new_look import open_page
from test_ui_pages import FakeLibrary

BOTH_LOOKS = ('old', 'new')
NOTES_BUTTONS = ['Favourite', 'Unfavourite', 'Add tag', 'Remove tag']


@pytest.fixture
def models(tmp_path, make_st):
    """portrait and its copy, and two files of their own."""
    loras = tmp_path / 'models' / 'loras'
    loras.mkdir(parents=True)
    first = make_st(loras / 'portrait.safetensors', tensors={'w': ('F32', [400])})
    (loras / 'portrait-copy.safetensors').write_bytes(first.read_bytes())
    make_st(loras / 'style.safetensors', tensors={'w': ('F32', [200])})
    make_st(loras / 'other.safetensors', tensors={'w': ('F32', [100])})
    return tmp_path / 'models'


async def _library(tmp_path: Any, look: str) -> Library:
    roots = [Root('a', 'Models', 'win', str(tmp_path / 'models'), 'comfyui')]
    lib = Library(Settings(roots=roots, hash_auto=False, ui=look), data_dir=tmp_path / 'data')
    await until(lib._ready.is_set, 30)
    await until(lambda: not lib.action_status()['running'], 30)
    lib.rescan()
    await until(lambda: not lib.scan_status()['running'] and lib.files(), 30)
    lib.start_hashing()
    await until(lambda: not lib.hash_status()['running'] and all(r['notes_ok'] for r in lib.files()), 30)
    return lib


def run_page(tmp_path: Any, look: str, body: Any) -> None:
    async def _run() -> None:
        lib = await _library(tmp_path, look)
        try:
            async with user_simulation() as user:
                h = await (open_page if look == 'new' else _page)(user, lib)
                page = h['page']
                await body(page, page.library_tab, lib)
                h['client'].__exit__(None, None, None)
        finally:
            lib.close()

    asyncio.run(_run())


def emit(tab: Any, added: bool, names: tuple) -> None:
    """What the browser sends for a tick or an untick."""
    rows = [r for r in tab._table.rows if r['name'].removesuffix('.safetensors') in names]
    assert len(rows) == len(names)
    for listener in list(tab._table._event_listeners.values()):
        if listener.type == 'selection':
            tab._table._handle_event({'listener_id': listener.id, 'args': {
                'added': added, 'rows': rows, 'keys': [r['key'] for r in rows]}})


def names(tab: Any) -> list[str]:
    return sorted(r['name'].removesuffix('.safetensors') for r in tab._table.rows if r['key'] in tab.picked)


def ticked(tab: Any) -> list[str]:
    """The table's own ticks."""
    keys = {r['key'] for r in tab._table.selected}
    return sorted(r['name'].removesuffix('.safetensors') for r in tab._table.rows if r['key'] in keys)


def bar_buttons(tab: Any) -> list[str]:
    return [b.text for b in all_buttons(tab._pick_bar)]


def tags_of(lib: Library) -> dict:
    return {r['name'].removesuffix('.safetensors'): (r['favourite'], r['tags']) for r in lib.files()}


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_ticks_show_the_bar_and_it_counts_what_is_ticked(tmp_path, models, look) -> None:
    async def body(page: Any, tab: Any, lib: Library) -> None:
        assert tab._table.selection == 'multiple' and not tab._pick_bar.visible
        emit(tab, True, ('portrait', 'other'))
        assert names(tab) == ticked(tab) == ['other', 'portrait'] and tab._pick_bar.visible
        size = sum(r['size'] for r in lib.files() if r['name'] in ('portrait.safetensors', 'other.safetensors'))
        assert tab._pick_label.text == f'2 selected · {library_tab.fmt_size(size)}'
        assert bar_buttons(tab) == NOTES_BUTTONS + ['Move to Holding', 'Select all 4 shown', 'Clear']
        assert not tab._pick_locked.visible
        emit(tab, False, ('other',))
        assert names(tab) == ['portrait'] and tab._pick_label.text.startswith('1 selected · ')
        click(find_button(tab._pick_bar, 'Clear'))
        assert names(tab) == ticked(tab) == [] and not tab._pick_bar.visible

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_a_tick_survives_a_refresh_and_an_unchanged_table_is_not_resent(tmp_path, models, look, monkeypatch) -> None:
    async def body(page: Any, tab: Any, lib: Library) -> None:
        emit(tab, True, ('style',))
        sent: list = []
        real = tab._table.update
        monkeypatch.setattr(tab._table, 'update', lambda: (sent.append(1), real()))
        tab.refresh_table(force=False)
        tab.refresh_table(force=False)
        assert not sent and names(tab) == ticked(tab) == ['style']
        lib.set_notes(next(r['key'] for r in lib.files() if r['name'] == 'other.safetensors'), favourite=True)
        tab.refresh_table(force=False)
        assert sent and names(tab) == ticked(tab) == ['style'] and tab._pick_bar.visible

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_the_search_and_a_filter_drop_the_ticks_they_hide(tmp_path, models, look) -> None:
    async def body(page: Any, tab: Any, lib: Library) -> None:
        emit(tab, True, ('portrait', 'style'))
        tab.search = 'portrait'
        tab.refresh_table(force=False)
        assert names(tab) == ticked(tab) == ['portrait'] and tab._pick_label.text.startswith('1 selected')
        click(find_button(tab._pick_bar, 'Select all 2 shown'))
        assert names(tab) == ticked(tab) == ['portrait', 'portrait-copy']
        tab.search = ''
        tab.refresh_table(force=False)
        assert names(tab) == ['portrait', 'portrait-copy']  # what was dropped or not shown does not come back ticked
        emit(tab, True, ('other',))
        tab.flag = 'duplicate'
        tab.refresh_table(force=False)
        assert names(tab) == ticked(tab) == ['portrait', 'portrait-copy']
        tab.search = 'nothing at all'
        tab.refresh_table(force=False)
        assert names(tab) == [] and not tab._pick_bar.visible

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_an_action_takes_only_what_is_shown_at_the_click(tmp_path, models, look, monkeypatch) -> None:
    toasts = Toasts(monkeypatch, library_tab)

    async def body(page: Any, tab: Any, lib: Library) -> None:
        emit(tab, True, ('portrait', 'style', 'other'))
        tab.search = 'style'  # changed, the table not yet refreshed
        click(find_button(tab._pick_bar, 'Favourite'))
        await until(lambda: toasts.ok)
        assert toasts.ok == ['1 file added to favourites.'] and names(tab) == ['style']
        assert {n for n, (fav, _) in tags_of(lib).items() if fav} == {'style'}

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_add_tag_remove_tag_and_unfavourite(tmp_path, models, look, monkeypatch) -> None:
    toasts = Toasts(monkeypatch, library_tab)
    also = ' The same change reached 1 file you did not tick: identical copies share tags and favourites.'

    async def body(page: Any, tab: Any, lib: Library) -> None:
        lib.set_notes(next(r['key'] for r in lib.files() if r['name'] == 'style.safetensors'), tags=['Keep'])
        tab.refresh_table(force=False)
        emit(tab, True, ('portrait', 'style'))

        click(find_button(tab._pick_bar, 'Add tag'))
        dlg = tab._pick_dialog
        assert 'Add a tag to 2 files' in labels(dlg)
        field = next(e for e in dlg.descendants() if isinstance(e, ui.input))
        field.value = 'anime'
        click(find_button(dlg, 'Add tag'))
        await until(lambda: toasts.ok and not dlg.value)
        assert toasts.ok[-1] == 'Added the tag “anime” to 2 files.' + also
        assert tags_of(lib) == {'portrait': (False, ['anime']), 'portrait-copy': (False, ['anime']),
                                'style': (False, ['anime', 'Keep']), 'other': (False, [])}
        assert names(tab) == ['portrait', 'style']

        click(find_button(tab._pick_bar, 'Favourite'))
        await until(lambda: len(toasts.ok) == 2)
        assert toasts.ok[-1] == '2 files added to favourites.' + also
        click(find_button(tab._pick_bar, 'Unfavourite'))
        dlg = tab._pick_dialog
        assert 'Remove 2 files from favourites?' in labels(dlg)
        assert [fav for fav, _ in tags_of(lib).values()].count(True) == 3  # asking changes nothing
        click(find_button(dlg, 'Unfavourite'))
        await until(lambda: len(toasts.ok) == 3 and not dlg.value)
        assert toasts.ok[-1] == '2 files removed from favourites.' + also
        assert not any(fav for fav, _ in tags_of(lib).values())

        click(find_button(tab._pick_bar, 'Remove tag'))
        dlg = tab._pick_dialog
        select = next(e for e in dlg.descendants() if isinstance(e, ui.select))
        assert select.options == {'anime': 'anime (2 files)', 'Keep': 'Keep (1 file)'}
        click(find_button(dlg, 'Remove tag'))
        await until(lambda: len(toasts.ok) == 4 and not dlg.value)
        assert toasts.ok[-1] == 'Removed the tag “anime” from 2 files.' + also
        assert tags_of(lib)['style'] == (False, ['Keep']) and tags_of(lib)['portrait'] == (False, [])
        assert not toasts.err

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_move_to_holding_plans_exactly_the_ticked_files_and_says_the_last_copies(tmp_path, models, look,
                                                                               monkeypatch) -> None:
    planned: list = []

    async def body(page: Any, tab: Any, lib: Library) -> None:
        real = lib.plan_batch

        def plan_batch(keys: list, *a: Any, **k: Any) -> dict:
            planned.append(list(keys))
            return real(keys, *a, **k)

        monkeypatch.setattr(lib, 'plan_batch', plan_batch)
        emit(tab, True, ('portrait', 'style'))
        click(find_button(tab._pick_bar, 'Move to Holding'))
        bd = page.actions.dialogs[-1]
        await until(lambda: bd.stage == 'plan' and not bd.pending)
        assert planned == [[r['key'] for r in tab._table.rows if r['key'] in tab.picked]]
        assert len(lib.files()) == 4  # the dialog is only the plan
        said = labels(bd.dialog)
        assert said.count('The app knows no other healthy copy of 1 file in this list.') == 1
        assert said.count('This is the only copy the app knows.') == 1
        click(find_button(bd.dialog, 'Move to Holding'))
        await until(lambda: not lib.action_status()['running'] and lib.action_status()['last'], 30)
        assert sorted(r['name'] for r in lib.files()) == ['other.safetensors', 'portrait-copy.safetensors']
        await until(lambda: not page.actions.busy)
        tab.refresh_table(force=False)
        assert names(tab) == [] and not tab._pick_bar.visible

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_holding_is_off_while_an_action_runs_and_the_notes_buttons_with_read_only_notes(tmp_path, models, look,
                                                                                       monkeypatch) -> None:
    async def body(page: Any, tab: Any, lib: Library) -> None:
        emit(tab, True, ('style',))
        hold = find_button(tab._pick_bar, 'Move to Holding')
        assert hold.enabled and not tab._hold_tip.visible
        tab.set_busy(True)
        assert not hold.enabled and tab._hold_tip.visible and tab._hold_tip.text == actions.BUSY_TEXT
        tab.set_busy(False)
        assert hold.enabled
        monkeypatch.setattr(lib, 'notes_status', lambda: {'read_only': True, 'detail': 'damaged', 'path': ''})
        tab.refresh_table(force=False)
        assert [find_button(tab._pick_bar, t).enabled for t in NOTES_BUTTONS] == [False] * 4
        assert tab._pick_locked.visible and library_tab.NOTES_LOCKED in labels(tab._pick_bar) and hold.enabled

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_the_table_has_the_tick_column_and_a_click_in_it_is_not_a_row_click(tmp_path, models, look) -> None:
    async def body(page: Any, tab: Any, lib: Library) -> None:
        assert {'header-selection', 'body-selection'} <= set(tab._table.slots)
        assert library_tab.PAGE_TICK_TEXT in tab._table.slots['header-selection'].template
        click_row = [x for x in tab._table._event_listeners.values() if x.type == 'rowClick']
        assert [x.js_handler for x in click_row] == [library_tab.ROW_CLICK_JS]
        assert 'cellIndex === 0' in library_tab.ROW_CLICK_JS
        assert [c['classes'] for c in tab._table.columns] == ['rz-col-' + c['name'] for c in tab._table.columns]

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_a_library_without_the_new_call_still_builds(look) -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._settings.ui = look
        assert not hasattr(lib, 'set_notes_many')
        async with user_simulation() as user:
            h = await (open_page if look == 'new' else _page)(user, lib)
            tab = h['page'].library_tab
            assert tab._notes_btns == [] and not set(NOTES_BUTTONS) & set(bar_buttons(tab))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


@pytest.mark.parametrize('items, lines', [
    ([], []),
    ([{'last_copy': ''}, {}], []),
    ([{'last_copy': 'only'}], ['The app knows no other healthy copy of 1 file in this list.']),
    ([{'last_copy': 'only'}, {'last_copy': 'last'}, {'last_copy': 'unknown'}],
     ['The app knows no other healthy copy of 2 files in this list.',
      '1 file has no current hash, so the app cannot tell whether another copy of it exists.']),
    ([{'last_copy': 'unknown'}] * 2,
     ['2 files have no current hash, so the app cannot tell whether another copy of them exists.']),
])
def test_the_summary_of_the_batch_dialog(items, lines) -> None:
    assert batch_dialog.last_copy_lines(items) == lines


def test_the_message_names_the_skipped_files(monkeypatch) -> None:
    said = []
    monkeypatch.setattr(library_tab.ui, 'notify', lambda text, **_: said.append(text))
    skipped = [{'key': n, 'name': n, 'reason': 'Not hashed yet.'} for n in 'abcde']
    skipped.append({'key': 'f', 'name': 'f', 'reason': 'It would have more than 20 tags.'})
    library_tab.LibraryTab._say_changed({'changed': 1, 'others': 0, 'skipped': skipped}, None, 'x', '')
    assert said == ['Added the tag “x” to 1 file. Skipped 5 files: not hashed yet (a, b, c and 2 more). '
                    'Skipped 1 file: it would have more than 20 tags (f).']


def test_the_bar_can_stick_to_the_window() -> None:
    # a panel with overflow: auto would hold the bar under the last row, out of sight
    assert '.q-panel.scroll:has(.rz-lib-table) { overflow: clip; }' in theme.LIBRARY_TABLE_CSS


def test_no_page_size_shows_every_row() -> None:
    assert library_tab.PAGE_SIZES and 0 < min(library_tab.PAGE_SIZES) and max(library_tab.PAGE_SIZES) <= 250
