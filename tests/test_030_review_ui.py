"""0.3.0 review fixes in the Library and Settings screens: the detail panel is not rebuilt under the cursor, tag changes
cannot overwrite each other, the panel is not stale after a note save, one remove-previews dialog, and the notes
filters, Fav column and pickle icon of the table. NiceGUI user simulation, fake Library."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import library_tab
from test_030_f10_ui import Toasts
from test_030_wiring_ui import WiringLibrary, all_text, button, click, rec_of, select
from test_ui_actions import WIN_KEY, _page


def fire(el: Any, kind: str) -> None:
    for listener in list(el._event_listeners.values()):
        if listener.type == kind:
            el._handle_event({'listener_id': listener.id, 'args': {}})


def area(page: Any) -> Any:
    return next(e for e in page.library_tab._detail_box.descendants() if isinstance(e, ui.textarea))


def tag_box(page: Any) -> Any:
    return next(e for e in page.library_tab._detail_box.descendants() if isinstance(e, ui.input))


class SlowLibrary(WiringLibrary):
    """set_notes takes a while, and can change something else meanwhile (a background hash, a picture)."""

    def __init__(self) -> None:
        super().__init__()
        self.delay = 0.0
        self.during_save: Any = None

    def set_notes(self, key: str, note: str | None = None, tags: list[str] | None = None,
                  favourite: bool | None = None) -> dict[str, Any]:
        time.sleep(self.delay)
        if self.during_save is not None:
            self.during_save()
        return super().set_notes(key, note=note, tags=tags, favourite=favourite)


class Box:
    """What _add_tag needs of an input."""

    def __init__(self, value: str) -> None:
        self.value = value

    def set_value(self, v: str) -> None:
        self.value = v


# ---------------------------------------------------------------- 1. the panel is not rebuilt under the cursor

def test_a_blur_saves_the_note_and_a_blur_from_a_replaced_box_does_not() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='', tags=[], favourite=False)
            box = area(page)
            box.set_value('typed')
            fire(box, 'blur')  # the user leaves the box
            await asyncio.sleep(0.4)
            assert [c['note'] for c in lib.notes_calls] == ['typed']
            # a box that was replaced by a redraw: its blur is not the user leaving it
            box = area(page)
            box.set_value('half typed')
            page.library_tab.refresh_detail()  # something (a click elsewhere) draws the panel again
            fire(box, 'blur')
            await asyncio.sleep(0.4)
            assert [c['note'] for c in lib.notes_calls] == ['typed']
            assert area(page).value == 'half typed'  # the draft is kept in the new box
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_poll_does_not_rebuild_the_panel_while_a_note_or_tag_is_being_typed() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='old', tags=[], favourite=False)
            tab = page.library_tab
            note_box, tags_box = area(page), tag_box(page)
            note_box.set_value('half a note')
            lib.hint['error'] = 'a picture failed'  # a background change the poll wants to draw
            tab.refresh_detail(force=False)
            assert area(page) is note_box and not note_box.is_deleted  # same box: focus and text stay
            assert 'a picture failed' not in all_text(page)
            click(button(page, 'Save note'))
            await asyncio.sleep(0.4)
            tab.refresh_detail(force=False)  # the text is saved: the poll may draw the panel now
            assert 'a picture failed' in all_text(page)
            assert area(page).value == 'half a note'
            # the same for text in the tag box, which is also kept when the panel is drawn on purpose
            lib.hint['error'] = 'again'
            tags_box = tag_box(page)
            tags_box.set_value('newtag')
            tab.refresh_detail(force=False)
            assert tag_box(page) is tags_box and 'again' not in all_text(page)
            tab.refresh_detail()
            assert tag_box(page).value == 'newtag' and 'again' in all_text(page)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- 2. tags are changed one at a time

def test_two_quick_tag_adds_both_end_up_in_the_list() -> None:
    async def _run() -> None:
        lib = SlowLibrary()
        lib.delay = 0.15
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='', tags=[], favourite=False)
            tab = page.library_tab
            await asyncio.gather(tab._add_tag(WIN_KEY, Box('a')), tab._add_tag(WIN_KEY, Box('b')),
                                 tab._add_tag(WIN_KEY, Box('A')))
            assert lib.file(WIN_KEY)['tags'] == ['a', 'b']  # the second add built on the first; "A" is a duplicate
            await asyncio.gather(tab._remove_tag(WIN_KEY, 'a'), tab._add_tag(WIN_KEY, Box('c')))
            assert lib.file(WIN_KEY)['tags'] == ['b', 'c']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_adding_a_tag_clears_the_box_and_its_draft() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='', tags=[], favourite=False)
            tab = page.library_tab
            tag_box(page).set_value('fresh')
            fire(tag_box(page), 'keydown.enter')
            await asyncio.sleep(0.4)
            assert lib.file(WIN_KEY)['tags'] == ['fresh']
            assert tag_box(page).value == '' and not tab._tag_drafts.get(WIN_KEY)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- 3. no stale panel after a note save

def test_a_change_that_lands_during_a_note_save_is_drawn_afterwards() -> None:
    async def _run() -> None:
        lib = SlowLibrary()
        lib.delay = 0.1
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='', tags=[], favourite=False)
            tab = page.library_tab
            lib.during_save = lambda: lib.hint.update(error='landed during the save')
            area(page).set_value('words')
            click(button(page, 'Save note'))
            await asyncio.sleep(0.5)
            tab.refresh_detail(force=False)  # the status poll
            assert 'landed during the save' in all_text(page)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_note_save_alone_does_not_make_the_poll_rebuild_the_panel() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='', tags=[], favourite=False)
            tab = page.library_tab
            box = area(page)
            box.set_value('only a note')
            click(button(page, 'Save note'))
            await asyncio.sleep(0.4)
            tab.refresh_detail(force=False)
            assert area(page) is box  # the box the user is in stays
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- 4. one remove-previews dialog

def test_remove_previews_makes_one_dialog_however_often_it_is_asked() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            for _ in range(3):
                click(tab._remove_previews_button)
                await asyncio.sleep(0.3)
            titles = [e for e in user.client.layout.descendants()
                      if isinstance(e, ui.label) and e.text == 'Remove the downloaded previews?']
            assert len(titles) == 1
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- 5/6. toasts, filters, Fav column, pickle icon

def test_a_failed_set_notes_is_a_toast_and_nothing_changes(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        toasts = Toasts(monkeypatch, library_tab)

        def boom(*a: Any, **k: Any) -> Any:
            raise OSError('disk full')

        lib.set_notes = boom  # type: ignore[method-assign]
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='', tags=[], favourite=False)
            click(button(page, icon='star_border'))
            await asyncio.sleep(0.4)
            assert toasts.err and 'disk full' in toasts.err[-1]
            assert lib.file(WIN_KEY)['favourite'] is False
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


class FilterLibrary(WiringLibrary):
    def __init__(self) -> None:
        super().__init__()
        self.files_kwargs: list[dict[str, Any]] = []

    def files(self, **kw: Any) -> list[dict[str, Any]]:
        self.files_kwargs.append(dict(kw))
        extra = {k: kw.pop(k) for k in ('favourites_only', 'tag') if k in kw}
        out = super().files(**kw)
        if extra.get('favourites_only'):
            out = [r for r in out if r.get('favourite')]
        return out

    def facets(self) -> dict[str, Any]:
        return {**super().facets(), 'favourites': 1, 'tags': {'alpha': 2, 'beta': 1}}


def test_the_favourites_chip_and_the_tag_filter_reach_the_library() -> None:
    async def _run() -> None:
        lib = FilterLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, favourite=True, tags=['alpha'])
            tab = page.library_tab
            assert 'favourites_only' not in lib.files_kwargs[-1] and 'tag' not in lib.files_kwargs[-1]
            chip = next(e for e in tab._flags_box.descendants() if isinstance(e, ui.button) and e.text == 'Favourites (1)')
            click(chip)
            assert lib.files_kwargs[-1].get('favourites_only') is True
            assert [r['key'] for r in tab._table.rows] == [WIN_KEY]
            assert tab.favourites_only and 'Clear filters' in '\n'.join(texts_of(tab._flags_box))
            tab._tag_select.set_value('beta')
            assert lib.files_kwargs[-1].get('tag') == 'beta' and lib.files_kwargs[-1].get('favourites_only') is True
            tab._clear_filters()
            assert 'tag' not in lib.files_kwargs[-1] and 'favourites_only' not in lib.files_kwargs[-1]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def texts_of(box: Any) -> list[str]:
    out = []
    for e in box.descendants():
        if isinstance(e, (ui.label, ui.button)) and getattr(e, 'text', ''):
            out.append(e.text)
    return out


def test_the_fav_column_and_the_table_pickle_icon_are_in_the_rows_and_the_slots() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        pk = {'state': 'checked', 'verdict': 'danger', 'format': 'pickle', 'dangerous': ['os.system'], 'unknown': [],
              'expected': [], 'unresolved': 0, 'error': ''}
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, favourite=True, pickle=pk)
            table = page.library_tab._table
            row = next(r for r in table.rows if r['key'] == WIN_KEY)
            assert row['fav'] is True and row['fav_sort'] == 1
            assert row['pickle_tone'] == 'rz-err' and 'can run code' in row['pickle_tip']
            assert 'fav' in [c['name'] for c in table.columns]
            assert 'props.row.fav' in table.slots['body-cell-fav'].template
            assert 'props.row.pickle_tone' in table.slots['body-cell-flags_display'].template
            other = next(r for r in table.rows if r['key'] != WIN_KEY)
            assert other['fav'] is False and other['pickle_tone'] == ''
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())



def test_a_favourite_or_tag_change_does_not_replace_a_note_box_with_unsaved_text() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='old', tags=['one'], favourite=False)
            box = area(page)
            box.set_value('half a note')
            click(button(page, icon='star_border'))
            await asyncio.sleep(0.4)
            assert lib.file(WIN_KEY)['favourite'] is True
            assert area(page) is box and not box.is_deleted  # focus and text stay
            click(button(page, 'one'))
            await asyncio.sleep(0.4)
            assert area(page) is box
            click(button(page, 'Save note'))
            await asyncio.sleep(0.4)
            page.library_tab.refresh_detail(force=False)  # the poll draws what changed once the text is saved
            assert area(page) is not box and button(page, icon='star')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_typing_during_a_note_save_keeps_the_newer_draft() -> None:
    async def _run() -> None:
        lib = SlowLibrary()
        lib.delay = 0.1
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='', tags=[], favourite=False)
            tab = page.library_tab
            lib.during_save = lambda: tab._note_drafts.__setitem__(WIN_KEY, 'first words and more')
            area(page).set_value('first words')
            click(button(page, 'Save note'))
            await asyncio.sleep(0.5)
            assert tab._note_drafts.get(WIN_KEY) == 'first words and more'
            tab.refresh_detail()
            assert area(page).value == 'first words and more'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
