"""0.20.0 in the page, both looks, with the real Library: "Keep these on purpose" and "Stop keeping" on the Duplicates
tab, the kept section, the counts, the Space tab, the detail panel, the Keep one copy dialog and a keep-both.json that
cannot be read."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from rulz_model_library.ui import app_page, duplicates_tab, keep_one_dialog
from test_030_f10_ui import Toasts
from test_030_wiring_ui import click
from test_060_ui import all_buttons, find_button, labels
from test_090_ui import until
from test_fileops_service import no_real_detection  # noqa: F401
from test_ui_actions import _page
from test_ui_new_look import open_page

BOTH_LOOKS = ('old', 'new')
KEEP, STOP = 'Keep these on purpose', 'Stop keeping'


@pytest.fixture
def models(tmp_path, make_st):
    """Two groups of two copies each; the bigger one is 'x'."""
    loras = tmp_path / 'models' / 'loras'
    loras.mkdir(parents=True)
    for name, rank, size in (('x', 1, 400), ('y', 2, 100)):
        path = make_st(loras / f'{name}.safetensors', tensors={'w%d' % rank: ('F32', [size])})
        (loras / f'{name}-copy.safetensors').write_bytes(path.read_bytes())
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


def run_page(tmp_path: Any, look: str, body: Any, before: Any = None) -> None:
    async def _run() -> None:
        lib = await _library(tmp_path, look)
        if before is not None:
            before(lib)
            lib.close()
            lib = await _library(tmp_path, look)
        try:
            async with user_simulation() as user:
                h = await (open_page if look == 'new' else _page)(user, lib)
                page = h['page']
                page._switch_tab('duplicates')
                await until(lambda: page.duplicates_tab._drawn_sig is not None)
                await body(page, page.duplicates_tab, lib)
                h['client'].__exit__(None, None, None)
        finally:
            lib.close()

    asyncio.run(_run())


def buttons(el: Any, text: str) -> list:
    return [b for b in all_buttons(el) if b.text == text]


def sections(tab: Any) -> list:
    return [e for e in tab._list_box.descendants() if isinstance(e, ui.expansion)]


def names(el: Any) -> set:
    return {os.path.basename(line) for line in labels(el).split('\n') if line.endswith('.safetensors')}


def badge(page: Any) -> Any:
    if page.new_look:
        return page.frame._counts['duplicates']
    return int(page._dup_badge.text or 0)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_keep_and_stop_keeping(tmp_path, models, look, monkeypatch, no_real_detection) -> None:
    async def body(page: Any, tab: Any, lib: Library) -> None:
        toasts = Toasts(monkeypatch, duplicates_tab)
        assert len(buttons(tab._list_box, KEEP)) == 2 and not sections(tab) and badge(page) == 2
        assert 'Keep these on purpose takes a group out' in labels(tab._list_box.parent_slot.parent)

        click(buttons(tab._list_box, KEEP)[0])  # the bigger group comes first
        await until(lambda: sections(tab))
        assert toasts.ok == ['Kept on purpose: these copies no longer count as duplicates.']
        (section,) = sections(tab)
        assert section.text == 'Kept on purpose (1)' and not section.value
        assert names(section) == {'x.safetensors', 'x-copy.safetensors'}
        assert len(buttons(section, STOP)) == 1 and len(buttons(section, 'Delete this copy')) == 2
        assert len(buttons(tab._list_box, KEEP)) == 1 and 'Kept' in labels(section)
        assert tab._summary.text.startswith('1 duplicate group · ')
        page.poll_status()
        assert badge(page) == 1

        section.value = True
        page.poll_status()
        tab.refresh()
        assert sections(tab) == [section]  # nothing changed: not drawn again

        click(buttons(tab._list_box, KEEP)[0])
        await until(lambda: sections(tab) and sections(tab)[0].text == 'Kept on purpose (2)')
        assert sections(tab)[0].value  # drawn again, and still open
        said = labels(tab._list_box)
        assert 'No duplicate files found' not in said and 'No extra copies to sort out.' in said
        assert tab._summary.text == 'No duplicate groups to sort out' and not buttons(tab._list_box, KEEP)
        page.poll_status()
        assert badge(page) == 0 and lib.totals()['duplicate_bytes'] == 0

        click(buttons(sections(tab)[0], STOP)[0])
        await until(lambda: buttons(tab._list_box, KEEP))
        assert toasts.ok[-1] == 'No longer kept: these copies count as duplicates again.'
        assert sections(tab)[0].text == 'Kept on purpose (1)' and sections(tab)[0].value and not toasts.err
        page.poll_status()
        assert badge(page) == 1

    run_page(tmp_path, look, body)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_a_stale_card_is_refused_and_drawn_again(tmp_path, models, look, monkeypatch, no_real_detection) -> None:
    async def body(page: Any, tab: Any, lib: Library) -> None:
        toasts = Toasts(monkeypatch, duplicates_tab)
        stale = buttons(tab._list_box, KEEP)[0]
        (models / 'third.safetensors').write_bytes((models / 'loras' / 'x.safetensors').read_bytes())
        lib.rescan()
        await until(lambda: not lib.scan_status()['running'], 30)
        lib.start_hashing()
        await until(lambda: not lib.hash_status()['running'] and all(r['notes_ok'] for r in lib.files()), 30)
        assert 'third.safetensors' not in names(tab._list_box)  # the card is still the old one
        tab.set_busy(True)
        assert not stale.enabled  # like the delete buttons
        tab.set_busy(False)  # the page saw the scan start, and not yet its end
        click(stale)
        await until(lambda: toasts.err)
        assert toasts.err == ['The copies of this file changed since the list was drawn. Look at it again.']
        await until(lambda: 'third.safetensors' in names(tab._list_box))
        assert not sections(tab) and not (tmp_path / 'data' / 'keep-both.json').exists()
        assert all(b.enabled for b in buttons(tab._list_box, KEEP))

    run_page(tmp_path, look, body)


def keep_biggest(lib: Library) -> None:
    group = lib.duplicates()[0]
    lib.keep_copies(group['sha256'], [f['key'] for f in group['files']])


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_the_space_tab_the_detail_panel_and_keep_one(tmp_path, models, look, no_real_detection) -> None:
    async def body(page: Any, tab: Any, lib: Library) -> None:
        page._switch_tab('space')
        await until(lambda: page.space_tab.data is not None)
        said = labels(page.space_tab._box)
        assert '1 duplicate group wastes' in said
        assert '1 group you keep on purpose is not counted here. The files are still in the total.' in said

        page._switch_tab('library')
        kept = next(r for r in lib.files() if r['name'] == 'x.safetensors')
        other = next(r for r in lib.files() if r['name'] == 'y.safetensors')
        page.library_tab.select_file(kept['key'])
        detail = page.library_tab._detail_box
        assert 'Extra copies kept on purpose' in labels(detail) and 'Duplicate' not in labels(detail).split('\n')
        page.library_tab.select_file(other['key'])
        assert 'Extra copies kept on purpose' not in labels(detail) and 'Duplicate' in labels(detail).split('\n')

        dialog = keep_one_dialog.KeepOneDialog(lib, lambda keys, keep: None).build()
        await until(lambda: not dialog.pending)
        said = labels(dialog.body)
        assert 'You chose to keep these copies.' in said and 'Left alone: x-copy.safetensors' in said
        assert list(dialog.ticked) == [other['sha256']]
        dialog.dialog.close()

        second = lib.duplicates()[1]
        lib.keep_copies(second['sha256'], [f['key'] for f in second['files']])
        page._switch_tab('space')
        await until(lambda: 'No extra copies to sort out.' in labels(page.space_tab._box))
        said = labels(page.space_tab._box)
        assert 'No duplicate files found' not in said
        assert '2 groups you keep on purpose are not counted here.' in said

    run_page(tmp_path, look, body, before=keep_biggest)


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_a_damaged_file_turns_the_buttons_off_and_offers_the_backup(tmp_path, models, look, monkeypatch,
                                                                    no_real_detection) -> None:
    def damage(lib: Library) -> None:
        keep_biggest(lib)
        second = lib.duplicates()[1]
        lib.keep_copies(second['sha256'], [f['key'] for f in second['files']])  # the backup holds the first
        (tmp_path / 'data' / 'keep-both.json').write_text('garbage', encoding='utf-8')

    async def body(page: Any, tab: Any, lib: Library) -> None:
        toasts = Toasts(monkeypatch, app_page)
        assert not sections(tab) and badge(page) == 2
        off = buttons(tab._list_box, KEEP)
        assert len(off) == 2 and not any(b.enabled for b in off)
        said = labels(tab._list_box)
        assert 'Nothing counts as kept on purpose, and the buttons for it are off.' in said
        assert 'is damaged (it is not valid JSON)' in said
        box = page._notice_box
        assert 'The groups you keep on purpose could not be read' in labels(box)
        click(find_button(box, 'Use the backup'))
        await until(lambda: toasts.ok)
        assert toasts.ok == ['The backup of the groups you keep on purpose is in use again.']
        assert sections(tab)[0].text == 'Kept on purpose (1)' and buttons(tab._list_box, KEEP)[0].enabled
        assert 'keep on purpose could not be read' not in labels(box)
        page.poll_status()
        assert badge(page) == 1

    run_page(tmp_path, look, body, before=damage)
