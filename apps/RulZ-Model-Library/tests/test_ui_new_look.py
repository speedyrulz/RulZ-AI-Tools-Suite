"""The new look (0.12.0 preview): the switch, the rail and its places, the running card, the meters, page size, and
that the old look is unchanged."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import sys
from types import SimpleNamespace
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import config
from rulz_model_library.service import Library
from rulz_model_library.ui import ModelLibraryPage, app_page, theme
from rulz_model_library.ui.new import style
from test_ui_pages import FakeLibrary

WIN_KEY = r'win:C:\LLM\style_v1_copy.safetensors'
OLD_CSS_SHA256 = 'efd9f5f798a4163c9c0d07638608e5bef5c2cf8d69ad399d142d1e5459becc0d'  # theme.CSS of 0.11.1: the old look's stylesheet


def run(coro: Any) -> None:
    asyncio.run(coro)


async def open_page(user: Any, lib: FakeLibrary, carry: dict[str, Any] | None = None) -> dict[str, Any]:
    theme.setup()
    holder: dict[str, Any] = {}

    @ui.page('/')
    def _p() -> None:
        page = ModelLibraryPage(lib)
        holder['page'] = page
        holder['client'] = ui.context.client
        page.build(carry=carry)

    await user.open('/')
    holder['client'].__enter__()
    return holder


def new_lib(**settings: Any) -> FakeLibrary:
    lib = FakeLibrary()
    lib._settings = dataclasses.replace(lib._settings, ui='new', **settings)
    return lib


# ---------------------------------------------------------------- settings and stylesheet


def test_the_look_is_kept_in_settings_json_only_when_it_is_new() -> None:
    s = config.Settings()
    assert s.ui == 'old' and 'ui' not in config.settings_to_dict(s)
    d = config.settings_to_dict(dataclasses.replace(s, ui='new'))
    assert d['ui'] == 'new'
    back, bad = config._check_settings(d)
    assert back.ui == 'new' and bad == []
    wrong, bad = config._check_settings({'ui': 'fancy'})
    assert wrong.ui == 'old' and bad == ['ui']


def test_the_new_look_takes_its_colours_from_the_guides_tokens() -> None:
    data = json.loads(style.TOKENS.read_text(encoding='utf-8'))
    colors = {t['name']: t['value'] for t in data['color']['tokens']}
    for theme_name in ('dark', 'light'):
        v = style.variables(theme_name)
        assert v['bg'] == colors['comfortable-bg'][theme_name]
        assert v['surface'] == colors['comfortable-panel'][theme_name]
        assert v['border-strong'] == colors['comfortable-border-strong'][theme_name]
        assert v['muted'] == colors['comfortable-muted'][theme_name]
        assert v['meter'] == colors['chart-1'][theme_name]
    assert style.variables('light')['red-hover'] == colors['accent-hover']['light']
    assert '86%' in style.variables('dark')['red-hover']


def test_every_rule_of_the_new_look_is_scoped_to_it() -> None:
    """The new look's stylesheet can never change the old look: each selector names body.rz-new."""
    css = style.css()
    depth = 0
    selectors: list[str] = []
    buf = ''
    for ch in css:
        if ch == '{':
            if not buf.strip().startswith('@'):
                selectors.append(buf.strip())
            depth += 1
            buf = ''
        elif ch == '}':
            depth -= 1
            buf = ''
        elif ch == ';' and depth:
            buf = ''
        else:
            buf += ch
    rules = [s for s in selectors if s and not s.startswith('/*')]
    assert rules
    for sel in rules:
        sel = sel.split('*/')[-1].strip()
        for part in sel.split(','):
            assert 'rz-new' in part, part


def test_the_old_looks_stylesheet_is_the_one_of_0_11_1() -> None:
    # One change since, the owner's (30 December 2026): the table head is in sentence case. All else is as it was.
    head = 'font-weight: 600; font-size: 11px; color: var(--rz-muted);'
    assert theme.CSS.count(head) == 1
    css = theme.CSS.replace(head, 'font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; '
                                  'color: var(--rz-muted);')
    digest = hashlib.sha256(css.encode('utf-8')).hexdigest()
    assert digest == OLD_CSS_SHA256


def test_page_size_script_keeps_the_size_per_browser_between_75_and_110() -> None:
    js = style.head_html()
    assert "'rulz-model-library.zoom'" in js
    assert 'MIN = 75, MAX = 110, STEP = 5, DEF = 90' in js
    assert 'localStorage.removeItem(KEY)' in js  # 90% is not stored


# ---------------------------------------------------------------- the old look


def test_the_old_look_is_the_default_and_has_try_the_new_ui() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await open_page(user, lib)
            page = h['page']
            assert page.frame is None and not page.new_look
            assert isinstance(page.tabs, ui.tabs)
            await user.should_see('Try the new UI')
            await user.should_not_see('Back to the old UI')

    run(_run())


def test_try_the_new_ui_saves_the_choice_and_redraws_keeping_the_place(monkeypatch: Any) -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        went: list[str] = []
        monkeypatch.setattr(ui.navigate, 'to', lambda url, *a, **k: went.append(url))
        async with user_simulation() as user:
            h = await open_page(user, lib)
            page = h['page']
            page._switch_tab('space')
            page.library_tab.kind = 'lora'
            page.library_tab.selected_key = WIN_KEY
            page._search_applied = 'style'
            await page._switch_look(True)
            assert lib.settings().ui == 'new'
            assert went and went[0].startswith('/?carry=')
            carried = app_page.CARRY[went[0].split('=', 1)[1]]
            assert carried['look'] == 'new' and carried['place'] == 'space'
            assert carried['library']['kind'] == 'lora' and carried['selected'] == WIN_KEY
            assert carried['search'] == 'style'

    run(_run())


# ---------------------------------------------------------------- the new look


def test_the_new_look_has_the_rail_with_five_places_or_fewer() -> None:
    async def _run() -> None:
        lib = new_lib()
        async with user_simulation() as user:
            h = await open_page(user, lib)
            page = h['page']
            assert page.new_look and page.frame is not None
            places = page.frame._places
            assert list(places) == ['library', 'cleanup', 'space', 'holding']  # no inbox in this Library
            assert len(places) <= 5
            assert 'rz-current' in places['library']._classes
            await user.should_see('Clean up')
            await user.should_not_see('Try the new UI')
            assert page._dup_badge is None  # duplicates are counted on Clean up's view tabs

    run(_run())


def test_clean_up_opens_on_the_last_view_and_counts_on_the_view_tabs() -> None:
    async def _run() -> None:
        lib = new_lib()
        async with user_simulation() as user:
            h = await open_page(user, lib)
            page, fr = h['page'], h['page'].frame
            fr.go('cleanup')
            assert page.tabs.value == 'duplicates'
            assert 'rz-current' in fr._places['cleanup']._classes
            assert 'rz-current' not in fr._places['library']._classes
            page._switch_tab('problems')
            fr.go('library')
            fr.go('cleanup')
            assert page.tabs.value == 'problems'
            dup = len(lib.duplicates())
            counts = {view: label.text for view, _b, label in fr._view_tabs}
            assert counts['duplicates'] == str(dup)
            assert page._prob_badge.text == str(len(lib.problems()))

    run(_run())


def test_settings_opens_from_the_foot_and_has_page_size_and_back_to_the_old_ui(monkeypatch: Any) -> None:
    async def _run() -> None:
        lib = new_lib()
        went: list[str] = []
        monkeypatch.setattr(ui.navigate, 'to', lambda url, *a, **k: went.append(url))
        async with user_simulation() as user:
            h = await open_page(user, lib)
            page, fr = h['page'], h['page'].frame
            page._switch_tab('settings')
            assert all('rz-current' in b._classes for b in fr._settings_buttons)
            await user.should_see('Page size')
            await user.should_see('Back to the old UI')
            fr._set_zoom(113)
            assert fr._zoom_label.text == '110%'
            fr._set_zoom(60)
            assert fr._zoom_label.text == '75%'
            await page._switch_look(False)
            assert lib.settings().ui == 'old'
            assert app_page.CARRY[went[-1].split('=', 1)[1]]['place'] == 'settings'

    run(_run())


def test_a_carried_state_is_put_back_after_the_redraw() -> None:
    async def _run() -> None:
        lib = new_lib()
        carry = {'look': 'new', 'place': 'holding', 'search': 'style',
                 'library': {'kind': 'lora', 'linked_only': True}, 'selected': WIN_KEY}
        async with user_simulation() as user:
            h = await open_page(user, lib, carry=carry)
            page = h['page']
            assert page.tabs.value == 'holding'
            assert page._search_input.value == 'style' and page.library_tab.search == 'style'
            assert page.library_tab.kind == 'lora' and page.library_tab.linked_only is True
            assert page.library_tab.selected_key == WIN_KEY

    run(_run())


def test_a_carried_look_wins_over_settings_json_for_that_tab() -> None:
    async def _run() -> None:
        lib = FakeLibrary()  # settings say old: saving failed, this tab still shows the new look
        async with user_simulation() as user:
            h = await open_page(user, lib, carry={'look': 'new', 'place': 'library'})
            assert h['page'].new_look

    run(_run())


def test_another_browser_tab_follows_a_switch(monkeypatch: Any) -> None:
    async def _run() -> None:
        lib = new_lib()
        went: list[str] = []
        monkeypatch.setattr(ui.navigate, 'to', lambda url, *a, **k: went.append(url))
        async with user_simulation() as user:
            h = await open_page(user, lib)
            page = h['page']
            page.poll_status()
            assert went == []
            lib._settings = dataclasses.replace(lib._settings, ui='old')  # switched in another tab
            page.poll_status()
            assert len(went) == 1
            assert app_page.CARRY[went[0].split('=', 1)[1]]['look'] == 'old'
            page.poll_status()
            assert len(went) == 1  # once

    run(_run())


def test_the_running_card_shows_hashing_with_pause_and_resume() -> None:
    async def _run() -> None:
        lib = new_lib()
        async with user_simulation() as user:
            h = await open_page(user, lib)
            page = h['page']
            assert not page._progress_card.visible
            lib.start_hashing()
            page.poll_status()
            assert page._progress_card.visible
            assert page._progress_label.text.startswith('Hashing')
            assert page._run_pause_btn.visible and page._run_pause_btn.text == 'Pause'
            assert page._hash_btn.text == 'Pause'
            lib.pause_hashing()
            page.poll_status()
            assert page._run_pause_btn.text == 'Resume'
            assert 'icon' not in page._hash_btn.props  # Material icons stay out of the new look's header
            lib._act = {'running': True, 'op': 'move', 'name': 'x.safetensors', 'done': 1, 'total': 4}
            page.poll_status()
            assert page._cancel_btn.visible and not page._run_pause_btn.visible

    run(_run())


def test_the_detail_panel_opens_as_a_sheet_and_closes() -> None:
    async def _run() -> None:
        lib = new_lib()
        async with user_simulation() as user:
            h = await open_page(user, lib)
            tab = h['page'].library_tab
            assert 'rz-detail' in tab._detail_box._classes
            tab.select_file(WIN_KEY)
            assert 'rz-open' in tab._detail_box._classes
            tab._close_detail()
            assert tab.selected_key is None and 'rz-open' not in tab._detail_box._classes

    run(_run())


def test_the_library_header_holds_the_totals_and_the_more_menu() -> None:
    async def _run() -> None:
        lib = new_lib()
        async with user_simulation() as user:
            h = await open_page(user, lib)
            page = h['page']
            assert page.library_tab._export_btn is None  # in the More menu instead
            assert page._more_btn is not None
            assert 'files' in page.library_tab._totals_label.text

    run(_run())


def test_the_disk_meters_show_free_space_in_words() -> None:
    async def _run() -> None:
        lib = new_lib()
        lib.disk_space = lambda: [{'label': 'C:', 'free': 210 * 2**30, 'total': 1000 * 2**30},
                                  {'label': 'F:', 'free': 5 * 2**30, 'total': 1000 * 2**30}]
        async with user_simulation() as user:
            h = await open_page(user, lib)
            fr = h['page'].frame
            await fr.refresh_meters()
            labels = [e.text for e in fr._meters.descendants() if isinstance(e, ui.label)]
            assert 'C:' in labels and 'F:' in labels
            assert any(t.endswith('free') for t in labels)
            low = [e for e in fr._meters.descendants() if 'rz-low' in e._classes]
            assert len(low) == 1  # F: has under 10% free

    run(_run())


def test_the_inbox_place_shows_only_while_the_inbox_is_on() -> None:
    async def _run() -> None:
        lib = new_lib()
        lib.inbox_status = lambda: {'on': False}
        lib.inbox_list = lambda: []
        lib.inbox_waiting = lambda: []
        async with user_simulation() as user:
            h = await open_page(user, lib)
            fr = h['page'].frame
            assert 'inbox' in fr._places and not fr._places['inbox'].visible
            lib._settings.inbox_path = r'C:\Downloads'
            fr.tick()
            assert fr._places['inbox'].visible

    run(_run())


def test_disk_space_lists_each_drive_of_the_turned_on_folders_once(tmp_path: Any) -> None:
    win = sys.platform.startswith('win')
    side = 'win' if win else 'wsl'
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    roots = [config.Root(id='r1', label='A', side=side, path=str(a), kind='custom'),
             config.Root(id='r2', label='B', side=side, path=str(b), kind='custom'),
             config.Root(id='r3', label='Off', side=side, path=str(a), kind='custom', enabled=False)]
    fake = SimpleNamespace(_settings=config.Settings(roots=roots), _local_path=lambda s, p: p)
    disks = Library.disk_space(fake)
    assert len(disks) == 1
    expect = os.path.splitdrive(str(a))[0].upper() if win else 'WSL'
    assert disks[0]['label'] == expect and disks[0]['total'] > 0 and 0 <= disks[0]['free'] <= disks[0]['total']


def test_help_opens_and_closes() -> None:
    async def _run() -> None:
        lib = new_lib()
        async with user_simulation() as user:
            h = await open_page(user, lib)
            fr = h['page'].frame
            assert not fr._help.visible
            fr.toggle_help()
            assert fr._help.visible
            fr._on_key(SimpleNamespace(action=SimpleNamespace(keydown=True), key=SimpleNamespace(escape=True)))
            assert not fr._help.visible

    run(_run())
