"""UI/UX audit of 30 December 2026: names, focus, wording, the Remove folder question and the toast colours."""

from __future__ import annotations

import asyncio
import importlib
import json
import re
import shutil
import subprocess
from typing import Any
from unittest.mock import MagicMock

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from rulz_model_library.ui import actions, common, duplicates_tab, keep_one_dialog, library_tab, runs_tab, settings_tab, theme
from rulz_model_library.ui.new import frame
from test_030_review_ui import fire
from test_030_wiring_ui import WiringLibrary, click, select
from test_060_ui import all_buttons, find_button, labels
from test_090_ui import COPY, Lib90, run_with, until
from test_0100_ui import LORA, DL, Lib100, row
from test_0200_keep_both_ui import KEEP, STOP, buttons, models, run_page, sections  # noqa: F401
from test_fileops_service import no_real_detection  # noqa: F401
from test_ui_actions import WIN_KEY, _page, texts
from test_ui_new_look import new_lib, open_page
from test_ui_pages import FakeLibrary


def run(body: Any, lib: Any = None, opener: Any = _page) -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await opener(user, lib if lib is not None else FakeLibrary())
            await body(h['page'])
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def kind(el: Any, cls: type) -> list[Any]:
    return [e for e in el.descendants() if isinstance(e, cls)]


def label_of(el: Any) -> str:
    return el.props.get('aria-label', '')


# ---------------------------------------------------------------- colours (S1, S13)

def _colour(value: str, dark: bool) -> str:
    """A colour of FIXES_CSS: a hex value, or a --rz-* variable as theme.CSS sets it for this theme."""
    if value.startswith('#'):
        return value
    name = value[len('var('):-1]
    blocks = re.findall(r'^(:root|body\.body--light) \{(.*?)^\}', theme.CSS, re.S | re.M)
    found = [v for sel, body in blocks if dark or sel == 'body.body--light'
             for v in re.findall(re.escape(name) + r': (#[0-9a-fA-F]{6})', body)]
    if not found:
        found = re.findall(re.escape(name) + r': (#[0-9a-fA-F]{6})', blocks[0][1])
    return found[0]


def _contrast(a: str, b: str) -> float:
    def lum(c: str) -> float:
        parts = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [p / 12.92 if p <= .03928 else ((p + .055) / 1.055) ** 2.4 for p in parts]
        return .2126 * lin[0] + .7152 * lin[1] + .0722 * lin[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + .05) / (lo + .05)


def _rule(selector: str) -> str:
    return re.search(re.escape(selector) + r'[^{}]*\{([^}]*)\}', theme.FIXES_CSS).group(1)


@pytest.mark.parametrize('dark', [True, False])
@pytest.mark.parametrize('selector', ['.q-notification.bg-positive', '.q-notification.bg-negative',
                                      '.q-badge.bg-negative'])
def test_toasts_and_the_problem_count_can_be_read(selector: str, dark: bool) -> None:
    body = _rule(selector)
    back = re.search(r'background: ([^ ;]+) !important', body).group(1)
    text = re.search(r'(?<![-\w])color: ([^ ;]+) !important', body).group(1)
    assert _contrast(_colour(text, dark), _colour(back, dark)) >= 4.5


def test_the_dark_red_button_gets_darker_and_the_new_sheet_is_used(monkeypatch) -> None:
    body = _rule('body:not(.body--light) .q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):hover')
    assert _contrast('#ffffff', re.search(r'#[0-9a-f]{6}', body).group(0)) >= 4.5
    added: list[str] = []
    monkeypatch.setattr(theme.ui, 'add_css', lambda css, shared=False: added.append(css))
    monkeypatch.setattr(theme.app, 'add_static_files', lambda *a, **k: None)
    monkeypatch.setattr(theme.app, 'colors', lambda **k: None)
    monkeypatch.setattr(theme, '_setup_done', False)
    theme.setup()
    assert theme.FIXES_CSS in added


def test_the_page_says_its_language(monkeypatch, no_real_detection) -> None:  # noqa: F811
    import nicegui

    # by name: user_simulation drops the app from sys.modules, so an attribute of the package can be an old module
    main, app_ui, app_theme = (importlib.import_module(f'rulz_model_library.{m}') for m in ('main', 'ui', 'ui.theme'))
    seen: dict[str, Any] = {}
    monkeypatch.setattr(nicegui.ui, 'run', lambda **k: seen.update(k))  # nothing is served or started
    monkeypatch.setattr(nicegui, 'app', MagicMock())  # no routes or handlers on the app other tests use
    monkeypatch.setattr(app_ui, 'register_pages', lambda library: None)
    monkeypatch.setattr(app_theme, 'setup', lambda: None)
    monkeypatch.setattr(main, '_port_free', lambda host, port: True)
    main.main(['--port', '19499', '--no-browser'])
    assert seen.get('language') == 'en-US'


# ---------------------------------------------------------------- the Downloads inbox (S4, R2)

def test_the_source_filter_and_the_inbox_boxes_are_named() -> None:
    lib = Lib100()
    lib.inbox_path = DL
    lib.rows = [row(LORA)]
    lib._records.append({**lib._records[0], 'key': 'win:dl', 'root_id': 'downloads-inbox'})

    async def body(page: Any) -> None:
        tab = page.library_tab
        tab.refresh()
        chips = [b.text for b in all_buttons(tab._source_box)]
        assert any(c.startswith('Downloads inbox (') for c in chips) and not any('downloads-inbox' in c for c in chips)
        page._switch_tab('inbox')
        await until(lambda: kind(page.inbox_tab._box, ui.checkbox))
        (box,) = kind(page.inbox_tab._box, ui.checkbox)
        assert label_of(box) == 'Move style_v2.safetensors'

    run(body, lib)


# ---------------------------------------------------------------- names (R1, R3, S9, S11, S12)

def test_keep_one_has_named_boxes_keeps_an_unticked_group_and_counts_one_file() -> None:
    async def body(page: Any) -> None:
        kd = page.actions.open_keep_one()
        await until(lambda: not kd.pending)
        (box,) = kind(kd.dialog, ui.checkbox)
        assert label_of(box) == 'Move the extra copies of style_v1.safetensors to Holding'
        assert label_of(kd.dialog) == 'Keep one copy of each'
        assert '1 file goes to Holding' in kd.total_label.text
        box.set_value(False)
        kd._on_rule('newest')  # another rule: the group that was left out stays out
        await until(lambda: not kd.pending)
        assert [b.value for b in kind(kd.dialog, ui.checkbox)] == [False]

    run(body, Lib90())


def test_the_runs_boxes_are_named_and_the_last_save_is_called_final() -> None:
    lib = Lib90()
    r = run_with(2)
    r['files'].append({**r['files'][0], 'key': 'win:final', 'name': 'job.safetensors', 'step': None})
    lib.runs = [r]

    async def body(page: Any) -> None:
        tab = page.runs_tab
        await tab.refresh_async(True)
        assert [label_of(b) for b in kind(tab._box, ui.checkbox)] == [f"Keep {f['name']}" for f in r['files']]
        said = '\n'.join(texts(tab._box))
        assert 'Final' in said and 'No number' not in said

    run(body, lib)
    assert runs_tab.number_label({'name': 'other.safetensors'}, 'job') == 'No number'


def test_dialogs_switches_and_bars_are_named() -> None:
    async def body(page: Any) -> None:
        page.library_tab.select_file(WIN_KEY)
        dialog = page.actions.open_rename(WIN_KEY)
        assert label_of(dialog.dialog) == 'Rename file'
        settings = page.settings_tab
        assert [label_of(s) for s in kind(settings._roots_box, ui.switch)] == \
            ['Scan ComfyUI models (WSL)', 'Scan LLM Suite models']
        removes = [b for b in all_buttons(settings._roots_box) if b.text == 'Remove']
        assert [label_of(b) for b in removes] == ['Remove, ComfyUI models (WSL)', 'Remove, LLM Suite models']
        said = labels(settings._roots_box).split('\n')
        assert 'ComfyUI' in said and 'LLM' in said and 'comfyui' not in said and 'llm' not in said

    run(body)


def test_the_space_bars_are_named_and_one_group_wastes() -> None:
    async def body(page: Any) -> None:
        space = page.space_tab
        with page.library_tab._detail_box as box:
            space._list_card('By folder', 'folder', [{'label': 'loras', 'bytes': 2048, 'files': 1}], 4096,
                             lambda e: e['label'])
            space._duplicates_card({'groups': 1, 'bytes': 2048})
        (bar,) = kind(box, ui.linear_progress)
        assert label_of(bar).startswith('loras: ')
        assert '1 duplicate group wastes' in labels(box)

    run(body)


# ---------------------------------------------------------------- the dialogs' words (S6, S16, S17)

def test_move_keeps_its_label_above_the_example_and_delete_speaks_of_one_file() -> None:
    async def body(page: Any) -> None:
        move = page.actions.open_move(WIN_KEY)
        folder = next(e for e in kind(move.dialog, ui.input) if e.props.get('placeholder') == 'loras/styles')
        assert 'stack-label' in folder.props
        move.dialog.close()
        delete = page.actions.open_delete(WIN_KEY)
        assert 'The file goes to the holding folder' in '\n'.join(texts(delete.dialog))

    run(body)


def test_the_detail_panel_shows_no_side_code() -> None:
    async def body(page: Any) -> None:
        page.library_tab.select_file(WIN_KEY)
        said = labels(page.library_tab._detail_box)
        assert 'Source: LLM Suite models · ' in said and '(win)' not in said

    run(body)


# ---------------------------------------------------------------- Remove a folder (S5)

def test_removing_a_folder_asks_first() -> None:
    lib = FakeLibrary()

    async def body(page: Any) -> None:
        settings = page.settings_tab
        client = page.library_tab._detail_box.client

        def dialog() -> Any:
            return [e for e in client.layout.descendants() if isinstance(e, ui.dialog) and e.value][-1]

        def remove() -> Any:
            return next(b for b in all_buttons(settings._roots_box) if label_of(b) == 'Remove, LLM Suite models')

        click(remove())
        await asyncio.sleep(0.1)
        assert [r.id for r in lib.roots()] == ['wsl-comfyui', 'win-llm']  # nothing yet
        said = '\n'.join(texts(dialog()))
        assert 'LLM Suite models' in said and 'hashed again' in said and label_of(dialog()) == 'Remove this folder?'
        click(find_button(dialog(), 'Keep folder'))
        await asyncio.sleep(0.1)
        assert len(lib.roots()) == 2
        click(remove())
        click(find_button(dialog(), 'Remove folder'))
        await until(lambda: [r.id for r in lib.roots()] == ['wsl-comfyui'])

    run(body, lib)


def test_a_folder_added_again_has_to_be_hashed_again(tmp_path, make_st, no_real_detection) -> None:
    """What the question says is true."""
    folder = tmp_path / 'models' / 'loras'
    folder.mkdir(parents=True)
    make_st(folder / 'a.safetensors')

    async def _run() -> None:
        lib = Library(Settings(roots=[Root('a', 'Models', 'win', str(folder), 'custom')], hash_auto=False),
                      data_dir=tmp_path / 'data')
        try:
            await until(lib._ready.is_set, 30)
            await until(lambda: not lib.action_status()['running'], 30)
            lib.rescan()
            await until(lambda: not lib.scan_status()['running'] and lib.files(), 30)
            lib.start_hashing()
            await until(lambda: not lib.hash_status()['running'] and lib.files()[0]['sha256'], 30)
            lib.remove_root('a')
            lib.add_root('win', str(folder), 'Models')
            lib.rescan()
            await until(lambda: not lib.scan_status()['running'] and lib.files(), 30)
            assert not lib.files()[0]['sha256']
        finally:
            lib.close()

    asyncio.run(_run())


# ---------------------------------------------------------------- where the focus goes (S3)

def test_the_star_and_the_tag_box_get_the_focus_back(monkeypatch) -> None:
    focused: list[Any] = []
    monkeypatch.setattr(library_tab, 'refocus_element', lambda *e: focused.append(e[0]))

    async def _run() -> None:
        async with user_simulation() as user:
            lib = WiringLibrary()
            h, page = await select(user, lib, notes_ok=True, sha256='a' * 64, tags=['old'])
            tab = page.library_tab

            def star() -> Any:
                return next(b for b in all_buttons(tab._detail_box) if 'favourites' in label_of(b))

            old = star()
            click(old)
            await until(lambda: focused)
            assert focused[-1] is star() and focused[-1] is not old
            box = next(e for e in kind(tab._detail_box, ui.input) if 'Add a tag' in e.props.get('placeholder', ''))
            box.set_value('portrait')
            fire(box, 'keydown.enter')
            await until(lambda: len(focused) == 2)
            assert 'Add a tag' in focused[-1].props['placeholder'] and not focused[-1].is_deleted
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_keep_on_purpose_moves_the_focus_on(tmp_path, models, monkeypatch, no_real_detection) -> None:  # noqa: F811
    focused: list[Any] = []
    monkeypatch.setattr(duplicates_tab, 'focus_element', lambda *e: focused.append(e))

    async def body(page: Any, tab: Any, lib: Library) -> None:
        click(buttons(tab._list_box, KEEP)[0])
        await until(lambda: focused)
        (next_keep,) = buttons(tab._list_box, KEEP)
        assert focused[-1][0] is next_keep  # the group that took its place
        click(buttons(sections(tab)[0], STOP)[0])
        await until(lambda: len(focused) == 2)
        assert focused[-1][0] is buttons(tab._list_box, KEEP)[0]  # the group that came back

    run_page(tmp_path, 'old', body)


def test_removing_a_folder_moves_the_focus_to_the_next_remove(monkeypatch) -> None:
    focused: list[Any] = []
    monkeypatch.setattr(settings_tab, 'focus_element', lambda *e: focused.append(e))

    async def body(page: Any) -> None:
        settings = page.settings_tab
        await settings._remove_root('wsl-comfyui')
        assert label_of(focused[-1][0]) == 'Remove, LLM Suite models' and not focused[-1][0].is_deleted
        await settings._remove_root('win-llm')
        assert focused[-1][-1] is settings._path_input

    run(body)


def test_after_a_file_action_focus_that_fell_to_the_page_is_picked_up(monkeypatch) -> None:
    seen: list[int] = []
    monkeypatch.setattr(actions, 'keep_focus', lambda: seen.append(1))

    async def body(page: Any) -> None:
        page.actions._started()
        assert seen

    run(body)


# ---------------------------------------------------------------- Help in the new look (S2)

def test_help_takes_the_focus_and_escape_works_on_a_button(monkeypatch) -> None:
    focused: list[Any] = []
    monkeypatch.setattr(frame, 'focus_element', lambda *e: focused.append(e[0]))

    async def body(page: Any) -> None:
        help_frame = page.frame
        keyboard = [e for e in page.library_tab._detail_box.client.elements.values() if isinstance(e, ui.keyboard)]
        assert any('button' not in e.props['ignore'] and 'input' in e.props['ignore'] for e in keyboard)
        help_frame.toggle_help()
        assert help_frame._help.visible and label_of(focused[-1]) == 'Close help'
        help_frame.close_help()
        assert not help_frame._help.visible

    run(body, new_lib(), open_page)


# A page small enough for node: `focus` calls are counted, and time passes with tick().
_PAGE = """
const timers=new Map();let id=0,now=0;
const add=(f,ms,every)=>{timers.set(++id,{f,at:now+ms,ms,every});return id};
global.setTimeout=(f,ms)=>add(f,ms,false);global.setInterval=(f,ms)=>add(f,ms,true);
global.clearInterval=global.clearTimeout=i=>{timers.delete(i)};
const tick=ms=>{const end=now+ms;for(;;){const due=[...timers].filter(([,t])=>t.at<=end).sort((a,b)=>a[1].at-b[1].at)[0];
if(!due)break;const [i,t]=due;now=t.at;if(t.every)t.at+=t.ms;else timers.delete(i);t.f()}now=end};
const listeners=new Set();
const el=(tag)=>({tag,matches:s=>s.split(',').includes(tag),querySelector:()=>null,closest:()=>null,
getClientRects:()=>[1],focus(){document.activeElement=this}});
const body=el('body'),byId={};
global.window=global;global.document={body,activeElement:body,getElementById:i=>byId[i]||null,querySelector:()=>null,
querySelectorAll:()=>[],addEventListener:(n,f)=>listeners.add(f),removeEventListener:(n,f)=>listeners.delete(f)};
"""

needs_node = pytest.mark.skipif(not shutil.which('node'), reason='needs node to run the JavaScript')


def in_page(code: str) -> Any:
    done = subprocess.run([shutil.which('node'), '-e', f'{_PAGE}{code}'], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@needs_node
def test_the_focus_watch_leaves_nothing_behind() -> None:
    watch = common._KEEP_FOCUS_JS
    assert in_page(f'{watch};{watch};{watch};const during=[listeners.size,timers.size];tick(11000);'
                   'console.log(JSON.stringify([during,listeners.size,timers.size]))') == [[1, 1], 0, 0]
    # a click ends it at once
    assert in_page(f'{watch};[...listeners][0]({{target:body}});'
                   'console.log(JSON.stringify([listeners.size,timers.size]))') == [0, 0]


@needs_node
def test_a_redrawn_control_does_not_take_the_focus_from_where_the_user_went() -> None:
    back = common._REFOCUS_JS % 'star'
    # the old star goes, the new one gets the focus
    assert in_page("const old=el('button');document.activeElement=old;" + back + ";tick(100);"
                   "byId.star=el('button');document.activeElement=body;tick(100);"
                   'console.log(JSON.stringify(document.activeElement===byId.star))') is True
    # the user is in the note box by then
    assert in_page("byId.star=el('button');const note=el('textarea');document.activeElement=note;" + back + ";tick(3000);"
                   'console.log(JSON.stringify([document.activeElement===note,timers.size]))') == [True, 0]
