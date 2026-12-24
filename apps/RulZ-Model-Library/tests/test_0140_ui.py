"""0.14.0 in the page: the Missing view and the Inbox's "Needed by" lines. NiceGUI user simulation, fake Library."""
from __future__ import annotations

import asyncio
import threading
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import missing_tab
from test_030_wiring_ui import click
from test_060_ui import find_button
from test_090_ui import until
from test_0100_ui import DL, LORA, Lib100, box_text, boxes, field, row
from test_ui_actions import WIN_KEY, _page, held_entry, texts
from test_ui_new_look import open_page
from test_ui_pages import FakeLibrary

HOSTILE = '<img src=x onerror=alert(1)>.safetensors'
LINKS = [{'label': 'Search on Civitai', 'url': 'https://civitai.com/search/models?query=x'},
         {'label': 'Search on Hugging Face', 'url': 'https://huggingface.co/models?search=x'}]
BOTH_LOOKS = ('old', 'new')


def wf(title: str, label: str = 'Workflows') -> dict[str, Any]:
    return {'workflow': title, 'side': 'win', 'path': rf'C:\wf\{title}.json', 'folder_id': label, 'folder_label': label}


def item(name: str, reason: str, **over: Any) -> dict[str, Any]:
    base = {'name': name, 'directory': 'loras', 'reason': reason, 'workflows': [wf('portrait')], 'files': [],
            'entry': None, 'links': []}
    base.update(over)
    return base


def lib_file(key: str = WIN_KEY, side: str = 'win') -> dict[str, Any]:
    return {'key': key, 'name': key.rsplit('\\', 1)[-1], 'side': side, 'path': key[4:], 'root_label': 'LLM Suite'}


def answer(items: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    base = {'items': items, 'workflow_folders': 1, 'workflows_read': 4, 'notes': []}
    base.update(over)
    return base


def every_reason() -> list[dict[str, Any]]:
    return [
        item('a.safetensors', 'other_side', files=[lib_file()]),
        item('b.safetensors', 'holding', entry=held_entry(1)),
        item('c.safetensors', 'inbox', files=[lib_file(r'win:C:\Downloads\c.safetensors')]),
        item('d.safetensors', 'elsewhere', files=[lib_file()]),
        item('e.safetensors', 'holding_elsewhere', entry=held_entry(2)),
        item(HOSTILE, 'not_found', directory='', links=LINKS, workflows=[wf('<b>bold</b>')]),
    ]


class Lib140(Lib100):
    def __init__(self, data: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.data = data if data is not None else answer(every_reason())
        self.version = 1
        self.reads = 0
        self.gate: threading.Event | None = None  # set: missing_models waits for it
        self.running = 0
        self.most_running = 0
        self.fail = ''

    def missing_version(self) -> int:
        return self.version

    def missing_models(self) -> dict[str, Any]:
        self.reads += 1
        data = self.data
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            if self.gate is not None:
                self.gate.wait(5)
            if self.fail:
                raise OSError(self.fail)
            return data
        finally:
            self.running -= 1


async def open_missing(user: Any, lib: Lib140, look: str = 'old') -> tuple[dict[str, Any], Any]:
    lib._settings.ui = look
    h = await (open_page if look == 'new' else _page)(user, lib)
    page = h['page']
    tab = page.missing_tab
    assert tab is not None and lib.reads == 0  # nothing is read until the view is opened
    page._switch_tab('missing')
    await until(lambda: lib.reads > 0 and not tab._reading)
    return h, tab


def cards(tab: Any) -> list[Any]:
    return [e for e in tab._box.descendants() if isinstance(e, ui.card) and 'missing-item' in e._classes]


def card(tab: Any, name: str) -> Any:
    return next(c for c in cards(tab) if name in texts(c))


def buttons(el: Any) -> list[str]:
    return [e.text for e in el.descendants() if isinstance(e, ui.button)]


def done(h: dict[str, Any]) -> None:
    h['client'].__exit__(None, None, None)


# ---------------------------------------------------------------- the view

def test_each_reason_shows_its_words_and_its_action_in_both_looks() -> None:
    async def _run(look: str) -> None:
        lib = Lib140()
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib, look)
            expect = {'a.safetensors': ('Only on Windows', ['Show in Library']),
                      'b.safetensors': ('In Holding', ['Restore']),
                      'c.safetensors': ('In your Downloads inbox', ['Open the Inbox']),
                      'd.safetensors': ('In another folder', ['Show in Library']),
                      'e.safetensors': ('In Holding, from another folder', ['Restore']),
                      HOSTILE: ('Not found', [])}
            assert len(cards(tab)) == len(expect)
            for name, (word, btns) in expect.items():
                c = card(tab, name)
                assert word in texts(c) and buttons(c) == btns, name
                assert 'Needed by' in texts(c)
            assert 'Was at: C:\\LLM\\old_1.safetensors' in texts(card(tab, 'b.safetensors'))
            assert r'Windows: C:\LLM\style_v1_copy.safetensors' in texts(card(tab, 'a.safetensors'))
            assert 'loras' in texts(card(tab, 'a.safetensors'))
            links = [e for e in card(tab, HOSTILE).descendants() if isinstance(e, ui.link)]
            assert [(e.text, e.props['href'], e.props['target']) for e in links] == \
                [(x['label'], x['url'], '_blank') for x in LINKS]
            # text from workflows is only ever plain label text
            assert HOSTILE in texts(card(tab, HOSTILE)) and '<b>bold</b>' in texts(card(tab, HOSTILE))
            assert not [e for e in tab._box.descendants() if isinstance(e, (ui.html, ui.markdown))]
            everything = ' '.join(texts(tab._box)).lower()
            assert 'deleted' not in everything and 'gone' not in everything
            assert '6 models ComfyUI may not find' in texts(tab._box)
            await user.should_see(missing_tab.INTRO)
            await user.should_see(missing_tab.FOOTNOTE)
            done(h)

    for look in BOTH_LOOKS:
        asyncio.run(_run(look))


def test_a_wsl_only_file_says_only_in_wsl() -> None:
    assert missing_tab._status(item('a', 'other_side', files=[lib_file(side='wsl')]))[0] == 'Only in WSL'


def test_the_actions_go_to_the_library_the_inbox_and_the_restore_dialog() -> None:
    async def _run() -> None:
        lib = Lib140()
        lib.inbox_path = DL
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            page = h['page']
            opened: list[Any] = []
            page.actions.open_restore = lambda e: opened.append(e)  # type: ignore[method-assign]
            for name in ('b.safetensors', 'e.safetensors'):
                click(find_button(card(tab, name), 'Restore'))
            await until(lambda: len(opened) == 2)
            assert [e['id'] for e in opened] == [held_entry(1)['id'], held_entry(2)['id']]
            click(find_button(card(tab, 'c.safetensors'), 'Open the Inbox'))
            await until(lambda: page.tabs.value == 'inbox')
            page._switch_tab('missing')
            click(find_button(card(tab, 'a.safetensors'), 'Show in Library'))
            await until(lambda: page.tabs.value == 'library')
            assert page.library_tab.selected_key == WIN_KEY
            done(h)

    asyncio.run(_run())


def test_restore_is_off_while_the_page_is_busy_and_for_an_entry_the_library_refuses() -> None:
    async def _run() -> None:
        lib = Lib140(answer([item('b', 'holding', entry=held_entry(1)),
                             item('x', 'holding', entry=held_entry(2, state='damaged', problem='No journal.'))]))
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            page = h['page']
            good, bad = find_button(card(tab, 'b'), 'Restore'), find_button(card(tab, 'x'), 'Restore')
            assert good.enabled and not bad.enabled
            lib._act.update(running=True, op='delete', name='x')
            page.poll_status()
            assert not good.enabled
            lib._act.update(running=False)
            page.poll_status()
            assert good.enabled and not bad.enabled
            tab.set_busy(True)
            tab.data, tab._drawn_sig = dict(tab.data), None
            tab.render()  # drawn while busy: off from the start
            assert not find_button(card(tab, 'b'), 'Restore').enabled
            done(h)

    asyncio.run(_run())


def test_notes_show_as_a_warning_banner_also_over_an_empty_list() -> None:
    async def _run() -> None:
        notes = ['A workflow folder could not be read.', 'WSL did not answer.']
        lib = Lib140(answer([], notes=notes))
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            (banner,) = [e for e in tab._box.descendants() if 'missing-notes' in e._classes]
            assert 'warn' in banner._classes and texts(banner) == notes
            assert [e for e in banner.descendants() if isinstance(e, ui.icon)]
            assert 'Nothing missing among the 4 workflows read.' in texts(tab._box)
            done(h)

    asyncio.run(_run())


def test_the_empty_states() -> None:
    async def _run() -> None:
        lib = Lib140(answer([], workflow_folders=0, workflows_read=0, notes=['No workflow folder is turned on.']))
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            page = h['page']
            assert texts(tab._box).count('No workflow folder is turned on.') == 1  # said once, not as a note too
            click(find_button(tab._box, 'Open Settings'))
            await until(lambda: page.tabs.value == 'settings')
            lib.data = answer([], workflows_read=1)
            page._switch_tab('missing')
            await until(lambda: 'Nothing missing among the 1 workflow read.' in texts(tab._box))
            done(h)

    asyncio.run(_run())


def test_more_than_100_items_are_drawn_100_at_a_time() -> None:
    async def _run() -> None:
        lib = Lib140(answer([item(f'm{n:03}.safetensors', 'not_found') for n in range(250)]))
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            assert len(cards(tab)) == 100 and '250 models ComfyUI may not find' in texts(tab._box)
            tab._show_more()
            assert len(cards(tab)) == 200
            click(find_button(tab._box, 'Show more (50 not shown)'))
            await until(lambda: len(cards(tab)) == 250)
            assert not [b for b in buttons(tab._box) if b.startswith('Show more')]
            done(h)

    asyncio.run(_run())


def test_ten_workflows_are_named_and_the_folder_only_tells_two_equal_titles_apart() -> None:
    many = [wf('same', 'Win'), wf('same', 'WSL'), wf('other', 'Win')] + [wf(f't{n:02}') for n in range(11)]
    assert missing_tab.workflow_titles(many)[:3] == ['same (Win)', 'same (WSL)', 'other']
    assert len(missing_tab.workflow_titles(many)) == 10

    async def _run() -> None:
        lib = Lib140(answer([item('a', 'not_found', workflows=many)]))
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            assert 'and 4 more' in texts(card(tab, 'a'))
            done(h)

    asyncio.run(_run())


def test_it_reads_on_open_refresh_and_a_changed_version_only() -> None:
    async def _run() -> None:
        lib = Lib140()
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            page = h['page']
            for _ in range(3):
                page.poll_status()
                page._refresh_all_data(force=False)
            await asyncio.sleep(0.1)
            assert lib.reads == 1
            lib.version = 2
            page.poll_status()
            await until(lambda: lib.reads == 2 and not tab._reading)
            # a scan runs: the read waits until it has ended
            lib._scan['running'] = True
            lib.version = 3
            page.poll_status()
            await asyncio.sleep(0.1)
            assert lib.reads == 2
            lib._scan['running'] = False
            page.poll_status()
            await until(lambda: lib.reads == 3 and not tab._reading)
            click(find_button(h['page'].missing_tab._refresh_btn.parent_slot.parent, 'Refresh'))
            await until(lambda: lib.reads == 4 and not tab._reading)
            page._switch_tab('library')
            lib.version = 5
            page.poll_status()  # another view is open: nothing is read
            await asyncio.sleep(0.1)
            assert lib.reads == 4
            page._switch_tab('missing')
            await until(lambda: lib.reads == 5)
            done(h)

    asyncio.run(_run())


def test_one_read_at_a_time_and_looking_shows_while_the_first_runs() -> None:
    async def _run() -> None:
        lib = Lib140()
        lib.gate = threading.Event()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            tab = page.missing_tab
            page._switch_tab('missing')
            await until(lambda: lib.running == 1)
            assert missing_tab.LOOKING_TEXT in texts(tab._box) and not tab._refresh_btn.enabled
            old, lib.data = lib.data, answer([item('new.safetensors', 'not_found')])
            assert old is not lib.data
            tab.refresh(True)
            tab.refresh(True)
            page.poll_status()
            lib.gate.set()
            await until(lambda: not tab._reading)
            assert lib.reads == 2 and lib.most_running == 1 and tab._refresh_btn.enabled
            assert len(cards(tab)) == 1 and missing_tab.LOOKING_TEXT not in texts(tab._box)
            done(h)

    asyncio.run(_run())


def test_a_page_closed_while_reading_is_left_alone() -> None:
    async def _run() -> None:
        lib = Lib140()
        lib.gate = threading.Event()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].missing_tab
            h['page']._switch_tab('missing')
            await until(lambda: lib.running == 1)
            done(h)
            h['client'].delete()
            lib.gate.set()
            await until(lambda: not tab._reading)
            assert tab.data is None

    asyncio.run(_run())


def test_a_failed_read_says_why_and_is_not_repeated_by_the_poll() -> None:
    async def _run() -> None:
        lib = Lib140()
        lib.fail = 'disk error'
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            assert 'Could not look for missing models: disk error' in texts(tab._box)
            h['page'].poll_status()
            await asyncio.sleep(0.1)
            assert lib.reads == 1
            lib.fail = ''
            tab.refresh(True)
            await until(lambda: len(cards(tab)) == 6)
            lib.fail = 'later'  # the last answer stays on screen
            tab.refresh(True)
            await until(lambda: lib.reads == 3 and not tab._reading)
            assert len(cards(tab)) == 6
            done(h)

    asyncio.run(_run())


# ---------------------------------------------------------------- the two looks

def test_the_old_look_has_the_missing_tab_after_problems() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, Lib140())
            tabs = [e for e in h['page'].tabs.descendants() if isinstance(e, ui.tab)]
            names = [t.props.get('name') for t in tabs]
            assert names[names.index('problems') + 1] == 'missing'
            tab = tabs[names.index('missing')]
            assert tab.props.get('label') == 'Missing' and tab.props.get('icon') == 'link_off'
            done(h)

    asyncio.run(_run())


def test_the_new_look_has_missing_as_a_clean_up_view() -> None:
    async def _run() -> None:
        lib = Lib140()
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib, 'new')
            page, fr = h['page'], h['page'].frame
            assert 'rz-current' in fr._places['cleanup']._classes
            fr.go('library')
            fr.go('cleanup')
            assert page.tabs.value == 'missing'  # the last view shown
            views = [view for view, _b, _c in fr._view_tabs]
            assert views[:3] == ['duplicates', 'problems', 'missing']
            await user.should_see('files with problems, missing models, and training runs')
            done(h)

    asyncio.run(_run())


def test_a_library_without_missing_models_has_no_missing_view() -> None:
    async def _run(look: str) -> None:
        lib = FakeLibrary()
        lib._settings.ui = look
        async with user_simulation() as user:
            h = await (open_page if look == 'new' else _page)(user, lib)
            page = h['page']
            assert page.missing_tab is None
            if look == 'new':
                assert 'missing' not in [view for view, _b, _c in page.frame._view_tabs]
                page.frame._cleanup_view = 'missing'
                page.frame.go('cleanup')
                assert page.tabs.value == 'duplicates'
            else:
                assert 'missing' not in [t.props.get('name') for t in page.tabs.default_slot.children]
            page._apply_carry({'place': 'missing'})  # a carried place that is not there stays on the Library
            page.poll_status()
            done(h)

    for look in BOTH_LOOKS:
        asyncio.run(_run(look))


# ---------------------------------------------------------------- the Inbox

def test_the_inbox_row_says_which_workflows_need_the_file_and_an_edit_survives() -> None:
    async def _run(look: str) -> None:
        lib = Lib140()
        lib.inbox_path = DL
        lib._settings.ui = look
        lib.rows = [row(LORA, suggest_from='workflow', suggest_folder='loras/flux',
                        needed_by=['<b>a</b>', 'b'], needed_total=4, needed_folders=[], needed_note='')]
        async with user_simulation() as user:
            h = await (open_page if look == 'new' else _page)(user, lib)
            tab = h['page'].inbox_tab
            await tab.refresh_async(True)
            assert 'Needed by: <b>a</b>, b and 2 more' in texts(tab._box)
            (folder,) = field(tab, 'Subfolder')
            assert folder.value == 'loras/flux'
            folder.set_value('loras/mine')
            lib.rows[0].update(suggest_folder='', ticked_by_default=False,
                               needed_note='Your workflows name different folders.',
                               needed_folders=[{'folder': 'loras/flux', 'workflows': ['<b>a</b>']},
                                               {'folder': 'loras/sdxl', 'workflows': ['b', 'c']}])
            await tab.refresh_async()
            assert field(tab, 'Subfolder')[0].value == 'loras/mine'  # the user's folder wins
            assert 'Your workflows name different folders.' in box_text(tab._box)
            assert 'loras/flux: <b>a</b>' in texts(tab._box) and 'loras/sdxl: b, c' in texts(tab._box)
            assert not boxes(tab)[0].value  # the Library no longer ticks it, and the user never did
            done(h)

    for look in BOTH_LOOKS:
        asyncio.run(_run(look))


def test_inbox_rows_without_the_needed_keys_show_nothing_new() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].inbox_tab
            await tab.refresh_async(True)
            assert 'Needed by' not in box_text(tab._box)
            done(h)

    asyncio.run(_run())
