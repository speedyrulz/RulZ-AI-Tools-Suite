"""UI and UX audit of 30 December 2026: typed text that was thrown away, focus, names, plurals and confirmations."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

from nicegui import Client, ui

from rulz_hf_manager import config, hub
from rulz_hf_manager.ui import browser, common, repo_actions, settings_page, theme, vast_page
from test_audit_1213_ui import (Browse, Hub, Page, event, fresh_settings, fresh_warnings, own_slot,  # noqa: F401
                                press_in_slot, repo_rows)

UI = Path(common.__file__).parent


def named(page, label: str):
    return page.find(ui.button, lambda b: b.props.get('aria-label') == label)[0]


async def soon(element) -> asyncio.Task:
    """Click ``element`` and come back while what it started (a question) is still waiting for an answer."""
    task = asyncio.ensure_future(press_in_slot(element))
    await asyncio.sleep(0.1)
    return task


def questions(page) -> list[str]:
    return [e.text for d in page.dialogs() for e in d.descendants() if isinstance(e, ui.label) and
            e.text.endswith('?')]


# ---------------------------------------------------------------- the preview's editor

def editor_page(monkeypatch) -> Browse:
    return Browse(monkeypatch, [hub.Entry('notes.txt', False, size=5, raw=object())], files={'notes.txt': b'hello'})


async def open_preview(page) -> None:
    await page.open_browser()
    with own_slot(page.table):
        await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview',
                                                                        'row': {'path': 'notes.txt'}}))


def test_closing_the_editor_with_typed_text_asks_first(monkeypatch):
    page = editor_page(monkeypatch)

    async def main():
        await open_preview(page)
        preview = page.dialogs()[0]
        await page.press(page.button('Edit'))
        page.find(ui.codemirror)[0].value = 'hello world'
        assert preview.props.get('persistent')  # Esc and a click beside it no longer close it
        task = await soon(named(page, 'Close'))
        assert questions(page) == ['Discard your changes?'] and preview.value
        keep = page.button('Keep editing')
        assert keep.props.get('autofocus')
        await press_in_slot(keep)
        await task
        assert preview.value and page.find(ui.codemirror)[0].value == 'hello world'

        await asyncio.sleep(0.4)
        task = await soon(named(page, 'Close'))
        await press_in_slot(page.button('Discard'))
        await task
        assert not preview.value
    asyncio.run(main())


def test_esc_on_the_editor_with_typed_text_asks_too(monkeypatch):
    page = editor_page(monkeypatch)

    async def main():
        await open_preview(page)
        preview = page.dialogs()[0]
        await page.press(page.button('Edit'))
        page.find(ui.codemirror)[0].value = 'hello world'
        task = asyncio.ensure_future(page.send(preview, 'shake'))
        await asyncio.sleep(0.6)
        assert questions(page) == ['Discard your changes?'] and preview.value
        await press_in_slot(page.button('Keep editing'))
        await task
    asyncio.run(main())


def test_the_editor_closes_without_a_question_when_nothing_changed(monkeypatch):
    page = editor_page(monkeypatch)

    async def main():
        await open_preview(page)
        preview = page.dialogs()[0]
        await page.press(page.button('Edit'))
        page.find(ui.codemirror)[0].value = 'hello world'
        page.find(ui.codemirror)[0].value = 'hello'
        assert not preview.props.get('persistent')
        await press_in_slot(named(page, 'Close'))
        assert not preview.value and not questions(page)
    asyncio.run(main())


def test_the_preview_is_not_drawn_before_its_contents_are_ready(monkeypatch):
    """A listener added to a dialog the browser already has draws it anew, and its focus is then not given back."""
    page = Browse(monkeypatch, [hub.Entry('config.json', False, size=8, raw=object())],
                  files={'config.json': b'{"a": 1}'})
    there: list = []
    pretty = browser._pretty_json
    monkeypatch.setattr(browser, '_pretty_json', lambda text: (there.append(len(page.dialogs())), pretty(text))[1])

    async def main():
        await page.open_browser()
        with own_slot(page.table):
            await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview',
                                                                            'row': {'path': 'config.json'}}))
        assert there == [0] and len(page.dialogs()) == 1
    asyncio.run(main())


# ---------------------------------------------------------------- questions, names and states

def test_a_typed_confirmation_names_its_box():
    async def main():
        client = Client(ui.page('/t-uiux2-confirm'))

        async def ask():
            with client:
                return await common.confirm('Delete it?', require_text='me/model')
        task = asyncio.ensure_future(ask())
        await asyncio.sleep(0.05)
        box = next(e for e in client.elements.values() if isinstance(e, ui.input))
        assert box.props['aria-label'] == 'Type "me/model" to confirm'
        next(e for e in client.elements.values() if isinstance(e, ui.dialog)).submit(False)
        await task
    asyncio.run(main())


def test_removing_the_saved_token_asks_first(monkeypatch):
    page = Page(monkeypatch, '/t-uiux2-token')
    config.get().token = 'hf_made_up'

    async def main():
        await page.open(settings_page.settings_page)
        remove = page.find(ui.button, lambda b: b.text.startswith('Remove'))[0]
        task = await soon(remove)
        assert questions(page) == ['Remove the saved token?'] and config.get().token == 'hf_made_up'
        assert page.button('Cancel').props.get('autofocus')
        await press_in_slot(page.button('Cancel'))
        await task
        assert config.get().token == 'hf_made_up'
    asyncio.run(main())


def test_the_favorite_button_says_whether_it_is_on(monkeypatch):
    page = Browse(monkeypatch, [], files={})

    async def main():
        await page.open_browser()
        star = named(page, 'Favorite')
        assert star.props['aria-pressed'] == 'false'
        await page.press(star)
        assert star.props['aria-pressed'] == 'true'
    asyncio.run(main())


def test_a_grey_button_says_what_it_needs(monkeypatch):
    page = Browse(monkeypatch, [hub.Entry('a.txt', False, size=1, raw=object())])

    async def main():
        await page.open_browser()
        rename = page.button('Rename')
        tips = [t for t in rename.descendants() if isinstance(t, ui.tooltip)]
        assert [t.text for t in tips] == ['Tick one file or folder to rename it'] and tips[0].visible
    asyncio.run(main())


def test_every_progress_bar_has_a_name():
    for file in sorted(UI.rglob('*.py')):
        lines = file.read_text(encoding='utf-8').splitlines()
        for i, line in enumerate(lines):  # the name is given where the bar is made, or right after
            if 'ui.linear_progress(' in line:
                assert 'aria-label' in ' '.join(lines[i:i + 5]), f'{file.name}:{i + 1}'


def test_a_transfer_says_its_state_in_sentence_case(monkeypatch):
    client = Client(ui.page('/t-uiux2-transfers'))
    with client:
        cards = vast_page.TransferCards(ui.column(), *[lambda *a, **k: None] * 4)
        cards.show([{'id': 'j1', 'state': 'running', 'title': 'u/m', 'bytes_total': 10, 'bytes_done': 5}])
    labels = [e for e in client.elements.values() if isinstance(e, ui.label)]
    state = next(e for e in labels if e.text.lower() == 'running')
    assert state.text == 'Running' and 'uppercase' not in state.classes
    assert cards.refs['j1']['bar'].props['aria-label']


# ---------------------------------------------------------------- creating, moving between folders

def test_the_type_cannot_change_while_it_is_being_created(monkeypatch):
    page = Page(monkeypatch, '/t-uiux2-create')
    made: list = []
    went: list = []
    monkeypatch.setattr(ui.navigate, 'to', lambda url, *a, **k: went.append(url))

    async def main():
        page.client = Client(ui.page(page.path))

        async def show():
            with page.client:
                await repo_actions.create_dialog(['me'])
        task = asyncio.ensure_future(show())
        await asyncio.sleep(0.05)
        kind = page.find(ui.toggle)[0]

        def create_repo(chosen, repo_id, private, sdk):
            made.append((chosen, kind.enabled))
            kind.value = 'dataset'  # a click that was already on its way
        monkeypatch.setattr(hub, 'create_repo', create_repo)
        await press_in_slot(page.button('Create'))
        assert page.find(ui.label, lambda e: e.text == 'Enter a name (letters, digits, "-", "_" and ".").')
        page.find(ui.input)[0].value = 'thing'
        await press_in_slot(page.button('Create'))
        await task
    asyncio.run(main())
    assert made == [('model', False)] and went == [common.browse_url('model', 'me/thing')]


def test_opening_a_folder_keeps_the_keyboard_on_the_page(monkeypatch):
    page = Browse(monkeypatch, [hub.Entry('sub', True, raw=object())])
    scripts: list = []
    monkeypatch.setattr(ui, 'run_javascript', lambda code, *a, **k: scripts.append(code))

    async def main():
        await page.open_browser()
        scripts.clear()
        await page.send(page.table, 'open_entry', {'path': 'sub', 'is_dir': True})
        await page.settle()
        assert any('rz-here' in s and 'focus()' in s for s in scripts)
        assert [b.text for b in page.find(ui.button, lambda b: 'rz-here' in b.classes)] == ['sub']
    asyncio.run(main())


# ---------------------------------------------------------------- words

def test_counts_are_written_as_one_or_many():
    assert [hub.plural(n, 'file') for n in (0, 1, 2, 1200)] == ['0 files', '1 file', '2 files', '1,200 files']
    assert hub.plural(2, 'match', 'matches') == '2 matches'
    package = UI.parent
    assert [f.name for f in package.rglob('*.py') if '(s)' in f.read_text(encoding='utf-8').replace("'(s)'", '')
            and any('(s)' in n.value for n in ast.walk(ast.parse(f.read_text(encoding='utf-8')))
                    if isinstance(n, ast.Constant) and isinstance(n.value, str))] == []


def test_the_hub_counts_one_like_as_one_like(monkeypatch):
    rows = repo_rows()[:1]
    rows[0].likes, rows[0].downloads = 1, 1
    page = Hub(monkeypatch, rows)

    async def main():
        await page.open_hub()
        said = ' '.join(str(v) for v in page.table.rows[0].values())
        assert '1 like' in said and '1 likes' not in said and '1 downloads' not in said
    asyncio.run(main())


# ---------------------------------------------------------------- looks

def test_the_page_has_a_language_and_the_added_styles(monkeypatch):
    css: list = []
    head: list = []
    monkeypatch.setattr(ui, 'add_css', lambda text, **k: css.append(text))
    monkeypatch.setattr(ui, 'add_head_html', lambda text, **k: head.append(text))
    theme.setup()
    sheet = '\n'.join(css)
    assert 'documentElement.lang = "en"' in ''.join(head)
    assert '.q-btn.bg-warning' in sheet and '.q-notification.bg-positive' in sheet and '#cd010c' in sheet


def test_the_header_keeps_the_vast_button_when_narrow(monkeypatch):
    page = Page(monkeypatch, '/t-uiux2-header')

    async def main():
        await page.open(settings_page.settings_page)
        vast_button = named(page, 'vast.ai')
        assert not {'gt-sm', 'gt-xs'} & set(vast_button.classes)
    asyncio.run(main())


def test_a_gated_repo_says_how_access_is_given(monkeypatch):
    page = Browse(monkeypatch, [], summary=lambda kind, repo_id: {'private': False, 'size': 5, 'gated': 'auto'})

    async def main():
        await page.open_browser()
        chips = [c.text for c in page.find(ui.chip)]
        assert 'Gated: automatic approval' in chips and 'gated: auto' not in chips
    asyncio.run(main())
