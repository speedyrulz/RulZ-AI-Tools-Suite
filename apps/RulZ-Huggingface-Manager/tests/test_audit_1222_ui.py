"""Regression tests for the 2026-12-22 audit: the pages. Built without a browser, with the harness of the 12-13 tests."""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
import threading
from types import SimpleNamespace

import pytest
from nicegui import Client, events, ui
from nicegui.elements.upload_files import LargeFileUpload

from rulz_hf_manager import config, hub, vast
from rulz_hf_manager.ui import browser, pickers, settings_page, vast_page
from test_audit_1213_ui import (  # noqa: F401  (fixtures are used by name)
    SEND_CONN, Browse, Page, callback_of, fresh_settings, fresh_warnings, item_with_text, press_in_slot, vast_harness)
from test_open_items_191 import open_picker

A = SEND_CONN
B = vast.Conn(host='2.2.2.2', port=40002, route='direct', instance_id=222, label='B 222')


def file(path, size=5):
    return hub.Entry(path, False, size=size, raw=object())


def folder(path):
    return hub.Entry(path, True, raw=object())


@pytest.fixture
def jobs(monkeypatch):
    made: list = []
    monkeypatch.setattr(browser, 'run_job', lambda title, fn, **kw: made.append((title, fn, kw)))
    return made


@pytest.fixture
def notes(monkeypatch):
    shown: list = []
    real = ui.notify
    monkeypatch.setattr(ui, 'notify', lambda m, **kw: (real(m, **kw), shown.append(str(m))))
    return shown


async def finish_job(page, job) -> None:
    job[1](None)
    with page.client:
        job[2]['after'](None)
    await page.settle()


def home(page):
    return page.find(ui.button, lambda b: b.props.get('icon') == 'home')[0]


# ---------------------------------------------------------------- the file browser

def test_download_all_waits_for_the_open_folder(monkeypatch, jobs, notes):
    page, gate = Browse(monkeypatch, []), threading.Event()

    def list_dir(path):
        if not path:
            return [folder('small'), file('huge.safetensors', 10 ** 11)]
        gate.wait(10)
        return [file('small/a.txt')]
    page.fs.list_dir = list_dir

    async def main():
        await page.open_browser()
        opening = asyncio.ensure_future(page.send(page.table, 'open_entry', dict(page.rows()[0])))
        await asyncio.sleep(0.1)
        item = page.find(ui.menu_item, lambda m: any('To my download folder' in (c.text or '') for c in m.descendants()
                                                     if isinstance(c, ui.item_section)))[0]
        await page.press(item)
        assert not jobs and 'still loading' in notes[-1]
        gate.set()
        await opening
        await page.press(item)
        assert [j[0] for j in jobs] == ['Download a.txt']
    asyncio.run(main())


def test_history_shows_a_change_made_in_the_app(monkeypatch, jobs):
    page, commits = Browse(monkeypatch, [file('a.txt')]), ['first']
    page.fs.history = lambda: [dict(id=c, short=c, title=c, authors='', date=None) for c in commits]
    page.fs.delete = lambda *a: commits.insert(0, 'second')

    async def main():
        await page.open_browser()
        on_tab = next(f for f, _ in page.find(ui.tab_panels)[0]._change_handlers if 'on_tab' in repr(f))

        async def visit():
            with page.client:
                await on_tab(SimpleNamespace(value='history'))
            tables = [t for t in page.find(ui.table) if t is not page.table]
            assert len(tables) == 1
            return [r['title'] for r in tables[0].rows]
        assert await visit() == ['first']
        deleting = asyncio.ensure_future(page.send(page.table, 'row_action',
                                                   {'action': 'delete', 'row': {'path': 'a.txt'}}))
        await asyncio.sleep(0.1)
        await page.close(page.dialogs()[0], True)
        await deleting
        await finish_job(page, jobs[0])
        assert await visit() == ['second', 'first']
    asyncio.run(main())


def test_a_filled_new_folder_is_gone_once_deleted(monkeypatch, jobs):
    page, store = Browse(monkeypatch, []), {'keep.txt'}

    def list_dir(path):
        out, prefix = {}, path + '/' if path else ''
        for f in store:
            if f.startswith(prefix):
                first, _, rest = f[len(prefix):].partition('/')
                out[first] = folder(prefix + first) if rest else file(prefix + first)
        return list(out.values())
    page.fs.list_dir = list_dir
    page.fs.delete = lambda entries, *a: store.discard('x/f.txt')

    async def answer(*a, **k):
        return 'x'
    monkeypatch.setattr(browser, 'prompt', answer)

    async def main():
        await page.open_browser()
        await page.press(page.button('New folder'))
        await page.press(home(page))
        assert [(r['path'], r['virtual']) for r in page.rows()] == [('x', True), ('keep.txt', False)]
        store.add('x/f.txt')
        await page.press(home(page))
        deleting = asyncio.ensure_future(page.send(page.table, 'row_action',
                                                   {'action': 'delete', 'row': {'path': 'x'}}))
        await asyncio.sleep(0.1)
        await page.close(page.dialogs()[0], True)
        await deleting
        await finish_job(page, jobs[0])
        assert [r['path'] for r in page.rows()] == ['keep.txt']
    asyncio.run(main())


def test_two_dropped_files_with_one_name_never_mix(monkeypatch, tmp_path, jobs, notes):
    page = Browse(monkeypatch, [])
    size = 12 << 20

    def dropped(letter):
        path = tmp_path / letter
        path.write_bytes(letter.encode() * size)
        return LargeFileUpload('model.safetensors', 'x', path)

    async def main():
        await page.open_browser()
        opening = asyncio.ensure_future(page.press(item_with_text(page, 'Drag & drop')))
        await asyncio.sleep(0.1)
        upload = page.find(ui.upload)[0]
        handler = upload._upload_handlers[0]

        async def one(f):
            with upload.parent_slot:
                await handler(events.UploadEventArguments(sender=upload, client=page.client, file=f))
        await asyncio.gather(one(dropped('A')), one(dropped('B')))
        staged = inspect.getclosurevars(handler).nonlocals['staged']
        data = staged['model.safetensors'].read_bytes()
        assert data in (b'A' * size, b'B' * size)
        assert any('Two files named' in n for n in notes)
        await page.close(page.dialogs()[0], False)
        await opening
    asyncio.run(main())


def test_the_upload_dialog_names_the_folder_the_files_go_to(monkeypatch, tmp_path, jobs):
    page, gate = Browse(monkeypatch, []), threading.Event()
    (tmp_path / 'm.bin').write_bytes(b'x')
    page.fs.list_dir = lambda path: [] if path else [folder('A')]
    page.fs.existing = lambda paths: set()

    async def pick(*a, **k):
        return [str(tmp_path / 'm.bin')]
    monkeypatch.setattr(browser, 'pick_local', pick)
    real = hub.local_items_to_uploads
    monkeypatch.setattr(hub, 'local_items_to_uploads', lambda *a: (gate.wait(10), real(*a))[1])

    async def main():
        await page.open(lambda *a: browser.browse_page(*a, path='A'), 'model', 'u', 'r')
        uploading = asyncio.ensure_future(page.press(item_with_text(page, 'Files or folders from')))
        await asyncio.sleep(0.1)
        await page.press(home(page))
        gate.set()
        await asyncio.sleep(0.2)
        texts = [x.text for x in page.dialogs()[0].descendants() if isinstance(x, ui.label)]
        assert 'Destination: u/r / A' in texts and 'A/m.bin' in texts
        await page.close(page.dialogs()[0], False)
        await uploading
    asyncio.run(main())


@pytest.mark.parametrize('refused', [True, False])
def test_a_save_reports_after_the_preview_was_closed(monkeypatch, notes, refused):
    page, gate = Browse(monkeypatch, [file('n.txt')], files={'n.txt': b'hi'}), threading.Event()

    def write(*a, **k):
        gate.wait(10)
        if refused:
            raise RuntimeError('save refused')
    page.fs.write_bytes = write

    async def main():
        await page.open_browser()
        await page.send(page.table, 'row_action', {'action': 'preview', 'row': {'path': 'n.txt'}})
        await page.press(page.button('Edit'))
        page.find(ui.codemirror)[0].value = 'hi2'
        save = page.button('Save')
        slot, callback = save.parent_slot, callback_of(save)
        del save

        async def click():
            with slot:
                await callback()
        saving = asyncio.ensure_future(click())
        await asyncio.sleep(0.1)
        await page.close(page.dialogs()[-1], True)
        preview = page.dialogs()[0]
        preview.close()
        await page.send(preview, 'hide')
        del preview
        await page.settle()
        gate.set()
        await saving
        assert any(('save refused' if refused else 'Saved') in n for n in notes)
        assert ('refresh' in [getattr(c, '__name__', '') for c in page.pending]) == (not refused)
    asyncio.run(main())


# ---------------------------------------------------------------- the local picker, Settings

def test_the_picker_shows_a_folder_with_a_name_that_is_not_utf8(tmp_path):
    if sys.platform != 'linux':
        pytest.skip('Linux file names')
    open(os.fsencode(tmp_path) + b'/caf\xe9.txt', 'w').close()
    (tmp_path / 'ok.txt').write_text('x')
    assert [r['name'] for r in pickers._scan(tmp_path, False, True)] == ['ok.txt']


def test_a_relative_path_opens_below_the_open_folder(monkeypatch, tmp_path):
    page = Page(monkeypatch, '/t-relative')
    (tmp_path / 'sub').mkdir()
    monkeypatch.chdir(tmp_path)

    async def main():
        task, dialog, _, _ = await open_picker(page, monkeypatch, mode='folder')
        box = next(e for e in dialog.descendants() if isinstance(e, ui.input))
        for typed, expected in (('', tmp_path), ('sub', tmp_path / 'sub'), ('..', tmp_path)):
            box.value = typed
            await page.send(box, 'keydown.enter')
            await asyncio.sleep(0.15)
            assert box.value == str(expected.resolve())
        await page.press(next(b for b in dialog.descendants() if isinstance(b, ui.button)
                              and b.props.get('icon') == 'arrow_upward'))
        assert box.value == str(tmp_path.resolve().parent)
        await page.press(page.button('Use this folder'))
        assert await task == [str(tmp_path.resolve().parent)]
    asyncio.run(main())


def test_an_old_tokens_test_does_not_replace_the_new_ones(monkeypatch):
    page, gate = Page(monkeypatch, '/t-token'), threading.Event()

    def whoami(force=False):
        if config.get().token == 'hf_old':
            gate.wait(5)
            raise RuntimeError('401 invalid token')
        return hub.Identity(name='newuser')
    monkeypatch.setattr(hub, 'whoami', whoami)
    config.get().token = 'hf_old'

    async def main():
        await page.open(settings_page.settings_page, settle=False)
        test = page.timer('test_token')

        async def first():
            with page.client:
                await test()
        old = asyncio.ensure_future(first())
        await asyncio.sleep(0.1)
        page.find(ui.input, lambda e: e.props.get('label') == 'Token')[0].value = 'hf_new'
        await page.press(page.button('Save & test'))
        gate.set()
        await old
        texts = [e.text for e in page.find(ui.label)]
        assert any('newuser' in t for t in texts) and not any('401' in t for t in texts)
    asyncio.run(main())


# ---------------------------------------------------------------- the vast.ai page

def test_detach_leaves_an_instance_another_tab_attached(monkeypatch):
    page = vast_harness(monkeypatch)

    async def main():
        vast.save_attached(A)
        await page.open('/t-detach')
        vast.save_attached(B)
        await page.press(page.button('Detach'))
        assert vast.same_instance(vast.attached(), B)
        vast.save_attached(A)
        await page.press(page.button('Detach'))
        assert vast.attached() is None
    asyncio.run(main())


def test_the_instance_list_keeps_its_reason(monkeypatch):
    page = vast_harness(monkeypatch)

    def refuse():
        raise vast.VastError('Could not reach vast.ai: timeout')

    async def main():
        await page.open('/t-nokey')
        page.find(ui.input, lambda e: 'ssh -p' in str(e.props.get('placeholder')))[0].value = 'root@9.9.9.9:22'
        await page.press(page.button('Connect'))
        assert any('Add your vast.ai API key' in t for t in page.texts())
        monkeypatch.setattr(vast, 'list_instances', refuse)
        config.get().vast_api_key = 'k'
        await page.open('/t-listfail')
        await page.press(page.button('Detach'))
        assert any('Could not reach' in t for t in page.texts())
        assert not any('No instances on' in t for t in page.texts())
    asyncio.run(main())


def test_an_old_instance_listing_does_not_replace_the_new_one(monkeypatch):
    page, gate = vast_harness(monkeypatch), threading.Event()

    def instances():
        if vast.api_key() == 'old':
            gate.wait(5)
            raise vast.VastError('vast.ai refused the API key.')
        return [vast.Instance(id=5, label='mine', status='running', gpu='RTX')]
    monkeypatch.setattr(vast, 'list_instances', instances)

    async def main():
        config.get().vast_api_key = 'old'
        page.client = Client(ui.page('/t-race'))
        with page.client:
            await vast_page.vast_page()
        settling = asyncio.ensure_future(page.settle())
        await asyncio.sleep(0.1)
        page.find(ui.input, lambda e: e.props.get('label') == 'vast.ai API key')[0].value = 'new'
        await page.press(page.button('Save'))
        gate.set()
        await settling
        assert any('mine' in t for t in page.texts()) and not any('refused' in t for t in page.texts())
    asyncio.run(main())


async def open_send(page, path, started=None):
    page.client = Client(ui.page(path))

    async def send():
        with page.client:
            await vast_page.send_dialog([vast.Source('model', 'u/m')], on_started=started)
    task = asyncio.ensure_future(send())
    await asyncio.sleep(0.05)
    return task


def send_page(monkeypatch):
    page = vast_harness(monkeypatch)
    monkeypatch.setattr(vast, 'list_source_files', lambda s: [('w.bin', 10, 'w.bin', {})])
    monkeypatch.setattr(vast, 'hf_token', lambda: '')
    vast.save_attached(A)
    return page


def dest_box(page):
    return next(e for e in page.dialogs()[0].descendants() if isinstance(e, ui.input))


@pytest.mark.parametrize('fails', [False, True])
def test_send_reports_after_its_dialog_was_closed(monkeypatch, fails):
    page, gate, started = send_page(monkeypatch), threading.Event(), []

    def start_transfer(*a):
        gate.wait(5)
        if fails:
            raise vast.VastError('ssh failed')
        return {'id': 'j1'}
    monkeypatch.setattr(vast, 'start_transfer', start_transfer)
    slots: list = []
    record = vast_page.notify_error if fails else vast_page.follow_job
    monkeypatch.setattr(vast_page, 'notify_error' if fails else 'follow_job',
                        lambda *a, **k: (slots.append(ui.context.client), record(*a, **k))[1])

    async def main():
        task = await open_send(page, f'/t-close-{fails}', lambda: started.append(1))
        await page.settle()
        sending = asyncio.ensure_future(press_in_slot(page.button('Send')))
        await asyncio.sleep(0.05)
        page.dialogs()[0].submit(None)
        await asyncio.sleep(0.05)
        gate.set()
        await sending
        await task
        assert slots == [page.client] and len(started) == (not fails)
    asyncio.run(main())


@pytest.mark.parametrize('case', ['remembered', 'picked early', 'own folder', 'typed', 'same chip'])
def test_the_cache_layout_goes_to_hf_home(monkeypatch, case):
    page, gate, sent = send_page(monkeypatch), threading.Event(), []
    monkeypatch.setattr(vast, 'start_transfer', lambda plan, path, mode, *a: sent.append((mode, path)) or {'id': 'j'})

    def hook(cmd, conn, args):
        if cmd == 'info':
            gate.wait(5)
            return {'gpus': ['RTX'], 'hf_home': ['/w/.hf_home'], 'workspace': {'free': 10 ** 12, 'total': 10 ** 12}}
        return {'free': 10 ** 12, 'exists': True} if cmd == 'df' else None
    page.hook = hook
    s = config.get()
    s.vast_layout = 'keep' if case == 'picked early' else 'cache'
    s.vast_recent_dests = ['/w/last']
    s.vast_cache_dest = '/w/last' if case == 'own folder' else ''

    async def main():
        task = await open_send(page, '/t-cache-' + case.replace(' ', '-'))
        settling = asyncio.ensure_future(page.settle())
        await asyncio.sleep(0.2)
        if case == 'picked early':
            page.find(ui.radio)[0].value = 'cache'
        if case == 'typed':
            dest_box(page).value = '/w/typed'
        if case == 'same chip':
            chip = next(c for c in page.find(ui.chip) if c.text == '/w/last')
            asyncio.ensure_future(press_in_slot(chip))
            await asyncio.sleep(0.05)
        send = page.button('Send')
        assert send.enabled == (case in ('typed', 'same chip'))  # else it waits for the instance's HF_HOME
        gate.set()
        await settling
        await page.settle()
        await press_in_slot(page.button('Send'))
        await task
        assert sent == [('cache', {'own folder': '/w/last', 'same chip': '/w/last', 'typed': '/w/typed'}.get(case, '/w/.hf_home'))]
        assert s.vast_cache_dest == ('' if sent[0][1] == '/w/.hf_home' else sent[0][1])
    asyncio.run(main())


def test_send_without_a_folder_says_so(monkeypatch):
    page, sent = send_page(monkeypatch), []
    monkeypatch.setattr(vast, 'start_transfer', lambda *a: sent.append(a) or {'id': 'j'})

    async def main():
        task = await open_send(page, '/t-empty')
        await page.settle()
        dest_box(page).value = ''
        await press_in_slot(page.button('Send'))
        assert not sent and any('Choose where' in str(e) for e in page.errors)
        page.dialogs()[0].submit(None)
        await task
    asyncio.run(main())


def test_a_link_pasted_during_add_stays(monkeypatch):
    page, gate = vast_harness(monkeypatch), threading.Event()

    def source(line):
        gate.wait(5)
        if line == 'Model: bad':
            raise ValueError('nothing there')
        return vast.Source('model', line)
    monkeypatch.setattr(vast, 'source_from_text', source)

    async def main():
        vast_page.BASKET.clear()
        await page.open('/t-paste')
        box = page.find(ui.textarea)[0]
        box.value = 'u/one\nModel: bad'
        adding = asyncio.ensure_future(page.press(page.button('Add')))
        await asyncio.sleep(0.05)
        box.value = 'u/one\nModel: bad\nu/two'
        gate.set()
        await adding
        assert box.value == 'Model: bad\nu/two' and [s.repo_id for s in vast_page.BASKET] == ['u/one']
    try:
        asyncio.run(main())
    finally:
        vast_page.BASKET.clear()


def test_the_arrow_keys_when_another_tab_ran_a_command(monkeypatch):
    page = vast_harness(monkeypatch)
    monkeypatch.setitem(vast_page.SHELL, 'history', ['a'])

    async def main():
        vast.save_attached(A)
        await page.open('/t-history')
        vast_page.SHELL['history'].append('b')
        box = page.find(ui.input, lambda e: 'nvidia-smi' in str(e.props.get('placeholder')))[0]
        keys = next(x for x in box._event_listeners.values() if x.type == 'keydown').handler
        box.value = 'typed'
        seen = []
        for key in ('ArrowDown', 'ArrowUp', 'ArrowUp', 'ArrowDown', 'ArrowDown', 'ArrowDown'):
            keys(SimpleNamespace(args=key))
            seen.append(box.value)
        assert seen == ['typed', 'b', 'a', 'b', 'typed', 'typed']
    asyncio.run(main())
