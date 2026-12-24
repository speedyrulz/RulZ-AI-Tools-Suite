"""Regression tests for the 2026-12-13 audit of the UI layer (findings U1-U10, S1, S2).

The pages are built in a NiceGUI ``Client`` without a browser (as the vast.ai page tests do): timers are collected and
run by ``settle``, the Hub is faked, and a "click" calls the handler a button was given. Nothing here touches the
network, a token, vast.ai or a GPU."""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from nicegui import Client, events, run, ui
from nicegui.helpers import warnings as nicegui_warnings

from rulz_hf_manager import config, hub, vast
from rulz_hf_manager.jobs import Job
from rulz_hf_manager.ui import browser, common, dashboard, settings_page, vast_page

UTC = timezone.utc


# ---------------------------------------------------------------- a page without a browser

def own_slot(element):
    """Where NiceGUI runs an element's handlers: the slot the element sits in. A handler that deletes it (a button in a
    banner that is drawn again, or in a dialog that closes) has no slot after that, and ``ui.notify`` and the like
    raise. In the page's own slot (``with page.client:``) such a bug stays hidden."""
    return element.parent_slot or element.client.layout.default_slot


class Page:
    """A page function run in a NiceGUI Client. One-shot timers wait in ``pending`` until ``settle`` runs them;
    repeating ones are only collected."""

    def __init__(self, monkeypatch, path: str) -> None:
        self.pending: list = []
        self.repeating: list = []
        self.path = path
        monkeypatch.setattr(ui, 'timer', lambda interval, cb, once=False, **kw:
                            (self.pending if once else self.repeating).append(cb))
        monkeypatch.setattr(hub, 'whoami', lambda force=False: None)
        config.get().look_chosen = True  # no "Choose your look" dialog

    async def open(self, page_fn, *args, settle: bool = True) -> None:
        self.client = Client(ui.page(self.path))
        with self.client:
            await page_fn(*args)
        if settle:
            await self.settle()

    async def settle(self, rounds: int = 6) -> None:
        for _ in range(rounds):
            while self.pending:
                cb = self.pending.pop(0)
                with self.client:
                    r = cb()
                    if inspect.isawaitable(r):
                        await r
            await asyncio.sleep(0.02)

    def timer(self, name: str):
        """The pending one-shot timer callback called ``name`` (taken out of the queue)."""
        cb = next(c for c in self.pending if getattr(c, '__name__', '') == name)
        self.pending.remove(cb)
        return cb

    def find(self, kind, test=lambda e: True) -> list:
        return [e for e in self.client.layout.descendants() if isinstance(e, kind) and test(e)]

    def dialogs(self) -> list:
        return self.find(ui.dialog)

    def button(self, text: str):
        found = self.find(ui.button, lambda e: e.text == text)
        return found[0] if found else None

    def elements(self, skip: str = '') -> int:
        return sum(1 for e in self.client.elements.values() if type(e).__name__ != skip)

    async def press(self, element) -> None:
        """Run the callback an element (button, menu item) was given, and wait for it."""
        for listener in list(element._event_listeners.values()):
            if listener.type != 'click':
                continue
            handler = listener.handler
            fn = handler.__closure__[handler.__code__.co_freevars.index('callback')].cell_contents
            with own_slot(element):
                r = fn()
                if inspect.isawaitable(r):
                    await r
            return
        raise AssertionError('no click handler')

    async def send(self, element, event_type: str, args=None) -> None:
        """Deliver a browser event to an element: its handler gets the event as NiceGUI would build it. (NiceGUI's
        own dispatch starts async handlers on the server's loop, which a test client does not have.)"""
        handler = self.handler(element, event_type)
        with own_slot(element):
            e = events.GenericEventArguments(sender=element, client=element.client, args=args)
            r = handler(e) if events_expect_args(handler) else handler()
            if inspect.isawaitable(r):
                await r
        await asyncio.sleep(0.02)

    def handler(self, element, event_type: str):
        return next(l for l in element._event_listeners.values() if l.type == event_type).handler

    async def close(self, dialog, result=None) -> None:
        """Answer an awaited dialog."""
        dialog.submit(result)
        await asyncio.sleep(0.02)


def callback_of(element):
    """The callback a button or menu item was given."""
    listener = next(l for l in element._event_listeners.values() if l.type == 'click')
    handler = listener.handler
    return handler.__closure__[handler.__code__.co_freevars.index('callback')].cell_contents


async def double_click(element) -> None:
    """Two clicks on the same element, the second one while the first is still being handled. (The first can redraw
    the element: both clicks use the callback and the slot it had.)"""
    fn, slot = callback_of(element), own_slot(element)

    async def one():
        with slot:
            r = fn()
            if inspect.isawaitable(r):
                await r
    await asyncio.gather(one(), one())


def events_expect_args(fn) -> bool:
    from nicegui.helpers import expects_arguments
    return expects_arguments(fn)


def event(sender, args) -> events.GenericEventArguments:
    return events.GenericEventArguments(sender=sender, client=sender.client, args=args)


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch, tmp_path):
    """The tests change settings (look_chosen, download_dir, vast_conn, favorites): none of it may reach the next test."""
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')


@pytest.fixture(autouse=True)
def fresh_warnings():
    nicegui_warnings.reset()  # NiceGUI warns once per text: every test starts with a clean slate
    yield
    nicegui_warnings.reset()


@pytest.fixture
def no_ui_warnings(caplog):
    """Fails the test when NiceGUI said that a deleted element is still being used."""
    caplog.set_level(logging.WARNING)
    yield
    assert not [r.getMessage() for r in caplog.records if 'deleted but is still being used' in r.getMessage()]


# ---------------------------------------------------------------- the file browser page

class FakeFS:
    kind = 'model'
    repo_id = 'u/r'
    is_bucket = False
    revision = None

    def __init__(self, entries, files=None) -> None:
        self.entries, self.files = entries, files or {}
        self.writes: list = []
        self.dates_batches: list = []

    def uri(self, folder: str) -> str:
        return f'hf://u/r/{folder}'

    def list_dir(self, folder: str):
        return list(self.entries)

    def list_folders(self, folder: str):
        return []

    def paths_dates(self, batch: list) -> dict:
        self.dates_batches.append(len(batch))
        return {p: datetime(2026, 1, 1, tzinfo=UTC) for p in batch}

    def branches(self):
        return ['main']

    def revision_sha(self):
        return 'abc123'

    def read_bytes(self, path: str) -> bytes:
        return self.files[path]

    def write_bytes(self, path, data, message, create_pr, **kw) -> None:
        self.writes.append((path, bytes(data)))


def big_folder(n: int) -> list:
    return [hub.Entry(f'folder/shard_{i:05d}-of-{n}.safetensors', False, size=1_000_000 + i, raw=object())
            for i in range(n)]


class Browse(Page):
    def __init__(self, monkeypatch, entries, files=None, summary=None) -> None:
        super().__init__(monkeypatch, '/t-browse-1213')
        self.fs = FakeFS(entries, files)
        self.summary_calls: list = []
        monkeypatch.setattr(hub, 'open_fs', lambda kind, repo_id, revision=None: self.fs)
        monkeypatch.setattr(hub, 'repo_summary', summary or (lambda kind, repo_id: {'private': False, 'size': 5}))
        monkeypatch.setattr(config.get(), 'repo_dates', True)

    async def open_browser(self, **kw) -> None:
        await self.open(browser.browse_page, 'model', 'u', 'r', **kw)
        self.table = self.find(ui.table)[0]

    def rows(self) -> list:
        return self.table.rows


# ---- U1: select-all with thousands of rows

def test_u1_a_plain_table_asks_the_browser_for_every_row():
    """What NiceGUI does by default (and why select-all dies over ~3,000 rows): the selection event carries the rows."""
    async def main():
        with Client(ui.page('/t-u1-plain')):
            table = ui.table(columns=[{'name': 'a', 'label': 'a', 'field': 'a'}], rows=[{'a': 'x'}], row_key='a',
                             selection='multiple')
        listener = next(l for l in table._event_listeners.values() if l.type == 'selection')
        assert 'rows' in listener.args[0]
    asyncio.run(main())


def test_u1_select_all_is_resolved_from_row_keys():
    async def main():
        rows = [{'path': f'folder/shard_{i:05d}-of-10000.safetensors', 'size': i} for i in range(10_000)]
        seen = []
        with Client(ui.page('/t-u1-keys')):
            table = common.KeySelectTable(columns=[{'name': 'path', 'label': 'p', 'field': 'path'}], rows=rows,
                                          row_key='path', selection='multiple', on_select=lambda e: seen.append(e))
        listener = next(l for l in table._event_listeners.values() if l.type == 'selection')
        assert 'rows' not in listener.args[0] and 'keys' in listener.args[0]
        keys = [r['path'] for r in rows]
        # what the browser sends for select-all: the keys and the flag, a few hundred KB, not every row
        import json
        assert len(json.dumps({'added': True, 'keys': keys})) < 900_000
        table._handle_event({'listener_id': listener.id, 'args': {'added': True, 'keys': keys}})
        assert len(table.selected) == 10_000 and seen[-1].selection is table.selected
        table._handle_event({'listener_id': listener.id, 'args': {'added': False, 'keys': keys[:3]}})
        assert len(table.selected) == 9_997 and rows[0] not in table.selected
        table._handle_event({'listener_id': listener.id, 'args': {'added': True, 'keys': ['gone/from/the/table']}})
        assert len(table.selected) == 9_997  # a key the table no longer has is ignored
    asyncio.run(main())


def test_u1_the_browser_page_selects_all_ten_thousand_rows(monkeypatch):
    page = Browse(monkeypatch, big_folder(10_000))

    async def main():
        await page.open_browser()
        table = page.table
        assert len(table.rows) == 10_000
        listener = next(l for l in table._event_listeners.values() if l.type == 'selection')
        assert 'rows' not in listener.args[0], 'select-all would send every row back (over the 1 MB limit)'
        await page.send(table, 'selection', {'added': True, 'keys': [r['path'] for r in table.rows]})
        assert len(table.selected) == 10_000
        assert page.button('Delete').enabled and page.button('Move').enabled
        footer = [e.text for e in page.find(ui.label) if 'selected' in e.text]
        assert footer and '10000 selected' in footer[0]
    asyncio.run(main())


# ---- U2: no disk access for the activity drawer

def test_u2_the_activity_list_does_not_ask_the_disk(monkeypatch):
    def boom(self):
        raise AssertionError('Path.is_dir() on the event loop')
    monkeypatch.setattr(Path, 'is_dir', boom)
    folder = Job(1, 'Download x', status='done', result=Path('//sleeping-nas/share/x'), result_is_dir=True)
    plain = Job(2, 'Prepare y', status='done', result=Path('//sleeping-nas/share/y.zip'), result_is_dir=False)
    assert common._job_shape(folder)[-1] == str(folder.result)
    assert common._job_shape(plain)[-1] == ''
    monkeypatch.setattr(common.manager, 'jobs', [folder, plain])

    async def main():
        with Client(ui.page('/t-u2')) as client:
            common._job_list({})
        buttons = [e for e in client.elements.values() if isinstance(e, ui.button) and e.text == 'Open folder']
        assert len(buttons) == 1  # only the folder job offers it
    asyncio.run(main())


# ---- U3: dialogs are deleted after use

def test_u3_confirm_and_prompt_leave_nothing_in_the_page():
    async def main():
        client = Client(ui.page('/t-u3-dialogs'))
        with client:
            ui.label('page')

        async def ask(coro_fn):
            async def inside():
                with client:
                    return await coro_fn()
            task = asyncio.ensure_future(inside())
            await asyncio.sleep(0.02)
            dialog = next(e for e in client.elements.values() if isinstance(e, ui.dialog) and not e.is_deleted)
            return dialog, task

        before = len(client.elements)
        for _ in range(6):
            dialog, task = await ask(lambda: common.confirm('Sure?', 'x' * 100, items=['a', 'b', 'c']))
            dialog.submit(True)
            assert await task is True
            dialog, task = await ask(lambda: common.prompt('Name', 'Name', 'abc.txt'))
            dialog.submit('new')
            assert await task == 'new'
        leftover = [e for e in client.elements.values() if isinstance(e, (ui.dialog, ui.card, ui.button, ui.input))]
        assert not leftover
        # NiceGUI keeps one bare hidden element ("canary") per dialog; the dialogs themselves, with their cards,
        # labels and buttons, are gone
        assert len(client.elements) - before <= 12
    asyncio.run(main())


def test_u3_the_image_preview_is_deleted_after_it_is_closed(monkeypatch, no_ui_warnings):
    png = b'\x89PNG\r\n\x1a\n' + b'0' * 5000
    page = Browse(monkeypatch, [hub.Entry('pic.png', False, size=len(png), raw=object())], files={'pic.png': png})

    async def main():
        await page.open_browser()
        base = page.elements(skip='Notification')
        for _ in range(5):
            with own_slot(page.table):
                await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview',
                                                                                 'row': {'path': 'pic.png'}}))
            dialog = next(d for d in page.dialogs())
            assert page.find(ui.image)  # the picture is in the page while the preview is open
            with page.client:
                dialog.close()
            await page.send(dialog, 'hide')  # the browser says the closing animation is over
            await page.settle()
            assert not page.dialogs() and not page.find(ui.image) and not page.find(ui.card, lambda c: c.is_deleted)
            await asyncio.sleep(0.7)  # the double-click guard of the same file lets go
        assert not [e for e in page.client.elements.values() if isinstance(e, (ui.image, ui.card, ui.dialog))
                    and e not in page.find(ui.card)]
        # at most NiceGUI's bare hidden element per dialog (the "Loading..." notifications are NiceGUI's own business)
        assert page.elements(skip='Notification') - base <= 5
    asyncio.run(main())


def test_u3_a_picker_closed_while_a_folder_loads_is_not_touched(monkeypatch, no_ui_warnings):
    """A folder scan that ends after the picker was closed must not update the (deleted) picker."""
    from rulz_hf_manager.ui import pickers
    gate = threading.Event()
    scans: list = []

    def scan(path, folders_only, hidden):
        scans.append(path)
        if len(scans) >= 2:
            gate.wait(5)  # the second scan (Refresh) is the slow one
        return []
    monkeypatch.setattr(pickers, '_scan', scan)
    monkeypatch.setattr(pickers, 'quick_locations', lambda: [])
    page = Page(monkeypatch, '/t-u3-picker')

    async def main():
        page.client = Client(ui.page(page.path))

        async def open_picker():
            with page.client:
                return await pickers.pick_local('folder', 'Pick', Path('.').resolve())
        task = asyncio.ensure_future(open_picker())
        await asyncio.sleep(0.2)
        dialog = page.dialogs()[0]
        refresh = [b for b in dialog.descendants() if isinstance(b, ui.button) and b.props.get('icon') == 'refresh'][0]
        slow = asyncio.ensure_future(page.press(refresh))
        await asyncio.sleep(0.1)
        dialog.submit(None)  # Cancel while the folder is still being read
        assert await task is None and dialog.is_deleted
        gate.set()
        await slow  # the late result is dropped, and nothing touches the deleted picker
    asyncio.run(main())


# ---- U4: old downloads are cleared in a worker thread

def test_u4_the_browser_download_sweep_runs_off_the_event_loop(monkeypatch):
    main_thread = threading.get_ident()
    swept: list = []
    monkeypatch.setattr(browser, '_sweep_downloads', lambda now: swept.append(threading.get_ident()))
    jobs: list = []
    monkeypatch.setattr(browser, 'run_job', lambda title, fn, **kw: jobs.append(title))
    page = Browse(monkeypatch, [hub.Entry('a.bin', False, size=5, raw=object())])

    async def main():
        await page.open_browser()
        item = page.find(ui.menu_item, lambda e: any('Through the browser' in (c.text or '')
                                                      for c in e.descendants() if isinstance(c, ui.item_section)))
        await page.press(item[0])
        await asyncio.sleep(0.2)
        assert swept, 'the old zips were not looked at'
        assert swept[0] != main_thread, 'rmtree of GB-sized zips ran on the event loop'
        assert jobs  # the download itself still started
    asyncio.run(main())


def test_u4_two_overlapping_sweeps_do_not_fail(monkeypatch):
    old = (Path('old'), 0.0)
    entries = [old]
    monkeypatch.setattr(browser, '_temp_downloads', entries)
    monkeypatch.setattr(browser.hub, 'cleanup_temp', lambda p: entries.clear())  # the other sweep removed it first
    browser._sweep_downloads(7 * 3600)  # must not raise ValueError from list.remove


# ---- U5: settings page: no disk access on the event loop

def test_u5_the_download_folder_is_checked_and_made_in_a_worker_thread(monkeypatch, tmp_path):
    main_thread = threading.get_ident()
    seen: list = []
    real_exists, real_mkdir = Path.exists, Path.mkdir

    def exists(self):
        seen.append(('exists', threading.get_ident()))
        return real_exists(self)

    def mkdir(self, *a, **kw):
        seen.append(('mkdir', threading.get_ident()))
        return real_mkdir(self, *a, **kw)
    monkeypatch.setattr(Path, 'exists', exists)
    monkeypatch.setattr(Path, 'mkdir', mkdir)

    async def main():
        assert await settings_page.dir_exists_off_loop(tmp_path) is True
        await settings_page.make_dir_off_loop(tmp_path / 'new' / 'deeper')
    asyncio.run(main())
    assert (tmp_path / 'new' / 'deeper').is_dir()
    assert seen[0][0] == 'exists' and any(k == 'mkdir' for k, _ in seen)
    assert all(t != main_thread for _, t in seen)


def test_u5_the_settings_page_does_not_touch_the_disk_when_opening_the_download_folder(monkeypatch, tmp_path):
    main_thread = threading.get_ident()
    seen: list = []
    real_mkdir = Path.mkdir

    def mkdir(self, *a, **kw):
        seen.append(threading.get_ident())
        return real_mkdir(self, *a, **kw)
    monkeypatch.setattr(Path, 'mkdir', mkdir)
    opened: list = []
    monkeypatch.setattr(settings_page, 'open_folder', lambda d: opened.append(d) or True)
    config.get().download_dir = str(tmp_path / 'downloads')
    page = Page(monkeypatch, '/t-u5-settings')

    async def main():
        await page.open(settings_page.settings_page)
        launch = page.find(ui.button, lambda b: b.props.get('icon') == 'launch')[0]
        await page.press(launch)
        assert opened and (tmp_path / 'downloads').is_dir()
        assert seen and all(t != main_thread for t in seen), 'mkdir ran on the event loop'
    asyncio.run(main())


# ---- U7: double clicks

def test_u7_once_guard_runs_a_second_start_only_after_the_first():
    async def main():
        guard = common.OnceGuard()
        runs: list = []

        async def work():
            runs.append('start')
            await asyncio.sleep(0.05)
        await asyncio.gather(guard.run('k', work), guard.run('k', work), guard.run('other', work))
        assert runs == ['start', 'start']  # 'k' once, 'other' once
        await guard.run('g', work, grace=0)
        await guard.run('g', work, grace=0)  # no grace: the next one may start at once
        assert len(runs) == 4
    asyncio.run(main())


@pytest.mark.parametrize('label', ['Rename', 'Move', 'Copy', 'Delete'])
def test_u7_a_double_click_on_a_toolbar_action_opens_one_dialog(monkeypatch, label, no_ui_warnings):
    page = Browse(monkeypatch, [hub.Entry('a.bin', False, size=5, raw=object())])

    async def main():
        await page.open_browser()
        page.table.selected[:] = [page.table.rows[0]]
        button = page.button(label)
        clicks = asyncio.ensure_future(double_click(button))
        await asyncio.sleep(0.15)
        assert len(page.dialogs()) == 1, 'a double click opened two dialogs'
        await page.close(page.dialogs()[0], None)
        await clicks
        assert not page.dialogs()
    asyncio.run(main())


def test_u7_a_double_click_on_save_commits_once(monkeypatch, no_ui_warnings):
    page = Browse(monkeypatch, [hub.Entry('notes.txt', False, size=5, raw=object())], files={'notes.txt': b'hello'})

    async def main():
        await page.open_browser()
        with own_slot(page.table):
            await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview',
                                                                             'row': {'path': 'notes.txt'}}))
        await page.press(page.button('Edit'))
        page.find(ui.codemirror)[0].value = 'hello world'
        save = page.button('Save')
        clicks = asyncio.ensure_future(double_click(save))
        await asyncio.sleep(0.15)
        commit_dialogs = [d for d in page.dialogs() if page.find(ui.input, lambda i: i.props.get('label') == 'Commit message')
                          and any(isinstance(c, ui.input) and c.props.get('label') == 'Commit message'
                                  for c in d.descendants())]
        assert len(commit_dialogs) == 1, 'a double click on Save asked for the commit message twice'
        await page.close(commit_dialogs[0], True)
        await clicks
        assert [w[0] for w in page.fs.writes] == ['notes.txt']
    asyncio.run(main())


def test_u7_the_vast_buttons_ignore_a_double_click(monkeypatch):
    from test_vast_183 import PageHarness, A
    from test_vast_184 import DIRECT_R, instance
    page = PageHarness(monkeypatch)
    attaches: list = []

    def attach_instance(inst):
        attaches.append(inst.id)
        time.sleep(0.1)
        return A, {'gpus': ['RTX'], 'workspace': {'free': 1, 'total': 2}}
    monkeypatch.setattr(vast, 'attach_instance', attach_instance)
    monkeypatch.setattr(vast, 'api_key', lambda: 'key')
    monkeypatch.setattr(vast, 'list_instances', lambda: [instance(DIRECT_R)])
    manual: list = []

    def attach_manual(conn):
        manual.append(conn)
        time.sleep(0.1)
        return conn, {'gpus': ['RTX'], 'workspace': {'free': 1, 'total': 2}}
    monkeypatch.setattr(vast, 'attach_manual', attach_manual)

    async def main():
        await page.open('/t-u7-vast-1213')
        # Attach
        attach = page.button('Attach')
        await double_click(attach)
        assert attaches == [111]
        # Test
        vast.save_attached(A)
        asked: list = []
        real_info = vast_page.instance_info

        async def counting_info(*a, **kw):
            asked.append(1)
            await asyncio.sleep(0.1)
            return await real_info(*a, **kw)
        monkeypatch.setattr(vast_page, 'instance_info', counting_info)
        test = page.button('Test')
        await double_click(test)
        assert len(asked) == 1
        # Connect
        page.find(page.ui.input, lambda e: 'ssh -p' in str(e.props.get('placeholder')))[0].value = 'root@3.3.3.3:2222'
        connect = page.button('Connect')
        await double_click(connect)
        assert len(manual) == 1
    asyncio.run(main())


# ---- U8: the size badge belongs to the newest call

def test_u8_load_summary_applies_only_the_newest_answer(monkeypatch):
    sizes = {1: 1_000_000_000, 2: 2_000_000}
    gate = threading.Event()
    calls: list = []

    def repo_summary(kind, repo_id):
        calls.append(1)
        n = len(calls)
        if n == 1:
            gate.wait(5)
        return {'private': False, 'size': sizes[n]}
    page = Browse(monkeypatch, [], summary=repo_summary)

    async def main():
        await page.open_browser(settle=False)
        first = page.timer('load_summary')
        with page.client:
            t1 = asyncio.ensure_future(first())  # call 1: slow
            await asyncio.sleep(0.05)
            t2 = asyncio.ensure_future(first())  # call 2: fast
            await t2
        gate.set()  # the older answer arrives last
        with page.client:
            await t1
        chips = [e.text for e in page.find(ui.chip)]
        assert any('2.0 MB' in c or '1.9 MB' in c or '2 MB' in c for c in chips) and \
            not any('GB' in c for c in chips), chips
    asyncio.run(main())


# ---- U9 / U10: the My Hub table

class Hub(Page):
    def __init__(self, monkeypatch, rows) -> None:
        super().__init__(monkeypatch, '/t-hub-1213')
        self.rows = rows
        self.errors: list = []
        ident = SimpleNamespace(name='me', fullname='', avatar='', namespaces=['me'], token_role='', token_name='',
                                is_oauth=False, expires=None)
        monkeypatch.setattr(hub, 'whoami', lambda force=False: ident)
        monkeypatch.setattr(hub, 'list_namespace', lambda ns, kinds=hub.KINDS: list(self.rows))
        monkeypatch.setattr(dashboard, 'notify_error', lambda e, prefix='': self.errors.append(str(e)))
        monkeypatch.setattr(dashboard, '_last_namespace', None)

    async def open_hub(self) -> None:
        await self.open(dashboard.dashboard_page)
        self.table = self.find(ui.table)[0]
        await self.load()

    async def load(self) -> None:
        """What choosing the namespace does (NiceGUI starts the async handler on its own loop, which a test client
        does not have)."""
        ns_select = self.find(ui.select)[0]
        handler = ns_select._change_handlers[-1][0]
        with self.client:
            await handler()


def repo_rows() -> list:
    return [hub.RepoRow('model', f'me/m{i}', size=100 * i, updated=datetime(2026, 1, 1 + i, tzinfo=UTC))
            for i in range(4)]


def test_u9_a_favorite_keeps_the_ticked_repos(monkeypatch):
    page = Hub(monkeypatch, repo_rows())

    async def main():
        await page.open_hub()
        table = page.table
        assert len(table.rows) == 4
        table.selected[:] = [table.rows[0], table.rows[2]]
        await page.send(table, 'act', {'action': 'favorite', 'row': {'kind': 'model', 'id': 'me/m1'}})
        assert config.get().is_favorite('model', 'me/m1')
        assert sorted(r['id'] for r in table.selected) == ['me/m0', 'me/m2']
        assert [r['favorite'] for r in table.rows if r['id'] == 'me/m1'] == [True]  # the star is redrawn
    asyncio.run(main())


def test_u10_a_failed_refresh_keeps_the_rows(monkeypatch):
    page = Hub(monkeypatch, repo_rows())

    async def main():
        await page.open_hub()
        table = page.table
        assert len(table.rows) == 4

        def fail(ns, kinds=hub.KINDS):
            raise RuntimeError('Hub is down')
        monkeypatch.setattr(hub, 'list_namespace', fail)
        await page.press(page.find(ui.button, lambda b: b.props.get('icon') == 'refresh')[0])
        assert page.errors == ['Hub is down']
        assert len(table.rows) == 4
        assert 'loading' not in table.props
    asyncio.run(main())


def test_u10_a_failed_first_load_still_draws_the_empty_page(monkeypatch):
    page = Hub(monkeypatch, [])

    def fail(ns, kinds=hub.KINDS):
        raise RuntimeError('Hub is down')
    monkeypatch.setattr(hub, 'list_namespace', fail)

    async def main():
        await page.open_hub()
        table = page.table
        assert page.errors == ['Hub is down'] and table.rows == []
        assert [e.text for e in page.find(ui.label) if e.text.startswith('0 ')]  # the (empty) type tiles are there
    asyncio.run(main())


# ---- S1: date fill pushes the table at most twice a second

def test_s1_the_throttle_pushes_at_most_every_interval_and_always_last():
    now = [100]
    pushed: list = []
    throttle = browser.UpdateThrottle(lambda: pushed.append(now[0]), every=5, clock=lambda: now[0])
    throttle.flush()
    assert pushed == []  # nothing changed: nothing to send
    throttle.mark()  # the first change goes out at once
    for _ in range(4):  # four more within the interval
        now[0] += 1
        throttle.mark()
    assert pushed == [100]
    now[0] += 5  # 9 since the push
    throttle.mark()
    assert pushed == [100, 109]
    now[0] += 1
    throttle.mark()  # inside the new interval: held back
    assert len(pushed) == 2
    throttle.flush()  # the last one is always sent
    assert len(pushed) == 3
    throttle.flush()
    assert len(pushed) == 3


def test_s1_opening_a_big_folder_sends_the_table_twice_not_once_per_batch(monkeypatch):
    """Every batch of dates changed rows, and a changed row queues the whole table (~3 MB) for sending: a send per
    batch, six for a 3,000-date folder. The batches are now applied quietly and sent at most every half second."""
    page = Browse(monkeypatch, big_folder(10_000))
    sends: list = []

    async def main():
        await page.open_browser(settle=False)
        table = page.find(ui.table)[0]
        outbox = page.client.outbox
        real_batches = browser.run_date_batches

        async def spying(batches, gate, is_current, fetch, apply):
            outbox.updates.pop(table.id, None)  # the list itself was sent already

            def apply_then_send(dates):
                apply(dates)
                # the outbox sends a table that is queued before the next batch arrives (they are seconds apart)
                if outbox.updates.pop(table.id, None) is not None:
                    sends.append(sum(1 for r in table.rows if r['modified']))
            return await real_batches(batches, gate, is_current, fetch, apply_then_send)
        monkeypatch.setattr(browser, 'run_date_batches', spying)
        await page.settle()
        await asyncio.sleep(0.2)
        if outbox.updates.pop(table.id, None) is not None:  # the last push, after the final batch
            sends.append(sum(1 for r in table.rows if r['modified']))
        assert sum(1 for r in table.rows if r['modified']) == hub.DATES_LIMIT
    asyncio.run(main())
    assert page.fs.dates_batches == [500] * 6
    assert len(sends) <= 3, sends  # before: one per batch
    assert sends[-1] == hub.DATES_LIMIT  # the last send has every date


# ---- S2: pasted lines are looked up together

def test_s2_pasted_lines_are_looked_up_at_the_same_time_and_keep_their_order(monkeypatch):
    barrier = threading.Barrier(4)  # all four lookups must be in flight together, or this wait times out

    def source_from_text(line):
        barrier.wait(timeout=3)
        if line == 'bad/one':
            raise ValueError('not found')
        return f'source:{line}'
    monkeypatch.setattr(vast, 'source_from_text', source_from_text)
    added, bad = asyncio.run(vast_page.look_up_pasted(['a/one', 'bad/one', 'c/three', 'd/four']))
    assert added == ['source:a/one', 'source:c/three', 'source:d/four']
    assert bad == ['bad/one: not found']


def test_u10_a_failed_switch_to_another_namespace_does_not_show_the_old_rows(monkeypatch):
    # Review follow-up: keeping rows on a failed load is only right for the namespace those rows belong to.
    page = Hub(monkeypatch, repo_rows())

    async def main():
        await page.open_hub()
        table = page.table
        assert len(table.rows) == 4

        def fail(ns, kinds=hub.KINDS):
            raise RuntimeError('Hub is down')
        monkeypatch.setattr(hub, 'list_namespace', fail)
        ns_select = page.find(ui.select)[0]
        handlers, ns_select._change_handlers = ns_select._change_handlers, []
        with page.client:
            ns_select.options = ['me', 'someone-else']
            ns_select.value = 'someone-else'
        ns_select._change_handlers = handlers
        await page.load()
        assert page.errors == ['Hub is down']
        assert table.rows == []  # me's repos are not shown under someone-else's name
    asyncio.run(main())


# ================================================================ review round 2 (R1-R9)

def inside_dialog(slot) -> bool:
    """Whether ``slot`` belongs to an element inside a ``ui.dialog``: what is created there is deleted with it."""
    element = slot.parent
    while element is not None:
        if isinstance(element, ui.dialog):
            return True
        parent_slot = getattr(element, 'parent_slot', None)
        element = parent_slot.parent if parent_slot else None
    return False


async def press_in_slot(element) -> None:
    """``Page.press`` for a page that has another one."""
    fn = callback_of(element)
    with own_slot(element):
        r = fn()
        if inspect.isawaitable(r):
            await r


def item_with_text(page, text: str):
    return next(m for m in page.find(ui.menu_item)
                if any(isinstance(d, ui.label) and d.text.startswith(text) for d in m.descendants()))


SEND_CONN = vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='A 111 - RTX')


def vast_harness(monkeypatch):
    """The vast.ai page harness of the 1.8.3 tests (faked Remote and timers), with this file's finders."""
    from test_vast_183 import PageHarness

    class Harness(PageHarness):
        def dialogs(self) -> list:
            return self.find(ui.dialog)

        def button(self, text: str):
            found = self.find(ui.button, lambda e: e.text == text)
            return found[0] if found else None
    return Harness(monkeypatch)


# ---- R1: the Send dialog's on_started runs outside the dialog

def test_r1_send_calls_on_started_after_the_dialog_is_gone(monkeypatch, no_ui_warnings):
    page = vast_harness(monkeypatch)
    monkeypatch.setattr(vast, 'list_source_files', lambda s: [('w.bin', 10, 'w.bin', {})])
    monkeypatch.setattr(vast, 'hf_token', lambda: '')
    monkeypatch.setattr(vast, 'start_transfer', lambda plan, path, mode, title, conn, send_token: {'id': 'j1'})
    seen: list = []

    def started() -> None:  # what send_basket's does: a timer, made in whatever slot this runs in
        seen.append((inside_dialog(ui.context.slot), dialog.is_deleted))

    async def main():
        nonlocal dialog
        vast.save_attached(SEND_CONN)
        page.client = Client(ui.page('/t-r1-send'))

        async def send():
            with page.client:
                await vast_page.send_dialog([vast.Source('model', 'u/m')], on_started=started)
        task = asyncio.ensure_future(send())
        await asyncio.sleep(0.05)
        await page.settle()
        dialog = page.dialogs()[0]
        send_btn = page.button('Send')
        assert send_btn.enabled
        await press_in_slot(send_btn)
        await task
        assert page.follows == ['j1'] and dialog.is_deleted
        assert seen == [(False, True)], 'on_started ran inside the Send dialog, whose deletion kills what it makes'
    dialog = None
    asyncio.run(main())


# ---- R2: the reload after a save is not scheduled from inside the preview dialog

def test_r2_the_reload_after_a_save_is_made_outside_the_preview(monkeypatch, no_ui_warnings):
    page = Browse(monkeypatch, [hub.Entry('notes.txt', False, size=5, raw=object())], files={'notes.txt': b'hello'})
    made: list = []
    page_timer = ui.timer

    def timer(interval, cb, once=False, **kw):
        made.append((interval, inside_dialog(ui.context.slot)))
        return page_timer(interval, cb, once=once, **kw)
    monkeypatch.setattr(ui, 'timer', timer)

    async def main():
        await page.open_browser()
        with own_slot(page.table):
            await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview',
                                                                             'row': {'path': 'notes.txt'}}))
        await page.press(page.button('Edit'))
        page.find(ui.codemirror)[0].value = 'hello world'
        made.clear()
        saving = asyncio.ensure_future(press_in_slot(page.button('Save')))
        await asyncio.sleep(0.15)
        commit = next(d for d in page.dialogs() if any(isinstance(c, ui.input) and c.props.get('label') == 'Commit message'
                                                       for c in d.descendants()))
        await page.close(commit, True)
        await saving
        assert [w[0] for w in page.fs.writes] == ['notes.txt']
        reload = [inside for interval, inside in made if interval in (0.05, 0.3)]
        assert reload == [False, False], 'the timers of the reload were made inside the preview dialog'
        await page.settle()
    asyncio.run(main())


# ---- R3: the vast.ai folder picker does nothing once it is closed

def test_r3_a_closed_vast_folder_picker_lists_nothing(monkeypatch, no_ui_warnings):
    page = vast_harness(monkeypatch)

    async def main():
        page.client = Client(ui.page('/t-r3-picker'))

        async def pick():
            with page.client:
                return await vast_page.pick_vast_folder('/workspace', conn=SEND_CONN)
        task = asyncio.ensure_future(pick())
        await asyncio.sleep(0.05)
        page.dialogs()[0].submit(None)  # closed before the first listing (the timer) started
        assert await task is None
        await page.settle()
        assert not [c for c in page.calls if c[0] == 'ls']
    asyncio.run(main())


def test_r3_a_folder_made_after_the_picker_was_closed_is_not_opened(monkeypatch, no_ui_warnings):
    page = vast_harness(monkeypatch)

    async def main():
        page.client = Client(ui.page('/t-r3-new-folder'))

        async def closes_the_picker(*args, **kw):
            page.dialogs()[0].submit(None)
            await asyncio.sleep(0.1)  # the picker is deleted meanwhile
            return 'made'
        monkeypatch.setattr(vast_page, 'prompt', closes_the_picker)

        async def pick():
            with page.client:
                return await vast_page.pick_vast_folder('/workspace', conn=SEND_CONN)
        task = asyncio.ensure_future(pick())
        await asyncio.sleep(0.05)
        await page.settle()
        listings = len([c for c in page.calls if c[0] == 'ls'])
        assert listings == 1
        await press_in_slot(page.button('New folder'))
        assert await task is None
        await page.settle()
        assert len([c for c in page.calls if c[0] == 'ls']) == listings
    asyncio.run(main())


# ---- R4: closing the Sync dialog by cancelling its task still cleans up

def test_r4_a_sync_dialog_whose_wait_is_cancelled_is_cleaned_up(monkeypatch, no_ui_warnings):
    page = Browse(monkeypatch, [], files={})
    page.fs.is_bucket = True

    async def main():
        await page.open(browser.browse_page, 'bucket', 'u', 'r')
        task = asyncio.ensure_future(press_in_slot(item_with_text(page, 'Sync a folder')))
        await asyncio.sleep(0.1)
        dialog = page.dialogs()[-1]
        task.cancel()  # the tab went away
        with pytest.raises(asyncio.CancelledError):
            await task
        assert dialog.is_deleted
    asyncio.run(main())


# ---- R5: a folder picked after the dialog was closed is dropped

@pytest.mark.parametrize('bucket', [True, False])
def test_r5_a_local_folder_picked_after_the_dialog_was_closed_is_dropped(monkeypatch, no_ui_warnings, bucket):
    page = Browse(monkeypatch, [], files={})
    page.fs.is_bucket = bucket

    async def closes_the_dialog(mode, title=None, start=None):
        page.dialogs()[-1].submit(None)
        await asyncio.sleep(0.1)  # the dialog is deleted meanwhile
        return ['/picked']
    monkeypatch.setattr(browser, 'pick_local', closes_the_dialog)

    async def main():
        await page.open(browser.browse_page, 'bucket' if bucket else 'model', 'u', 'r')
        task = asyncio.ensure_future(press_in_slot(item_with_text(page, 'Sync a folder' if bucket
                                                                  else 'Push a whole folder')))
        await asyncio.sleep(0.1)
        dialog = page.dialogs()[-1]
        local = next(i for i in dialog.descendants() if isinstance(i, ui.input) and i.props.get('label') == 'Local folder')
        browse = next(b for b in dialog.descendants() if isinstance(b, ui.button) and b.props.get('icon') == 'folder_open')
        await press_in_slot(browse)
        await task
        assert dialog.is_deleted and local.value == ''
    asyncio.run(main())


def test_r5_a_folder_made_in_a_closed_remote_picker_is_not_opened(monkeypatch, no_ui_warnings):
    from rulz_hf_manager.ui import pickers
    page = Page(monkeypatch, '/t-r5-remote')
    spinners: list = []
    spinner = ui.spinner
    monkeypatch.setattr(ui, 'spinner', lambda *a, **kw: spinners.append(1) or spinner(*a, **kw))  # one per show()

    async def closes_the_picker(*args, **kw):
        page.dialogs()[0].submit(None)
        await asyncio.sleep(0.1)
        return 'made'
    monkeypatch.setattr(common, 'prompt', closes_the_picker)

    async def main():
        page.client = Client(ui.page(page.path))

        async def pick():
            with page.client:
                return await pickers.pick_remote_folder(FakeFS([]), '')
        task = asyncio.ensure_future(pick())
        await asyncio.sleep(0.1)
        assert len(spinners) == 1
        await press_in_slot(page.button('New folder'))
        assert await task is None
        assert len(spinners) == 1  # the picker that is gone does not show the new folder
    asyncio.run(main())


def test_r5_a_late_scan_error_of_a_closed_local_picker_is_not_shown(monkeypatch):
    from rulz_hf_manager.ui import pickers
    gate = threading.Event()
    scans: list = []
    errors: list = []

    def scan(path, folders_only, hidden):
        scans.append(path)
        if len(scans) >= 2:
            gate.wait(5)
            raise OSError('late error')
        return []
    monkeypatch.setattr(pickers, '_scan', scan)
    monkeypatch.setattr(pickers, 'quick_locations', lambda: [])
    monkeypatch.setattr(pickers, 'notify_error', lambda e, prefix='': errors.append(str(e)))
    page = Page(monkeypatch, '/t-r5-late-error')

    async def main():
        page.client = Client(ui.page(page.path))

        async def open_picker():
            with page.client:
                return await pickers.pick_local('folder', 'Pick', Path('.').resolve())
        task = asyncio.ensure_future(open_picker())
        await asyncio.sleep(0.2)
        dialog = page.dialogs()[0]
        refresh = [b for b in dialog.descendants() if isinstance(b, ui.button) and b.props.get('icon') == 'refresh'][0]
        slow = asyncio.ensure_future(page.press(refresh))
        await asyncio.sleep(0.1)
        dialog.submit(None)
        assert await task is None and dialog.is_deleted
        gate.set()
        await slow
        assert errors == []
    asyncio.run(main())


# ---- R6: cancelling an upload through the browser removes its staging folder off the event loop

def test_r6_the_staging_folder_of_a_cancelled_upload_is_removed_in_a_worker_thread(monkeypatch):
    import shutil
    page = Browse(monkeypatch, [], files={})
    removed: list = []
    real_rmtree = shutil.rmtree

    def rmtree(path, *args, **kw):
        if 'rulz-hf-up-' in str(path):
            removed.append((str(path), threading.get_ident()))
        return real_rmtree(path, *args, **kw)
    monkeypatch.setattr(shutil, 'rmtree', rmtree)

    async def main():
        await page.open_browser()
        loop_thread = threading.get_ident()
        task = asyncio.ensure_future(press_in_slot(item_with_text(page, 'Drag & drop files')))
        await asyncio.sleep(0.1)
        page.dialogs()[-1].submit(False)  # Cancel
        await task
        assert len(removed) == 1 and not Path(removed[0][0]).exists()
        assert removed[0][1] != loop_thread, 'the folder was removed on the event loop'
    asyncio.run(main())


# ---- R7 / R8: the My Hub table sends keys, and unticking is not quadratic

def test_r7_the_my_hub_table_selects_by_row_keys(monkeypatch):
    page = Hub(monkeypatch, repo_rows())

    async def main():
        await page.open_hub()
        table = page.table
        assert isinstance(table, common.KeySelectTable) and table.props['row-key'] == 'key'
        listener = next(l for l in table._event_listeners.values() if l.type == 'selection')
        assert 'rows' not in listener.args[0], 'select-all would send every row back (over the 1 MB limit)'
        await page.send(table, 'selection', {'added': True, 'keys': [r['key'] for r in table.rows]})
        assert len(table.selected) == 4
    asyncio.run(main())


def test_r8_unticking_select_all_is_linear_and_does_not_build_the_row_map(monkeypatch):
    class CountingKeys(list):
        contains = 0

        def __contains__(self, item):
            CountingKeys.contains += 1
            return super().__contains__(item)

    row_reads: list = []
    rows_property = ui.table.rows
    monkeypatch.setattr(common.KeySelectTable, 'rows',
                        property(lambda self: (row_reads.append(1), rows_property.fget(self))[1], rows_property.fset))

    async def main():
        rows = [{'path': f'folder/shard_{i:05d}-of-10000.safetensors'} for i in range(10_000)]
        with Client(ui.page('/t-r8')):
            table = common.KeySelectTable(columns=[{'name': 'path', 'label': 'p', 'field': 'path'}], rows=rows,
                                          row_key='path', selection='multiple')
        listener = next(l for l in table._event_listeners.values() if l.type == 'selection')
        keys = [r['path'] for r in rows]
        table._handle_event({'listener_id': listener.id, 'args': {'added': True, 'keys': keys}})
        assert len(table.selected) == 10_000
        row_reads.clear()
        started = time.perf_counter()
        table._handle_event({'listener_id': listener.id, 'args': {'added': False, 'keys': CountingKeys(keys)}})
        elapsed = time.perf_counter() - started
        assert table.selected == []
        assert CountingKeys.contains == 0, 'every selected row was searched for in the key list (O(n^2))'
        assert not row_reads, 'the key -> row map was built for an unselect'
        assert elapsed < 0.3
    asyncio.run(main())


# ---- R9: a huge paste does not flood the shared worker pool

def test_r9_pasted_lines_are_looked_up_at_most_eight_at_a_time(monkeypatch):
    state = {'now': 0, 'most': 0}

    async def io_bound(fn, *args, **kw):
        state['now'] += 1
        state['most'] = max(state['most'], state['now'])
        await asyncio.sleep(0.01)
        try:
            return fn(*args)
        finally:
            state['now'] -= 1

    def source_from_text(line):
        if line.startswith('bad'):
            raise ValueError('not found')
        return f'source:{line}'
    monkeypatch.setattr(run, 'io_bound', io_bound)
    monkeypatch.setattr(vast, 'source_from_text', source_from_text)
    lines = [f'{"bad" if n % 7 == 3 else "ok"}/{n}' for n in range(60)]
    added, bad = asyncio.run(vast_page.look_up_pasted(lines))
    assert 2 <= state['most'] <= 8
    assert added == [f'source:{l}' for l in lines if not l.startswith('bad')]
    assert bad == [f'{l}: not found' for l in lines if l.startswith('bad')]
