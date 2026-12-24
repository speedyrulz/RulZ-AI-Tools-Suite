"""Regression tests for three open items of 1.9.0: the vast.ai page tabs share one transfer-list call per instance (O1),
the local file picker sends a bounded, slim list to the browser (O2), and the first-start look dialog is deleted once
it is hidden (O3). Nothing here touches the network, a token, vast.ai or a GPU."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest
from nicegui import app, ui

from rulz_hf_manager import config, vast
from rulz_hf_manager.ui import pickers, theme

from test_audit_1213_ui import Page, events_expect_args, own_slot
from test_vast_183 import A, B, PageHarness


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')
    monkeypatch.setattr(app.config, 'dark', None, raising=False)  # save_look sets it: undone afterwards


@pytest.fixture(autouse=True)
def fresh_job_share():
    getattr(vast, '_jobs_shared', {}).clear()  # what an earlier test fetched must not be reused here
    yield


# ---------------------------------------------------------------- O1: the tabs share the transfer list

class CountingRemote:
    """vast.Remote without ssh: counts the 'jobs' calls; each answers with its own number."""
    calls: list = []
    gate: threading.Event | None = None
    fail = False

    def __init__(self, conn):
        self.conn = conn

    def call(self, cmd, timeout=90, **args):
        assert cmd == 'jobs'
        CountingRemote.calls.append(self.conn)
        n = len(CountingRemote.calls)
        if CountingRemote.gate is not None:
            CountingRemote.gate.wait(5)
        if CountingRemote.fail:
            raise vast.VastError('ssh failed')
        return {'jobs': [{'id': f'call{n}', 'state': 'running'}]}


@pytest.fixture
def counting(monkeypatch):
    CountingRemote.calls, CountingRemote.gate, CountingRemote.fail = [], None, False
    monkeypatch.setattr(vast, 'Remote', CountingRemote)
    return CountingRemote


def wait_for_call(remote) -> None:
    deadline = time.monotonic() + 3
    while not remote.calls and time.monotonic() < deadline:
        time.sleep(0.01)


def ids(r: dict) -> list:
    return [j['id'] for j in r['jobs']]


def test_o1_a_timer_refresh_within_the_window_reuses_the_result(counting):
    first = vast.shared_jobs(A, fresh=True)
    second = vast.shared_jobs(A)  # another tab's timer
    third = vast.shared_jobs(A)
    assert len(counting.calls) == 1 and ids(first) == ids(second) == ids(third) == ['call1']
    second['jobs'].clear()  # a tab changing its copy does not change the others'
    assert ids(vast.shared_jobs(A)) == ['call1']


def test_o1_a_timer_refresh_after_the_window_calls_again(counting, monkeypatch):
    vast.shared_jobs(A)
    monkeypatch.setattr(vast, 'JOBS_SHARE_SECONDS', 0.0)
    vast.shared_jobs(A)
    assert len(counting.calls) == 2


def test_o1_an_explicit_refresh_always_makes_a_new_call(counting):
    vast.shared_jobs(A)
    fresh = vast.shared_jobs(A, fresh=True)
    assert len(counting.calls) == 2 and ids(fresh) == ['call2']
    assert ids(vast.shared_jobs(A)) == ['call2']  # and refreshed what the timers share


def test_o1_two_timers_at_once_share_the_call_that_is_running(counting):
    counting.gate = threading.Event()
    out: list = []
    threads = [threading.Thread(target=lambda: out.append(vast.shared_jobs(A))) for _ in range(2)]
    threads[0].start()
    wait_for_call(counting)
    threads[1].start()
    time.sleep(0.2)  # the second one has joined by now
    counting.gate.set()
    for t in threads:
        t.join(5)
    assert len(counting.calls) == 1 and [ids(r) for r in out] == [['call1'], ['call1']]


def test_o1_an_explicit_refresh_does_not_join_a_call_that_began_earlier(counting):
    counting.gate = threading.Event()
    out: dict = {}
    old = threading.Thread(target=lambda: out.setdefault('old', vast.shared_jobs(A)))
    old.start()
    wait_for_call(counting)
    new = threading.Thread(target=lambda: out.setdefault('new', vast.shared_jobs(A, fresh=True)))
    new.start()
    time.sleep(0.2)
    counting.gate.set()
    old.join(5)
    new.join(5)
    assert len(counting.calls) == 2 and ids(out['new']) == ['call2']


def test_o1_another_address_does_not_share_and_errors_are_not_kept(counting):
    vast.shared_jobs(A)
    vast.shared_jobs(B)
    moved = vast.Conn(host=A.host, port=A.port + 1, route='direct', instance_id=A.instance_id, label=A.label)
    vast.shared_jobs(moved)
    assert len(counting.calls) == 3
    other = vast.Conn(host='3.3.3.3', port=40003, route='direct', instance_id=333, label='C')
    counting.fail = True
    with pytest.raises(vast.VastError):
        vast.shared_jobs(other)
    counting.fail = False
    assert ids(vast.shared_jobs(other)) == ['call5']  # the failed call left nothing behind: a new call, not a replay


def test_o1_the_page_timer_reuses_what_a_refresh_just_fetched(monkeypatch):
    running = {'id': 'a1', 'title': 'u/a', 'state': 'running', 'files_done': 0, 'files_total': 2, 'dest': '/w'}
    page = PageHarness(monkeypatch, jobs={111: [running]})

    def jobs_calls():
        return [c for c in page.calls if c[0] == 'jobs']

    async def main():
        vast.save_attached(A)
        await page.open('/t-o1-share')
        assert len(jobs_calls()) == 1
        await page.tick('auto_refresh')
        await page.tick('auto_refresh')
        assert len(jobs_calls()) == 1  # the timers used the result the page's own load just fetched
        refresh = [b for b in page.find(page.ui.button) if b.props.get('icon') == 'refresh'][-1]  # the transfers card's
        await page.press(refresh)
        assert len(jobs_calls()) == 2  # a button always asks the instance
        await page.tick('auto_refresh')
        assert len(jobs_calls()) == 2
    asyncio.run(main())



def test_o1_a_failed_fresh_call_drops_what_was_kept(counting):
    # Codex review: a Cancel whose fresh look fails must not leave the list from before it for other tabs to reuse.
    assert ids(vast.shared_jobs(A)) == ['call1']
    counting.fail = True
    with pytest.raises(vast.VastError):
        vast.shared_jobs(A, fresh=True)
    counting.fail = False
    assert ids(vast.shared_jobs(A)) == ['call3']  # a new call, not call1 again

# ---------------------------------------------------------------- O2: the local picker's rows

def make_files(folder: Path, n: int) -> None:
    for i in range(n):
        (folder / f'file-{i:05d}.bin').write_bytes(b'x')


def test_o2_a_row_holds_only_what_the_table_uses(tmp_path):
    (tmp_path / 'sub').mkdir()
    make_files(tmp_path, 1)
    rows = pickers._scan(tmp_path, False, True)
    folder, file = rows
    assert folder['is_dir'] and 'icon' not in folder and 'size' not in folder
    assert not file['is_dir'] and file['size'] == 1 and 'icon' not in file
    assert {'path', 'name', 'is_dir', 'modified', 'created'} <= set(file)


async def open_picker(page, monkeypatch, scan=None, mode='any'):
    monkeypatch.setattr(pickers, 'quick_locations', lambda: [])
    if scan:
        monkeypatch.setattr(pickers, '_scan', scan)
    from nicegui import Client
    page.client = Client(ui.page(page.path))

    async def run_picker():
        with page.client:
            return await pickers.pick_local(mode, 'Pick', Path('.').resolve())
    task = asyncio.ensure_future(run_picker())
    await asyncio.sleep(0.3)
    dialog = page.dialogs()[0]
    table = next(e for e in dialog.descendants() if isinstance(e, ui.table))
    search = next(e for e in dialog.descendants() if isinstance(e, ui.input) and e.props.get('placeholder') == 'Filter...')
    return task, dialog, table, search


async def type_filter(page, search, text: str) -> None:
    """Type into the Filter box and run its change handlers (a test client has no server loop to run them)."""
    from nicegui.events import ValueChangeEventArguments
    with own_slot(search):
        search.value = text
        for handler, _ in list(search._change_handlers):
            r = handler(ValueChangeEventArguments(sender=search, client=search.client, value=text,
                                                  previous_value=None))
            if asyncio.iscoroutine(r):
                await r


def notes(dialog) -> list:
    return [e.text for e in dialog.descendants() if isinstance(e, ui.label) and e.text.startswith('Showing')
            and e.visible]


def test_o2_a_big_folder_sends_only_the_first_rows_and_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(pickers, 'ROW_LIMIT', 50, raising=False)
    (tmp_path / 'sub').mkdir()
    make_files(tmp_path, 120)
    real = pickers._scan
    page = Page(monkeypatch, '/t-o2-big')

    async def main():
        task, dialog, table, search = await open_picker(page, monkeypatch, lambda p, f, h: real(tmp_path, f, h))
        assert len(table.rows) == 50 and table.rows[0]['name'] == 'sub'  # folders first, then by name
        assert table.rows[1]['name'] == 'file-00000.bin' and table.rows[-1]['name'] == 'file-00048.bin'
        assert notes(dialog) == ['Showing 50 of 121 items: type in Filter to narrow them']
        dialog.submit(None)
        await task
    asyncio.run(main())


def test_o2_the_filter_of_a_big_folder_finds_a_file_beyond_the_limit_and_keeps_ticked_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(pickers, 'ROW_LIMIT', 50, raising=False)
    make_files(tmp_path, 120)
    real = pickers._scan
    page = Page(monkeypatch, '/t-o2-filter')

    async def main():
        task, dialog, table, search = await open_picker(page, monkeypatch, lambda p, f, h: real(tmp_path, f, h))
        ticked = table.rows[3]
        table.selected.append(ticked)
        await type_filter(page, search, 'file-00099')
        names = [r['name'] for r in table.rows]
        assert 'file-00099.bin' in names and len(names) <= 2
        assert [r['path'] for r in table.selected] == [ticked['path']]  # still ticked, though out of the list
        assert notes(dialog) == []
        await type_filter(page, search, '')
        assert len(table.rows) == 50 and len(notes(dialog)) == 1
        dialog.submit(None)
        await task
    asyncio.run(main())



def test_o2_a_big_folder_is_cut_in_the_order_the_table_sorts(monkeypatch, tmp_path):
    # Codex review: sorting by Size must show the biggest file of the whole folder, not of the first names.
    monkeypatch.setattr(pickers, 'ROW_LIMIT', 50, raising=False)
    make_files(tmp_path, 120)
    (tmp_path / 'file-00110.bin').write_bytes(b'x' * 100)
    real = pickers._scan
    page = Page(monkeypatch, '/t-o2-sort')

    async def main():
        task, dialog, table, search = await open_picker(page, monkeypatch, lambda p, f, h: real(tmp_path, f, h))
        assert 'file-00110.bin' not in [r['name'] for r in table.rows]
        table._props['pagination'] = {'rowsPerPage': 0, 'sortBy': 'size', 'descending': True}
        from nicegui.events import ValueChangeEventArguments
        with own_slot(table):
            for handler in list(table._pagination_change_handlers):
                r = handler(ValueChangeEventArguments(sender=table, client=table.client, value=table.pagination,
                                                      previous_value=None))
                if asyncio.iscoroutine(r):
                    await r
        await asyncio.sleep(0.05)
        assert table.rows[0]['name'] == 'file-00110.bin' and len(table.rows) == 50
        dialog.submit(None)
        await task
    asyncio.run(main())


def test_o2_the_filter_of_a_big_folder_matches_dates_too(monkeypatch):
    # Codex review: the table's own filter matches the dates it shows; the server-side one must too.
    monkeypatch.setattr(pickers, 'ROW_LIMIT', 50, raising=False)
    rows = [{'path': f'/d/f{i:05d}', 'name': f'f{i:05d}', 'is_dir': False, 'size': 1,
             'modified': '2020-01-01 10:00' if i == 99 else '2024-05-05 10:00', 'created': ''} for i in range(120)]
    page = Page(monkeypatch, '/t-o2-date')

    async def main():
        task, dialog, table, search = await open_picker(page, monkeypatch, lambda p, f, h: [dict(r) for r in rows])
        await type_filter(page, search, '2020-01-01')
        assert [r['name'] for r in table.rows] == ['f00099']
        dialog.submit(None)
        await task
    asyncio.run(main())

def test_o2_the_default_limit_is_5000_rows(monkeypatch):
    rows = [{'path': f'/d/f{i:05d}', 'name': f'f{i:05d}', 'is_dir': False, 'size': 1, 'modified': '', 'created': ''}
            for i in range(6000)]
    page = Page(monkeypatch, '/t-o2-default')

    async def main():
        task, dialog, table, search = await open_picker(page, monkeypatch, lambda p, f, h: list(rows))
        assert len(table.rows) == 5000
        assert notes(dialog) == ['Showing 5,000 of 6,000 items: type in Filter to narrow them']
        dialog.submit(None)
        await task
    asyncio.run(main())


def test_o2_a_small_folder_is_unchanged(monkeypatch, tmp_path):
    make_files(tmp_path, 30)
    real = pickers._scan
    page = Page(monkeypatch, '/t-o2-small')

    async def main():
        task, dialog, table, search = await open_picker(page, monkeypatch, lambda p, f, h: real(tmp_path, f, h))
        assert len(table.rows) == 30 and notes(dialog) == []
        await type_filter(page, search, 'file-00007')
        assert len(table.rows) == 30  # the table filters these in the browser
        dialog.submit(None)
        await task
    asyncio.run(main())


# ---------------------------------------------------------------- O3: the look dialog is deleted

def hide(page, dialog) -> None:
    """The browser says the dialog is hidden: every 'hide' listener runs."""
    from nicegui import events
    for listener in [l for l in dialog._event_listeners.values() if l.type == 'hide']:
        with own_slot(dialog):
            fn = listener.handler
            fn(events.GenericEventArguments(sender=dialog, client=dialog.client, args=None)) \
                if events_expect_args(fn) else fn()


@pytest.mark.parametrize('continued, light', [(True, True), (False, False)])
def test_o3_the_look_dialog_is_deleted_after_it_hides(monkeypatch, continued, light):
    page = Page(monkeypatch, '/t-o3-look')

    async def main():
        from nicegui import Client
        page.client = Client(ui.page(page.path))
        with page.client:
            look = theme.PageLook()
            theme.choose_look(look)
        dialog = page.dialogs()[0]
        if continued:
            cards = [c for c in dialog.descendants() if isinstance(c, ui.column) and 'rz-look' in c.classes]
            light_card = cards[1]
            handler = next(l for l in light_card._event_listeners.values() if l.type == 'click').handler
            with own_slot(light_card):
                handler(None)
            await page.press(page.button('Continue'))
        hide(page, dialog)
        await page.settle()
        assert dialog.is_deleted
        assert not page.find(ui.dialog)
        assert (config.get().dark_mode == 'light') is light and config.get().look_chosen
    asyncio.run(main())
