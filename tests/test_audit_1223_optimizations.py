"""Regression tests for the 2026-12-23 audit of wasted work: requests sent twice, ssh logins nobody needed, temp files
kept too long, table and job-list data sent for nothing. No network, token, vast.ai or GPU."""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
import threading
import time
import types
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile
from nicegui import Client, ui

from rulz_hf_manager import config, hub, platform_utils, vast
from rulz_hf_manager.jobs import Job
from rulz_hf_manager.ui import browser, common, pickers, vast_page
from test_audit_1213_ui import Browse, Page, event, fresh_settings, fresh_warnings, own_slot  # noqa: F401 (fixtures)
from test_ui_new_look import _frame_of
from test_audit_1222_ui import dest_box, open_send, send_page
from test_vast_183 import A, PageHarness

NS = types.SimpleNamespace


# ---------------------------------------------------------------- downloads through the browser

def test_only_the_zip_is_left_of_a_download(monkeypatch, tmp_path):
    fs = hub.RepoFS('model', 'u/m')

    def download(entries, root, *a, **k):
        for n in ('a.bin', 'b.bin'):
            (Path(root) / 'loras').mkdir(parents=True, exist_ok=True)
            (Path(root) / 'loras' / n).write_bytes(os.urandom(200_000))
    monkeypatch.setattr(fs, 'download', download)
    path, name = fs.download_to_temp([hub.Entry('loras', True)])
    try:
        left = [p for p in path.parent.rglob('*') if p.is_file()]
        assert left == [path] and name.endswith('.zip')
        with zipfile.ZipFile(path) as zf:
            assert len(zf.namelist()) == 2 and zf.testzip() is None
    finally:
        hub.shutil.rmtree(path.parent, ignore_errors=True)


def test_an_expired_download_is_deleted_while_the_app_just_runs(monkeypatch, tmp_path):
    swept = []

    async def sweep(now):
        swept.append(now)
    monkeypatch.setattr(browser, '_sweep_downloads_off_loop', sweep)
    monkeypatch.setattr(browser, '_temp_downloads', {})
    asyncio.run(browser._sweep_while_running())
    assert not swept  # nothing waits: no thread is started for it
    monkeypatch.setattr(browser, '_temp_downloads', {'t': object()})
    asyncio.run(browser._sweep_while_running())
    assert len(swept) == 1


# ---------------------------------------------------------------- repo -> bucket in one batch

class CountingApi(HfApi):
    """The real library with its requests replaced: what copy_files sends is what huggingface_hub itself decides."""

    def __init__(self, files: dict) -> None:
        super().__init__(token=False)
        self.files, self.requests, self.copies, self.one_by_one = files, 0, [], []

    def get_bucket_paths_info(self, bucket_id, paths, **k):
        self.requests += 1
        return iter([])

    def list_bucket_tree(self, bucket_id, **k):
        self.requests += 1
        return iter([])

    def get_paths_info(self, repo_id, paths, *, repo_type=None, revision=None, **k):
        self.requests += 1
        assert len(paths) <= 500
        return [RepoFile(path=p, size=1, oid='0', xetHash=self.files[p]) for p in paths if p in self.files]

    def list_repo_tree(self, *a, **k):
        raise AssertionError('no request in a test')

    def batch_bucket_files(self, bucket_id, *, copy=None, **k):
        self.requests += 1
        self.copies += copy or []

    def copy_files(self, source, destination, **k):
        self.one_by_one.append(source)
        return super().copy_files(source, destination, **k)


@pytest.mark.parametrize('kind', ['model', 'dataset', 'space'])
@pytest.mark.parametrize('dest', ['', 'backup/x'])
def test_ticked_files_go_to_a_bucket_in_one_batch_with_the_librarys_own_operations(monkeypatch, kind, dest):
    files = {f'sub/f{i}.bin': f'xet{i}' for i in range(100)}
    entries = [hub.Entry(p, False, size=1) for p in files]
    ours, theirs = CountingApi(files), CountingApi(files)
    monkeypatch.setattr(hub, 'api', lambda: ours)
    hub.RepoFS(kind, 'u/m').copy_to(entries, 'bucket', 'u/b', dest)
    monkeypatch.setattr(hub, 'api', lambda: theirs)
    for e in entries:  # one file goes the way every file went before
        hub.RepoFS(kind, 'u/m').copy_to([e], 'bucket', 'u/b', dest)
    assert len(ours.copies) == 100 and sorted(ours.copies) == sorted(theirs.copies)
    assert not ours.one_by_one and len(theirs.one_by_one) == 100
    assert ours.requests <= 3 and theirs.requests >= 200


def test_a_file_without_a_xet_hash_and_a_folder_still_go_through_copy_files(monkeypatch):
    calls, batches = [], []
    monkeypatch.setattr(hub, 'api', lambda: NS(
        get_paths_info=lambda repo, paths, **k: [NS(path='a.bin', xet_hash='xa'), NS(path='b.json', xet_hash=None)],
        batch_bucket_files=lambda b, copy: batches.append(copy),
        copy_files=lambda s, d: calls.append(s), get_bucket_paths_info=lambda b, p: []))
    job = Job(1, 'copy')
    hub.RepoFS('model', 'u/m').copy_to(
        [hub.Entry('sub', True), hub.Entry('a.bin', False), hub.Entry('b.json', False), hub.Entry('gone.bin', False)],
        'bucket', 'u/b', 'd', job=job)
    assert batches == [[('model', 'u/m', 'xa', 'd/a.bin')]]
    # b.json is copied, and gone.bin still gives the library's own error
    assert calls == ['hf://u/m/sub/', 'hf://u/m/b.json', 'hf://u/m/gone.bin']


# ---------------------------------------------------------------- who am I

@pytest.fixture
def asked(monkeypatch):
    """whoami asks a Hub that answers when ``gate`` opens; ``asked.n`` counts the requests."""
    state = NS(n=0, gate=threading.Event(), error=None)

    def ask():
        state.n += 1
        assert state.gate.wait(10)
        if state.error:
            raise state.error
        return hub.Identity(name=f'u{state.n}')
    monkeypatch.setattr(hub, '_ask_identity', ask)
    monkeypatch.setattr(hub, 'configured_token', lambda: 'hf_test')
    monkeypatch.setattr(hub, 'token_source', lambda: 'settings')
    hub.forget_identity()
    yield state
    hub.forget_identity()


def together(n: int) -> tuple[list, list]:
    out: list = []

    def one():
        try:
            out.append(hub.whoami())
        except Exception as e:  # noqa: BLE001
            out.append(e)
    threads = [threading.Thread(target=one) for _ in range(n)]
    for t in threads:
        t.start()
    time.sleep(0.15)
    return threads, out


def join(threads: list) -> None:
    for t in threads:
        t.join(10)
        assert not t.is_alive()


def test_callers_at_the_same_time_share_one_whoami_request(asked):
    threads, out = together(4)
    asked.gate.set()
    join(threads)
    assert asked.n == 1 and [i.name for i in out] == ['u1'] * 4
    assert hub.whoami().name == 'u1' and asked.n == 1  # cached
    assert hub.whoami(force=True).name == 'u2' and hub.whoami().name == 'u2'


def test_a_failed_whoami_reaches_every_caller_and_is_asked_again_later(asked):
    asked.error = OSError('offline')
    threads, out = together(3)
    asked.gate.set()
    join(threads)
    assert asked.n == 1 and all(e is asked.error for e in out) and len(out) == 3
    asked.error = None
    assert hub.whoami().name == 'u2'


def test_an_answer_from_before_the_login_changed_is_not_kept(asked):
    threads, out = together(1)
    hub.forget_identity()
    asked.gate.set()
    join(threads)
    assert out[0].name == 'u1' and hub.whoami().name == 'u2'


# ---------------------------------------------------------------- My Hub's four listings

def namespace_api(monkeypatch, listing):
    monkeypatch.setattr(hub, 'api', lambda: NS(
        list_models=lambda **k: listing('model'), list_datasets=lambda **k: listing('dataset'),
        list_spaces=lambda **k: listing('space'), list_buckets=lambda *a, **k: listing('bucket')))


def test_the_four_listings_run_at_the_same_time_and_the_first_error_is_kept(monkeypatch):
    barrier = threading.Barrier(4)

    def listing(kind):
        barrier.wait(10)  # breaks unless all four are asked together
        time.sleep(0.05 if kind == 'model' else 0)  # the first kind answers last
        raise RuntimeError(kind)
    namespace_api(monkeypatch, listing)
    with pytest.raises(RuntimeError, match='model'):
        hub.list_namespace('someone')


# ---------------------------------------------------------------- where a selected file goes

def old_rel(f, selection):
    """The rule as it was before the lookup."""
    for e in selection:
        if f.path == e.path or (e.is_dir and f.path.startswith(e.path + '/')):
            return f.path[len(e.parent) + 1:] if e.parent else f.path
    return f.name


def test_the_path_lookup_gives_the_same_answer_as_the_comparison():
    E = hub.Entry
    selections = [
        [E('a', True)], [E('x/a', True), E('x/a/b', True)], [E('x/a/b', True), E('x/a', True)],
        [E('x/a/b/f', False), E('x/a', True)], [E('x/a', True), E('x/a/b/f', False)], [E('x/a', False)], [],
    ]
    files = [E(p, False) for p in ('a', 'a/f', 'a/b/f', 'ab/f', 'x/a', 'x/a/f', 'x/a/b/f', 'x/ab/f', 'f', 'q/w/e')]
    for sel in selections:
        assert hub._rel_to_selection(files, sel) == [old_rel(f, sel) for f in files], sel


def test_thousands_of_ticked_files_are_looked_up_not_compared():
    reads = [0]

    class Counted(hub.Entry):
        def __getattribute__(self, name):
            if name == 'path':
                reads[0] += 1
            return super().__getattribute__(name)
    files = [Counted(f'folder/f{i}', False) for i in range(3000)]
    assert hub._rel_to_selection(files, files) == [f'f{i}' for i in range(3000)]
    assert reads[0] < 100_000  # comparing each file with each entry reads millions


# ---------------------------------------------------------------- opening a folder

def test_open_folder_does_not_stop_the_event_loop(monkeypatch, tmp_path):
    seen = []

    def slow(path):
        seen.append(threading.current_thread() is threading.main_thread())
        time.sleep(0.3)
        return False
    monkeypatch.setattr(common, 'open_folder', slow)
    notes = []
    monkeypatch.setattr(ui, 'notify', lambda text, **k: notes.append(text))

    async def main():
        ticks = 0
        client = Client(ui.page('/t-open-folder-1223'))

        async def click():
            with client:
                await common.show_folder(tmp_path)
        task = asyncio.ensure_future(click())
        while not task.done():
            await asyncio.sleep(0.01)
            ticks += 1
        await task
        assert ticks > 5
    asyncio.run(main())
    assert seen == [False] and notes == ['Could not open the folder']


@pytest.mark.skipif(sys.platform != 'win32' or not os.environ.get('GITHUB_ACTIONS'),
                    reason='opens a real Explorer window: only on the Windows build machine')
def test_windows_opens_a_folder_from_a_worker_thread(tmp_path):
    out: list = []
    t = threading.Thread(target=lambda: out.append(platform_utils.open_folder(tmp_path)), daemon=True)
    t.start()
    t.join(60)
    assert out == [True]


# ---------------------------------------------------------------- the file browser

def test_dates_that_did_not_change_do_not_send_the_table(monkeypatch):
    monkeypatch.setattr(browser, 'fmt_ago', lambda d: f'{d:%Y}' if d else '')  # the age text of a long test run may move on
    page = Browse(monkeypatch, [hub.Entry(f'f{i}.bin', False, size=1, raw=object()) for i in range(5)])
    marks = []
    real = browser.UpdateThrottle.mark
    monkeypatch.setattr(browser.UpdateThrottle, 'mark', lambda self: (marks.append(1), real(self))[1])

    async def main():
        await page.open_browser()
        assert marks and all(r['modified'] for r in page.rows())
        before = [dict(r) for r in page.rows()]
        marks.clear()
        dated = [hub.Entry(e.path, False, size=1, raw=object(), modified=datetime(2026, 1, 1, tzinfo=timezone.utc))
                 for e in page.fs.entries]
        page.fs.entries = dated  # the page keeps the dates it has over a refresh
        refresh = next(b for b in page.find(ui.button) if b.props.get('icon') == 'refresh')
        n = len(page.fs.dates_batches)
        await page.press(refresh)
        await page.settle()
        assert len(page.fs.dates_batches) > n and not marks  # asked again, nothing new, nothing sent
        assert page.rows() == before
    asyncio.run(main())


def test_the_delete_dialog_lists_300_names_at_most(monkeypatch):
    page = Browse(monkeypatch, [hub.Entry(f'f{i:04d}.bin', False, size=1, raw=object()) for i in range(1000)])

    async def main():
        await page.open_browser()
        await page.send(page.table, 'selection', {'added': True, 'keys': [r['path'] for r in page.rows()]})
        task = asyncio.ensure_future(page.press(page.button('Delete')))
        await asyncio.sleep(0.05)
        dialog = page.dialogs()[0]
        texts = [e.text for e in dialog.descendants() if isinstance(e, ui.label)]
        assert 'Delete 1000 item(s)?' in texts and '... and 700 more' in texts
        assert len([t for t in texts if t.endswith('.bin')]) == 300
        await page.close(dialog, None)
        await task
    asyncio.run(main())


@pytest.mark.parametrize('name, lookups', [('pic.png', 0), ('notes.txt', 1)])
def test_an_image_preview_does_not_ask_for_the_commit(monkeypatch, name, lookups):
    page = Browse(monkeypatch, [hub.Entry(name, False, size=4, raw=object())], files={name: b'data'})
    asked = []
    page.fs.revision_sha = lambda: asked.append(1) or 'abc'

    async def main():
        await page.open_browser()
        asked.clear()
        with own_slot(page.table):
            await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview', 'row': {'path': name}}))
        assert page.dialogs() and len(asked) == lookups
    asyncio.run(main())


def test_the_filters_wait_for_a_pause_in_the_typing(monkeypatch):
    page = Browse(monkeypatch, [])

    async def main():
        await page.open_browser()
        box = page.find(ui.input, lambda e: e.props.get('placeholder') == 'Filter...')[0]
        assert box.props['debounce'] == '250'
    asyncio.run(main())
    assert 'debounce=250' in inspect.getsource(pickers)


# ---------------------------------------------------------------- the frame of every page

@pytest.mark.parametrize('look', ['old', 'new'])
def test_the_job_cards_are_made_when_the_activity_list_is_first_opened(monkeypatch, look):
    config.get().ui = look
    monkeypatch.setattr(common.manager, 'jobs', [Job(i, f'Upload number {i}', status='done') for i in range(60)])
    page = Page(monkeypatch, f'/t-activity-{look}-1223')

    def cards() -> int:
        return len([e for e in page.find(ui.label) if e.text.startswith('Upload number')])

    async def main():
        async def build():
            with common.frame('hub'):
                ui.label('page')
        await page.open(build)
        ticks = [cb for cb in page.repeating if 'tick' in getattr(cb, '__name__', '')]
        assert ticks
        for cb in ticks:
            with page.client:
                cb()
        assert cards() == 0
        if look == 'old':
            page.find(ui.right_drawer)[0].set_value(True)
        else:
            await page.send(_frame_of(page)._run_card, 'click')
        await page.settle()
        for cb in ticks:
            with page.client:
                cb()
        assert cards() == 60
    asyncio.run(main())


def test_the_meter_is_read_once_when_a_page_opens(monkeypatch):
    config.get().ui = 'new'
    page = Page(monkeypatch, '/t-meter-1223')
    timers = []
    monkeypatch.setattr(ui, 'timer', lambda interval, cb, once=False, immediate=True, **k:
                        timers.append((getattr(cb, '__name__', ''), once or immediate)))

    async def main():
        async def build():
            with common.frame('hub'):
                pass
        await page.open(build)
    asyncio.run(main())
    meter = [now for name, now in timers if name == 'refresh_meter']
    assert len(meter) == 2 and sum(meter) == 1  # one timer at once, one every minute from then on


# ---------------------------------------------------------------- the vast.ai page: fewer ssh logins

RUNNING = {'id': 't1', 'title': 'u/r', 'state': 'running', 'files_done': 1, 'files_total': 4, 'bytes_total': 100,
           'bytes_done': 10, 'partial': 0, 'dest': '/w', 'spawned': 1000.0}


def test_the_list_is_not_read_again_while_a_follow_reports_every_transfer(monkeypatch):
    page = PageHarness(monkeypatch, jobs=[dict(RUNNING)])
    watched = {vast._watch_key(A, 't1'): {**RUNNING, 'bytes_done': 50}}
    monkeypatch.setattr(vast, '_watched', watched)
    monkeypatch.setattr(vast, 'JOBS_SHARE_SECONDS', 0)
    clock = [1000.0]
    # Only the page's clock: patching time.monotonic itself would stop asyncio's.
    monkeypatch.setattr(vast_page, 'time', NS(monotonic=lambda: clock[0], perf_counter=time.perf_counter, time=time.time,
                                              sleep=time.sleep))

    def reads() -> int:
        return sum(1 for c in page.calls if c[0] == 'jobs')

    async def main():
        vast.save_attached(A)
        await page.open('/t-followed-1223')
        n = reads()
        for _ in range(5):
            clock[0] += 5
            await page.tick('auto_refresh')
        assert reads() == n
        clock[0] += 6  # over 30 s: once, for a transfer another computer started
        await page.tick('auto_refresh')
        assert reads() == n + 1
        # Anything the Follow does not say about a running transfer: the list is read as before.
        key = vast._watch_key(A, 't1')
        for live in (None, {**RUNNING, 'spawned': 2000.0}, {**RUNNING, 'state': 'queued'},
                     {**RUNNING, 'failed': [{'path': 'x'}]}, {k: v for k, v in RUNNING.items() if k != 'spawned'}):
            watched.clear()
            if live:
                watched[key] = live
            n = reads()
            clock[0] += 5
            await page.tick('auto_refresh')
            assert reads() == n + 1, live
        # A failed reading is tried again at the next refresh, also while everything is followed.
        watched[key] = dict(RUNNING)
        page.jobs = [dict(RUNNING)]
        page.hook = lambda cmd, conn, args: (_ for _ in ()).throw(vast.VastError('down')) if cmd == 'jobs' else None
        clock[0] += 31
        await page.tick('auto_refresh')
        n = reads()
        clock[0] += 5
        await page.tick('auto_refresh')
        assert reads() == n + 1
    asyncio.run(main())


def test_the_note_about_another_tabs_instance_still_comes_while_followed(monkeypatch):
    from test_vast_183 import B
    page = PageHarness(monkeypatch, jobs=[dict(RUNNING)])
    monkeypatch.setattr(vast, '_watched', {vast._watch_key(A, 't1'): dict(RUNNING)})

    async def main():
        vast.save_attached(A)
        await page.open('/t-followed-other-1223')
        n = len(page.calls)
        vast.save_attached(B)
        await page.tick('auto_refresh')
        assert len(page.calls) == n
        assert any('Another tab attached' in t for t in page.texts())
    asyncio.run(main())


async def deliver(page, element, event_type: str) -> None:
    handler = next(l for l in element._event_listeners.values() if l.type == event_type).handler
    with own_slot(element):
        r = handler(event(element, None)) if inspect.signature(handler).parameters else handler()
        if inspect.isawaitable(r):
            await r


def test_leaving_the_folder_box_does_not_check_the_same_folder_twice(monkeypatch):
    page = send_page(monkeypatch)
    checks, fail = [], [False]

    def hook(cmd, conn, args):
        if cmd == 'df':
            checks.append(args)
            if fail[0]:
                raise vast.VastError('ssh failed')
            return {'free': 5 * 2 ** 30, 'exists': True}
        return None
    page.hook = hook

    async def main():
        task = await open_send(page, '/t-df-1223')
        await page.settle()
        box = dest_box(page)
        box.value = '/workspace/one'
        await deliver(page, box, 'keydown.enter')
        n = len(checks)
        assert n >= 1
        for _ in range(3):
            await deliver(page, box, 'blur')
        assert len(checks) == n
        await deliver(page, box, 'keydown.enter')  # Enter always checks
        assert len(checks) == n + 1
        box.value = '/workspace/two'
        fail[0] = True
        await deliver(page, box, 'blur')
        assert len(checks) == n + 2 and any('Could not check the space' in t for t in page.texts())
        fail[0] = False
        await deliver(page, box, 'blur')  # it failed: leaving the box tries again
        assert len(checks) == n + 3 and any('free there' in t for t in page.texts())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(main())
