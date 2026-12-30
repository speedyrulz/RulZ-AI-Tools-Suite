"""1.19.0: cancelling a job, what the Activity list shows of it, and bucket downloads that never leave a broken file."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from nicegui import Client, ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_1160_space import Bucket, download_page  # noqa: E402,F401
from test_audit_1213_ui import callback_of, fresh_settings  # noqa: E402,F401

from rulz_hf_manager import alerts, config, hub, jobs, main, power, space, transfers  # noqa: E402
from rulz_hf_manager.jobs import Job, JobCancelled, JobManager  # noqa: E402
from rulz_hf_manager.ui import browser, common  # noqa: E402

GB = 1024 ** 3


@pytest.fixture
def loop(monkeypatch):
    """``run(scenario)`` with a JobManager of its own and real worker threads."""
    async def io_bound(fn, *a):
        return await asyncio.to_thread(fn, *a)

    tasks = []
    monkeypatch.setattr(jobs.run, 'io_bound', io_bound)
    monkeypatch.setattr(jobs.background_tasks, 'create',
                        lambda coro, name=None: tasks.append(asyncio.ensure_future(coro)))

    def run(scenario, slots=1):
        async def whole():
            await scenario(JobManager(max_concurrent=slots))
            await asyncio.wait_for(asyncio.gather(*tasks), 10)
        asyncio.run(whole())
    return run


async def until(what) -> None:
    for _ in range(300):
        if what():
            return
        await asyncio.sleep(0.01)
    raise AssertionError('waited too long')


# ---------------------------------------------------------------- the job manager

def test_a_queued_job_is_dropped_at_once_and_never_runs(loop):
    ran, cleared, called = [], [], []

    async def scenario(m):
        gate = threading.Event()
        first = m.submit('first', lambda j: gate.wait(10))
        second = m.submit('second', lambda j: ran.append(2), dropped=lambda: cleared.append(2),
                          on_success=called.append, on_error=called.append)
        third = m.submit('third', lambda j: ran.append(3), dropped=lambda: cleared.append(3))
        await until(lambda: first.status == 'running')
        assert second.can_cancel and not first.can_cancel and not m.cancel(first)
        assert m.cancel(second) and not m.cancel(second)
        assert (second.status, second.message, second.started) == ('cancelled', 'Cancelled.', None)
        assert not second.active
        await until(lambda: cleared == [2])  # while the first still runs
        assert first.status == 'running'
        gate.set()
        await until(lambda: third.status == 'done')
        assert second.status == 'cancelled'
    loop(scenario)
    assert ran == [3] and cleared == [2] and not called


def test_a_running_job_that_knows_how_stops_between_two_items(loop):
    done = []

    async def scenario(m):
        def work(job):
            for i in range(1000):
                if job.cancelling:
                    raise JobCancelled
                done.append(i)
                time.sleep(0.01)
        job = m.submit('rows', work, stoppable=True)
        other = m.submit('other', lambda j: time.sleep(0.2))
        await until(lambda: done)
        assert m.cancel(job) and job.cancelling and job.active and not job.can_cancel
        await until(lambda: not job.active)
        assert (job.status, job.message, job.error, job.cancel_fn) == ('cancelled', 'Cancelled.', '', None)
        await until(lambda: not other.active)
        assert other.status == 'done'
    loop(scenario, slots=2)
    assert len(done) < 100


def test_a_job_that_finished_first_says_so_and_still_calls_back(loop):
    called = []

    async def scenario(m):
        gate = threading.Event()

        def work(job):
            job.cancel_fn = lambda: called.append('asked')
            gate.wait(10)
            return 'there'
        job = m.submit('up', work, stoppable=True, on_success=lambda j: called.append(j.result))
        await until(lambda: job.cancel_fn)
        m.cancel(job)
        gate.set()
        await until(lambda: job.status == 'done')
        assert job.message == 'Finished before it could be cancelled.'
    loop(scenario)
    assert called == ['asked', 'there']


def test_a_cancelled_job_is_no_failure(loop, monkeypatch, caplog):
    monkeypatch.setattr(alerts, 'QUICK_SECONDS', 0)
    alerts._alerts.clear()
    called = []

    def stop(job):
        raise JobCancelled('Cancelled. Files already finished stay in the folder.')

    async def scenario(m):
        job = m.submit('dl', stop, on_success=called.append, on_error=called.append)
        await until(lambda: not job.active)
        assert (job.status, job.error) == ('cancelled', '') and 'stay in the folder' in job.message
        m.clear_finished()
        assert not m.jobs
    loop(scenario)
    assert not called and not alerts.recent() and not caplog.records


@pytest.mark.parametrize('changed', [True, False])
def test_a_page_is_refreshed_after_a_cancel_that_may_have_changed_something(loop, monkeypatch, changed):
    said, refreshed = [], []
    monkeypatch.setattr(common, 'in_client', lambda client, fn: fn())
    monkeypatch.setattr(common.ui, 'notify', lambda text, **kw: said.append(text))

    def stop(job):
        raise JobCancelled('Cancelled.', changed=changed)

    async def scenario(m):
        monkeypatch.setattr(common, 'manager', m)
        with Client(ui.page('/t-1190-after')):
            job = common.run_job('Push x', stop, stoppable=True, after=lambda j: refreshed.append('after'),
                                 after_cancel=lambda j: refreshed.append('cancel'))
        await until(lambda: not job.active)
        await asyncio.sleep(0.05)
    loop(scenario)
    assert refreshed == (['cancel'] if changed else []) and said == ['Started: Push x']


# ---------------------------------------------------------------- closing the app (for real in test_1190_shutdown)

def test_closing_drops_every_waiting_job_before_a_slot_gets_free(loop, monkeypatch):
    ran, cleared, gate = [], [], threading.Event()
    monkeypatch.setattr(transfers, 'stop_all', lambda limit: (gate.set(), time.sleep(0.2)))  # frees the slot

    async def scenario(m):
        running = m.submit('sync down', lambda j: gate.wait(10))
        waiting = [m.submit(kind, lambda j, k=kind: ran.append(k), dropped=lambda k=kind: cleared.append(k),
                            stoppable=kind == 'upload') for kind in ('delete', 'move', 'upload')]
        await until(lambda: running.status == 'running')
        follow = m.submit('follow', lambda j: ran.append('follow'), limited=False)  # its task has not begun
        await m.close()
        assert [j.status for j in (*waiting, follow)] == ['cancelled'] * 4
        assert sorted(cleared) == ['delete', 'move', 'upload']
        late = m.submit('late', lambda j: ran.append('late'), dropped=lambda: cleared.append('late'))
        await until(lambda: running.status == 'done')  # one that runs in this process ends by itself
        assert late.status == 'cancelled' and not m.active_count
        await until(lambda: 'late' in cleared)
    loop(scenario)
    assert not ran


def test_closing_clears_after_waiting_jobs_while_a_running_one_keeps_the_slot(loop, monkeypatch):
    cleared, gate = [], threading.Event()
    monkeypatch.setattr(transfers, 'stop_all', lambda limit: None)

    async def scenario(m):
        running = m.submit('sync down', lambda j: gate.wait(10))
        waiting = m.submit('upload', lambda j: None, dropped=lambda: cleared.append(1))
        await until(lambda: running.status == 'running')
        await m.close()
        assert (running.status, waiting.status, cleared) == ('running', 'cancelled', [1])
        gate.set()
    loop(scenario)


def test_no_job_starts_once_quit_was_given(loop, monkeypatch):
    # The server waits for its open requests before it runs the shutdown hooks: a job may get its slot meanwhile.
    ran, cleared, server = [], [], NS(should_exit=False)
    monkeypatch.setattr(jobs.Server, 'instance', server, raising=False)

    async def scenario(m):
        gate = threading.Event()
        first = m.submit('first', lambda j: gate.wait(10))
        second = m.submit('second', lambda j: ran.append(2), dropped=lambda: cleared.append(2))
        await until(lambda: first.status == 'running')
        server.should_exit = True
        gate.set()
        await until(lambda: second.status == 'cancelled' and cleared)
        assert first.status == 'done'
    loop(scenario)
    assert not ran and cleared == [2]


def test_a_job_that_waits_for_a_worker_thread_when_the_app_closes_does_not_start(loop, monkeypatch):
    ran, cleared = [], []
    monkeypatch.setattr(transfers, 'stop_all', lambda limit: None)

    async def scenario(m):
        async def io_bound(fn, *a):  # every worker is busy until the app closes
            await m.close()
            return await asyncio.to_thread(fn, *a)
        monkeypatch.setattr(jobs.run, 'io_bound', io_bound)
        job = m.submit('delete', lambda j: ran.append(1), dropped=lambda: cleared.append(1))
        await until(lambda: job.status == 'cancelled')
    loop(scenario)
    assert not ran and cleared == [1]


def test_a_follow_of_a_transfer_on_an_instance_has_no_cancel():
    assert not Job(1, 'f', status='running', limited=False).can_cancel
    assert not Job(1, 'f', limited=False).can_cancel


def test_quit_and_keep_awake_count_a_job_until_it_ended(monkeypatch, fresh_settings):  # noqa: F811
    job = Job(1, 'Upload x', status='running', stoppable=True, cancelling=True)
    monkeypatch.setattr(jobs.manager, 'jobs', [job])
    config.get().keep_awake = True
    assert main.rulz_status()['busy'] and power.wanted()
    job.status = 'cancelled'
    assert not main.rulz_status()['busy'] and not power.wanted()


# ---------------------------------------------------------------- the Activity list, the same in both looks

def cards(*shown: Job) -> tuple[list[str], list]:
    async def build():
        with Client(ui.page('/t-1190')) as client:
            common._job_list({})
        out = [e.text for e in client.elements.values() if isinstance(e, (ui.label, ui.button))]
        icons = [e.props.get('name') for e in client.elements.values() if isinstance(e, ui.icon)]
        return out, icons, [e for e in client.elements.values() if isinstance(e, ui.button)]
    common.manager.jobs = list(shown)
    texts, icons, buttons = asyncio.run(build())
    return texts + icons, buttons


@pytest.fixture
def activity(monkeypatch):
    monkeypatch.setattr(common.manager, 'jobs', [])


def test_the_cards_offer_cancel_where_it_works(activity):
    running = Job(4, 'Download a "b"', status='running', stoppable=True, started=time.time())
    texts, buttons = cards(Job(1, 'q'), Job(2, 'Delete', status='running', started=1.0), running,
                           Job(5, 'follow', status='running', limited=False, started=1.0))
    assert [b.text for b in buttons] == ['Cancel', 'Cancel']
    before = common._job_shape(running)
    callback_of(next(b for b in buttons if 'Download' in b.props['aria-label']))()
    assert running.cancelling and common._job_shape(running) != before  # so the card is drawn again
    texts, buttons = cards(running)
    assert 'Cancelling...' in texts and not buttons


@pytest.mark.parametrize('title', [r'Push \\nas\users\x to u/r', r'Download a\Ub "b"', "Bob's <a> & b.bin", 'x \\'])
def test_the_cancel_button_is_read_out_with_the_title_as_it_is(activity, title):
    _texts, buttons = cards(Job(1, title), Job(2, 'other'))  # shown newest first
    assert [b.props['aria-label'] for b in buttons] == ['Cancel other', f'Cancel {title}']
    assert buttons[1].props['size'] == 'sm' and buttons[0].props['no-caps']


def test_a_cancelled_card_is_grey_and_shows_no_waiting(activity):
    texts, buttons = cards(Job(1, 'never ran', status='cancelled', message='Cancelled.'))
    assert 'block' in texts and 'Cancelled.' in texts and not {'queued', 'error'} & {t.lower() for t in texts}
    assert [b.props['aria-label'] for b in buttons] == ['Remove never ran from the list']


# ---------------------------------------------------------------- the file browser

def submitted(page, monkeypatch) -> list:
    made: list = []

    def run_job(title, fn, **kw):
        made.append((title, fn, kw))
        return Job(len(made), title)
    monkeypatch.setattr(browser, 'run_job', run_job)
    return made


def test_a_download_job_can_be_cancelled_and_does_the_same_as_before(download_page, monkeypatch):  # noqa: F811
    page = download_page
    page.free = 20 * GB
    made = submitted(page, monkeypatch)

    async def go():
        await page.open_browser()
        await page.send(page.table, 'row_action', {'action': 'download', 'row': {'path': page.entry.path}})
        await asyncio.sleep(0.2)
    asyncio.run(go())
    title, fn, kw = made[0]
    target = config.get().effective_download_dir() / 'models/u/r'
    assert kw['stoppable'] and fn(Job(1, title)) == target and page.downloads == [target]


@pytest.mark.parametrize('direction', ['up', 'down'])
def test_a_sync_can_be_cancelled_on_its_way_up_only(download_page, monkeypatch, tmp_path, direction):  # noqa: F811
    page = download_page
    page.fs, page.free = Bucket(), 20 * GB
    made = submitted(page, monkeypatch)
    ran = []
    monkeypatch.setattr(transfers, 'execute', lambda spec, job, tmp: ran.append((spec['op'], spec['args'])))
    (tmp_path / 'sync').mkdir()

    async def go():
        await page.open(browser.browse_page, 'bucket', 'u', 'b')
        text = 'Sync a folder...' if direction == 'up' else 'Sync bucket folder to this computer...'
        item = next(i for i in page.find(ui.menu_item) if text in [getattr(c, 'text', '') for c in i.descendants()])
        opened = asyncio.ensure_future(page.press(item))
        await asyncio.sleep(0.1)
        page.find(ui.input, lambda e: e.props.get('label') == 'Local folder')[0].value = str(tmp_path / 'sync')
        await page.press(page.button('Preview changes'))
        await page.press(page.button('Run sync'))
        await opened
    asyncio.run(go())
    (_title, fn, kw), = made
    assert kw['stoppable'] == (direction == 'up') and kw['after_cancel'] == kw['after']
    fn(Job(1, 'sync'))
    if direction == 'up':
        assert [op for op, _ in ran] == ['sync_up'] and not page.fs.applied
        plan = Path(ran[0][1]['plan_file'])
    else:
        assert not ran and len(page.fs.applied) == 1
        plan = Path(page.fs.applied[0])
    assert not plan.parent.exists()
    plan.parent.mkdir()  # cancelled before it ran: the plan goes too
    kw['dropped']()
    assert not plan.parent.exists()


def item(page, text: str):
    return next(i for i in page.find(ui.menu_item) if any(text in getattr(c, 'text', '') for c in i.descendants()))


async def from_this_computer(page, monkeypatch, tmp_path):
    (tmp_path / 'm.bin').write_bytes(b'x')

    async def pick(*a, **kw):
        return [str(tmp_path / 'm.bin')]
    monkeypatch.setattr(browser, 'pick_local', pick)
    opened = asyncio.ensure_future(page.press(item(page, 'Files or folders from this computer')))
    await asyncio.sleep(0.2)
    await page.press(page.find(ui.button, lambda b: b.text == 'Upload')[-1])
    await opened


async def from_the_browser(page, monkeypatch, tmp_path):
    monkeypatch.setattr(browser.tempfile, 'tempdir', str(tmp_path / 'temp'))
    (tmp_path / 'temp').mkdir()
    opened = asyncio.ensure_future(page.press(item(page, 'Drag & drop files')))
    await asyncio.sleep(0.1)

    async def save(target):
        Path(target).write_bytes(b'x')
    drop = page.find(ui.upload)[0]
    with drop.parent_slot:
        await drop._upload_handlers[0](NS(file=NS(name='m.bin', save=save)))
    await page.press(page.button('Continue'))
    await asyncio.sleep(0.2)
    await page.press(page.find(ui.button, lambda b: b.text == 'Upload')[-1])
    await opened


async def push(page, monkeypatch, tmp_path):
    (tmp_path / 'run').mkdir()
    (tmp_path / 'run/m.bin').write_bytes(b'x')
    opened = asyncio.ensure_future(page.press(item(page, 'Push a whole folder')))
    await asyncio.sleep(0.1)
    page.find(ui.input, lambda e: e.props.get('label') == 'Local folder')[0].value = str(tmp_path / 'run')
    await page.press(page.button('Push'))
    await asyncio.sleep(0.3)
    await page.press(page.button('Push'))  # the question
    await opened


async def copy_to(page, monkeypatch, tmp_path):
    monkeypatch.setattr(browser.hub, 'copy_to_conflicts', lambda *a, **k: [])  # nothing there to overwrite
    page.table.selected = [page.table.rows[0]]
    opened = asyncio.ensure_future(page.press(page.button('Copy to...')))
    await asyncio.sleep(0.2)
    page.find(ui.input, lambda e: e.props.get('label') == 'Destination id (namespace/name)')[0].value = 'u/other'
    await page.press(page.find(ui.button, lambda e: e.text == 'Copy')[-1])
    await opened


async def through_the_browser(page, monkeypatch, tmp_path):
    page.table.selected = [page.table.rows[0]]
    await page.press(item(page, 'Through the browser (single file'))


@pytest.mark.parametrize('action, op, changes_the_page', [
    (from_this_computer, 'upload', True), (from_the_browser, 'upload', True), (push, 'push', True),
    (copy_to, 'copy_to', False), (through_the_browser, 'browser_zip', False)])
def test_every_transfer_can_be_cancelled(download_page, monkeypatch, tmp_path,  # noqa: F811
                                         action, op, changes_the_page):
    page = download_page
    page.free = 200 * GB
    page.fs.existing = lambda paths: set()
    made, ran = submitted(page, monkeypatch), []

    def execute(spec, job, tmp):
        ran.append((spec, job))
        return (tmp_path / 'z.zip', 'z.zip') if op == 'browser_zip' else None
    monkeypatch.setattr(transfers, 'execute', execute)

    async def go():
        await page.open_browser()
        await action(page, monkeypatch, tmp_path)
        await asyncio.sleep(0.2)
    asyncio.run(go())
    (title, fn, kw), = made
    job = Job(1, title)
    staged = [Path(p) for p in (tmp_path / 'temp').glob('*')] if action is from_the_browser else []
    assert kw['stoppable'] and len(staged) == (action is from_the_browser)
    fn(job)
    assert [(spec['op'], j) for spec, j in ran] == [(op, job)]
    assert kw.get('after_cancel') == (kw['after'] if changes_the_page else None)
    if staged:
        assert not staged[0].exists()  # after the upload
        staged[0].mkdir()
        kw['dropped']()  # cancelled before it ran
        assert not staged[0].exists()


# ---------------------------------------------------------------- bucket downloads: beside the target, then into place

class BucketApi:
    """Writes each file where it is told to, half of it first. ``fail`` names the file it stops at."""

    def __init__(self, contents: dict[str, bytes], fail: str = '') -> None:
        self.contents, self.fail, self.calls = contents, fail, []
        self.watch = lambda: None

    def get_bucket_paths_info(self, bucket_id, paths):
        return [NS(path=p) for p in paths if p in self.contents]

    def download_bucket_files(self, bucket_id, files, raise_on_missing_files):
        assert raise_on_missing_files
        self.calls.append([p for p, _ in files])
        for path, dest in files:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(self.contents[path][:1])
            self.watch()
            if path == self.fail:
                raise RuntimeError('connection lost')
            Path(dest).write_bytes(self.contents[path])


def bucket(monkeypatch, api: BucketApi) -> hub.BucketFS:
    monkeypatch.setattr(hub, 'api', lambda: api)
    return hub.BucketFS('bucket', 'u/b')


def entries(api: BucketApi) -> list[hub.Entry]:
    return [hub.Entry(p, False, size=len(c), xet_hash='h', raw=True) for p, c in api.contents.items()]


def names(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file())


def test_groups_hold_100_files_or_1_gb_and_a_bigger_file_goes_alone():
    def sizes(*all_sizes):
        return [[f.size for f in g] for g in hub.download_groups([hub.Entry('x', False, size=s) for s in all_sizes])]
    assert sizes() == [] and sizes(1, 2) == [[1, 2]]
    assert [len(g) for g in sizes(*[1] * 250)] == [100, 100, 50]
    assert sizes(5, 3 * GB, 6, GB - 6, 1) == [[5], [3 * GB], [6, GB - 6], [1]]


def test_a_bucket_file_has_its_name_only_when_it_is_whole(monkeypatch, tmp_path):
    api = BucketApi({'a.bin': b'aaaa', 'd/b.bin': b'bbbb', 'c.bin': b'cccc'}, fail='c.bin')
    fs = bucket(monkeypatch, api)
    monkeypatch.setattr(hub, 'GROUP_FILES', 2)
    (tmp_path / 'c.bin').write_bytes(b'old')
    (tmp_path / 'a.bin').write_bytes(b'1234')  # the same size: no new bytes
    seen = []
    api.watch = lambda: seen.append((names(tmp_path), (tmp_path / 'a.bin').read_bytes()))
    job = Job(1, 'd', status='running', mark='m1')
    with pytest.raises(RuntimeError, match='connection lost'):
        fs.download(entries(api), tmp_path, job)
    assert api.calls == [['a.bin', 'd/b.bin'], ['c.bin']]
    assert seen[0] == (['a.bin', 'a.bin.rulz-m1.part', 'c.bin'], b'1234')
    assert names(tmp_path) == ['a.bin', 'c.bin', 'd/b.bin'] and (tmp_path / 'c.bin').read_bytes() == b'old'
    assert (tmp_path / 'a.bin').read_bytes() == b'aaaa'
    assert (job.written_bytes, job.files_done, job.detail) == (4, 2, '2/3 files, 8 B of 12 B')


def test_what_is_still_needed_falls_with_every_group(monkeypatch, tmp_path):
    api = BucketApi({'a': b'a' * 10, 'b': b'b' * 20, 'c': b'c' * 30})
    fs = bucket(monkeypatch, api)
    monkeypatch.setattr(hub, 'GROUP_FILES', 1)
    (tmp_path / 'c').write_bytes(b'x' * 30)
    job = Job(1, 'd', status='running', volume='7', need_bytes=space.bucket_need(entries(api), tmp_path).bytes)
    left = []
    real = job.set
    job.set = lambda *a, **kw: (real(*a, **kw), left.append(space.still_needed([job], '7')))
    fs.download(entries(api), tmp_path, job)
    # The room for the new copy of c is counted until the end.
    assert [x for i, x in enumerate(left) if i == 0 or x != left[i - 1]] == [60, 50, 30]


def test_two_downloads_into_one_folder_leave_each_other_alone(monkeypatch, tmp_path):
    api = BucketApi({'a.bin': b'aaaa'}, fail='a.bin')
    fs = bucket(monkeypatch, api)
    other = tmp_path / 'a.bin.rulz-other.part'
    other.write_bytes(b'x')
    mine = Job(1, 'd', mark='mine')
    with pytest.raises(RuntimeError):
        fs.download(entries(api), tmp_path, mine)
    assert names(tmp_path) == [other.name] and mine.unfinished == [str(tmp_path / 'a.bin.rulz-mine.part')]
    Path(mine.unfinished[0]).write_bytes(b'x')  # as a killed child leaves it
    transfers._enter(tmp_path)
    transfers._leave(tmp_path, mine.unfinished, time.time())
    assert names(tmp_path) == [other.name]


def test_a_missing_file_is_found_out_before_the_first_group(monkeypatch, tmp_path):
    api = BucketApi({'a': b'a', 'b': b'b'})
    fs = bucket(monkeypatch, api)
    monkeypatch.setattr(hub, 'GROUP_FILES', 1)
    with pytest.raises(ValueError, match='"gone" is no longer in the bucket'):
        fs.download([*entries(api), hub.Entry('gone', False, size=1)], tmp_path)
    assert not api.calls


def test_part_names_that_would_be_too_long_or_the_same_on_windows(tmp_path):
    long = 'x' * 250
    parts = hub._part_paths([tmp_path / long, tmp_path / 'A.txt', tmp_path / 'a.txt'], 'm')
    assert [p.name for p in parts] == ['0.rulz-m.part', 'A.txt.rulz-m.part', '2.rulz-m.part']


def test_a_file_a_virus_scanner_holds_is_tried_again(monkeypatch, tmp_path):
    (tmp_path / 'p').write_bytes(b'x')
    tries, real = [], hub.os.replace

    def replace(a, b):
        tries.append(a)
        if len(tries) < 3:
            raise PermissionError('in use')
        real(a, b)
    monkeypatch.setattr(hub.os, 'replace', replace)
    monkeypatch.setattr(hub.time, 'sleep', lambda s: None)
    hub._put_in_place(tmp_path / 'p', tmp_path / 'target')
    assert len(tries) == 3 and names(tmp_path) == ['target']


# ---- long paths on Windows

@pytest.mark.parametrize('path, limit, expected', [
    ('C:\\short\\a.bin', 247, 'C:\\short\\a.bin'),
    ('C:\\' + 'x' * 243, 247, 'C:\\' + 'x' * 243),  # 246 long
    ('C:\\' + 'x' * 245, 247, '\\\\?\\C:\\' + 'x' * 245),
    ('C:\\a/./b\\..\\' + 'x' * 250, 247, '\\\\?\\C:\\a\\' + 'x' * 250),  # such a path is taken literally
    ('\\\\nas\\share\\' + 'x' * 250, 247, '\\\\?\\UNC\\nas\\share\\' + 'x' * 250),
    ('\\\\?\\C:\\' + 'x' * 250, 247, '\\\\?\\C:\\' + 'x' * 250),
    ('C:\\dl', 0, '\\\\?\\C:\\dl')])
def test_a_long_path_gets_the_form_windows_allows(monkeypatch, path, limit, expected):
    monkeypatch.setattr(hub, '_on_windows', lambda: False)  # the tests run on Windows too
    assert hub.long_path(path, limit) == path
    monkeypatch.setattr(hub, '_on_windows', lambda: True)
    assert hub.long_path(path, limit) == expected


def test_a_bucket_download_uses_the_long_form_everywhere(monkeypatch, tmp_path):
    # In place of Windows' two spellings of one folder: what is not asked for in the long form is not there.
    plain, extended = tmp_path / 'plain', tmp_path / 'extended'
    monkeypatch.setattr(hub, 'long_path', lambda p, limit=247: str(p).replace(str(plain), str(extended)))
    monkeypatch.setattr(space, 'long_path', hub.long_path)
    extended.mkdir()
    (extended / 'a.bin').write_bytes(b'1234')
    api = BucketApi({'a.bin': b'aaaa', 'd/b.bin': b'bbbb'})
    job = Job(1, 'd', status='running', mark='m1')
    assert space.repo_need(entries(api), plain).bytes == 4  # a.bin is there already
    bucket(monkeypatch, api).download(entries(api), plain, job)
    assert names(plain) == [] and names(extended) == ['a.bin', 'd/b.bin'] and job.written_bytes == 4
    assert (extended / 'a.bin').read_bytes() == b'aaaa'
    api.fail = 'a.bin'
    with pytest.raises(RuntimeError):
        bucket(monkeypatch, api).download(entries(api), plain, job)
    assert names(extended) == ['a.bin', 'd/b.bin']


def test_the_clean_up_walk_uses_the_long_form(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(hub, 'long_path', lambda p, limit=247: asked.append((Path(p), limit)) or str(tmp_path / 'long'))
    (tmp_path / 'long/deep').mkdir(parents=True)
    (tmp_path / 'long/deep/x.incomplete').write_bytes(b'x')
    transfers._enter(tmp_path / 'dl')
    transfers._leave(tmp_path / 'dl', [], time.time())
    assert asked == [(tmp_path / 'dl/.cache/huggingface/download', 0)] and names(tmp_path) == []


# ---- a target that is a link

def linked(tmp_path) -> tuple[Path, Path]:
    drive, folder = tmp_path / 'drive', tmp_path / 'dl'
    drive.mkdir()
    folder.mkdir()
    (drive / 'real.bin').write_bytes(b'old')
    try:
        (folder / 'a.bin').symlink_to(drive / 'real.bin')
    except OSError:
        pytest.skip('no links here')
    return drive, folder


@pytest.mark.parametrize('fail', ['', 'a.bin'])
def test_a_link_stays_and_the_file_behind_it_is_written(monkeypatch, tmp_path, fail):
    drive, folder = linked(tmp_path)
    api, seen = BucketApi({'a.bin': b'aaaa', 'b.bin': b'bbbb'}, fail), []
    api.watch = lambda: seen.append((names(drive), (drive / 'real.bin').read_bytes()))
    fs = bucket(monkeypatch, api)
    if fail:
        with pytest.raises(RuntimeError):
            fs.download(entries(api), folder, Job(1, 'd', mark='m1'))
    else:
        fs.download(entries(api), folder, Job(1, 'd', mark='m1'))
    assert seen[0] == (['real.bin', 'real.bin.rulz-m1.part'], b'old')
    assert (folder / 'a.bin').is_symlink() and names(drive) == ['real.bin']
    assert (drive / 'real.bin').read_bytes() == (b'old' if fail else b'aaaa')


def test_a_link_to_a_drive_that_is_away_stops_the_download_before_it_starts(monkeypatch, tmp_path):
    drive, folder = linked(tmp_path)
    api = BucketApi({'b.bin': b'bbbb', 'a.bin': b'aaaa'})
    (drive / 'real.bin').unlink()
    bucket(monkeypatch, api).download(entries(api), folder)  # only the file is gone: written anew
    assert (drive / 'real.bin').read_bytes() == b'aaaa' and (folder / 'a.bin').is_symlink()
    drive.rename(tmp_path / 'away')
    api.calls.clear()
    with pytest.raises(ValueError, match='that folder is not there. Nothing was downloaded'):
        bucket(monkeypatch, api).download(entries(api), folder)
    assert not api.calls and not drive.exists()


# ---- unfinished files that an app that was killed left behind

LEFT = 'a.bin' + hub.part_suffix(Job(1, 'x').mark)


def test_unfinished_files_are_not_uploaded(tmp_path):
    (tmp_path / 'sub').mkdir()
    for name in (LEFT, f'sub/{LEFT}'):
        (tmp_path / name).write_bytes(b'half')
    assert hub.push_state(tmp_path)[:2] == ([], 0)  # so a push says that there is nothing, also with Mirror
    assert hub.local_items_to_uploads([tmp_path], '') == []
    for name in ('own.part', 'b.rulz-notes.part'):  # the user's own
        (tmp_path / name).write_bytes(b'x')
    files, size, _digest = hub.push_state(tmp_path)
    assert (len(files), size) == (2, 2) and len(hub.local_items_to_uploads([tmp_path], '')) == 2


@pytest.mark.parametrize('direction, expected', [
    ('up', [('delete', 'gone.bin'), ('upload', 'mine.bin')]),
    ('down', [('delete', 'mine.bin'), ('download', 'gone.bin')])])
def test_a_sync_neither_moves_nor_deletes_unfinished_files(monkeypatch, tmp_path, direction, expected):
    """With the library's own plan. Going down, the local one may be another download's, written right now."""
    from huggingface_hub import HfApi, _buckets
    remote = ['gone.bin', 'other.bin.rulz-0123abcd.part']
    monkeypatch.setattr(_buckets, '_list_remote_files', lambda api, bucket_id, prefix: iter(
        [(p, 3, 0.0, _buckets.BucketFile(type='file', path=p, size=3, xetHash='h', mtime=None)) for p in remote]))
    monkeypatch.setattr(hub, 'api', lambda: HfApi(token=False))
    folder = tmp_path / 'sync'
    folder.mkdir()
    for name in ('mine.bin', LEFT):
        (folder / name).write_bytes(b'x')
    plan = hub.BucketFS('bucket', 'u/b').sync(str(folder), '', direction, True, None, None, str(tmp_path / 'plan'))
    assert sorted((op.action, op.path) for op in plan.operations) == expected
