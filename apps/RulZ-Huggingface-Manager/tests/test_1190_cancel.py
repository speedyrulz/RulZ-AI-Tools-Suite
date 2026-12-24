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
                job.stop_if_cancelled()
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


def test_a_cancelled_card_is_grey_and_shows_no_waiting(activity):
    texts, buttons = cards(Job(1, 'never ran', status='cancelled', message='Cancelled.'))
    assert 'block' in texts and 'Cancelled.' in texts and 'queued' not in texts and 'error' not in texts
    assert not buttons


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
    assert kw['stoppable'] == (direction == 'up')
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
    assert left == [60, 50, 30, 30]  # the room for the new copy of c is counted until the end


def test_two_downloads_into_one_folder_leave_each_other_alone(monkeypatch, tmp_path):
    api = BucketApi({'a.bin': b'aaaa'}, fail='a.bin')
    fs = bucket(monkeypatch, api)
    other = tmp_path / 'a.bin.rulz-other.part'
    other.write_bytes(b'x')
    with pytest.raises(RuntimeError):
        fs.download(entries(api), tmp_path, Job(1, 'd', mark='mine'))
    (tmp_path / 'a.bin.rulz-mine.part').write_bytes(b'x')  # as a killed child leaves it
    transfers._enter(tmp_path)
    transfers._leave(tmp_path, 'mine', time.time())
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
