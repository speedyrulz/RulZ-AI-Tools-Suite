"""The free-space check before a download: the sums, and what the page does with them (no browser, no network)."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from nicegui import ui
from test_audit_1213_ui import Browse, callback_of, fresh_settings, fresh_warnings, no_ui_warnings  # noqa: F401

from rulz_hf_manager import config, hub, platform_utils, space
from rulz_hf_manager.jobs import Job, manager
from rulz_hf_manager.ui import browser
from rulz_hf_manager.ui.new import frame

GB = 1024 ** 3


def files(*sizes, prefix='f'):
    return [hub.Entry(f'{prefix}{i}.bin', False, size=s) for i, s in enumerate(sizes)]


def on_disk(folder: Path, name: str, size: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b'x' * size)


# ---------------------------------------------------------------- the sums

def test_a_repo_download_counts_missing_and_changed_files_only(tmp_path):
    on_disk(tmp_path, 'f0.bin', 10)  # the same size: there already
    on_disk(tmp_path, 'f1.bin', 3)  # another size: fetched again, and nothing is taken off for the old copy
    need = space.repo_need(files(10, 20, 40, None), tmp_path)
    assert need == space.Need(60, 10, 1)


def test_a_bucket_download_also_keeps_room_for_the_group_with_the_most_that_is_there(tmp_path, monkeypatch):
    for i, size in enumerate((10, 30)):
        on_disk(tmp_path, f'f{i}.bin', size)
    assert space.bucket_need(files(10, 30, 5, None), tmp_path) == space.Need(45, 0, 1)
    monkeypatch.setattr(hub, 'GROUP_FILES', 1)
    assert space.bucket_need(files(10, 30, 5, None), tmp_path) == space.Need(35, 10, 1)
    assert space.bucket_need(files(7), tmp_path / 'nothing') == space.Need(7, 0, 0)


def test_browser_temp_and_sync_needs():
    assert space.browser_need(files(10), True) == space.Need(10, 0, 0)
    assert space.browser_need(files(10, 20, None), False) == space.Need(60, 0, 1)
    assert space.temp_need(files(10, 20)).bytes == 30
    ops = [NS(action='download', size=5), NS(action='download', size=None), NS(action='delete', size=100),
           NS(action='skip', size=100)]
    assert space.planned_need(ops) == space.Need(5, 0, 1)


def test_other_downloads_on_the_same_drive_count_what_they_still_need():
    jobs = [Job(1, 'a', status='running', progress=0.9, need_bytes=1000, written_bytes=250, volume='1'),
            Job(2, 'b', need_bytes=10, volume='1'),  # queued, no progress yet
            Job(3, 'c', status='done', need_bytes=500, volume='1'),
            Job(4, 'd', status='running', need_bytes=500, volume='2')]
    assert space.still_needed(jobs, '1') == 760


def test_it_warns_only_when_the_margin_would_be_eaten():
    free = 2 * GB
    assert not space.short(space.Need(free - space.MARGIN), free)
    assert space.short(space.Need(free - space.MARGIN + 1), free)
    assert space.short(space.Need(GB), free, others=GB)
    assert not space.short(space.Need(0, present=GB, unknown=3), 0)  # nothing new: never stopped


def test_the_text_says_every_number():
    folder = Path('/d/models')
    text = space.describe(space.Need(3 * GB, GB, 2), folder, 2 * GB, 4 * GB)
    for part in (hub.human_size(3 * GB), str(folder), f'{hub.human_size(2 * GB)} is free',
                 f'{hub.human_size(GB)} is already there', '2 file(s) of unknown size',
                 f'still need {hub.human_size(4 * GB)}'):
        assert part in text, (part, text)


def test_the_drive_of_a_folder_that_is_not_there_yet(tmp_path, monkeypatch):
    room = platform_utils.disk_room(tmp_path / 'not' / 'yet')
    assert room.total >= room.free > 0 and room.volume == str(tmp_path.stat().st_dev)
    config.get().download_dir = str(tmp_path / 'not' / 'yet')
    assert frame.download_space()[1] == room.total

    def gone(_):
        raise OSError('No such device')
    monkeypatch.setattr(platform_utils.shutil, 'disk_usage', gone)
    assert platform_utils.disk_room(tmp_path) is None and frame.download_space() is None


def test_the_files_of_a_repo_download_are_those_of_the_commit(monkeypatch):
    fs, seen = hub.RepoFS('model', 'u/m'), []
    monkeypatch.setattr(fs, 'revision_sha', lambda: 'a' * 40)
    monkeypatch.setattr(fs, '_files_at', lambda rev, entries: seen.append(rev) or ['x'])
    assert fs.files_for_download([]) == ['x'] and seen == ['a' * 40]
    bucket = hub.BucketFS('bucket', 'u/b')
    monkeypatch.setattr(bucket, 'list_files', lambda folder: files(4))
    assert [f.size for f in bucket.files_for_download([hub.Entry('d', True)])] == [4]


def test_a_download_of_several_files_reports_the_bytes_it_wrote(monkeypatch, tmp_path):
    fs = hub.RepoFS('model', 'u/m')
    seen = []

    class Api:
        def hf_hub_download(self, repo_id, path, *, local_dir, **kw):
            on_disk(local_dir, path, 10 if path == 'f0.bin' else 70)
    monkeypatch.setattr(hub.RepoFS, 'api', property(lambda self: Api()))
    monkeypatch.setattr(fs, '_download_small', lambda *a: False)
    on_disk(tmp_path, 'f0.bin', 10)  # there already, and not in need_bytes either
    job = Job(1, 'd', status='running', need_bytes=140, volume='1')
    fs._download_files(files(10, 70), 'a' * 40, tmp_path, job)
    seen.append(space.still_needed([job], '1'))
    assert job.written_bytes == 70 and seen == [70]


# ---------------------------------------------------------------- the page

@pytest.fixture
def download_page(monkeypatch, tmp_path, fresh_settings):  # noqa: F811
    """The browser page with a download folder of its own, a chosen amount of free space and jobs that only record."""
    config.get().download_dir = str(tmp_path / 'downloads')
    entry = hub.Entry('model.bin', False, size=10 * GB, raw=object())
    page = Browse(monkeypatch, [entry])
    page.entry, page.free, page.jobs, page.listed, page.downloads = entry, GB, [], [], []
    monkeypatch.setattr(browser, 'disk_room', lambda folder: platform_utils.Room(page.free, 100 * GB, '7'))
    page.fs.files_for_download = lambda entries: page.listed.append(entries) or list(entries)
    page.fs.download = lambda entries, target, job: page.downloads.append(target)
    monkeypatch.setattr(manager, 'jobs', [])

    def run_job(title, fn, **kw):
        job = Job(len(page.jobs) + 1, title)
        page.jobs.append(job)
        return job
    monkeypatch.setattr(browser, 'run_job', run_job)
    return page


async def press_download(page) -> asyncio.Task:
    """The row's download button, without waiting: a question may be open."""
    task = asyncio.ensure_future(page.send(page.table, 'row_action',
                                           {'action': 'download', 'row': {'path': page.entry.path}}))
    await asyncio.sleep(0.2)
    return task


def texts(page) -> str:
    return '\n'.join(e.text for e in page.find(ui.label))


def test_a_download_that_fits_starts_without_a_question(download_page):
    page = download_page
    page.free = 20 * GB

    async def main():
        await page.open_browser()
        await (await press_download(page))
        assert not page.dialogs()
        assert [(j.need_bytes, j.volume) for j in page.jobs] == [(10 * GB, '7')]
    asyncio.run(main())


@pytest.mark.parametrize('look', ['old', 'new'])
@pytest.mark.parametrize('answer, started', [('Cancel', 0), ('Download anyway', 1)])
def test_a_download_that_does_not_fit_asks(download_page, answer, started, look):
    page = download_page
    config.get().ui = look

    async def main():
        await page.open_browser()
        task = await press_download(page)
        assert not page.jobs
        assert 'Not enough free space' in texts(page) and hub.human_size(10 * GB) in texts(page)
        await page.press(page.button(answer))
        await task
        assert len(page.jobs) == started
    asyncio.run(main())


def test_a_running_download_counts_against_the_next(download_page):
    page = download_page
    page.free = 15 * GB
    manager.jobs = [Job(9, 'other', status='running', need_bytes=8 * GB, volume='7')]

    async def main():
        await page.open_browser()
        task = await press_download(page)
        assert 'Other running downloads still need' in texts(page)
        await page.press(page.button('Cancel'))
        await task
        assert not page.jobs
    asyncio.run(main())


@pytest.mark.parametrize('broken', ['listing', 'drive'])
def test_when_the_check_cannot_be_made_the_download_starts_as_before(download_page, monkeypatch, broken):
    page = download_page

    def fail(*_):
        raise OSError('no')
    if broken == 'listing':
        page.fs.files_for_download = fail
    else:
        monkeypatch.setattr(browser, 'disk_room', lambda folder: None)

    async def main():
        await page.open_browser()
        await (await press_download(page))
        assert not page.dialogs() and [(j.need_bytes, j.volume) for j in page.jobs] == [(0, '')]
    asyncio.run(main())


def test_a_second_click_during_the_check_is_ignored(download_page):
    page = download_page
    page.free = 20 * GB

    async def main():
        await page.open_browser()
        # The menu item, not the row's button: that one has a guard of its own.
        item = next(i for i in page.find(ui.menu_item)
                    if 'To my download folder' in [getattr(c, 'text', '') for c in i.descendants()])
        await asyncio.gather(page.press(item), page.press(item))
        assert len(page.listed) == 1 and len(page.jobs) == 1
    asyncio.run(main())


def test_the_download_button_of_a_closed_dialog_still_checks_and_asks(download_page, no_ui_warnings):  # noqa: F811
    page = download_page

    async def main():
        await page.open_browser()
        await page.send(page.table, 'open_entry', page.table.rows[0])  # no preview for a .bin: a small dialog
        dialog = page.dialogs()[0]
        button = [b for b in page.find(ui.button) if b.text == 'Download' and dialog in b.ancestors()][0]
        slot_parent = button.parent_slot.parent
        listed = page.fs.files_for_download

        def slow(entries):
            import time
            time.sleep(0.3)
            return listed(entries)
        page.fs.files_for_download = slow
        fn = callback_of(button)
        with button.parent_slot:  # as NiceGUI runs a handler
            task = asyncio.ensure_future(fn())
        await asyncio.sleep(0.05)
        with page.client:
            dialog.delete()  # what closing it leads to, while the check still runs
        assert slot_parent.is_deleted
        await asyncio.sleep(0.5)
        assert 'Not enough free space' in texts(page)
        await page.press(page.button('Download anyway'))
        await task
        assert len(page.jobs) == 1 and page.jobs[0].need_bytes == 10 * GB
    asyncio.run(main())


@pytest.mark.parametrize('fits', [True, False])
def test_a_page_left_during_the_check_still_downloads_what_fits(download_page, monkeypatch, fits):
    page, submitted, told = download_page, [], []
    page.free = 20 * GB if fits else GB
    monkeypatch.setattr(manager, 'submit', lambda title, fn, **kw: submitted.append(title) or Job(1, title))
    monkeypatch.setattr(browser.alerts, 'add', lambda *a: told.append(a))

    async def main():
        await page.open_browser()
        listed = page.fs.files_for_download

        def close_the_tab(entries):
            page.client._deleted = True
            return listed(entries)
        page.fs.files_for_download = close_the_tab
        await (await press_download(page))
        assert page.listed and not page.jobs
        assert submitted == (['Download model.bin'] if fits else [])
        assert [t[2] for t in told] == ([] if fits else ['Not started: Download model.bin'])
    asyncio.run(main())


def test_the_browser_download_is_checked_on_the_temp_folder(download_page, monkeypatch):
    page, asked = download_page, []
    monkeypatch.setattr(browser, 'disk_room',
                        lambda folder: asked.append(folder) or platform_utils.Room(20 * GB, 100 * GB, '7'))

    async def nothing(now):
        return None
    monkeypatch.setattr(browser, '_sweep_downloads_off_loop', nothing)

    async def main():
        await page.open_browser()
        item = next(i for i in page.find(ui.menu_item)
                    if 'Through the browser (single file / zip)' in [getattr(c, 'text', '') for c in i.descendants()])
        await asyncio.wait_for(page.press(item), 5)
        assert asked == [Path(tempfile.gettempdir())] and page.jobs[0].need_bytes == 10 * GB
    asyncio.run(main())


# ---------------------------------------------------------------- sync down and copy to a repo

class Bucket:
    """A bucket whose sync plan downloads 10 GB."""
    kind, is_bucket, revision = 'bucket', True, None

    def __init__(self) -> None:
        self.applied, self.copied = [], []
        self.entry = hub.Entry('big.bin', False, size=10 * GB, raw=object())

    def uri(self, path):
        return f'hf://buckets/u/b/{path}'

    def list_dir(self, folder):
        return [self.entry]

    def list_folders(self, folder):
        return []

    def files_for_download(self, entries):
        return list(entries)

    def sync(self, local, remote, direction, delete, include, exclude, plan_file=None, apply_file=None):
        if apply_file:
            self.applied.append(apply_file)
            return None
        op = NS(action='download', path='big.bin', size=10 * GB, reason='new')
        return NS(operations=[op], summary=lambda: {'downloads': 1, 'total_size': 10 * GB})

    def copy_to(self, *args, **kw):
        self.copied.append(args)


@pytest.fixture
def bucket_page(download_page):
    download_page.fs = Bucket()
    return download_page


def test_sync_down_asks_when_run_is_pressed_and_keeps_the_dialog_on_cancel(bucket_page, tmp_path):
    page = bucket_page

    async def main():
        await page.open(browser.browse_page, 'bucket', 'u', 'b')
        item = next(i for i in page.find(ui.menu_item) if any(
            getattr(c, 'text', '') == 'Sync bucket folder to this computer...' for c in i.descendants()))
        opened = asyncio.ensure_future(page.press(item))
        await asyncio.sleep(0.1)
        page.find(ui.input, lambda e: e.props.get('label') == 'Local folder')[0].value = str(tmp_path / 'sync')
        await page.press(page.button('Preview changes'))
        for answer, jobs in (('Cancel', 0), ('Download anyway', 1)):
            task = asyncio.ensure_future(page.press(page.button('Run sync')))
            await asyncio.sleep(0.2)
            assert 'Not enough free space' in texts(page)
            await page.press(page.button(answer))
            await task
            assert len(page.jobs) == jobs
        assert page.jobs[0].need_bytes == 10 * GB
        await opened
    asyncio.run(main())


@pytest.mark.parametrize('dest, asks', [('model', True), ('bucket', False)])
def test_copy_to_a_repo_checks_the_temp_folder(bucket_page, monkeypatch, dest, asks):
    page = bucket_page
    monkeypatch.setattr(browser.hub, 'copy_to_conflicts', lambda *a: ['big.bin'])

    async def main():
        await page.open(browser.browse_page, 'bucket', 'u', 'b')
        page.table = page.find(ui.table)[0]
        page.table.selected = [page.table.rows[0]]
        opened = asyncio.ensure_future(page.press(page.button('Copy to...')))
        await asyncio.sleep(0.2)
        page.find(ui.toggle, lambda e: 'model' in e.options)[0].value = dest
        page.find(ui.input, lambda e: e.props.get('label') == 'Destination id (namespace/name)')[0].value = 'u/other'
        await page.press(page.find(ui.button, lambda e: e.text == 'Copy')[-1])  # the dialog's, not the toolbar's
        await asyncio.sleep(0.2)
        assert 'Overwrite files?' in texts(page)  # the first question; the one about the space comes after it
        await page.press(page.find(ui.button, lambda e: e.text == 'Copy')[-1])
        await asyncio.sleep(0.2)
        assert ('Not enough free space' in texts(page)) is asks
        if asks:
            await page.press(page.button('Cancel'))
        await opened
        assert len(page.jobs) == (0 if asks else 1)
    asyncio.run(main())
