"""1.22.0, the search results on the file browser page: what an action touches, limits and Stop told, late answers,
closed tabs, changes of the repo. The real page and the real RepoFS / BucketFS over a Hub in memory (mem_hub.py)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pytest
from nicegui import Client, ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mem_hub import MemHub  # noqa: E402
from test_audit_1213_ui import (Page, callback_of, event, fresh_settings, fresh_warnings,  # noqa: E402,F401
                                no_ui_warnings)
from test_ui_new_look import new_look  # noqa: E402

from rulz_hf_manager import config, hub, jobs, platform_utils, search  # noqa: E402
from rulz_hf_manager.jobs import manager  # noqa: E402
from rulz_hf_manager.ui import browser, common, retry, search_view, vast_page  # noqa: E402

GB = 1024 ** 3
FILES = {
    'README.md': b'readme', 'a/krea.safetensors': b'one', 'a/deep/er/Krea_V2.safetensors': b'two!',
    'b/krea.safetensors': b'three', 'b/notes.txt': b'four', 'loras/x.txt': b'five',
}
KREA = ['a/deep/er/Krea_V2.safetensors', 'a/krea.safetensors', 'b/krea.safetensors']


class Tab(Page):
    """The page of u/r with a repo in memory. Jobs run for real, in this process."""

    def __init__(self, monkeypatch, files, kind='model', **kw) -> None:
        super().__init__(monkeypatch, '/t-1220')
        self.kind, self.api = kind, MemHub(files, **kw)
        self.said: list[str] = []
        self.tasks: list = []
        self.online = True
        monkeypatch.setattr(hub, '_fixed_api', self.api)
        monkeypatch.setattr(hub, 'repo_summary', lambda kind, repo_id: {'private': False, 'size': 5})
        monkeypatch.setattr(hub.RepoFS, 'branches', lambda fs: ['main', 'dev'])
        monkeypatch.setattr(hub.RepoFS, 'paths_dates', lambda fs, batch: {})
        monkeypatch.setattr(hub, 'current_token', lambda: 'hf_x')
        monkeypatch.setattr(hub, 'account', lambda token: 'bob')
        monkeypatch.setattr(browser, 'disk_room', lambda folder: platform_utils.Room(50 * GB, 100 * GB, '7'))
        # As the real one: it fails in the slot of an element that is gone.
        monkeypatch.setattr(ui, 'notify', lambda text, **kw: self.said.append(str(text)) if ui.context.client else None)
        monkeypatch.setattr(jobs.background_tasks, 'create',
                            lambda coro, name=None: self.tasks.append(asyncio.ensure_future(coro)))
        for name, value in {'jobs': [], 'store': None, '_sem': None}.items():
            monkeypatch.setattr(manager, name, value)
        monkeypatch.setattr(vast_page, 'BASKET', [])
        monkeypatch.setattr(common, '_repo_pages', {})  # a page of another test is not told of changes here
        monkeypatch.setattr(Client, 'has_socket_connection', property(lambda client: self.online))
        monkeypatch.setattr(search_view, 'REST', 0)

    async def start(self, folder: str = '') -> None:
        await self.open(browser.browse_page, self.kind, 'u', 'r', folder)
        self.table = self.find(ui.table)[0]
        self.box = self.find(ui.input, lambda e: e.props.get('placeholder') == 'Filter...')[0]

    async def search(self, text: str) -> None:
        """Type it and press Enter: the key arrives first, then the box's text."""
        await self.send(self.box, 'keydown.enter', text)

    def searching(self, text: str) -> asyncio.Task:
        return asyncio.ensure_future(self.search(text))

    async def held(self) -> None:
        for _ in range(1000):
            if self.api.held.is_set():
                return
            await asyncio.sleep(0.01)
        raise AssertionError('the search asked for no page')

    def paths(self) -> list[str]:
        return sorted(r['path'] for r in self.table.rows)

    def shown(self) -> list[str]:
        """The rows the browser shows, as its filter method picks them from the filter it was sent."""
        if ':filter-method' not in self.table._props or not self.table._props.get('filter'):
            return self.paths()
        numbers = set()
        for part in filter(None, re.search("'([0-9,-]*)'", self.table._props[':filter-method'])[1].split(',')):
            first, _, last = part.partition('-')
            numbers |= set(range(int(first), int(last or first) + 1))
        return sorted(r['path'] for r in self.table.rows if r['n'] in numbers)

    def view(self) -> search_view.SearchView:
        return next(h.__self__ for h in self.client.disconnect_handlers if getattr(h, '__name__', '') == '_left')

    def loading(self) -> bool:
        return bool(self.table._props.get('loading'))

    async def refresh(self) -> None:
        await self.press(self.find(ui.button, lambda e: e.props.get('icon') == 'refresh')[0])

    async def delete(self, button: str = 'Delete') -> None:
        task = asyncio.ensure_future(self.press(self.starts(button)))
        await self.answer(await self.question(), 'Delete')
        await task
        await self.done()

    def tick(self, *paths: str) -> None:
        self.table.selected = [r for r in self.table.rows if r['path'] in paths]

    def banner(self) -> str:
        rows = self.find(ui.row, lambda e: 'rz-banner' in e.classes and 'info' in e.classes and e.visible)
        return ' | '.join(e.text for row in rows for e in row.descendants() if isinstance(e, ui.label))

    def starts(self, text: str):
        """The visible button whose text starts like this, None when there is none."""
        found = [b for b in self.find(ui.button, lambda e: (e.text or '').startswith(text)) if self.seen(b)]
        return found[0] if found else None

    @staticmethod
    def seen(element) -> bool:
        while element is not None:
            if not element.visible:
                return False
            element = element.parent_slot.parent if element.parent_slot else None
        return True

    def footer(self) -> str:
        return next(e.text for e in self.find(ui.label) if 'px-2' in e.classes and re.search(
            r'found|filter|this folder|selected', e.text or ''))

    async def menu(self, text: str) -> None:
        item = next(e for e in self.find(ui.menu_item)
                    if any(getattr(x, 'text', '') == text for x in (e, *e.descendants())))
        await self.press(item)

    async def row(self, action: str, path: str) -> None:
        row = next(r for r in self.table.rows if r['path'] == path)
        await self.send(self.table, 'row_action', {'action': action, 'row': row})

    async def question(self) -> ui.dialog:
        for _ in range(500):
            if found := [d for d in self.dialogs() if d.value]:
                return found[-1]
            await asyncio.sleep(0.01)
        raise AssertionError(f'no question; said: {self.said}')

    @staticmethod
    def texts(element) -> str:
        return ' | '.join(t for e in element.descendants() if (t := getattr(e, 'text', '')))

    async def answer(self, dialog, button: str) -> None:
        found = [e for e in dialog.descendants() if isinstance(e, ui.button) and e.text == button]
        assert found[0].enabled, f'{button} is off'
        await self.press(found[0])

    async def done(self) -> None:
        for _ in range(3):
            while pending := [t for t in self.tasks if not t.done()]:
                await asyncio.wait_for(asyncio.gather(*pending), 10)
            await self.settle(2)


@pytest.fixture
def tab(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))  # the zips

    def make(files=FILES, kind='model', **kw) -> Tab:
        made = Tab(monkeypatch, files, kind, **kw)
        config.get().download_dir = str(tmp_path / 'downloads')
        return made
    return make


def run(main) -> None:
    asyncio.run(asyncio.wait_for(main(), 60))


both_kinds = pytest.mark.parametrize('kind', ['model', 'bucket'])


# ---------------------------------------------------------------- the results

@pytest.mark.parametrize('look', ['old', 'new'])
@both_kinds
def test_enter_searches_every_folder(tab, look, kind, no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab(kind=kind)
        await page.start()
        assert page.paths() == ['README.md', 'a', 'b', 'loras'] and page.banner() == ''
        page.box.value = 'krea'
        await page.search('krea')
        assert page.paths() == KREA and [r['name'] for r in page.table.rows] == [r['path'] for r in page.table.rows]
        whole = 'the whole bucket' if kind == 'bucket' else 'the whole repo'
        assert page.banner() == f'3 file(s) match "krea" in {whole} | 6 file(s) searched'
        assert page.box.value == '', 'the box filters the results from now on'
        assert page.footer().startswith('3 file(s) found, 12 B')
        for text in ('Upload', 'New folder', 'Move', 'Copy', 'Copy to'):
            assert page.starts(text) is None, text
        assert page.starts('Search all folders') and page.starts('Tick all 3')
        for text in ('Download', 'To vast.ai', 'Delete'):
            button = page.starts(text)
            assert button is None or not button.enabled, f'{text} without a tick'
        await page.press(page.find(ui.button, lambda e: e.props.get('aria-label') == 'Close the search')[0])
        assert page.paths() == ['README.md', 'a', 'b', 'loras'] and page.banner() == ''
        assert page.starts('Upload') and page.starts('New folder') and page.starts('Download all here').enabled
        assert ':filter-method' not in page.table._props and page.table.row_filter is None
        assert page.table._props['no-data-label'] == 'This folder is empty.'
    run(main)


def test_the_button_does_the_same_and_an_empty_box_gets_a_hint(tab):
    async def main():
        page = tab()
        await page.start('a')
        await page.press(page.button('Search all folders'))
        assert 'Type what to look for first' in page.said[-1] and page.banner() == '' and 'page' not in page.api.calls
        page.box.value = 'krea'
        await page.press(page.button('Search all folders'))
        assert page.paths() == KREA[:2] and '"krea" in a |' in page.banner()
    run(main)


def test_limits_are_told_and_never_look_complete(tab, monkeypatch):
    monkeypatch.setattr(search, 'SHOW_LIMIT', 10)

    async def main():
        page = tab([f'd{i % 3}/f{i:03d}' for i in range(30)])
        await page.start()
        await page.search('f')
        assert page.banner().startswith('Showing the first 10 of 30 matches for "f"')
        assert 'The other 20 are not in the list' in page.banner() and 'searched' not in page.banner()
        assert page.starts('Tick all 10')
        monkeypatch.setattr(search, 'SCAN_LIMIT', 7)
        await page.search('f')
        assert 'Stopped after 7 files, so there can be more matches' in page.banner()
        page.api.page, page.api.broken_page = 5, 1
        await page.search('f0')
        assert page.banner().startswith('2 match(es) so far')
        assert 'broke off after 2 files' in page.banner() and 'the line is down' in page.banner()
    run(main)


def test_stop_shows_what_was_found_at_once(tab):
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        page.api.hold = 1
        await page.start()
        task = page.searching('f')
        await page.held()
        assert 'Searching for "f"' in page.banner() and page.paths() == ['d'], 'the folder can be used meanwhile'
        await page.press(page.button('Stop'))
        await asyncio.wait_for(task, 5)  # although the Hub does not answer
        assert len(page.paths()) == 9 and 'Stopped after 9 files' in page.banner()
        assert page.banner().startswith('9 match(es) so far for "f"')
        page.api.gate.set()
    run(main)


def test_a_search_that_cannot_start_leaves_the_page_as_it_is(tab, monkeypatch):
    said = []
    monkeypatch.setattr(search_view, 'notify_error', lambda e, prefix='': said.append(prefix + str(e)))

    async def main():
        page = tab()
        page.api.broken_page = 0
        await page.start()
        await page.search('krea')
        assert said == ['Could not search: the line is down'] and page.banner() == ''
        assert page.paths() == ['README.md', 'a', 'b', 'loras']
    run(main)


def test_hidden_files_are_not_in_the_results(tab):
    async def main():
        page = tab({**FILES, 'a/.cache/krea': b'x'})
        config.get().show_hidden = False
        await page.start()
        await page.search('krea')
        assert page.paths() == KREA and '1 match(es) in hidden files are left out' in page.banner()
    run(main)


def test_rows_open_their_folder_and_can_be_previewed(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        slot = page.table.slots['body-cell-actions'].template
        assert 'aria-label="Open folder"' in slot and "action: 'folder'" in slot
        await page.row('folder', 'a/deep/er/Krea_V2.safetensors')
        assert page.paths() == ['a/deep/er/Krea_V2.safetensors'] and page.banner() == ''
        assert 'n' not in page.table.rows[0] and page.starts('Upload')
        await page.search('notes')
        assert page.paths() == [], 'searched below the folder that is open now'
    run(main)


# ---------------------------------------------------------------- ticks and the filter

def test_tick_all_ticks_what_the_filter_shows_and_actions_touch_only_that(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        await page.press(page.starts('Tick all 3'))
        assert page.starts('Untick all 3') and page.starts('Delete 3') and page.starts('Download 3 (12 B)')
        page.box.value = 'B/*'
        assert page.shown() == ['b/krea.safetensors']
        assert page.starts('Delete 1') and page.starts('Send 1 to vast.ai')
        assert page.footer() == ('1 of 3 pass the filter  |  1 (5 B) ticked  |  2 more ticked file(s) are hidden by '
                                 'the filter: nothing happens to them')
        await page.menu('Add to the vast.ai transfer list')
        assert [s.paths for s in vast_page.BASKET] == [['b/krea.safetensors']]
        await page.press(page.starts('Untick all 1'))
        assert page.starts('Delete').text == 'Delete' and not page.starts('Delete').enabled
        page.box.value = ''
        assert page.shown() == KREA and page.starts('Delete 2'), 'the hidden ones kept their ticks'
        page.box.value = 'nothing like it'
        assert page.shown() == [] and page.table._props['filter'], 'not empty: that would show everything'
        assert not page.starts('Tick all').enabled and page.starts('Delete').text == 'Delete'
        for text in ('Add to the vast.ai transfer list', 'Send to my vast.ai instance...', 'To my download folder',
                     'Through the browser (single file / zip)'):
            await page.menu(text)
        assert len(vast_page.BASKET) == 1 and not manager.jobs and not [d for d in page.dialogs() if d.value]
    run(main)


@both_kinds
def test_delete_touches_only_the_ticked_files_that_are_seen(tab, kind):
    async def main():
        page = tab(kind=kind)
        await page.start()
        await page.search('krea')
        await page.press(page.starts('Tick all 3'))
        page.box.value = 'a/'
        task = asyncio.ensure_future(page.press(page.starts('Delete 2')))
        dialog = await page.question()
        text = page.texts(dialog)
        assert 'Delete 2 file(s), 7 B?' in text and KREA[0] in text and KREA[1] in text and KREA[2] not in text
        page.box.value = ''  # nothing done meanwhile changes what was asked
        await page.answer(dialog, 'Delete')
        await task
        await page.done()
        assert set(FILES) - set(page.api.files) == set(KREA[:2])
        assert page.paths() == ['b/krea.safetensors'] and 'Deleted 2 file(s)' in page.said
        assert '1 file(s) match "krea"' in page.banner(), 'the results stay on the screen, up to date'
    run(main)


@both_kinds
def test_a_file_that_changed_since_the_search_is_not_deleted(tab, kind):
    async def main():
        page = tab(kind=kind)
        await page.start()
        await page.search('krea')
        await page.press(page.starts('Tick all 3'))
        page.api.files['b/krea.safetensors'] = b'THREE'
        task = asyncio.ensure_future(page.press(page.starts('Delete 3')))
        await page.answer(await page.question(), 'Delete')
        await task
        await page.done()
        assert page.api.files['b/krea.safetensors'] == b'THREE' and page.paths() == ['b/krea.safetensors']
        left = '1 file(s) changed on the Hub since the search and were left, e.g. "b/krea.safetensors".'
        assert left in page.said and 'Deleted 2 file(s)' in page.said and manager.jobs[0].warning == left
        assert not page.table.selected, 'the tick was for the file as it was'
    run(main)


@pytest.mark.parametrize(('kind', 'count', 'asks'), [
    ('bucket', 49, False), ('bucket', 50, True), ('model', 500, False), ('model', 501, True)])
def test_a_large_delete_wants_the_count_typed(tab, kind, count, asks):
    async def main():
        page = tab([f'd/f{i:04d}' for i in range(count)], kind=kind)
        await page.start()
        await page.search('f')
        await page.press(page.starts('Tick all'))
        task = asyncio.ensure_future(page.press(page.starts('Delete')))
        dialog = await page.question()
        yes = next(e for e in dialog.descendants() if isinstance(e, ui.button) and e.text == 'Delete')
        assert (f'Type {count} to confirm:' in page.texts(dialog)) == asks and yes.enabled != asks
        if asks:
            box = [e for e in dialog.descendants() if isinstance(e, ui.input)][-1]
            for text, good in ((str(count - 1), False), ('', False), (None, False), (f' {count:,} ', True)):
                box.value = text
                assert yes.enabled == good, text
        await page.answer(dialog, 'Cancel')
        await task
        assert not manager.jobs and len(page.api.files) == count
    run(main)


def test_the_count_can_be_typed_as_the_page_writes_it():
    assert all(search_view.is_count(t, 5000) for t in ('5000', '5,000', '5.000', ' 5 000'))
    assert not any(search_view.is_count(t, 5000) for t in ('500', '', None, '5000x', '50000'))


def test_a_folder_that_is_open_is_deleted_as_before(tab):
    """The ticks of a folder's rows, and its plain delete, are not touched by the search."""
    async def main():
        page = tab()
        await page.start()
        page.tick('a')
        task = asyncio.ensure_future(page.press(page.starts('Delete')))
        dialog = await page.question()
        assert 'Delete 1 item(s)?' in page.texts(dialog) and 'a/' in page.texts(dialog)
        await page.answer(dialog, 'Delete')
        await task
        await page.done()
        assert set(page.api.files) == {p for p in FILES if not p.startswith('a/')}
        assert page.paths() == ['README.md', 'b', 'loras']
    run(main)


# ---------------------------------------------------------------- download and vast.ai

@both_kinds
def test_a_download_keeps_the_folders_and_can_be_retried(tab, kind, monkeypatch, tmp_path):
    async def main():
        page = tab(kind=kind)
        monkeypatch.setattr(retry, '_once', common.OnceGuard())
        await page.start()
        await page.search('krea')
        await page.press(page.starts('Tick all 3'))
        fetch = 'download_bucket_files' if kind == 'bucket' else 'hf_hub_download'
        good = getattr(page.api, fetch)

        def broken(*a, **kw):
            raise ConnectionError('down')
        setattr(page.api, fetch, broken)
        await page.menu('To my download folder')
        await page.done()
        job = manager.jobs[0]
        assert job.status == 'error' and job.redo['paths'] == [r['path'] for r in page.table.rows]
        assert job.title == 'Download 3 items'
        setattr(page.api, fetch, good)
        with page.client:
            await retry.retry(job)  # (all files are still there: nothing to ask)
        await page.done()
        folder = tmp_path / 'downloads' / f'{kind}s' / 'u' / 'r'
        got = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob('*') if p.is_file()
               and '.cache' not in p.parts}
        assert got == {p: FILES[p] for p in KREA}, page.said
    run(main)


def test_the_zip_for_the_browser_has_the_folders(tab, monkeypatch):
    handed: list = []
    monkeypatch.setattr(ui.download, 'file', lambda path, filename=None: handed.append((Path(path), filename)))

    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        await page.press(page.starts('Tick all 3'))
        await page.menu('Through the browser (single file / zip)')
        await page.done()
        path, name = handed[0]
        with zipfile.ZipFile(path) as z:
            assert sorted(z.namelist()) == KREA and name == 'r.zip'
    run(main)


def test_what_is_sent_to_vast_ai_keeps_its_folders(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        page.tick(*KREA[:2])
        await page.menu('Add to the vast.ai transfer list')
        await page.row('folder', 'b/krea.safetensors')
        page.tick('b/krea.safetensors')
        await page.menu('Add to the vast.ai transfer list')
        found, plain = vast_page.BASKET
        assert (found.base, sorted(found.paths), found.dirs) == ('', KREA[:2], []) and plain.base is None
    run(main)


# ---------------------------------------------------------------- late answers, other views, closed tabs

def test_going_to_a_folder_drops_a_search_that_still_runs(tab):
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        page.api.hold = 1
        await page.start()
        task = page.searching('f')
        await page.held()
        await page.send(page.table, 'open_entry', page.table.rows[0])
        await asyncio.wait_for(task, 5)
        page.api.gate.set()
        await page.settle()
        assert len(page.paths()) == 30 and page.banner() == '' and 'n' not in page.table.rows[0]
        assert page.starts('Upload')
    run(main)


def test_a_folder_listing_that_comes_late_does_not_replace_the_results(tab, monkeypatch):
    async def main():
        page = tab()
        await page.start()
        real, go, asked = hub.RepoFS.list_dir, asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()

        def slow(fs, folder):
            out = real(fs, folder)
            loop.call_soon_threadsafe(asked.set)
            asyncio.run_coroutine_threadsafe(go.wait(), loop).result(10)
            return out
        monkeypatch.setattr(hub.RepoFS, 'list_dir', slow)
        with page.client:
            button = page.find(ui.button, lambda e: e.props.get('icon') == 'refresh')[0]
            refresh = asyncio.ensure_future(page.press(button))
        await asked.wait()
        await page.search('krea')
        go.set()
        await refresh
        assert page.paths() == KREA and 'match "krea"' in page.banner() and not page.table._props.get('loading')
    run(main)


def test_only_the_last_of_two_searches_counts(tab):
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)] + ['e/g'], page=10)
        page.api.hold = 1
        await page.start()
        first = page.searching('f')
        await page.held()
        page.api.hold = None
        await page.search('g')
        page.api.gate.set()
        await asyncio.wait_for(first, 5)
        assert page.paths() == ['e/g'] and '"g"' in page.banner()
    run(main)


async def lose(page: Tab, monkeypatch) -> None:
    """The browser is gone, and 3 s have passed."""
    real, page.online = asyncio.sleep, False
    with monkeypatch.context() as m:
        m.setattr(search_view.asyncio, 'sleep', lambda s, *a: real(0, *a))
        for handler in page.client.disconnect_handlers:
            if getattr(handler, '__name__', '') == '_left':
                await handler()


@pytest.mark.parametrize('again', [False, True])
@pytest.mark.parametrize('back', [True, False])
def test_a_lost_tab_makes_no_more_requests_and_one_that_comes_back_goes_on(tab, monkeypatch, back, again):
    """``again``: not the user's search, but the one that brings the results up to date after a change."""
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        await page.start()
        if again:
            await page.search('f')
            page.api.files['d/f999'] = b'new'
            changed_file(page)
        page.api.hold = 1
        page.api.calls.clear()
        task = asyncio.ensure_future(page.settle()) if again else page.searching('f')
        await page.held()
        await lose(page, monkeypatch)
        page.api.gate.set()
        await asyncio.sleep(0.2)
        assert page.api.calls == ['page', 'page'] and not task.done(), 'only the page that was on its way'
        if back:
            page.online = True
            with page.client:
                for handler in page.client.connect_handlers:
                    handler()
        else:
            page.client.delete()  # what NiceGUI does after 10 s
        await asyncio.wait_for(task, 5)
        assert len(page.api.calls) == (4 if back else 2), page.api.calls
        if back:
            assert len(page.paths()) == (31 if again else 30) and 'Stopped' not in page.banner()
    run(main)


def test_a_deleted_page_lets_go_of_everything(tab, no_ui_warnings):  # noqa: F811
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        await page.start()
        await page.search('f00')
        page.api.hold, page.api.calls[:] = 1, []
        page.api.held.clear()
        task = page.searching('f')
        await page.held()
        page.client.delete()
        page.api.gate.set()
        await asyncio.wait_for(task, 5)
        assert page.api.calls == ['page', 'page']
    run(main)


def test_changing_the_branch_stops_the_search(tab, monkeypatch):
    went: list = []
    monkeypatch.setattr(ui.navigate, 'to', lambda url, **kw: went.append(url))

    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        page.api.hold = 1
        await page.start()
        task = page.searching('f')
        await page.held()
        page.find(ui.select, lambda e: 'dev' in (e.options or []))[0].value = 'dev'
        await asyncio.wait_for(task, 5)
        page.api.gate.set()
        assert went and 'dev' in went[0]
        assert page.api.calls.count('page') == 2
    run(main)


# ---------------------------------------------------------------- the repo changes

def changed_file(page: Tab):
    """What a job of any tab does at its end."""
    with page.client:
        common.refresh_repo(page.kind, 'u/r')


@both_kinds
def test_a_small_repo_is_searched_again_after_a_change(tab, kind):
    async def main():
        page = tab(kind=kind)
        await page.start()
        await page.search('krea')
        page.tick('a/krea.safetensors', 'b/krea.safetensors')
        page.box.value = 'krea.'
        page.table.pagination = {**page.table.pagination, 'page': 1, 'rowsPerPage': 50}
        page.api.files['b/krea.safetensors'] = b'other content'
        page.api.files['0/krea.new'] = b'new'
        changed_file(page)
        await page.done()
        assert page.paths() == sorted([*KREA, '0/krea.new']) and '4 file(s) match' in page.banner()
        assert page.box.value == 'krea.' and page.shown() == ['0/krea.new', 'a/krea.safetensors', 'b/krea.safetensors']
        assert [r['path'] for r in page.table.selected] == ['a/krea.safetensors'], 'the other one changed'
        assert page.table.selected[0]['n'] == page.table.rows.index(page.table.selected[0])
        assert page.table.pagination['rowsPerPage'] == 50 and page.starts('Delete 1')
    run(main)


def test_a_huge_repo_is_not_searched_again_after_a_change(tab, monkeypatch):
    monkeypatch.setattr(search_view, 'RERUN_FILES', 5)

    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        page.api.calls.clear()
        del page.api.files['a/krea.safetensors']
        page.api.files['0/krea.new'] = b'new'
        changed_file(page)
        await page.done()
        assert 'page' not in page.api.calls and page.paths() == [KREA[0], KREA[2]]
        assert 'New ones are not in the list' in page.banner() and page.button('Search again')
        await page.press(page.button('Search again'))
        assert len(page.paths()) == 3 and page.button('Search again') is None
    run(main)


def test_many_changes_at_once_are_one_look(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        page.api.calls.clear()
        for _ in range(5):
            changed_file(page)
        waiting = list(page.pending)
        assert waiting
        page.pending.clear()
        with page.client:
            await asyncio.gather(*[r for cb in waiting if asyncio.iscoroutine(r := cb())])
        assert 1 <= page.api.calls.count('page') <= 2, page.api.calls
    run(main)


def test_a_change_while_the_search_runs_is_not_missed(tab):
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        page.api.hold = 2
        await page.start()
        task = page.searching('f')
        await page.held()
        page.api.files['d/f000'] = b'longer'
        changed_file(page)
        await page.settle()
        page.api.hold = None
        page.api.gate.set()
        await asyncio.wait_for(task, 5)
        assert next(r['size'] for r in page.table.rows if r['path'] == 'd/f000') == 6 and 'match "f"' in page.banner()
    run(main)


def test_results_that_cannot_be_checked_stay_and_say_so(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        page.api.broken_page = 0
        changed_file(page)
        await page.done()
        assert page.paths() == KREA and 'some of these files may have changed or be gone' in page.banner()
        assert not page.table._props.get('loading')
    run(main)


def test_a_search_that_fails_does_not_hide_a_change(tab, monkeypatch):
    """It stops the look at the old results that was on its way."""
    said = []

    async def main():
        page = tab()
        await page.start()
        await page.search('krea')

        def back(e, prefix=''):
            said.append(prefix + str(e))
            page.api.broken_page = None  # the line is there again
        monkeypatch.setattr(search_view, 'notify_error', back)
        page.api.hold = 0
        del page.api.files['a/krea.safetensors']
        changed_file(page)
        look = asyncio.ensure_future(page.settle())
        await page.held()
        page.api.broken_page = 0
        failing = page.searching('zzz')
        await asyncio.sleep(0.05)
        page.api.gate.set()
        await failing
        await look
        assert said == ['Could not search: the line is down']
        assert page.paths() == [KREA[0], KREA[2]] and not page.loading()
    run(main)


def test_a_search_that_fails_leaves_the_old_results_marked_as_old(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        page.api.broken_page = 0  # and it stays down
        changed_file(page)
        with page.client:
            page.view().repo_changed()  # (the page's timer for the refresh has not come yet)
        await page.search('zzz')
        assert 'Files were changed since this search' in page.banner() and 'searched' not in page.banner()
        await page.press(page.button('Search again'))
        assert page.said[-1] == 'Could not search: Network problem: the line is down'
        page.api.broken_page = None
        await page.press(page.button('Search again'))
        assert '6 file(s) searched' in page.banner()
    run(main)


def test_refresh_during_a_first_search_is_no_change(tab, monkeypatch):
    monkeypatch.setattr(search_view, 'RERUN_FILES', 5)

    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        page.api.hold = 1
        await page.start()
        task = page.searching('f')
        await page.held()
        await page.refresh()
        page.api.hold = None
        page.api.gate.set()
        await task
        assert '30 file(s) searched' in page.banner() and 'changed' not in page.banner()
        assert page.api.calls.count('page') == 4 and 'info' not in page.api.calls, 'one search'
    run(main)


def test_refresh_during_a_second_search_leaves_it_alone(tab):
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        await page.start()
        await page.search('f')
        page.api.hold = 1
        task = page.searching('f00')
        await page.held()
        await page.refresh()
        page.api.gate.set()
        await asyncio.wait_for(task, 5)
        assert '"f00"' in page.banner() and len(page.paths()) == 10
    run(main)


def test_a_search_that_was_stopped_is_not_run_again_after_a_change(tab):
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        page.api.hold = 1
        await page.start()
        task = page.searching('f')
        await page.held()
        await page.press(page.button('Stop'))
        await task
        page.api.gate.set()
        page.api.hold = None
        await asyncio.sleep(0.05)
        page.api.calls.clear()
        changed_file(page)
        await page.done()
        assert 'page' not in page.api.calls and len(page.paths()) == 9
        assert 'Stopped after 9 files' in page.banner() and 'New ones are not in the list' in page.banner()
    run(main)


def test_the_list_shows_that_it_is_old_while_the_next_look_waits(tab, monkeypatch):
    """The pause between two looks can be long, and the rows can still be ticked and pressed."""
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        page.view()._rest_until = time.monotonic() + 0.5
        page.api.calls.clear()
        changed_file(page)
        look = asyncio.ensure_future(page.settle())
        await asyncio.sleep(0.15)
        assert page.loading() and page.api.calls == ['folder'] * page.api.calls.count('folder'), 'it waits'
        await look
        assert not page.loading() and page.api.calls.count('page') == 1
        monkeypatch.setattr(search_view, 'REST', 5)
        page.api.wait = 0.1
        changed_file(page)
        await page.settle()
        assert page.view()._rest_until - time.monotonic() > 0.2, 'as long as the last look took, five times'
        changed_file(page)
        look = asyncio.ensure_future(page.settle())
        await asyncio.sleep(0.15)
        assert page.loading()
        page.api.wait, page.api.hold = 0, 0
        page.api.held.clear()
        other = page.searching('notes')  # its own spinner says that something is on its way
        await page.held()
        assert not page.loading()
        page.api.gate.set()
        await other
        await look
        assert page.paths() == ['b/notes.txt'] and not page.loading()
    run(main)


def test_tick_all_keeps_its_count_when_the_banner_is_drawn_again(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        page.box.value = 'nothing like it'
        page.api.broken_page = 0
        changed_file(page)
        await page.done()
        assert 'changed since' in page.banner() and page.starts('Tick all').text == 'Tick all'
        assert not page.starts('Tick all').enabled
        await page.search('zzz')
        assert not page.starts('Tick all').enabled
        page.box.value = ''
        assert page.starts('Tick all 3').enabled
        await page.search('zzz')
        assert page.starts('Tick all 3').enabled
    run(main)


def test_a_change_does_not_send_a_filtered_list_to_its_first_page(tab):
    """The table in the browser goes there whenever the filter's text changes."""
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)])
        await page.start()
        await page.search('d')
        page.box.value = 'f'
        before = page.table._props['filter']
        page.tick('d/f003')
        page.view().changed()
        await page.delete()
        assert page.table._props['filter'] == before and len(page.shown()) == 29 and 'd/f003' not in page.shown()
        page.box.value = 'f00'
        assert page.table._props['filter'] != before and len(page.shown()) == 9
    run(main)


# ---------------------------------------------------------------- a delete that fails, and other tabs

def test_a_commit_in_the_middle_of_a_delete_is_told_and_delete_works_again(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        await page.press(page.starts('Tick all 3'))
        page.api.before_commit = lambda: page.api.files.update({'c/krea.new': b'new'})
        await page.delete()
        assert page.said[-1] == ('Delete 3 item(s) from u/r failed: The repo got a new commit meanwhile, so nothing '
                                 'was deleted. Press Delete again.')
        assert set(page.api.files) == {*FILES, 'c/krea.new'} and page.paths() == sorted([*KREA, 'c/krea.new'])
        page.api.before_commit = lambda: None
        await asyncio.sleep(0.65)  # the guard against a double click
        await page.delete('Delete 3')
        assert page.paths() == ['c/krea.new'] and 'Deleted 3 file(s)' in page.said
    run(main)


def test_a_bucket_delete_that_breaks_off_updates_the_results(tab, monkeypatch):
    async def main():
        page = tab(kind='bucket')
        await page.start()
        await page.search('krea')
        await page.press(page.starts('Tick all 3'))

        def half(bucket_id, *, delete=None, **kw):
            del page.api.files[KREA[0]]
            raise ConnectionError('the line is down')
        monkeypatch.setattr(page.api, 'batch_bucket_files', half)
        await page.delete()
        assert 'failed: ' in page.said[-1] and page.paths() == KREA[1:] and page.starts('Delete 2')
    run(main)


@both_kinds
def test_one_file_deleted_from_its_row_must_be_as_it_was_found(tab, kind):
    async def main():
        page = tab(kind=kind)
        await page.start()
        await page.search('krea')
        page.api.files['a/krea.safetensors'] = b'other'
        for path in ('a/krea.safetensors', 'b/krea.safetensors'):
            task = asyncio.ensure_future(page.row('delete', path))
            await page.answer(await page.question(), 'Delete')
            await task
            await asyncio.sleep(0.65)  # the guard against a double click
        await page.done()
        assert page.api.files['a/krea.safetensors'] == b'other' and 'b/krea.safetensors' not in page.api.files
        assert any('changed on the Hub since the search' in t for t in page.said)
    run(main)


@pytest.mark.parametrize('how', ['folder', 'row', 'results', 'fails', 'closed tab'])
def test_a_delete_tells_every_tab_that_shows_the_repo_once(tab, monkeypatch, how):
    async def main():
        told = []
        page = tab()
        await page.start()
        for name, repo in (('same', 'u/r'), ('other', 'u/x')):
            with Client(ui.page(f'/t-1220-{name}')):
                common.shows_repo('model', repo, lambda name=name: told.append(name))
        if how in ('results', 'fails'):
            await page.search('krea')
        if how == 'fails':
            page.api.before_commit = lambda: page.api.files.update({'c/new': b'new'})
        page.api.calls.clear()
        if how == 'row':
            task = asyncio.ensure_future(page.row('delete', 'README.md'))
        else:
            page.tick(page.table.rows[0]['path'])
            page.view().changed()
            task = asyncio.ensure_future(page.press(page.starts('Delete')))
        await page.answer(await page.question(), 'Delete')
        await task
        if how == 'closed tab':
            page.client.delete()
        await page.done()
        assert told == ['same']
        looks = page.api.calls.count('page' if page.view().found else 'folder') if how != 'closed tab' else 1
        assert looks == 1, page.api.calls
    run(main)


@both_kinds
def test_a_failed_delete_in_a_folder_keeps_the_ticks(tab, kind, monkeypatch):
    async def main():
        page = tab({f'f{i}': b'x' * (i + 1) for i in range(4)}, kind=kind)
        await page.start()
        page.tick('f0', 'f1', 'f2')
        page.view().changed()

        def fails(*a, **kw):
            page.api.files['f1'] = b'other content'
            raise ConnectionError('the line is down')
        monkeypatch.setattr(page.api, 'batch_bucket_files' if kind == 'bucket' else 'create_commit', fails)
        await page.delete()
        assert any('failed: ' in t for t in page.said)
        assert [r['path'] for r in page.table.selected] == ['f0', 'f2'], 'f1 is another file now'
        assert page.starts('Download (2)')
        changed_file(page)  # by another tab
        await page.done()
        assert len(page.table.selected) == 2
        monkeypatch.setattr(type(page.view().fs), 'list_dir', fails)
        changed_file(page)
        await page.done()
        assert len(page.paths()) == 4 and len(page.table.selected) == 2 and not page.loading()
        await page.refresh()  # (asked for: then the empty list says that nothing could be read)
        assert page.paths() == []
    run(main)


@pytest.mark.parametrize('results', [True, False])
def test_a_tab_that_was_away_when_its_delete_ended_is_refreshed_when_it_is_back(tab, results):
    async def main():
        page = tab({'f0': b'1', 'f1': b'2'})
        await page.start()
        if results:
            await page.search('f')
        page.tick('f0')
        page.view().changed()
        real = page.api.before_commit

        def away():
            page.online = False
            return real() if real else None
        page.api.before_commit = away
        await page.delete()
        assert page.paths() == ['f0', 'f1'] and set(page.api.files) == {'f1'}
        page.online = True

        def back():
            with page.client:
                for handler in page.client.connect_handlers:
                    handler()
        back()
        await page.done()
        assert page.paths() == ['f1']
        page.api.calls.clear()
        back()
        await page.done()
        assert not page.api.calls, 'only once'
    run(main)


def test_a_look_that_waits_shows_the_bar_again_after_a_failed_search(tab):
    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        page.view()._rest_until = time.monotonic() + 0.6
        changed_file(page)
        look = asyncio.ensure_future(page.settle())
        await asyncio.sleep(0.1)
        page.api.broken_page = 0
        await page.search('zzz')
        assert page.loading(), 'the rows are still old'
        page.api.broken_page = None
        await look
        assert not page.loading() and '6 file(s) searched' in page.banner()
    run(main)


def test_a_first_search_that_is_closed_does_not_leave_its_words_as_a_filter(tab):
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)], page=10)
        page.api.hold = 1
        await page.start()
        page.box.value = 'f0'
        task = page.searching('f0')
        await page.held()
        await page.send(page.box, 'keydown.esc')
        page.api.gate.set()
        await asyncio.wait_for(task, 5)
        assert page.box.value == '' and page.paths() == ['d']
    run(main)


# ---------------------------------------------------------------- keys, speed

def test_a_new_search_says_that_it_dropped_the_ticks(tab):
    async def main():
        page = tab()
        await page.start()
        page.tick('a')
        await page.search('krea')
        assert page.said == ['These are new results: your 1 tick(s) were dropped']
        await page.press(page.starts('Tick all 3'))
        await page.search('notes')
        assert page.said[1:] == ['These are new results: your 3 tick(s) were dropped']
        assert not page.table.selected and page.paths() == ['b/notes.txt']
        await page.search('krea')
        await page.press(page.starts('Tick all 3'))
        await page.refresh()
        assert len(page.said) == 2 and len(page.table.selected) == 3, 'the same search keeps them'
    run(main)


node = pytest.mark.skipif(not shutil.which('node'), reason='needs node to run the JavaScript')


def in_node(code: str):
    return json.loads(subprocess.run([shutil.which('node'), '-e', f'console.log(JSON.stringify({code}))'],
                                     capture_output=True, text=True, check=True, timeout=30).stdout)


@node
def test_the_browser_shows_the_rows_the_app_counts(tab):
    async def main():
        page = tab([f'd/f{i:03d}' for i in range(30)])
        await page.start()
        await page.search('f')
        for text in ('f00', '*5', 'zzz', 'f029'):
            page.box.value = text
            got = in_node(f"({page.table._props[':filter-method']})({json.dumps(page.table.rows)}, 'x', [], null)")
            assert sorted(r['path'] for r in got) == page.shown() and len(got) == len(page.view()._shown()), text
    run(main)


@node
def test_enter_sends_the_text_of_the_box_itself(tab):
    """The box tells its text a quarter of a second later (debounce): Enter must not search for the one before."""
    async def main():
        page = tab()
        await page.start()
        keys = next(x for x in page.box._event_listeners.values() if x.type == 'keydown.enter').js_handler
        got = in_node(f"""(() => {{ const sent = [], emit = (x) => sent.push(x), handler = {keys};
            for (const e of [{{}}, {{repeat: true}}, {{isComposing: true}}])
                handler({{...e, target: {{value: 'krea'}}}});
            return sent; }})()""")
        assert got == ['krea']
    run(main)



def test_escape_closes_the_results_but_an_open_dialog_first(tab):
    def key(page):
        keyboard = page.find(ui.keyboard)[-1]
        assert set(keyboard._props['ignore']) >= {'input', 'textarea'}
        return next(iter(keyboard._key_handlers))

    async def main():
        page = tab()
        await page.start()
        await page.search('krea')
        press = type('E', (), {'action': type('A', (), {'keydown': True}), 'key': type('K', (), {'escape': True})})
        with page.client.content:
            dialog = ui.dialog(value=True)
        await key(page)(press)
        assert page.banner(), 'the dialog closes, not the results behind it'
        dialog.value = False
        tabs = page.find(ui.tab_panels)[0]
        tabs._change_handlers = []  # (it would load the history)
        tabs.value = 'history'
        await key(page)(press)
        assert page.banner(), 'on the History tab nobody sees what Esc would close'
        tabs.value = 'files'
        page.client.rz_esc_used = time.monotonic()
        with page.client:
            await key(page)(press)
        assert page.banner(), 'this Esc has closed the Activity panel over it'
        page.client.rz_esc_used -= 1
        with page.client:
            await key(page)(press)
        assert page.banner() == '' and page.paths() == ['README.md', 'a', 'b', 'loras']
        await page.search('krea')
        await page.send(page.box, 'keydown.esc')
        assert page.banner() == ''
    run(main)


def test_ticks_and_filters_of_5000_results_do_not_send_the_rows(tab):
    async def main():
        page = tab([f'data/part_{i // 100:03d}/sample_{i:06d}' for i in range(5000)])
        await page.start()
        await page.search('sample')
        assert len(page.table.rows) == 5000 and len(page.table._to_dict()['props']['rows']) == 5000
        page.table.client.outbox.updates.clear()
        await page.press(page.starts('Tick all 5,000'))
        sent = page.table._to_dict()['props']
        assert 'rows' not in sent and sent['selected'][0] == {'path': page.table.rows[0]['path']}
        assert len(sent['selected']) == 5000
        page.box.value = '*7'
        assert len(page.table._props[':filter-method']) < 4400 and len(page.shown()) == 500
    run(main)


def test_ranges():
    assert search_view.ranges([]) == '' and search_view.ranges([0, 1, 2, 5, 7, 8]) == '0-2,5,7-8'
