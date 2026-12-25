"""1.24.0, the page of the storage report and the two ways to it: the real pages and the real huggingface_hub over a Hub
on this computer."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from nicegui import ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage_hub import StorageHub, big, sha, stored  # noqa: E402
from test_1220_search_ui import Tab  # noqa: E402
from test_audit_1213_ui import (callback_of, double_click, fresh_settings, fresh_warnings,  # noqa: E402,F401
                                no_ui_warnings)
from test_ui_new_look import new_look  # noqa: E402

from rulz_hf_manager import hub  # noqa: E402
from rulz_hf_manager.jobs import manager  # noqa: E402
from rulz_hf_manager.ui import browser, common, dashboard, storage_page  # noqa: E402

looks = pytest.mark.parametrize('look', ['old', 'new'])


class StorageTab(Tab):
    def __init__(self, monkeypatch, repo='model:u/r', role='write', mine=('u',), others=()) -> None:
        super().__init__(monkeypatch, {})
        self.fake = StorageHub(repo, others)
        monkeypatch.setattr(hub, '_fixed_api', self.fake.api())
        self.ident = NS(name='u', fullname='', avatar='', namespaces=list(mine), token_role=role, token_name='',
                        is_oauth=False, expires=None, orgs=list(mine[1:])) if mine else None
        monkeypatch.setattr(hub, 'whoami', lambda force=False: self.ident)
        monkeypatch.setattr(hub, '_hub_clock', None)
        monkeypatch.setattr(hub, '_seen_rows', {})
        monkeypatch.setattr(dashboard, '_last_namespace', None)
        monkeypatch.setattr(storage_page, '_carry', {})
        self.went: list[str] = []
        monkeypatch.setattr(ui.navigate, 'to', lambda url, new_tab=False: self.went.append(url))

    async def report(self, settle: bool = True) -> None:
        kind, name = self.fake.repo.split(':')
        await self.open(storage_page.storage_page, kind, *name.split('/'), settle=settle)

    def text(self) -> str:
        return self.texts(self.client.content) + ' '.join(r['name'] for t in self.find(ui.table) for r in t.rows)

    def view(self) -> storage_page.StorageView:
        return callback_of(self.button('Check again')).__self__

    async def until(self, test) -> None:
        for _ in range(500):
            if test():
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f'did not happen; the page says: {self.text()}')

    def hold(self, what: str) -> threading.Event:
        """The Hub's answer to ``what`` waits for this."""
        go = threading.Event()
        self.fake.instead[what] = lambda: go.wait(10) and None
        return go


@pytest.fixture
def tab(monkeypatch):
    made = []

    def make(*a, **kw) -> StorageTab:
        made.append(StorageTab(monkeypatch, *a, **kw))
        return made[-1]
    yield make
    for page in made:
        for button in page.find(ui.button, lambda e: e.text == 'Check again'):
            callback_of(button).__self__.stop()  # after a failed test: its thread would wait for a browser
        page.fake.close()


def run(main) -> None:
    asyncio.run(asyncio.wait_for(main(), 30))


@looks
def test_the_page(tab, look, no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab()
        page.fake.lfs = [stored('new', size=10 ** 9), stored('old', 'loras/v1.safetensors', 2 * 10 ** 9),
                         stored('nameless', None, 5), stored('young', days=1), stored('undated', pushedAt='?', size=0)]
        page.fake.groups |= {'tags': {'v1': 'c1', 'v2': 'c1'}, 'pullRequests': {'1': 'c1'}}
        await page.report()
        text = page.text()
        for said in ('All large files | 5 | 2.8 GB | 3 GB', 'In use | 1 | 953.7 MB | 1 GB',
                     'Not used any more | 2 | 1.9 GB | 2 GB', 'younger than 7 days | 2 | 1000 B | 1 kB',
                     'The whole repo, says the Hub |  | 1.0 GB | 1.07 GB',
                     'Looked at 1 branch, 2 tags and 1 pull request (1 commit)', 'Nothing is deleted here',
                     'A file is in use when any of these has it.', '1 file without a date that can be read counts',
                     'As the Hub writes it', 'can lag behind', 'one possible name',
                     'earlier commit can still be downloaded'):
            assert said.replace(' |  | ', ' | ') in text, said
        table = page.find(ui.table)[0]
        assert [(r['sha'], r['name'], r['size']) for r in table.rows] == [
            (sha('old'), 'loras/v1.safetensors', 2 * 10 ** 9), (sha('nameless'), '', 5)]
        assert [r['hub'] for r in table.rows] == ['2 GB', '5 B']
        assert [c['label'] for c in table.columns] == ['Possible name', 'Size', 'As the Hub writes it', 'Pushed']
        size = next(c for c in table.columns if c['name'] == 'size')
        assert size[':format'] == common.SIZE_FORMAT_JS  # else the browser shows plain bytes
        cell = table.slots['body-cell-name'].template
        assert 'props.row.name ||' in cell and 'props.row.sha' in cell
        assert table.pagination['sortBy'] == 'size' and table.pagination['descending']
        assert page.button('Check again').enabled
        assert table.pagination['rowsPerPage'] == 50 and table.props.get('selection') in (None, 'none')
        assert 'do not agree' not in text and not manager.jobs
        await page.press(page.button("Open the repo's settings on the Hub"))
        await page.press(page.button('Browse files'))
        assert page.went == [f'{page.fake.url}/u/r/settings', '/browse/model/u/r']
        assert not page.find(ui.checkbox) and not [
            b for b in page.find(ui.button) if any(w in (b.text or '').lower() for w in ('delete', 'free', 'remove'))]
    run(main)


@pytest.mark.parametrize('repo, url', [('dataset:u/r', '/datasets/u/r/settings'),
                                       ('space:u/r', '/spaces/u/r/settings')])
def test_the_settings_page_of_each_kind(tab, repo, url):
    async def main():
        page = tab(repo)
        await page.report()
        await page.press(page.button("Open the repo's settings on the Hub"))
        assert page.went == [page.fake.url + url]
    run(main)


def test_nothing_old_and_lists_that_do_not_agree(tab):
    async def main():
        page = tab()
        page.fake.lfs = []
        await page.report()
        assert 'None: every large file is in use' in page.text() and not page.find(ui.table)
        assert '1 large file in use is missing' in page.text() and 'may be wrong' in page.text()
        page.fake.lfs = [stored('new')]
        await page.press(page.button('Check again'))
        assert 'may be wrong' not in page.text() and 'without a date' not in page.text()
    run(main)


@looks
def test_no_report_says_why_and_shows_no_number(tab, look, no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab()
        page.fake.instead['lfs-files'] = 403, 'This token may not do that'
        await page.report()
        assert 'No report' in page.text() and 'refused it (403): This token may not do that.' in page.text()
        assert 'All large files' not in page.text() and not page.find(ui.table)
        page.fake.instead.clear()
        await page.press(page.button('Check again'))  # the button is still there, and works
        assert 'No report' not in page.text() and page.find(ui.table)
        page.fake.instead['refs'] = 429
        await page.press(page.button('Check again'))  # nor is the report from before left on the page
        assert 'Rate limited' in page.text() and not page.find(ui.table) and page.view().report is None
    run(main)


@pytest.mark.parametrize('kw, says', [
    ({'mine': ()}, 'Add your Hugging Face token'), ({'mine': ('me',)}, 'your own repos'), ({'mine': ('me', 'U')}, ''),
    ({'role': 'read'}, '')])
def test_only_for_own_repos_also_with_a_token_that_can_only_read(tab, kw, says):
    async def main():
        page = tab(**kw)
        await page.report()
        assert (says in page.text() and not page.fake.asked) if says else page.find(ui.table)
    run(main)


def test_who_you_are_is_not_known(tab, monkeypatch):
    async def main():
        page = tab()

        def fails(force=False):
            raise ConnectionError('offline')
        monkeypatch.setattr(hub, 'whoami', fails)
        await page.report()
        assert 'No report' in page.text() and 'offline' in page.text()
    run(main)


@looks
def test_progress_and_cancel(tab, look, monkeypatch, no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()
    ran = []
    monkeypatch.setattr(ui, 'run_javascript', lambda code, **kw: ran.append(code) if 'focus()' in code else None)

    async def main():
        page = tab()
        page.fake.groups['tags'] = {f'v{n}': f't{n}' for n in range(30)}
        page.fake.trees |= {f't{n}': [] for n in range(30)}
        go = page.hold('tree')
        task = asyncio.ensure_future(page.report())
        await page.until(lambda: sum(a.startswith('tree') for a in page.fake.asked) == 4)
        with page.client:
            [cb for cb in page.repeating if cb.__name__ == 'show'][-1]()
        assert page.find(ui.linear_progress)[-1].value == 0
        assert '0 of 31 commits' in page.text() and not page.button('Check again').enabled
        await page.press(page.button('Cancel'))
        assert 'Cancelled' in page.text() and page.button('Check again').enabled  # at once: the Hub still waits
        asked = len(page.fake.asked)
        assert ran and page.find(ui.label, lambda e: e.text == 'Cancelled')[0].props['tabindex'] == '-1'  # the focus
        go.set()
        await task
        assert len(page.fake.asked) == asked and 'Cancelled' in page.text()  # nothing more, and nothing drawn over it
        page.fake.instead.clear()
        await page.press(page.button('Check again'))
        assert page.find(ui.table) and page.fake.asked.count('info') == 3
    run(main)


def test_the_bar_moves(tab):
    async def main():
        page = tab()
        page.fake.groups['tags'] = {f'v{n}': f't{n}' for n in range(3)}
        page.fake.trees |= {f't{n}': [] for n in range(3)}
        go = page.hold('tree/c1')
        task = asyncio.ensure_future(page.report())
        await page.until(lambda: page.repeating and page.view().running and page.view().running.at[1] == 3)
        with page.client:
            [cb for cb in page.repeating if cb.__name__ == 'show'][-1]()
        assert page.find(ui.linear_progress)[-1].value == 0.75
        go.set()
        await task
    run(main)


def test_what_a_cancelled_check_still_finds_does_not_replace_the_next_one(tab):
    async def main():
        page = tab()
        go = page.hold('lfs-files')
        first = asyncio.ensure_future(page.report())
        await page.until(lambda: 'lfs-files' in page.fake.asked)
        await page.press(page.button('Cancel'))
        again = page.hold('refs')
        second = asyncio.ensure_future(page.press(page.button('Check again')))
        await page.until(lambda: page.fake.asked.count('refs') == 2)
        go.set()
        await first
        assert 'Looking at the repo' in page.text() and not page.find(ui.table)
        again.set()
        await second
        assert page.find(ui.table)
    run(main)


def test_a_double_start_runs_once(tab):
    async def main():
        page = tab()
        await page.report()
        page.fake.asked.clear()
        page.fake.wait = 0.02
        await double_click(page.button('Check again'))
        assert page.fake.asked.count('lfs-files') == 1 and page.find(ui.table)
    run(main)


def test_leaving_the_page_stops_it(tab):
    async def main():
        page = tab()
        page.fake.groups['tags'] = {f'v{n}': f't{n}' for n in range(30)}
        page.fake.trees |= {f't{n}': [] for n in range(30)}
        go = page.hold('tree')
        task = asyncio.ensure_future(page.report())
        await page.until(lambda: sum(a.startswith('tree') for a in page.fake.asked) == 4)
        page.client.delete()
        go.set()
        await asyncio.wait([task])
        assert sum(a.startswith('tree') for a in page.fake.asked) == 4
    run(main)


def test_a_page_without_its_browser_asks_for_nothing_more_until_it_is_back(tab):
    async def main():
        page = tab()
        page.fake.groups['tags'] = {f'v{n}': f't{n}' for n in range(30)}
        page.fake.trees |= {f't{n}': [] for n in range(30)}
        go = page.hold('tree')
        task = asyncio.ensure_future(page.report())
        await page.until(lambda: sum(a.startswith('tree') for a in page.fake.asked) == 4)
        page.online = False
        go.set()
        await asyncio.sleep(0.4)
        assert sum(a.startswith('tree') for a in page.fake.asked) == 4 and not page.find(ui.table)
        page.online = True
        await task
        assert page.find(ui.table)
    run(main)


def test_the_app_is_closing(tab, monkeypatch):
    async def main():
        page = tab()
        monkeypatch.setattr(manager, '_closing', True)
        await page.report()
        assert 'The app is closing.' in page.text() and not page.fake.asked
    run(main)


def test_a_browser_that_stays_away_ends_it_with_the_right_reason(tab, monkeypatch):
    async def main():
        page = tab()
        monkeypatch.setattr(storage_page, 'GONE', 0.2)
        page.online = False
        await page.report()
        assert 'had no connection for too long' in page.text() and 'app is closing' not in page.text()
        assert not page.fake.asked and page.button('Check again').enabled
    run(main)


def test_the_report_stays_when_the_look_is_switched(tab, monkeypatch):
    async def main():
        page = tab()
        await page.report()
        monkeypatch.setattr(ui.navigate, 'reload', lambda: None)
        with page.client:
            await common.switch_look(True)
        page.fake.asked.clear()
        await page.report()
        assert page.find(ui.table) and not page.fake.asked
        assert not storage_page._carry  # only that once
    run(main)


@pytest.mark.parametrize('how, says', [('cancel', 'Cancelled'), ('429', 'Rate limited by the Hub (429)')])
def test_no_report_is_no_reason_to_ask_again_when_the_look_is_switched(tab, monkeypatch, how, says):
    async def main():
        page = tab()
        monkeypatch.setattr(ui.navigate, 'reload', lambda: None)
        if how == '429':
            page.fake.instead['refs'] = 429
            await page.report()
        else:
            go = page.hold('refs')
            task = asyncio.ensure_future(page.report())
            await page.until(lambda: 'refs' in page.fake.asked)
            await page.press(page.button('Cancel'))
            go.set()
            await task
        with page.client:
            await common.switch_look(True)
        page.fake.asked.clear()
        await page.report()
        assert says in page.text() and not page.fake.asked and page.button('Check again').enabled
        page.fake.instead.clear()
        await page.press(page.button('Check again'))
        assert page.find(ui.table)
    run(main)


def test_switching_the_look_asks_first_while_it_runs(tab, monkeypatch):
    async def main():
        page = tab()
        asked, reloads = [], []

        async def confirm(title, text, **kw) -> bool:
            asked.append(text)
            return False
        monkeypatch.setattr(common, 'confirm', confirm)
        monkeypatch.setattr(ui.navigate, 'reload', lambda: reloads.append(1))
        go = page.hold('refs')
        task = asyncio.ensure_future(page.report())
        await page.until(lambda: 'refs' in page.fake.asked)
        with page.client:
            await common.switch_look(True)
        assert len(asked) == 1 and 'storage check is still running' in asked[0] and not reloads
        go.set()
        await task
        assert page.find(ui.table)
        with page.client:
            await common.switch_look(True)
        assert len(asked) == 1 and reloads
    run(main)


def test_every_visit_looks_again(tab, monkeypatch):
    """A branch made since can use a file that the last report called unused."""
    async def main():
        page = tab()
        await page.report()
        assert page.find(ui.table)
        page.fake.groups['branches']['back'] = 'c0'
        page.fake.trees['c0'] = [big('model.safetensors', 'old')]
        await page.report()
        assert not page.find(ui.table) and 'None: every large file is in use' in page.text()
        monkeypatch.setattr(ui.navigate, 'reload', lambda: None)  # the reload did not come through
        with page.client:
            await common.switch_look(True)
        monkeypatch.setattr(storage_page, 'RELOAD', -1)
        page.fake.asked.clear()
        await page.report()
        assert 'lfs-files' in page.fake.asked, 'what was kept for the reload is not shown much later'
    run(main)


def test_pull_requests_that_are_gone_are_told(tab):
    async def main():
        page = tab()
        page.fake.pulls = [4]
        await page.report()
        assert 'no files any more of 1 other pull request: its branch was deleted there.' in page.text()
    run(main)


def test_a_repo_with_another_name(tab):
    async def main():
        page = tab()
        page.fake.rename('model:u/r', 'model:u/new')
        page.fake.repo = 'model:u/new'
        await page.open(storage_page.storage_page, 'model', 'u', 'r')
        assert 'This repo is called u/new now.' in page.text()
        await page.press(page.button("Open the repo's settings on the Hub"))
        assert page.went == [f'{page.fake.url}/u/new/settings']
    run(main)


def test_other_capitals_are_not_another_name(tab, monkeypatch):
    async def main():
        page = tab()
        look_at = hub.look_at
        monkeypatch.setattr(hub, 'look_at', lambda kind, repo_id: look_at(kind, repo_id.lower()))  # as the Hub does
        await page.open(storage_page.storage_page, 'model', 'U', 'R')
        assert page.find(ui.table) and 'is called' not in page.text()
    run(main)


def test_no_page_for_a_bucket(tab):
    async def main():
        page = tab('bucket:u/r')
        await page.report()
        assert page.went == ['/'] and not page.fake.requests
    run(main)


def test_thousands_of_files(tab):
    async def main():
        page = tab()
        page.fake.lfs = [stored(f'n{n}', f'ckpt/step_{n}.safetensors', n) for n in range(5000)]
        t = time.monotonic()
        await page.report()
        assert len(page.find(ui.table)[0].rows) == 5000 and time.monotonic() - t < 10
        assert '4,999' not in page.text().split('Not used any more')[0] and '| 5,000 |' in page.text()
    run(main)


# ---------------------------------------------------------------- the ways to it

@pytest.mark.parametrize('mine, there', [(('u',), True), (('U',), True), (('me',), False), ((), False)])
def test_my_hub_offers_it_for_own_repos_that_are_no_bucket(tab, mine, there):
    async def main():
        page = tab(mine=mine, others=('dataset:u/d', 'space:u/s', 'bucket:u/b'))
        rows = [hub.RepoRow(k, f'u/{k}') for k in hub.KINDS]
        hub_list, hub.list_namespace = hub.list_namespace, lambda ns, kinds=hub.KINDS: rows
        try:
            await page.open(dashboard.dashboard_page)
            select = page.find(ui.select)[0]
            select.set_options(['u'])
            select.set_value('u')
            with page.client:
                await select._change_handlers[-1][0]()
        finally:
            hub.list_namespace = hub_list
        table = page.find(ui.table)[0]
        assert {r['kind']: r['report'] for r in table.rows} == {
            'model': there, 'dataset': there, 'space': there, 'bucket': False}
        item = table.slots['body-cell-actions'].template.split('v-if="props.row.report"')[1].split('</q-item>')[0]
        assert 'Storage report' in item and "$emit('act', {action: 'storage', row: props.row})" in item
        await page.send(table, 'act', {'action': 'storage', 'row': table.rows[0]})
        assert page.went[-1] == f'/storage/{table.rows[0]["kind"]}/{table.rows[0]["id"]}'
    run(main)


@looks
@pytest.mark.parametrize('kind, mine, there', [('model', ('u',), True), ('space', ('me', 'u'), True),
                                               ('model', ('me',), False), ('model', (), False),
                                               ('bucket', ('u',), None)])
def test_the_page_of_a_repo_offers_it(tab, look, kind, mine, there):
    if look == 'new':
        new_look()

    async def main():
        page = tab(f'{kind}:u/r', mine=mine)
        await page.open(browser.browse_page, kind, 'u', 'r')
        item = next((e for e in page.find(ui.menu_item) if 'Storage report' in page.texts(e)), None)
        if there is None:
            assert item is None
            return
        assert item.visible is there
        await page.press(item)
        assert page.went[-1] == f'/storage/{kind}/u/r'
    run(main)
