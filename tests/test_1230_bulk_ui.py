"""1.23.0, the Actions button of My Hub: that what the dialog lists is what is sent, the questions, who may do what, the
result, and one download per repo. The real page and the real huggingface_hub over a Hub on this computer."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from nicegui import ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bulk_hub import BulkHub  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from test_1220_search_ui import GB, Tab  # noqa: E402
from test_audit_1213_ui import callback_of, fresh_settings, fresh_warnings, no_ui_warnings  # noqa: E402,F401
from test_ui_new_look import _frame_of, new_look  # noqa: E402

from rulz_hf_manager import alerts, bulk, config, hub, jobs, platform_utils, space, unfinished  # noqa: E402
from rulz_hf_manager.jobs import Job, manager  # noqa: E402
from rulz_hf_manager.ui import browser, common, dashboard  # noqa: E402
from rulz_hf_manager.ui import bulk as bulk_ui  # noqa: E402

A, B, C, D = 'model:u/a', 'dataset:u/b', 'bucket:u/c', 'model:u/keep'
REPOS = {A: 'private', B: 'public', C: 'private', D: 'private'}


class HubTab(Tab):
    def __init__(self, monkeypatch, repos, role='write', mine=('u',), **kw) -> None:
        super().__init__(monkeypatch, {})
        self.fake = BulkHub(repos, **kw)
        monkeypatch.setattr(hub, '_fixed_api', self.fake.api())
        ident = NS(name='u', fullname='', avatar='', namespaces=list(mine), token_role=role, token_name='',
                   is_oauth=False, expires=None, orgs=list(mine[1:]))
        monkeypatch.setattr(hub, 'whoami', lambda force=False: ident)
        monkeypatch.setattr(dashboard, '_last_namespace', None)
        monkeypatch.setattr(hub, '_hub_clock', None)
        monkeypatch.setattr(hub, '_seen_rows', {})
        monkeypatch.setattr(bulk_ui, '_opened_meanwhile', [])
        monkeypatch.setattr(bulk_ui, '_once', common.OnceGuard())
        monkeypatch.setattr(alerts, '_alerts', alerts.deque(maxlen=20))

    async def begin(self, *ticked: str, ns: str = 'u') -> None:
        await self.open(dashboard.dashboard_page)
        self.table = self.find(ui.table)[0]
        await self.load(ns)
        await self.tick_repos(*ticked)

    async def load(self, ns: str = 'u') -> None:
        select = self.find(ui.select)[0]
        if ns not in select.options:
            select.set_options([*select.options, ns])
        select.set_value(ns)
        with self.client:
            await select._change_handlers[-1][0]()
        await self.settle(1)

    async def tick_repos(self, *repos: str) -> None:
        self.table.selected[:] = [r for r in self.table.rows if r['key'] in repos]
        with self.client:
            for handler in self.table._selection_handlers:
                handler(None)

    def actions(self):
        return next(b for b in self.find(ui.button) if (b.text or '').startswith('Actions'))

    def item(self, name: str):
        """Of the menu. (The moment in which a second click counts as a double click is over.)"""
        for key in [k for k, until in bulk_ui._once._until.items() if until is not None]:
            del bulk_ui._once._until[key]
        return next(e for e in self.find(ui.menu_item) if f'{name}...' in self.texts(e))

    def choose(self, name: str) -> asyncio.Task:
        return asyncio.ensure_future(self.press(self.item(name)))

    async def dialog(self, button: str):
        """The open dialog with this button, once it is there."""
        for _ in range(500):
            for d in self.dialogs():
                if d.value and any(isinstance(e, ui.button) and e.text == button for e in d.descendants()):
                    return d
            await asyncio.sleep(0.01)
        raise AssertionError(f'no dialog with {button}; said: {self.said}')

    def listed(self, dialog) -> list[str]:
        return [e.text for e in dialog.descendants() if isinstance(e, ui.label) and 'rulz-mono' in e.classes]

    async def confirm(self, name: str, typed: str = '', button: str = '') -> list[str]:
        """The whole way: choose it, type, confirm, wait until it is done. Returns what the dialog listed."""
        task = self.choose(name)
        dialog = await self.dialog(button or name)
        listed = self.listed(dialog)
        if typed:
            self.type(dialog, typed)
        await self.answer(dialog, button or name)
        await task
        await self.done()
        return listed

    @staticmethod
    def type(dialog, text: str) -> None:
        next(e for e in dialog.descendants() if isinstance(e, ui.input)).value = text

    def ok(self, dialog, button: str):
        return next(e for e in dialog.descendants() if isinstance(e, ui.button) and e.text == button)


@pytest.fixture
def tab(monkeypatch, tmp_path):
    made = []

    def make(repos=REPOS, **kw) -> HubTab:
        page = HubTab(monkeypatch, repos, **kw)
        config.get().download_dir = str(tmp_path / 'downloads')
        made.append(page)
        return page
    yield make
    for page in made:
        page.fake.close()


def run(main) -> None:
    asyncio.run(asyncio.wait_for(main(), 30))


def hub_date(ahead: float) -> str:
    """Now, as a Hub writes it whose clock shows ``ahead`` seconds more."""
    return datetime.fromtimestamp(time.time() + ahead, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


looks = pytest.mark.parametrize('look', ['old', 'new'])


# ---------------------------------------------------------------- the button

@looks
def test_the_button_is_off_without_ticks(tab, look, no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab()
        await page.begin()
        assert not page.actions().enabled and page.actions().text == 'Actions'
        await page.tick_repos(A, B)
        assert page.actions().enabled and page.actions().text == 'Actions (2)'
        assert [a for a in ('Download', 'Make private', 'Make public', 'Delete')
                if page.item(a).props.get('disable')] == []
        with page.client:
            page.find(ui.toggle)[0].set_value('dataset')  # another type unticks, as before
        assert not page.actions().enabled
    run(main)


@pytest.mark.parametrize('kw, ns, says', [
    ({'role': 'read'}, 'u', 'only read'), ({'mine': ('u',)}, 'other', 'your own repos'), ({}, 'u', '')])
def test_only_downloads_where_nothing_may_be_changed(tab, monkeypatch, kw, ns, says):
    async def main():
        page = tab({f'model:{ns}/a': 'private'}, **kw)
        monkeypatch.setattr(hub, 'list_namespace', lambda ns, kinds=hub.KINDS: [hub.RepoRow('model', f'{ns}/a')])
        await page.begin(f'model:{ns}/a', ns=ns)
        assert page.actions().enabled and not page.item('Download').props.get('disable')
        for name in ('Make private', 'Make public', 'Delete'):
            item = page.item(name)
            tip = next(e for e in item.descendants() if isinstance(e, ui.tooltip))
            assert bool(item.props.get('disable')) is bool(says) is tip.visible and says in tip.text
            if says:  # also when the click comes through
                await page.press(item)
                assert not [d for d in page.dialogs() if d.value] and says in page.said.pop()
        assert not page.fake.asked_for() and not manager.jobs
    run(main)


@pytest.mark.parametrize('name, most', [('Delete', 200), ('Make private', 200), ('Make public', 200),
                                        ('Download', 100)])
def test_so_many_at_a_time(tab, name, most):
    async def main():
        page = tab({f'model:u/m{n:03}': 'private' for n in range(most + 1)})
        await page.begin(*page.fake.repos)
        await page.press(page.item(name))
        assert page.said == [f'At most {most} repos at a time. Ticked: {most + 1}.'] and not page.fake.asked_for()
        if name != 'Make private':
            return
        await page.tick_repos(*list(page.fake.repos)[:most])
        await page.confirm(name)
        assert manager.jobs[0].report.summary() == f'{most} private now.'
    run(main)


# ---------------------------------------------------------------- what the dialog lists is what is sent

@looks
@pytest.mark.parametrize('name, typed, button', [('Delete', 'delete 2', 'Delete forever'),
                                                 ('Make public', 'public', ''), ('Make private', '', '')])
def test_what_is_listed_is_what_is_sent(tab, look, name, typed, button, no_ui_warnings):  # noqa: F811
    """While the dialog is open the ticks change, the list is read again and another namespace is shown."""
    if look == 'new':
        new_look()

    async def main():
        page = tab({**REPOS, 'model:other/x': 'private'}, mine=('u', 'other'))
        await page.begin(A, C)
        task = page.choose(name)
        dialog = await page.dialog(button or name)
        assert page.listed(dialog) == ['u/a', 'u/c']
        assert '1 model, 1 bucket' in page.texts(dialog) and '1.0 GB' in page.texts(dialog)
        await page.tick_repos(D)
        await page.load()
        await page.load('other')
        await page.tick_repos(*(r['key'] for r in page.table.rows))
        assert page.listed(dialog) == ['u/a', 'u/c'] and not page.fake.asked_for()
        if typed:
            page.type(dialog, typed)
        await page.answer(dialog, button or name)
        await task
        await page.done()
        assert [r for _, r in page.fake.changes] == [A, C]
        report = manager.jobs[0].report
        assert report.all_good and [i.id for i in report.items] == ['u/a', 'u/c']
    run(main)


def test_a_ticked_repo_that_the_filter_hides_is_listed_and_marked(tab):
    async def main():
        page = tab()
        await page.begin(A, B, C)
        next(e for e in page.find(ui.input) if e.props.get('placeholder') == 'Filter by name...').value = 'U/A'
        task = page.choose('Make private')
        dialog = await page.dialog('Make private')
        assert page.listed(dialog) == ['u/a', 'u/b', 'u/c']
        assert page.texts(dialog).count('hidden by the filter') == 2
        assert '2 of them are hidden by the name filter.' in page.texts(dialog)
        await page.answer(dialog, 'Cancel')
        await task
        assert not page.fake.asked_for() and not manager.jobs
    run(main)


def test_the_filter_looks_in_every_column_as_the_browser_does(tab):
    async def main():
        page = tab()
        await page.begin()
        row = dict(next(r for r in page.table.rows if r['id'] == 'u/a'), size=1536 * 1024 ** 2)
        for text, hidden in (('u/A', False), ('MODEL', False), ('priv', False), ('1.50 gb', False), ('2026-01', False),
                             ('', False), ('dataset', True), ('1.5 GB', True), ('1610612736', True)):
            assert bulk_ui.hidden_by_filter(page.table.columns, row, text) is hidden, text
    run(main)


@pytest.mark.parametrize('name, button, right', [('Delete', 'Delete forever', 'delete 2'),
                                                 ('Make public', 'Make public', 'public')])
def test_nothing_is_sent_without_the_typed_text(tab, name, button, right):
    async def main():
        page = tab()
        await page.begin(A, C)
        task = page.choose(name)
        dialog = await page.dialog(button)
        for text in ('', 'delete', 'delete 1', 'delete 22', 'Public', 'yes'):
            page.type(dialog, text)
            assert not page.ok(dialog, button).enabled, text
            await page.press(page.ok(dialog, button))  # a click that comes through all the same
            assert dialog.value
        page.type(dialog, f' {right} ')
        assert page.ok(dialog, button).enabled and not page.fake.asked_for()
        await page.answer(dialog, 'Cancel')
        await task
        assert not page.fake.asked_for() and not manager.jobs
    run(main)


def test_the_number_to_type_is_that_of_the_repos_that_are_left(tab):
    async def main():
        page = tab()
        await page.begin(A, B, C)
        page.fake.rename(A, 'model:u/new')
        task = page.choose('Delete')
        dialog = await page.dialog('Delete forever')
        texts = page.texts(dialog)
        assert 'Type "delete 2" to confirm:' in texts and 'Left out:' in texts and 'u/new' in texts
        assert page.listed(dialog) == ['u/b', 'u/c', 'u/a']
        page.type(dialog, 'delete 2')
        await page.answer(dialog, 'Delete forever')
        await task
        await page.done()
        job = manager.jobs[0]
        assert job.status == 'done' and job.message == '1 left alone, 2 deleted.', 'the third one is not forgotten'
        with page.client:
            common._show_report(job)
        assert 'It is called u/new now' in page.texts(await page.dialog('Close'))
        assert page.fake.changes == [('delete', B), ('delete', C)] and 'model:u/new' in page.fake.repos
    run(main)


@pytest.mark.parametrize('ahead', [-3600, 0, 3600])
@pytest.mark.parametrize('shown', ['read', 'remembered'])
def test_a_repo_made_anew_after_the_list_was_read_is_left_out(tab, monkeypatch, ahead, shown):
    """Until the list is read again: then it is the repo that was ticked. The clock of this PC may be wrong."""
    async def main():
        page = tab({A: 'private', 'model:other/x': 'private'}, mine=('u', 'other'))
        page.fake.ahead = ahead

        def made_now():  # as the Hub says it
            page.fake.remake(A, hub_date(ahead + 30))
            page.fake.ahead = ahead + 60  # clearly after the reading, which is only known to a second or two
        await page.begin(A)
        await asyncio.sleep(0.05)
        made_now()
        if shown == 'remembered':  # its rows are shown again as they were, and reading them anew fails
            await page.load('other')
            monkeypatch.setattr(dashboard, 'notify_error', lambda e, prefix='': None)
            monkeypatch.setattr(hub, 'list_namespace', lambda ns: 1 / 0)
            real = dashboard.run.io_bound
            seen = []

            async def before_it_failed(fn, *args):
                if fn is hub.list_namespace:
                    await page.tick_repos(A)
                    seen.append(page.table.selected and page.actions().enabled)
                    await page.press(page.item('Delete'))
                return await real(fn, *args)
            monkeypatch.setattr(dashboard.run, 'io_bound', before_it_failed)
            await page.load('u')
            assert seen == [True]
        else:
            await page.press(page.item('Delete'))
        result = await page.dialog('Close')
        assert 'made after this list was read' in page.texts(result) and not page.fake.asked_for()
        result.close()
        if shown == 'remembered':
            return
        page.fake.ahead += 10  # ten seconds later
        await page.load()
        await page.tick_repos(A)
        await page.confirm('Delete', 'delete 1', 'Delete forever')
        assert page.fake.changes == [('delete', A)]
    run(main)


def test_a_list_that_is_the_same_again_counts_as_read_now(tab):
    async def main():
        page = tab({A: 'private', 'model:other/x': 'private'}, mine=('u', 'other'))
        await page.begin(A)
        page.fake.remake(A, hub_date(5))
        await page.load('other')
        page.fake.ahead = 60  # a minute later
        await page.load('u')
        await page.tick_repos(A)
        await page.confirm('Delete', 'delete 1', 'Delete forever')
        assert page.fake.changes == [('delete', A)]
    run(main)


def test_public_ones_are_told_and_nothing_to_do_is_too(tab):
    async def main():
        page = tab()
        await page.begin(A, B)
        task = page.choose('Make public')
        dialog = await page.dialog('Make public')
        assert 'Make 1 model public?' in page.texts(dialog) and 'Public already, so left out:' in page.texts(dialog)
        assert 'anyone on the internet can see and download them' in page.texts(dialog)
        await page.answer(dialog, 'Cancel')
        await task
        await page.tick_repos(B)
        await page.press(page.item('Make public'))
        result = await page.dialog('Close')
        assert 'Nothing to do' in page.texts(result) and '1 public already' in page.texts(result)
        assert not page.fake.asked_for() and not manager.jobs
    run(main)


def test_a_stop_before_the_question_asks_nothing(tab):
    async def main():
        page = tab()
        await page.begin(A, C)
        page.fake.fail['GET', C] = 429
        errors = []
        page_error = bulk_ui.notify_error
        bulk_ui.notify_error = lambda e, prefix='': errors.append(prefix + str(e))
        try:
            await page.press(page.item('Delete'))
        finally:
            bulk_ui.notify_error = page_error
        assert '429' in errors[0] and errors[0].startswith('Not started.')
        assert not [d for d in page.dialogs() if d.value] and not page.fake.asked_for()
    run(main)


def test_cancel_while_the_repos_are_looked_up(tab):
    async def main():
        page = tab()
        await page.begin(A)
        gate, at_it = threading.Event(), threading.Event()
        page.fake.fail['GET', A] = lambda: (at_it.set(), gate.wait(10)) and None
        task = page.choose('Delete')
        assert await asyncio.to_thread(at_it.wait, 10)
        await page.answer(await page.dialog('Cancel'), 'Cancel')
        await asyncio.wait_for(task, 2)  # not after the Hub answered
        assert not [d for d in page.dialogs() if d.value] and not manager.jobs and not page.fake.asked_for()
        task = page.choose('Make private')  # the button works again meanwhile
        await page.answer(await page.dialog('Make private'), 'Cancel')
        await task
        gate.set()
        await asyncio.sleep(0.1)
        assert not [d for d in page.dialogs() if d.value], 'what was found after Cancel is not used'
    run(main)


def test_jobs_that_are_busy_with_a_repo_are_named(tab):
    async def main():
        page = tab()
        await page.begin(A, B)
        up = Job(900, 'Upload 3 files to u/a', status='running', repo=('model', 'u/a'))
        manager.jobs.append(up)
        for name, button in (('Delete', 'Delete forever'), ('Make public', ''), ('Make private', '')):
            task = page.choose(name)
            dialog = await page.dialog(button or name)
            assert 'still busy with them: Upload 3 files to u/a.' in page.texts(dialog), name
            await page.answer(dialog, 'Cancel')
            await task
    run(main)


def test_the_upload_of_a_repo_page_knows_its_repo(tab, monkeypatch):
    async def main():
        page = tab()
        await page.open(browser.browse_page, 'model', 'u', 'a')
        with page.client:
            job = common.run_job('Upload', lambda job: None)
        assert job.repo == ('model', 'u/a')
        await page.done()
    run(main)


def test_a_sync_whose_page_was_left_knows_its_repo(tab):
    async def main():
        page = tab()
        await page.begin(A)
        page.client.delete()
        browser.run_download(page.client, (0, ''), 'Sync u/a', lambda job: None, changes=('model', 'u/a'))
        assert bulk.jobs_with([bulk.Item('model', 'u/a')], manager.jobs) == ['Sync u/a']
        await page.done()
    run(main)


# ---------------------------------------------------------------- the job and its result

@looks
def test_the_result_lists_every_repo_and_stays_in_activity(tab, look, no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab()
        await page.begin(A, B, C)
        page.fake.fail['DELETE', B] = (403, 'You need the write role')
        config.get().favorites = [{'kind': 'model', 'id': 'u/a'}, {'kind': 'dataset', 'id': 'u/b'}]
        assert await page.confirm('Delete', 'delete 3', 'Delete forever') == ['u/a', 'u/b', 'u/c']
        dialog = await page.dialog('Close')
        texts = page.texts(dialog)
        assert '1 failed' in texts and 'You need the write role' in texts and '2 deleted' in texts
        assert texts.index('u/b') < texts.index('u/a'), 'what failed comes first'
        dialog.close()
        await page.settle()
        assert not [d for d in page.dialogs() if d.value]

        job = manager.jobs[0]
        assert job.status == 'error' and job.error == '1 failed, 2 deleted.' and not job.can_retry
        assert alerts.recent()[-1]['title'] == 'Not everything was done'
        assert sorted(r['id'] for r in page.table.rows) == ['u/b', 'u/keep'], 'the list was read again'
        assert [f['id'] for f in config.get().favorites] == ['u/b']

        with page.client:  # as its card in Activity does
            common._show_report(job)
        assert page.texts(await page.dialog('Close')) == texts
    run(main)


def test_the_card_has_show_result_and_no_retry(tab):
    async def main():
        page = tab()
        await page.begin(A)
        page.fake.fail['DELETE', A] = 403
        await page.confirm('Delete', 'delete 1', 'Delete forever')
        with page.client.content:
            common._job_list()
        assert page.button('Show result') and not page.button('Retry')
        for d in page.dialogs():
            d.close()
        await page.press(page.button('Show result'))
        assert 'u/a' in page.texts(await page.dialog('Close'))
    run(main)


def test_all_done_is_one_message_and_no_dialog(tab):
    async def main():
        page = tab()
        await page.begin(A, B)
        await page.confirm('Make private')
        assert not [d for d in page.dialogs() if d.value]
        assert page.said == ['Make private: 1 model, 1 dataset. 2 private now.']
        assert manager.jobs[0].status == 'done' and manager.jobs[0].message == '2 private now.'
    run(main)


@pytest.mark.parametrize('status, title', [('done', '1 job finished'), ('cancelled', '1 job cancelled'),
                                           ('error', '1 job did not finish')])
def test_the_new_look_keeps_the_way_to_the_result_until_it_was_seen(tab, monkeypatch, status, title):
    """Its Activity card is hidden when nothing runs. The tab that started it may be closed: this is another one."""
    new_look()

    async def main():
        page = tab()
        manager.jobs.append(Job(903, 'Delete: 2 models', status=status, report=bulk.Report('delete', [])))
        manager.jobs.append(Job(904, 'Delete: 1 model', status='done', report=bulk.Report('delete', []),
                                seen=status == 'done'))  # one that ended well does not count with the others
        await page.begin()
        monkeypatch.setattr(jobs.background_tasks, 'create', lambda coro, **kw: page.tasks.append(
            asyncio.ensure_future(coro)))  # the panel draws its list again through it
        fr = _frame_of(page)
        with page.client:
            fr.tick()
        assert fr._run_card.visible and fr._run_title.text == title
        await page.send(fr._run_card, 'click')
        await page.done()
        assert page.button('Show result') and manager.jobs[0].seen
        manager.version += 1
        with page.client:
            fr.tick()
        assert not fr._run_card.visible
    run(main)


def test_cancel_in_activity_keeps_the_result(tab):
    async def main():
        page = tab()
        await page.begin(A, B, C)

        def cancels():
            manager.jobs[0].cancelling = True
        page.fake.fail['DELETE', A] = cancels  # pressed while the first one is being deleted: that one ends
        await page.confirm('Delete', 'delete 3', 'Delete forever')
        job = manager.jobs[0]
        assert job.status == 'cancelled' and '2 not tried, 1 deleted.' in (job.message or job.error)
        texts = page.texts(await page.dialog('Close'))
        assert '2 not tried' in texts and '1 deleted' in texts
        assert page.fake.changes == [('delete', A)]
    run(main)


@pytest.mark.parametrize('away', ['closed', 'offline'])
def test_the_result_is_kept_when_the_tab_is_away(tab, away):
    async def main():
        page = tab()
        await page.begin(A, B)
        page.fake.fail['DELETE', B] = 403
        task = page.choose('Delete')
        dialog = await page.dialog('Delete forever')

        def leaves():
            page.online = False
        page.fake.fail['DELETE', A] = leaves
        page.type(dialog, 'delete 2')
        await page.answer(dialog, 'Delete forever')
        await task
        if away == 'closed':
            page.client.delete()
        await page.done()
        job = manager.jobs[0]
        assert job.report.summary() == '1 failed, 1 deleted.' and job.status == 'error'
        assert alerts.recent()[-1]['title'] == 'Not everything was done'
        if away == 'closed':
            return
        assert not [d for d in page.dialogs() if d.value]
        page.online = True
        for _ in range(2):  # shown once
            with page.client:
                for handler in list(page.client.connect_handlers):
                    handler()
        assert len([d for d in page.dialogs() if d.value]) == 1
        await page.settle()
        assert sorted(r['id'] for r in page.table.rows) == ['u/b', 'u/c', 'u/keep']
    run(main)


def test_one_at_a_time(tab):
    async def main():
        page = tab()
        await page.begin(A)
        task = page.choose('Delete')
        dialog = await page.dialog('Delete forever')
        busy = Job(901, 'Make private: 9 models', status='running', report=bulk.Report('private', []))
        manager.jobs.append(busy)  # started in another tab while the question was open
        page.type(dialog, 'delete 1')
        await page.answer(dialog, 'Delete forever')
        await task
        assert 'Make private: 9 models' in page.said.pop() and manager.jobs == [busy]
        await page.press(page.item('Delete'))
        assert 'still running' in page.said.pop() and not page.fake.asked_for()
        busy.status = 'done'
        await page.confirm('Delete', 'delete 1', 'Delete forever')
        assert page.fake.changes == [('delete', A)]
    run(main)


def test_two_clicks_are_one_question(tab):
    async def main():
        page = tab()
        await page.begin(A)
        fn = callback_of(page.item('Delete'))
        tasks = [asyncio.ensure_future(fn()) for _ in range(2)]
        dialog = await page.dialog('Delete forever')
        await asyncio.sleep(0.1)
        assert len([d for d in page.dialogs() if d.value]) == 1
        await page.answer(dialog, 'Cancel')
        await asyncio.gather(*tasks)
    run(main)


def test_a_delete_does_not_wait_behind_downloads(tab):
    async def main():
        page = tab()
        await page.begin(A)
        sem = manager._sem = asyncio.Semaphore(0)  # all three slots are taken
        await page.confirm('Delete', 'delete 1', 'Delete forever')
        assert page.fake.changes == [('delete', A)] and sem.locked()
        assert manager.jobs[0].no_retry == 'bulk' and manager.jobs[0].redo is None
    run(main)


def test_a_bulk_change_is_told_after_a_restart_and_never_started_again(tab, monkeypatch, tmp_path):
    """The app ends in the middle of it. The file it leaves is read by the next run."""
    monkeypatch.setattr(unfinished, 'config_dir', lambda: tmp_path)

    async def main():
        page = tab()
        store = unfinished.Store()
        store.start(lambda items: None)
        monkeypatch.setattr(manager, 'store', store)
        await page.begin(A, C)
        left = []

        def killed():
            store.close(10)
            left.append((tmp_path / 'transfers.json').read_bytes())
        page.fake.fail['DELETE', A] = killed
        await page.confirm('Delete', 'delete 2', 'Delete forever')
        (tmp_path / 'transfers.json').write_bytes(left[0])
        page.fake.requests.clear()

        found, read = [], threading.Event()
        again = unfinished.Store()
        again.start(lambda items: found.extend(items) or read.set())
        assert await asyncio.to_thread(read.wait, 10)
        later = jobs.JobManager(store=again)
        later._add_earlier(found)
        (job,) = later.jobs
        assert job.status == 'interrupted' and job.title == 'Delete: 1 model, 1 bucket' and not job.can_retry
        monkeypatch.setattr(manager, 'jobs', [job])
        with page.client.content:
            common._job_list()
        assert unfinished.NO_RETRY['bulk'] in page.texts(page.client.content) and not page.button('Retry')
        assert not page.fake.asked_for()
        again.close(10)
    run(main)


def test_quit_stops_before_the_next_repo(tab, monkeypatch):
    async def main():
        page = tab()
        await page.begin(A, C, D)
        page.fake.fail['DELETE', A] = lambda: setattr(manager, '_closing', True)
        try:
            await page.confirm('Delete', 'delete 3', 'Delete forever')
        finally:
            manager._closing = False
        assert page.fake.changes == [('delete', A)]
        assert manager.jobs[0].report.summary() == '2 not tried, 1 deleted.'
    run(main)


def test_a_page_opened_during_a_delete_lists_what_is_left(tab):
    """F5 in the middle of it: the new page has read a list that still has the repos."""
    async def main():
        page = tab()
        await page.begin(A, C)
        task = page.choose('Delete')
        dialog = await page.dialog('Delete forever')
        gate, at_it = threading.Event(), threading.Event()
        page.fake.fail['DELETE', A] = lambda: (at_it.set(), gate.wait(10)) and None
        page.type(dialog, 'delete 2')
        await page.answer(dialog, 'Delete forever')
        await task
        assert await asyncio.to_thread(at_it.wait, 10)
        page.client.delete()
        await page.begin()
        assert len(page.table.rows) == 4
        gate.set()
        await page.done()
        assert sorted(r['id'] for r in page.table.rows) == ['u/b', 'u/keep'] and not bulk_ui._opened_meanwhile
    run(main)


def test_the_places_in_activity_when_there_are_too_many_jobs(monkeypatch):
    """100 downloads started together: those that run came first, and must not fall off the list."""
    made = [Job(n, 'd', status='running' if n <= 3 else 'queued') for n in range(1, 101)]
    ended = Job(101, 'Delete', status='done', report=bulk.Report('delete', []))
    old = [Job(-n, 'old', status='done') for n in range(5)]
    monkeypatch.setattr(manager, 'jobs', [ended, *reversed(made), *old])
    shown, total = common._shown_jobs()
    assert total == 106 and [j.id for j in shown] == [3, 2, 1, 101, *range(4, 60)], 'progress is at the top'
    broken = Job(102, 'Download', status='error', redo={'op': 'download'})
    monkeypatch.setattr(manager, 'jobs', [broken, ended, *reversed(made), *old])
    assert broken.can_retry and [j.id for j in common._shown_jobs()[0]][:5] == [3, 2, 1, 102, 101]
    monkeypatch.setattr(manager, 'jobs', [ended, *reversed(made[:10]), *old])
    assert [j.id for j in common._shown_jobs()[0]] == [101, *range(10, 0, -1), 0, -1, -2, -3, -4], 'as before'


# ---------------------------------------------------------------- downloads

FILES = {'u/a': {'x.bin': b'x' * 100, 'sub/y.txt': b'yy'}, 'u/b': {'x.bin': b'z' * 50}, 'u/empty': {}}


@looks
def test_each_repo_is_its_own_download_as_its_page_starts_it(tab, look, tmp_path, monkeypatch,
                                                                   no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab({A: 'private', B: 'public'}, files=FILES)
        await page.begin(A, B)
        checks, made = [], {}  # when the room was looked at; what each job was started with
        room, submit = browser.disk_room, manager.submit
        monkeypatch.setattr(browser, 'disk_room', lambda folder: checks.append(len(manager.jobs)) or room(folder))

        def started(title, fn, **kw):
            made[title] = {k: kw.get(k) or None for k in ('icon', 'stoppable', 'redo', 'no_retry')}
            return submit(title, fn, **kw)
        monkeypatch.setattr(manager, 'submit', started)
        assert await page.confirm('Download') == ['u/a', 'u/b']
        assert checks == [0], 'the room for all together was looked at once, before the first one'
        jobs = {j.title: j for j in manager.jobs}
        assert set(jobs) == {'Download u/a', 'Download u/b'} and {j.status for j in jobs.values()} == {'done'}
        assert '2 downloads started. See Activity.' in page.said
        assert not [t for t in page.said if t.startswith('Download u/')], 'no message for each'
        root = tmp_path / 'downloads'
        assert (root / 'models/u/a/x.bin').read_bytes() == b'x' * 100
        assert (root / 'models/u/a/sub/y.txt').read_bytes() == b'yy'
        assert (root / 'datasets/u/b/x.bin').read_bytes() == b'z' * 50
        redo = made['Download u/a']['redo']
        assert redo['target'] == str((root / 'models/u/a').absolute()) and redo['paths'] == ['sub/y.txt', 'x.bin']
        assert made['Download u/a']['stoppable'] and jobs['Download u/a'].limited
        assert jobs['Download u/a'].need_bytes == 102 and not page.fake.asked_for()

        # the same as on the repo's own page
        manager.jobs.clear()
        await page.open(browser.browse_page, 'model', 'u', 'a')
        page.table = page.find(ui.table)[0]
        await page.menu('To my download folder')
        await page.done()
        (own,) = [m for title, m in made.items() if title not in jobs]
        for m in (own, made['Download u/a']):
            m['redo'].pop('since')
        assert own == made['Download u/a']
    run(main)


def test_no_room_for_all_together_starts_none(tab, monkeypatch):
    async def main():
        page = tab({A: 'private', B: 'public'}, files={'u/a': {'x': b'x' * 600}, 'u/b': {'x': b'x' * 600}})
        await page.begin(A, B)
        monkeypatch.setattr(browser, 'disk_room', lambda folder: platform_utils.Room(
            space.MARGIN + 1000, 100 * GB, '7'))
        task = page.choose('Download')
        await page.answer(await page.dialog('Download'), 'Download')
        for _ in range(300):
            open_now = [d for d in page.dialogs() if d.value and 'free' in page.texts(d).lower()]
            if open_now:
                break
            await asyncio.sleep(0.01)
        assert open_now and not manager.jobs, 'each one alone would fit, both do not'
        await page.answer(open_now[0], 'Cancel')
        await task
        assert not manager.jobs
    run(main)


def test_empty_and_unreadable_repos_are_told_and_the_rest_starts(tab):
    async def main():
        page = tab({A: 'private', 'model:u/empty': 'private', D: 'private'}, files=FILES)
        await page.begin(A, 'model:u/empty', D)
        real = page.fake.more
        page.fake.more = lambda h, path, body: h.answer(b'{}', 403) or True if '/u/keep/tree' in path \
            else real(h, path, body)
        await page.confirm('Download')
        texts = page.texts(await page.dialog('Close'))
        assert '2 not started' in texts and 'It is empty.' in texts and '1 started' in texts
        card, download = manager.jobs
        assert download.title == 'Download u/a' and card.title == 'Download: 3 models' and not card.can_retry
        assert card.status == 'error' and card.error == '2 not started, 1 started.' and card.report.items
    run(main)


def test_a_download_that_runs_already_is_not_started_twice(tab, monkeypatch):
    async def main():
        page = tab({A: 'private'}, files=FILES)
        await page.begin(A)
        submit = manager.submit

        def waits(title, fn, **kw):
            job = submit(title, lambda job: None, **kw)
            page.tasks.pop().cancel()  # still waiting for its turn
            return job
        monkeypatch.setattr(manager, 'submit', waits)
        await page.confirm('Download')
        assert manager.jobs[0].status == 'queued'
        monkeypatch.setattr(manager, 'submit', submit)
        await page.confirm('Download')
        assert 'already' in page.texts(await page.dialog('Close'))
        assert [j.title for j in manager.jobs] == ['Download: 1 model', 'Download u/a']
    run(main)


def test_a_failed_download_can_be_tried_again_from_activity(tab):
    async def main():
        page = tab({A: 'private'}, files=FILES)
        await page.begin(A)
        page.fake.status['x.bin'] = 403
        await page.confirm('Download')
        job = manager.jobs[0]
        assert job.status == 'error' and job.can_retry
        assert [t for t in page.said if t.startswith('Download u/a failed: ')], 'the page says it'
        page.fake.status.clear()
        with page.client.content:
            common._job_list()
        await page.press(page.button('Retry'))
        await page.done()
        (again,) = manager.jobs
        assert again is not job and again.status == 'done'
        assert (browser.download_folder('model', 'u/a') / 'x.bin').read_bytes() == FILES['u/a']['x.bin']
    run(main)


def test_a_bucket_is_downloaded_too(tab, monkeypatch):
    async def main():
        page = tab({C: 'private'}, files={'u/c': {'x.bin': b'c' * 30, 'y': b'yy'}})

        def fetch(api, bucket_id, *, files, raise_on_missing_files=False):  # (the real one needs a Xet server)
            for path, target in files:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(page.fake.files[bucket_id][path])
        monkeypatch.setattr(HfApi, 'download_bucket_files', fetch)
        await page.begin(C)
        await page.confirm('Download')
        (job,) = manager.jobs
        assert job.status == 'done' and job.need_bytes == 32, job.error
        target = browser.download_folder('bucket', 'u/c')
        assert (target / 'x.bin').read_bytes() == b'c' * 30 and (target / 'y').read_bytes() == b'yy'
    run(main)


async def meanwhile(page, monkeypatch, fn) -> None:
    """Download what is ticked; ``fn`` runs when all files are listed and nothing has started yet."""
    real = bulk.by_drive
    monkeypatch.setattr(bulk, 'by_drive', lambda *args: fn() or real(*args))
    await page.confirm('Download')


def test_a_download_started_meanwhile_in_another_tab_is_seen(tab, monkeypatch):
    async def main():
        page = tab({A: 'private', B: 'public'}, files=FILES)
        await page.begin(A, B)
        other = Job(950, 'Download u/a', status='running', redo=unfinished.make(
            'download', 'model', 'u/a', None, paths=['x.bin'], since=1.0,
            target=str(browser.download_folder('model', 'u/a').absolute())))
        await meanwhile(page, monkeypatch, lambda: manager.jobs.insert(0, other))
        assert [j.title for j in manager.jobs if j is not other] == ['Download: 1 model, 1 dataset', 'Download u/b']
        assert 'being downloaded already' in page.texts(await page.dialog('Close'))
    run(main)


def test_no_more_downloads_than_are_known_after_a_restart(tab, monkeypatch):
    """The file holds 100 transfers, and others may be waiting already."""
    async def main():
        page = tab({A: 'private', B: 'public'}, files=FILES)
        await page.begin(A, B)

        def waiting(n):
            return [Job(1000 + i, 'Upload', redo={'op': 'upload'}) for i in range(n)]
        manager.jobs = waiting(99) + [Job(5, 'Copy', status='done', redo={'op': 'upload'}), Job(6, 'Follow')]
        await page.press(page.item('Download'))
        assert page.said == ['At most 100 repos at a time. Ticked: 2. Jobs that run or wait already count too: 99.']
        manager.jobs = waiting(98)
        await meanwhile(page, monkeypatch, lambda: manager.jobs.append(waiting(1)[0]))
        report = manager.jobs[0].report
        assert report.summary() == '1 not started, 1 started.' and 'waiting already' in page.texts(
            await page.dialog('Close'))
    run(main)


def test_the_space_question_is_for_the_drive_the_files_go_to(tab, monkeypatch, tmp_path):
    """<downloads>/models is a link to a drive that is full; the datasets go to one with room."""
    async def main():
        page = tab({A: 'private', B: 'public'}, files=FILES)
        await page.begin(A, B)
        full = str(tmp_path / 'downloads' / 'models')

        def room(folder):
            return platform_utils.Room(1, 100 * GB, 'D') if str(folder).startswith(full) else \
                platform_utils.Room(50 * GB, 100 * GB, 'C')
        monkeypatch.setattr(browser, 'disk_room', room)
        monkeypatch.setattr(bulk, 'disk_room', room)
        for button in ('Cancel', 'Download anyway'):
            task = page.choose('Download')
            await page.answer(await page.dialog('Download'), 'Download')
            question = await page.dialog('Download anyway')
            assert full in page.texts(question) and '102 B' in page.texts(question) and not manager.jobs
            await page.answer(question, button)
            await task
            await page.done()
        assert {j.title: j.volume for j in manager.jobs} == {'Download u/a': 'D', 'Download u/b': 'C'}
    run(main)


@pytest.mark.parametrize('away', ['closed', 'offline'])
def test_what_was_not_started_can_be_read_later(tab, monkeypatch, away):
    async def main():
        page = tab({A: 'private', 'model:u/empty': 'private'}, files=FILES)
        await page.begin(A, 'model:u/empty')

        def leaves():
            page.online = False
            if away == 'closed':
                page.client.delete()
        await meanwhile(page, monkeypatch, leaves)
        card = manager.jobs[0]
        assert [j.title for j in manager.jobs] == ['Download: 2 models', 'Download u/a']
        assert [(r.item.id, r.text) for r in card.report.results if r.outcome == bulk.LEFT] == [
            ('u/empty', 'It is empty.')]
        alert = alerts.recent()[-1]
        assert alert['title'] == 'Not everything was done' and '1 not started' in alert['text']
        if away == 'offline':
            assert not [d for d in page.dialogs() if d.value]
            page.online = True
            with page.client:
                for handler in list(page.client.connect_handlers):
                    handler()
        else:
            page.online = True
            await page.begin()  # another tab
            with page.client.content:
                common._job_list()
            await page.press(page.button('Show result'))
        assert 'It is empty.' in page.texts(await page.dialog('Close'))
    run(main)


def test_a_full_disk_is_told_later_when_the_tab_was_closed(tab, monkeypatch):
    async def main():
        page = tab({A: 'private', 'model:u/empty': 'private'}, files=FILES)
        await page.begin(A, 'model:u/empty')
        monkeypatch.setattr(browser, 'disk_room', lambda folder: platform_utils.Room(1, 100 * GB, 'D'))
        await meanwhile(page, monkeypatch, page.client.delete)
        card, = manager.jobs
        assert {r.item.id: r.text for r in card.report.results} == {
            'u/empty': 'It is empty.', 'u/a': 'Nothing was started: there is not enough free space.'}
    run(main)


def test_a_size_that_is_not_known_is_told(tab, monkeypatch):
    async def main():
        page = tab({A: 'private'}, files=FILES)
        await page.begin(A)
        real = hub.RepoFS.files_for_download
        monkeypatch.setattr(hub.RepoFS, 'files_for_download', lambda fs, entries: 1 / 0)
        await meanwhile(page, monkeypatch, lambda: monkeypatch.setattr(hub.RepoFS, 'files_for_download', real))
        assert 'free space was not checked for it' in page.texts(await page.dialog('Close'))
        assert [(j.title, j.status) for j in manager.jobs] == [('Download: 1 model', 'done'), ('Download u/a', 'done')]
    run(main)


def test_cancel_while_the_files_are_listed_starts_nothing(tab):
    async def main():
        page = tab({A: 'private', B: 'public', D: 'private'}, files=FILES)
        await page.begin(A, B, D)
        gate, at_it = threading.Event(), threading.Event()
        real = page.fake.more

        def slow(h, path, body):
            if '/u/a/tree' in path:
                at_it.set()
                gate.wait(10)
            return real(h, path, body)
        page.fake.more = slow
        task = page.choose('Download')
        await page.answer(await page.dialog('Download'), 'Download')
        assert await asyncio.to_thread(at_it.wait, 10)
        await page.answer(next(d for d in page.dialogs() if d.value and 'Looking at' in page.texts(d)), 'Cancel')
        gate.set()
        await task
        assert not manager.jobs and not [p for _, p in page.fake.requests if '/u/b/tree' in p or '/u/keep/tree' in p]
    run(main)


@pytest.mark.parametrize('typed', ['other', 'U'])
def test_who_owns_the_rows_decides_and_not_what_the_picker_says(tab, monkeypatch, typed):
    """While another namespace loads, the rows of the first one are still on show."""
    async def main():
        page = tab()
        await page.begin(A)
        page.find(ui.select)[0].set_options(['u', typed])
        page.find(ui.select)[0].set_value(typed)
        await page.tick_repos(A)
        assert not page.item('Delete').props.get('disable')
        await page.confirm('Make private')
        assert page.fake.changes == [('private', A)]
    run(main)


def test_downloads_are_not_held_by_a_bulk_change(tab):
    async def main():
        page = tab({A: 'private'}, files=FILES)
        await page.begin(A)
        manager.jobs.append(Job(902, 'Make private: 9 models', status='running', report=bulk.Report('private', [])))
        await page.confirm('Download')
        assert manager.jobs[0].title == 'Download u/a' and manager.jobs[0].status == 'done'
    run(main)
