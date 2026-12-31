"""1.26.0, deleting old files from the page of the storage report: what can be ticked, the questions, the job and the
result. The real pages and the real huggingface_hub over a Hub on this computer."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from nicegui import ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage_hub import big, sha, stored  # noqa: E402
from test_1240_storage_ui import StorageTab, looks  # noqa: E402
from test_audit_1213_ui import fresh_settings, fresh_warnings, no_ui_warnings  # noqa: E402,F401
from test_ui_new_look import new_look  # noqa: E402

from rulz_hf_manager import (alerts, bulk, hub, jobs, platform_utils, purge, repo_guard, storage,  # noqa: E402
                             unfinished, vast)
from rulz_hf_manager.jobs import Job, manager  # noqa: E402
from rulz_hf_manager.purge import Result  # noqa: E402
from rulz_hf_manager.ui import bulk as bulk_ui  # noqa: E402
from rulz_hf_manager.ui import common, follows, storage_page  # noqa: E402
from rulz_hf_manager.ui import purge as purge_ui  # noqa: E402

A = vast.Conn(host='1.1.1.1', port=40001, instance_id=111, label='A 111')
B = vast.Conn(host='2.2.2.2', port=40002, instance_id=222, label='B 222')


def waits(what, limit: float = 10) -> bool:
    end = time.monotonic() + limit
    while not what() and time.monotonic() < end:
        time.sleep(0.01)
    return what()


class PurgeTab(StorageTab):
    def __init__(self, monkeypatch, *a, **kw) -> None:
        super().__init__(monkeypatch, *a, **kw)
        self.fake.lfs += [stored('older', 'a.bin', 7000, 90)]
        monkeypatch.setattr(purge, 'AFTER_WAITS', (0.0, 0.0))
        monkeypatch.setattr(storage, 'RETRY_WAITS', (0.0, 0.0))
        monkeypatch.setattr(purge_ui, '_once', common.OnceGuard())
        monkeypatch.setattr(bulk_ui, '_opened_meanwhile', [])
        monkeypatch.setattr(alerts, '_alerts', alerts.deque(maxlen=20))
        monkeypatch.setattr(purge_ui, '_pages', {})
        monkeypatch.setattr(purge_ui, '_asker', [])
        for name, value in {'_purges': {}, '_writes': type(repo_guard._writes)(), '_ended_badly': {}, '_names': {},
                            '_closed': []}.items():
            monkeypatch.setattr(repo_guard, name, value)
        self.store = unfinished.Store()
        self.store.start(lambda items: None)
        assert waits(lambda: not self.store.why_not())
        monkeypatch.setattr(manager, 'store', self.store)
        self.conn, self.saves = None, []
        monkeypatch.setattr(vast, 'attached', lambda: self.conn)
        monkeypatch.setattr(vast, 'shared_jobs', self._jobs)

    def _jobs(self, conn, fresh=False, timeout=45):
        if isinstance(self.saves, Exception):
            raise self.saves
        return {'jobs': self.saves}

    @property
    def table(self) -> ui.table:
        return self.find(ui.table)[0]

    @property
    def delete(self) -> ui.button:
        return self.button('Delete for good...')

    async def tick(self, *contents: str) -> None:
        """As the browser says it: the keys alone."""
        keys = [sha(c) for c in contents]
        for listener in list(self.table._event_listeners.values()):
            if listener.type == 'selection':
                with self.client:
                    listener.handler(ui_event(self, {'added': True, 'keys': keys}))

    async def begin(self, *contents: str) -> None:
        await self.report()
        await self.tick(*contents or ('old',))

    async def ask(self) -> ui.dialog:
        """Press the button: the question."""
        self.pressed = asyncio.ensure_future(self.press(self.delete))
        for _ in range(500):
            for d in self.dialogs():
                if d.value and self.has(d, 'Delete for good'):
                    return d
            if self.pressed.done() or self.pressed.cancelled():
                raise AssertionError(f'no question; said: {self.said}')
            await asyncio.sleep(0.01)
        raise AssertionError('no question')

    @staticmethod
    def has(dialog, button: str):
        return next((e for e in dialog.descendants() if isinstance(e, ui.button) and e.text == button), None)

    @staticmethod
    def fill(dialog, typed: str = 'u/r', alone: bool = True) -> None:
        next(e for e in dialog.descendants() if isinstance(e, ui.input)).value = typed
        next(e for e in dialog.descendants() if isinstance(e, ui.checkbox)).value = alone

    async def go(self) -> Job:
        """The whole way. Returns the job, which has ended."""
        await self.say_yes()
        await self.done()
        return manager.jobs[0]

    async def say_yes(self) -> None:
        dialog = await self.ask()
        self.fill(dialog)
        await self.answer(dialog, 'Delete for good')
        await self.pressed

    async def sent(self) -> threading.Event:
        """Old files are being deleted: the Hub has the request, and answers when this is set."""
        go = self.hold('batch')
        await self.say_yes()
        await self.until(lambda: self.fake.batches)
        return go

    async def switch(self, monkeypatch) -> list[str]:
        """The other look: the page is made anew. What was asked before that."""
        asked, before = [], self.client

        async def confirm(title, text, **kw) -> bool:
            asked.append(text)
            return True
        monkeypatch.setattr(common, 'confirm', confirm)
        monkeypatch.setattr(ui.navigate, 'reload', before.delete)
        with before:
            await common.switch_look(True)
        assert before.is_deleted
        await self.report()
        return asked

    def results(self) -> int:
        return sum(1 for d in self.dialogs() if d.value and self.has(d, 'Storage report'))

    def listed(self) -> list[str]:
        """What the report on the page lists."""
        return [r['sha'] for r in self.table.rows]

    def result(self) -> str:
        return next(self.texts(d) for d in self.dialogs() if d.value and self.has(d, 'Storage report'))


def ui_event(page, args):
    from nicegui.events import GenericEventArguments

    return GenericEventArguments(sender=page.table, client=page.client, args=args)


@pytest.fixture
def tab(monkeypatch):
    made = []

    def make(*a, **kw) -> PurgeTab:
        made.append(PurgeTab(monkeypatch, *a, **kw))
        return made[-1]
    yield make
    for page in made:
        if page.button('Check again'):
            page.view().stop()
        page.fake.close()
        page.store.close(10)


def run(main) -> None:
    asyncio.run(asyncio.wait_for(main(), 30))


# ---------------------------------------------------------------- the ticks

@looks
def test_nothing_is_ticked_and_the_line_counts(tab, look, no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab()
        await page.report()
        assert not page.table.selected and not page.delete.enabled and 'None ticked' in page.text()
        await page.tick('old')
        assert page.delete.enabled and '1 ticked, 4.9 KB' in page.text()
        await page.tick('older')
        assert '2 ticked, 11.7 KB' in page.text()
        with page.client:
            page.table.pagination = {**page.table.pagination, 'sortBy': 'name', 'page': 2}
        assert len(page.table.selected) == 2
        await page.press(page.button('Check again'))
        await page.settle()
        assert not page.table.selected and not page.delete.enabled
    run(main)


@pytest.mark.parametrize('how, says', [('read', 'Your token can only read'), ('lists', 'lists do not agree, so it'),
                                       ('many', 'At most 1 files at a time. Ticked: 2.')])
def test_why_it_cannot_be_pressed_is_said_on_the_page(tab, monkeypatch, how, says):
    async def main():
        page = tab(role='read' if how == 'read' else 'write')
        if how == 'lists':
            page.fake.lfs.pop(0)
        if how == 'many':
            monkeypatch.setattr(purge, 'MAX', 1)
        await page.report()
        if how == 'many':
            await page.tick('old')
            assert says not in page.text() and page.delete.enabled
        await page.tick('old', 'older')
        assert says in page.text() and not page.delete.enabled
        # The look is switched: the reason stays with the report.
        monkeypatch.setattr(ui.navigate, 'reload', lambda: None)
        with page.client:
            await common.switch_look(True)
        await page.report()
        assert (says in page.text()) == (how != 'many') and not page.delete.enabled
    run(main)


# ---------------------------------------------------------------- the question

@looks
def test_the_question_lists_what_is_sent_and_must_be_answered_in_full(tab, look, no_ui_warnings):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab()
        await page.begin('older', 'old')
        dialog = await page.ask()
        text = page.texts(dialog)
        for said in ('Delete 2 old files for good?', 'From: u/r', 'Together: 2 files, 11.7 KB (the Hub writes 12 kB)',
                     'This cannot be undone.', 'never be downloaded again, also not from an old commit',
                     'Commit IDs, branches, tags and pull requests do not change.',
                     'Copies you have made elsewhere are not touched.', 'can lag behind', 'Type "u/r" to confirm:',
                     'The names are the ones the Hub gives. A file may have had others too.',
                     'Nothing else is uploading to this repo: no other computer, notebook, vast.ai instance or second '
                     'copy of this app.'):
            assert said in text, said
        assert 'did not say' not in text and 'other vast.ai instances' not in text
        table = next(e for e in dialog.descendants() if isinstance(e, ui.table))
        assert [(r['sha'], r['name'], r['size']) for r in table.rows] == [
            (sha('older'), 'a.bin', 7000), (sha('old'), 'model.safetensors', 5000)]
        ok = page.has(dialog, 'Delete for good')
        for typed, alone, good in (('', False, False), ('u/r', False, False), ('', True, False), ('u/R', True, False),
                                   ('r', True, False), ('  u/r ', True, True), ('u/r', False, False)):
            page.fill(dialog, typed, alone)
            assert ok.enabled is good, (typed, alone)
        page.fill(dialog)
        await page.tick('young')  # what is ticked behind the dialog now is not what was asked about
        page.table.selected.clear()
        await page.press(ok)
        await page.pressed
        await page.done()
        assert page.fake.batches == [{'deletions': {'sha': [sha('older'), sha('old')], 'rewriteHistory': False}}]
    run(main)


@pytest.mark.parametrize('how', ['Cancel', 'closed'])
def test_no_is_no(tab, how):
    async def main():
        page = tab()
        await page.begin()
        dialog = await page.ask()
        page.fill(dialog)
        if how == 'Cancel':
            await page.press(page.has(dialog, 'Cancel'))
        else:
            dialog.close()
        await page.pressed
        assert not manager.jobs and not page.fake.batches and dialog.is_deleted
    run(main)


def test_a_double_click_asks_once(tab):
    async def main():
        page = tab()
        await page.begin()
        dialog = await page.ask()
        await page.press(page.delete)
        assert len([d for d in page.dialogs() if d.value]) == 1
        dialog.close()
        await page.pressed
    run(main)


def test_an_instance_that_saves_to_the_repo(tab, monkeypatch):
    async def main():
        page = tab()
        page.conn = A
        page.saves = [{'id': 'j', 'title': 'Save it', 'state': 'running', 'direction': 'up',
                       'target': {'kind': 'model', 'repo': 'u/r'}}]
        gone = []
        monkeypatch.setattr(ui.notification, 'dismiss', lambda note: gone.append(note))
        await page.begin()
        await page.press(page.delete)
        assert 'instance is saving to this repo: "Save it"' in page.said[-1] and not page.dialogs()
        assert gone == page.find(ui.notification) and len(gone) == 1  # the wait text goes
    run(main)


def test_an_instance_that_does_not_answer_is_said_in_the_question(tab):
    async def main():
        page = tab()
        page.conn, page.saves = A, vast.VastError('It is off.')
        await page.begin()
        dialog = await page.ask()
        assert '(A 111) did not say whether it saves to this repo. It is off. Go on only if you know' \
            in page.texts(dialog)
        page.fill(dialog)
        await page.answer(dialog, 'Delete for good')
        await page.pressed
        await page.done()
        assert manager.jobs[0].status == 'done' and page.fake.batches
    run(main)


def test_one_that_stops_answering_after_the_question_stops_it(tab):
    async def main():
        page = tab()
        page.conn = A
        await page.begin()
        dialog = await page.ask()
        page.saves = vast.VastError('It is off.')
        page.fill(dialog)
        await page.answer(dialog, 'Delete for good')
        await page.pressed
        await page.done()
        assert not page.fake.batches and 'did not say' in manager.jobs[0].error
    run(main)


def test_the_page_goes_on_while_the_instance_is_asked(tab, monkeypatch):
    async def main():
        page = tab()
        page.conn = A
        go = threading.Event()
        monkeypatch.setattr(vast, 'shared_jobs', lambda *a, **kw: go.wait(10) and {'jobs': []})
        await page.begin()
        page.pressed = asyncio.ensure_future(page.press(page.delete))
        await page.until(lambda: page.find(ui.notification))
        assert 'Asking the vast.ai instance' in page.find(ui.notification)[0].message
        assert not page.dialogs()
        go.set()
        await page.until(page.dialogs)
        page.dialogs()[0].close()
        await page.pressed
    run(main)


def test_saves_on_other_instances_that_the_app_remembers(tab, monkeypatch):
    async def main():
        page = tab()
        store = page.store
        for conn, job_id, title, saves in ((A, 'a', 'Save A', True), (B, 'b', 'Save B', True), (B, 'c', 'Send', False)):
            store._follows[follows._key(conn, job_id)] = follows._note(conn, job_id, title, saves, 1.0)
        page.conn = A
        await page.begin()
        text = page.texts(await page.ask())
        assert 'This save from other vast.ai instances may still be running, and this app cannot see where to:' in text
        assert 'Save B (instance 222)' in text and 'Save A' not in text and 'Send' not in text
        page.dialogs()[0].close()
        await page.pressed
        # The attached one does not answer: its save may run too.
        page.saves = vast.VastError('It is off.')
        for key in list(purge_ui._once._until):
            del purge_ui._once._until[key]
        text = page.texts(await page.ask())
        assert 'These saves from vast.ai instances may still be running, and this app cannot see where to:' in text
        assert 'Save A (instance 111)' in text and 'Save B (instance 222)' in text and 'Send' not in text
        page.dialogs()[0].close()
        await page.pressed
    run(main)


def test_there_is_no_question_for_a_page_that_is_gone(tab, monkeypatch):
    async def main():
        page = tab()
        await page.begin()
        order = purge.Order(page.view().report, tuple(page.view().report.old))
        page.client.delete()
        monkeypatch.setattr(ui, 'dialog', lambda *a, **kw: 1 / 0)
        assert await purge_ui.ask(page.client, order) is False
    run(main)


# ---------------------------------------------------------------- the job and the result

@looks
def test_the_whole_way(tab, look, no_ui_warnings, monkeypatch):  # noqa: F811
    if look == 'new':
        new_look()
    monkeypatch.setattr(alerts, 'QUICK_SECONDS', -1)

    async def main():
        page = tab()
        await page.begin()
        job = await page.go()
        assert job.title == 'Delete 1 old file for good: u/r' and job.status == 'done' and not job.can_retry
        assert job.repo == ('model', 'u/r') and job.no_retry == 'purge_sent' and job.redo is None and not job.limited
        assert job.message == 'Gone for good: 1 file, 4.9 KB.'
        text = page.result()
        assert '1 old file is gone for good' in text and 'has the same commit as before' in text
        await page.settle()
        assert [r['sha'] for r in page.table.rows] == [sha('older')] and not page.table.selected  # the new report
        assert len(page.fake.batches) == 1
        assert [(a['title'], a['text']) for a in alerts._alerts] == [('Finished', job.title)]
    run(main)


def test_it_does_not_wait_behind_uploads(tab):
    async def main():
        page = tab()
        await page.begin()
        manager._sem = asyncio.Semaphore(0)
        assert (await page.go()).status == 'done'
    run(main)


def test_nothing_was_sent(tab):
    async def main():
        page = tab()
        await page.begin()
        page.fake.trees['c2'] = []
        page.fake.groups['tags']['v1'] = 'c2'
        report = page.view().report
        job = await page.go()
        assert job.status == 'error' and job.error.startswith('Nothing was deleted. The repo has changed')
        text = page.result()
        assert 'Nothing was deleted' in text and '(tag v1)' in text and 'Gone' not in text
        await page.settle()
        assert page.view().report is report and not page.fake.batches  # the page stays as it is
    run(main)


def test_a_refusal_and_no_clear_answer(tab):
    async def main():
        page = tab()
        page.fake.instead['batch'] = 403, 'Not for you'
        await page.begin()
        job = await page.go()
        text = page.result()
        assert job.status == 'error' and 'Not deleted: 1 file' in text and '0 of 1 old file gone' in text
        assert alerts._alerts[-1]['title'] == 'Old files: look at the result'
        page.dialogs()[0].delete()
        page.fake.instead['batch'] = 500
        for key in list(purge_ui._once._until):
            del purge_ui._once._until[key]
        await page.settle()
        await page.tick('old')
        await page.go()
        text = page.result()
        assert 'Still there: 1 file' in text and 'The Hub gave no clear answer' in text
        assert 'It may still be deleted. Look again in a few minutes.' in text
        assert ('Do not upload or copy anything to this repo until a storage report without a warning does not list '
                'this file') in text
    run(main)


def test_warnings_stand_first(tab):
    async def main():
        page = tab()

        def act():
            page.fake.trees['c2'] = [big('back.bin', 'old')]
            page.fake.groups['branches']['main'] = 'c2'
        page.fake.instead['batch'] = act
        await page.begin()
        job = await page.go()
        text = page.result()
        assert job.status == 'error' and 'something needs a look' in text and 'back.bin' in text
        assert text.index('has lost the content') < text.index('Gone for good')
        names = next(e for e in page.find(ui.label) if e.text == 'back.bin')
        assert 'shrink-0' in names.parent_slot.parent.classes  # else the long lists below press it flat
    run(main)


def test_cancel_while_the_report_is_made(tab):
    async def main():
        page = tab()
        await page.begin()
        go = page.hold('tree')
        dialog = await page.ask()
        page.fill(dialog)
        n = page.fake.asked.count('tree/c1')
        await page.answer(dialog, 'Delete for good')
        await page.pressed
        await page.until(lambda: page.fake.asked.count('tree/c1') > n)
        job = manager.jobs[0]
        assert job.can_cancel and manager.cancel(job)
        go.set()
        await page.done()
        assert job.status == 'cancelled' and job.message == 'Nothing was deleted. Cancelled.'
        assert not page.fake.batches
    run(main)


def test_no_cancel_once_it_is_sent(tab):
    async def main():
        page = tab()
        await page.begin()
        go = page.hold('batch')
        dialog = await page.ask()
        page.fill(dialog)
        await page.answer(dialog, 'Delete for good')
        await page.pressed
        await page.until(lambda: page.fake.batches)
        job = manager.jobs[0]
        assert not job.can_cancel and not manager.cancel(job) and not job.cancelling
        go.set()
        await page.done()
        assert job.status == 'done' and 'could be cancelled' not in job.message
    run(main)


def test_cancel_in_the_very_moment_it_is_sent(tab, monkeypatch):
    """Cancel had looked, and says so only now: either nothing is sent, or Cancel says that it is too late."""
    async def main():
        page = tab()
        await page.begin()
        bump = manager.bump

        def pressed():  # (called between the two steps of about_to_send)
            job = manager.jobs[0]
            if job.report and not job.stoppable and not page.fake.batches:
                job.cancelling = True
            bump()
        monkeypatch.setattr(manager, 'bump', pressed)
        job = await page.go()
        assert job.status == 'cancelled' and not page.fake.batches
    run(main)


def test_the_app_closes_in_the_very_moment_it_is_sent(tab, monkeypatch):
    async def main():
        page = tab()
        await page.begin()
        bump = manager.bump

        def quit_now():  # (called between the two steps of about_to_send)
            if manager.jobs[0].report and not manager.jobs[0].stoppable:
                monkeypatch.setattr(manager, '_closing', True)
            bump()
        monkeypatch.setattr(manager, 'bump', quit_now)
        job = await page.go()
        assert job.message == 'Nothing was deleted. The app was closing.' and not page.fake.batches
    run(main)


def test_a_cancel_that_comes_too_late_says_so():
    class Late(Job):
        """``stoppable`` goes away between Cancel's first look and its second."""
        looks = 0

        @property
        def can_cancel(self) -> bool:
            self.stoppable = False
            return True
    job = Late(id=1, title='x', icon='x', stoppable=True, status='running')
    assert jobs.JobManager().cancel(job) is False and not job.cancelling


def test_the_page_is_closed_meanwhile(tab):
    """The job goes on, and its card in Activity has the result."""
    async def main():
        page = tab()
        await page.begin()
        go = page.hold('batch')
        dialog = await page.ask()
        page.fill(dialog)
        await page.answer(dialog, 'Delete for good')
        await page.pressed
        await page.until(lambda: page.fake.batches)
        page.client.delete()
        go.set()
        await page.done()
        job = manager.jobs[0]
        assert job.status == 'done' and job.report.all_good
        await page.open(lambda: _nothing())
        with page.client:
            common._show_report(job)
        assert '1 old file is gone for good' in page.result()
        page.went.clear()
        await page.press(page.button('Storage report'))
        assert page.went == ['/storage/model/u/r']
    run(main)


async def _nothing() -> None:
    ui.label('x')


# ---------------------------------------------------------------- every page that shows the repo

@pytest.mark.parametrize('name', ['r', 'R', 'before'])
def test_a_second_tab_gets_a_new_report_too(tab, name):
    async def main():
        page = tab()
        page.fake.moved.update({'model:u/before': 'model:u/r', 'model:u/R': 'model:u/r'})
        await page.open(storage_page.storage_page, 'model', 'u', name)
        second = page.client
        assert page.listed() == [sha('older'), sha('old')]
        await page.begin()
        first = page.client
        await page.go()
        await page.settle()
        assert page.listed() == [sha('older')] and page.results() == 1
        page.client = second
        assert page.listed() == [sha('older')] and page.results() == 0  # (the result is told once)
        page.view().stop()
        page.client = first
    run(main)


def test_a_page_of_another_repo_stays_as_it_is(tab):
    async def main():
        page = tab()
        await page.begin()
        view, looked = page.view(), page.fake.asked.count('lfs-files')
        for kind, name in (('dataset', 'u/r'), ('model', 'u/x')):
            assert not view.about(kind, name)
        view.kind = 'dataset'
        await page.go()
        n = page.fake.asked.count('lfs-files')
        await page.settle()
        assert n > looked and page.fake.asked.count('lfs-files') == n and len(page.table.rows) == 2
    run(main)


def test_the_look_is_switched_during_the_deletion(tab, monkeypatch):
    """The new page makes its own report, and another one when it is over; it also shows the result."""
    async def main():
        page = tab()
        await page.begin()
        go = await page.sent()
        n = page.fake.asked.count('lfs-files')
        assert not await page.switch(monkeypatch)  # nothing would be lost
        assert page.fake.asked.count('lfs-files') > n and page.listed() == [sha('older'), sha('old')]
        go.set()
        await page.done()
        await page.settle()
        assert page.listed() == [sha('older')] and page.results() == 1
        assert '1 old file is gone for good' in page.result()
    run(main)


def test_a_check_that_the_deletion_ends_anyway_is_no_reason_to_ask(tab, monkeypatch):
    async def main():
        page = tab()
        await page.begin()
        go = await page.sent()
        held = page.hold('refs')
        checking = asyncio.ensure_future(page.press(page.button('Check again')))
        await page.until(lambda: page.view().running)
        with page.client:
            reasons = [check() for check in common._page_hooks[page.client.id]['busy']]
        assert reasons == ['']
        go.set()
        held.set()
        await checking
        await page.done()
    run(main)


def test_the_result_does_not_come_twice_after_a_switch(tab, monkeypatch):
    async def main():
        page = tab()
        await page.begin()
        await page.go()
        await page.settle()
        await page.switch(monkeypatch)
        assert not page.results() and page.listed() == [sha('older')]
        # Another tab's deletion is not this page's to tell about.
        assert not purge_ui.asked_by(page.client)
    run(main)


def test_a_check_that_runs_is_stopped_when_it_starts_anew(tab):
    async def main():
        page = tab()
        await page.report()
        view, held = page.view(), page.hold('refs')
        checking = asyncio.ensure_future(page.press(page.button('Check again')))
        await page.until(lambda: view.running)
        mine = view.running
        view.start_anew()
        assert mine.stopped and view.running is None and view.report is None
        page.fake.drop([sha('old')])
        page.fake.instead.clear()
        held.set()
        await checking
        assert view.report is None  # what it had read before the deletion is not shown
        await page.settle()
        assert page.listed() == [sha('older')]
    run(main)


@pytest.mark.parametrize('status, started, no_retry, shown', [
    ('interrupted', 5.0, 'purge_sent', True), ('interrupted', 5.0, 'purge', False),
    ('interrupted', None, 'purge', False), ('error', 5.0, 'purge_sent', None), ('cancelled', 5.0, 'purge', None)])
def test_the_card_warns_only_when_it_may_have_been_sent(tab, status, started, no_retry, shown):
    async def main():
        page = tab()
        manager.jobs.insert(0, Job(id=1, title='Delete 1 old file for good: u/r', icon='x', status=status,
                                   started=started, no_retry=no_retry, earlier=True))
        await page.open(_nothing)
        with page.client.content:
            common._job_list()
        text = page.texts(page.client.content)
        assert ('It may have been sent before the app ended.' in text) is (shown is True)
        assert ('Nothing was deleted: it was not sent yet.' in text) is (shown is False)  # (None: its own text says it)
    run(main)


# ---------------------------------------------------------------- one at a time, and the other lists

def test_one_change_at_a_time_in_both_directions(tab):
    async def main():
        page = tab()
        await page.begin()
        other = Job(id=9, title='Delete: 2 models', icon='x', status='running',
                    report=bulk.Report('delete', []))
        manager.jobs.insert(0, other)
        await page.press(page.delete)
        assert '"Delete: 2 models" is still running' in page.said[-1] and not page.dialogs()
        other.status = 'done'
        mine = Job(id=10, title='Delete 1 old file for good: u/x', icon='x', status='running',
                   report=Result('model', 'u/x', ()))
        manager.jobs.insert(0, mine)
        assert bulk_ui.running_change() is mine
        with page.client:
            bulk_ui.BulkActions(list, lambda: '', lambda: None, None)
        assert not bulk_ui._opened_meanwhile  # (nobody would tell it: this changes no list of repos)
        mine.status = 'done'
        assert bulk_ui.running_change() is None
    run(main)


def test_a_change_that_began_while_the_question_stood_there(tab):
    async def main():
        page = tab()
        await page.begin()
        dialog = await page.ask()
        manager.jobs.insert(0, Job(id=9, title='Delete: 2 models', icon='x', status='running',
                                   report=bulk.Report('delete', [])))
        page.fill(dialog)
        await page.answer(dialog, 'Delete for good')
        await page.pressed
        assert len(manager.jobs) == 1 and 'still running' in page.said[-1]
    run(main)


def saved_list() -> dict:
    return json.loads((platform_utils.config_dir() / 'transfers.json').read_bytes())


async def next_start(page, monkeypatch, data: bytes | None = None) -> None:
    """The app ends (``data``: killed when this was the file) and starts again."""
    await asyncio.to_thread(page.store.close, 10)
    if data is not None:
        (platform_utils.config_dir() / 'transfers.json').write_bytes(data)
    repo_guard._closed.clear()
    repo_guard._ended_badly.clear()
    found: list = []
    page.store = unfinished.Store()
    page.store.start(found.extend)
    await page.until(lambda: not page.store.why_not())
    monkeypatch.setattr(manager, 'store', page.store)
    monkeypatch.setattr(manager, 'jobs', [])
    manager._add_earlier(found)


def closed() -> bool:
    try:
        with repo_guard.writing('model', 'u/r'):
            return False
    except repo_guard.RepoBusy as e:
        assert 'may still be being deleted' in str(e)
        return True


@pytest.mark.parametrize('sent', [True, False])
def test_after_a_restart(tab, monkeypatch, sent):
    """The app was killed in the middle of it. What the card says is true, what the app does fits it, and there is no
    Retry."""
    async def main():
        page = tab()
        await page.begin()
        page.store.flush()
        left = []

        def killed():
            if not sent:  # nothing waits for the note yet, the store's thread writes it a moment later
                page.store.flush()
            left.append((platform_utils.config_dir() / 'transfers.json').read_bytes())
        page.fake.instead['batch' if sent else 'tree'] = killed
        await page.go()
        page.fake.instead.clear()
        page.fake.lfs.append(stored('old', size=5000))  # (it may have been killed before the Hub did it)
        await next_start(page, monkeypatch, left[0])
        (job,) = manager.jobs
        assert job.status == 'interrupted' and job.title == 'Delete 1 old file for good: u/r' and not job.can_retry
        with page.client.content:
            common._job_list()
        text = page.texts(page.client.content)
        assert ('It may have been sent before the app ended. Open the storage report to see which files are gone, and '
                'upload nothing to this repo before that.' in text) is sent and not page.button('Retry')
        assert ('Nothing was deleted: it was not sent yet.' in text) is not sent
        assert closed() is sent
        page.store.flush()
        assert [(h['what'], h['repo'], h['shas']) for h in saved_list().get('holds', [])] == (
            [('purge', 'u/r', [sha('old')])] if sent else [])
        page.fake.drop([sha('old')])
        storage.look('model', 'u/r', lambda: False, lambda *a: None)
        assert not closed()
    run(main)


@pytest.mark.parametrize('how', ['clear', 'dismiss', 'many'])
def test_a_card_that_goes_does_not_open_the_repo_after_a_restart(tab, monkeypatch, how):
    async def main():
        page = tab()
        page.fake.later = 99
        await page.begin()
        job = await page.go()
        if how == 'clear':
            manager.clear_finished()
        elif how == 'dismiss':
            manager.dismiss(job)
        else:
            monkeypatch.setattr(unfinished, 'MAX_ITEMS', 0)
            assert not page.store.flush() and not saved_list()['items']
        await next_start(page, monkeypatch)
        assert not manager.jobs and closed()
        page.fake.later = 0
        page.fake._due.clear()
        page.fake.drop([sha('old')])
        storage.look('model', 'u/r', lambda: False, lambda *a: None)
        assert not closed()
        await next_start(page, monkeypatch)
        assert not closed()
    run(main)


def test_what_the_card_says_after_a_restart_is_still_true(tab, monkeypatch):
    async def main():
        page = tab()
        page.fake.later = 99
        await page.begin()
        await page.go()
        await next_start(page, monkeypatch)
        (job,) = manager.jobs
        assert job.status == 'error' and 'This app refuses to do it until then, or until ' in job.error and closed()
        until = time.mktime(time.strptime(job.error.split('or until ')[1], '%Y-%m-%d %H:%M.'))  # with the day
        assert 3500 < until - time.time() < 3700
    run(main)


@pytest.mark.parametrize('later', [0, 99])
def test_the_card_and_the_closed_repo_change_in_one_write(tab, monkeypatch, later):
    """And the request goes out only when that is in the file."""
    async def main():
        page = tab()
        page.fake.later = later
        written, sent = [], []
        real = unfinished.write_private

        def write(path, text, sure=False):
            time.sleep(0.05)  # the request does not overtake it
            real(path, text, sure)
            data = json.loads(text)
            written.append((next((i['no_retry'] for i in data['items'] if i['status'] == 'running'), None),
                            bool(data.get('holds'))))
        monkeypatch.setattr(unfinished, 'write_private', write)
        change = page.store.change

        def slowly(mark, **fields):  # (time for a write between the two)
            time.sleep(0.2 if 'no_retry' in fields else 0)
            change(mark, **fields)
        monkeypatch.setattr(page.store, 'change', slowly)

        def look():
            data = saved_list()
            sent.append((data['items'][0]['no_retry'], [h['shas'] for h in data['holds']]))
        page.fake.instead['batch'] = look
        await page.begin()
        await page.go()
        page.store.flush()
        assert sent == [('purge_sent', [[sha('old')]])]
        running = [w for w in written if w[0]]
        assert running[0] == ('purge', False) and ('purge_sent', True) in running
        assert ('purge', True) not in running
        assert running.index(('purge_sent', True)) == [w[0] for w in running].index('purge_sent')
        assert written[-1] == (None, bool(later))  # at the end it holds only what may still go
    run(main)


@pytest.mark.parametrize('how', ['disk', 'copy', 'none'])
def test_nothing_is_sent_when_it_cannot_be_noted(tab, monkeypatch, how):
    async def main():
        page = tab()
        await page.begin()
        dialog = await page.ask()
        says = {'disk': 'No space left on device.', 'copy': 'Another copy of this app runs on the same settings and '
                'must be closed first.', 'none': 'keeps no list'}[how]
        second = None
        if how == 'disk':
            monkeypatch.setattr(unfinished, 'write_private', lambda *a, **k: (_ for _ in ()).throw(
                OSError(28, 'No space left on device')))
        elif how == 'copy':
            second = unfinished.Store()
            second.start(lambda items: None)
            assert await asyncio.to_thread(waits, lambda: 'Another copy' in second.why_not())
            monkeypatch.setattr(manager, 'store', second)
        else:
            monkeypatch.setattr(manager, 'store', None)
        page.fill(dialog)
        await page.answer(dialog, 'Delete for good')
        await page.pressed
        await page.done()
        job = manager.jobs[0]
        assert job.status == 'error' and job.error.startswith('Nothing was deleted.') and says in job.error
        assert not page.fake.batches and not closed() and job.no_retry == 'purge'
        if second:
            second.close(10)
    run(main)


def test_a_second_copy_of_the_app_says_so_before_the_question(tab, monkeypatch):
    async def main():
        page = tab()
        await page.begin()
        second = unfinished.Store()
        second.start(lambda items: None)
        monkeypatch.setattr(manager, 'store', second)
        assert await asyncio.to_thread(waits, lambda: 'Another copy' in second.why_not())
        await page.press(page.delete)
        assert 'Another copy of this app runs on the same settings and must be closed first.' in page.said[-1]
        assert not page.dialogs() and not manager.jobs
        second.close(10)
    run(main)


def test_the_app_closes_while_it_is_noted(tab, monkeypatch):
    async def main():
        page = tab()
        await page.begin()
        flush = page.store.flush

        def quit_now():
            monkeypatch.setattr(manager, '_closing', True)
            return flush()
        monkeypatch.setattr(page.store, 'flush', quit_now)
        job = await page.go()
        assert job.message == 'Nothing was deleted. The app was closing.' and not page.fake.batches and not closed()
        await next_start(page, monkeypatch)
        assert [(j.status, j.no_retry) for j in manager.jobs] == [('interrupted', 'purge')] and not closed()
    run(main)


def test_the_app_ends_while_it_is_noted(tab, monkeypatch):
    """The real end of the app: the file is not closed before it says that nothing was sent."""
    async def main():
        page = tab()
        await page.begin()
        loop, flush, ended = asyncio.get_running_loop(), page.store.flush, []
        monkeypatch.setattr(manager, '_closing', False)
        monkeypatch.setattr(jobs.transfers, 'stop_all', lambda limit: None)

        def quit_now():
            ended.append(asyncio.run_coroutine_threadsafe(manager.close(), loop))
            time.sleep(1.5)  # a slow disk: longer than the end waits for other jobs
            return flush()
        monkeypatch.setattr(page.store, 'flush', quit_now)
        job = await page.go()
        assert job.message == 'Nothing was deleted. The app was closing.' and not page.fake.batches
        await asyncio.wrap_future(ended[0])
        await next_start(page, monkeypatch)
        assert [(j.status, j.no_retry) for j in manager.jobs] == [('interrupted', 'purge')] and not closed()
    run(main)


def test_the_report_of_a_repo_renamed_meanwhile_is_not_taken_for_it(tab):
    async def main():
        page = tab()
        await page.begin()
        order = purge.Order(replace(page.view().report, repo_id='u/before'), tuple(page.view().report.old[:1]))
        page.fake.moved['model:u/before'] = 'model:u/r'
        result = Result('model', 'u/before', order.chosen)
        purge.run(order, result, list, lambda: False, lambda: False, lambda *a: None, lambda: True, lambda close: '')
        assert 'is called u/r now' in result.stopped and not page.fake.batches
    run(main)


def test_the_error_text_is_the_apps_own():
    assert hub.friendly_error(repo_guard.RepoBusy('Old files are being deleted.')) == 'Old files are being deleted.'
