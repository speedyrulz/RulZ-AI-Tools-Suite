"""1.20.0: the Retry button: what it looks at again, what it asks, and when it refuses."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from huggingface_hub import errors as hf_errors
from nicegui import Client, ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_1190_cancel import (Bucket, activity, cards, copy_to, download_page, from_the_browser,  # noqa: E402,F401
                              from_this_computer, push, submitted, through_the_browser)
from test_1200_saved import redo, wait  # noqa: E402,F401
from test_audit_1213_ui import callback_of, fresh_settings, own_slot  # noqa: E402,F401
from test_ui_new_look import Hub, _frame_of, new_look, repo_rows  # noqa: E402

from rulz_hf_manager import hub, jobs, platform_utils, transfers, unfinished  # noqa: E402
from rulz_hf_manager.jobs import Job, manager  # noqa: E402
from rulz_hf_manager.ui import browser, common, retry  # noqa: E402

GB = 1024 ** 3


class Repo(hub.RepoFS):
    """A repo (or a bucket) with ``there``: {path: size}. Copies and uploads are only recorded."""

    there: dict[str, int] = {}
    uploaded: datetime | None = None
    bucket = False
    planned: list = []
    synced: list = []

    @property
    def is_bucket(self):
        return self.kind == 'bucket'

    def _entry(self, item):
        return hub.Entry(item.path, False, size=item.size, uploaded=self.uploaded, raw=True)

    def _infos(self, paths):
        return [NS(path=p, size=self.there[p]) for p in paths if p in self.there]

    def existing(self, paths):
        return {p for p in paths if p in self.there}

    def list_files(self, folder=''):
        found = [hub.Entry(p, False, size=s, uploaded=self.uploaded, raw=True) for p, s in self.there.items()
                 if p.startswith(folder + '/')]
        if not found and not self.is_bucket:  # a repo answers 404, a bucket an empty list
            raise hf_errors.EntryNotFoundError('404')
        return found

    def sync(self, local, remote, direction, delete, include, exclude, plan_file):
        self.synced.append((local, remote, direction, delete, include, exclude))
        Path(plan_file).write_text('plan')
        counts = {'uploads': sum(o.action == 'upload' for o in self.planned)}
        return NS(operations=self.planned, summary=lambda: counts)


@pytest.fixture(autouse=True)
def own_temp(monkeypatch, tmp_path):
    folder = tmp_path.parent / f'{tmp_path.name}-temp'  # (a test can have its own "temp")
    folder.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(folder))


class Tab:
    """One browser tab with the Activity list, and the jobs that a Retry really starts."""

    def __init__(self) -> None:
        self.ran: list = []
        self.said: list[str] = []
        self.tasks: list = []
        self.private: object = True

    def open(self, name='/t-1200') -> Client:
        client = Client(ui.page(name))
        self.show(client)
        return client

    @staticmethod
    def show(client) -> None:
        with client:
            common._job_list({})

    def buttons(self, client, text: str) -> list:
        return [e for e in client.elements.values() if isinstance(e, ui.button) and e.text == text]

    def press(self, client, text='Retry') -> asyncio.Task:
        button = self.buttons(client, text)[-1]

        async def click():
            with own_slot(button):
                result = callback_of(button)()
                if result is not None:
                    await result
        return asyncio.ensure_future(click())

    def dialog(self, client) -> list[str]:
        """The texts of the question that is open."""
        shown = [d for d in client.elements.values() if isinstance(d, ui.dialog) and d.value]
        return [t for d in shown[-1:] for e in d.descendants()
                if (t := getattr(e, 'text', None) or getattr(e, 'label', None) or '')]

    async def question(self, client) -> list[str]:
        for _ in range(500):
            if texts := self.dialog(client):
                return texts
            await asyncio.sleep(0.01)
        raise AssertionError(f'no question, but {self.said}')

    async def done(self, task=None) -> None:
        if task is not None:
            await asyncio.wait_for(task, 10)
        while pending := [t for t in self.tasks if not t.done()]:
            await asyncio.wait_for(asyncio.gather(*pending), 10)


@pytest.fixture
def tab(monkeypatch, tmp_path, fresh_settings):  # noqa: F811
    tab = Tab()

    async def io_bound(fn, *a):
        return await asyncio.to_thread(fn, *a)
    for module in (jobs, browser, common, retry):
        monkeypatch.setattr(module.run, 'io_bound', io_bound)
    monkeypatch.setattr(jobs.background_tasks, 'create',
                        lambda coro, name=None: tab.tasks.append(asyncio.ensure_future(coro)))
    monkeypatch.setattr(ui, 'notify', lambda text, **kw: tab.said.append(text))
    monkeypatch.setattr(Client, 'has_socket_connection', property(lambda self: True))
    monkeypatch.setattr(manager, 'jobs', [])
    monkeypatch.setattr(manager, 'store', None)
    monkeypatch.setattr(manager, '_sem', None)
    monkeypatch.setattr(retry, '_once', common.OnceGuard())
    monkeypatch.setattr(transfers, 'execute', lambda spec, job, tmp: tab.ran.append(spec))
    monkeypatch.setattr(hub, 'open_fs', Repo)
    monkeypatch.setattr(hub, 'current_token', lambda: 'now')
    monkeypatch.setattr(hub, 'account', lambda token: tab.user if token else '')
    monkeypatch.setattr(browser, 'disk_room', lambda folder: platform_utils.Room(tab.free, 100 * GB, '7'))
    tab.user, tab.free = 'bob', 50 * GB

    def summary(kind, repo_id):
        if isinstance(tab.private, Exception):
            raise tab.private
        return {'private': tab.private}
    monkeypatch.setattr(hub, 'repo_summary', summary)
    for name, value in {'there': {}, 'uploaded': None, 'planned': [], 'synced': []}.items():
        monkeypatch.setattr(Repo, name, value)
    return tab


def failed(tab, op='download', status='interrupted', account='bob', started=100.0, **args) -> Job:
    job = Job(-len(manager.jobs), f'{op} it', status=status, redo=redo(op, **args), account=account, started=started,
              earlier=True, icon='upload')
    manager.jobs.append(job)
    return job


def local_files(folder: Path, **contents: bytes) -> list[list]:
    """The ``files`` of an upload as they are saved at its start."""
    folder.mkdir(exist_ok=True)
    pairs = []
    for name, data in contents.items():
        (folder / f'{name}.bin').write_bytes(data)
        pairs.append((folder / f'{name}.bin', f'lora/{name}.bin'))
    return unfinished.files_of(pairs)


# ---------------------------------------------------------------- the cards

def test_which_cards_have_a_retry(activity):  # noqa: F811
    def card(**kw):
        texts, buttons = cards(Job(1, 'Push "x"', **kw))
        return texts, [b.props.get('aria-label') for b in buttons]
    for status in ('error', 'cancelled', 'interrupted'):
        texts, labels = card(status=status, redo=redo())
        assert labels == ['Retry Push "x"', 'Remove Push "x" from the list'] and 'Retry' in texts
        for why in ('mirror', 'browser', 'sync', 'sync_down', 'zip', 'lost'):
            texts, labels = card(status=status, no_retry=why)
            assert labels == ['Remove Push "x" from the list'] and unfinished.NO_RETRY[why] in texts
    assert card(status='done', redo=redo())[1] == card(status='running', started=1.0, redo=redo())[1] == []
    assert card(status='queued', redo=redo())[1] == ['Cancel Push "x"']
    texts, _ = card(status='interrupted', message=jobs.INTERRUPTED, created=time.time() - 7300, earlier=True)
    assert 'pause_circle' in texts and '2 h ago' in texts and jobs.INTERRUPTED in texts


def test_a_card_can_be_taken_out_of_the_list(activity):  # noqa: F811
    one, two = Job(1, 'one', status='error', redo=redo()), Job(2, 'two', status='cancelled')
    _texts, buttons = cards(one, two)
    callback_of(next(b for b in buttons if b.props['aria-label'] == 'Remove one from the list'))()
    assert manager.jobs == [two]


def test_the_first_tab_mentions_what_was_interrupted_once(tab, monkeypatch):
    monkeypatch.setattr(manager, 'news', 2)
    common.mention_interrupted()
    common.mention_interrupted()
    assert tab.said == ['2 transfers were interrupted when the app closed. See Activity.']


@pytest.mark.parametrize('look', ['old', 'new'])
def test_a_page_in_either_look_mentions_it(monkeypatch, look):
    if look == 'new':
        new_look()
    page = Hub(monkeypatch, repo_rows())
    one = Job(1, 'x', status='interrupted', redo=redo())
    monkeypatch.setattr(manager, 'jobs', [one])
    monkeypatch.setattr(manager, 'news', 1)
    said: list = []
    monkeypatch.setattr(ui, 'notify', lambda text, **kw: said.append(text))

    async def go():
        await page.open_hub()
        tick = next(cb for cb in page.repeating if getattr(cb, '__name__', '') == 'tick')
        with page.client:
            tick()
            tick()
    asyncio.run(go())
    assert [t for t in said if 'interrupted' in t] == ['1 transfer was interrupted when the app closed. See Activity.']
    assert one.mentioned


def test_the_new_look_keeps_the_way_to_a_retry_open(monkeypatch):
    """Its Activity card is left out while nothing runs, and there is no other way to the list."""
    new_look()
    page = Hub(monkeypatch, repo_rows())

    def again(n, status):
        return Job(n, 'x', status=status, redo=redo())
    states = [([], None, None), ([Job(1, 'x', status='done'), Job(2, 'x', status='cancelled')], None, None),
              ([again(1, 'interrupted')], '1 job did not finish', 'warning'),
              ([Job(1, 'x', status='interrupted', unsure=True)], '1 job needs a look', 'warning'),
              ([Job(1, 'x', status='interrupted', unsure=True), Job(2, 'x', status='error')], '2 jobs need a look',
               'warning'),
              ([again(1, 'cancelled'), Job(2, 'x', status='error')], '2 jobs did not finish', 'warning'),
              ([again(1, 'cancelled')], '1 job cancelled', 'grey'),
              ([again(1, 'cancelled'), again(2, 'cancelled')], '2 jobs cancelled', 'grey'),
              ([Job(3, 'Runs', status='running'), Job(1, 'x', status='error')], 'Runs', 'primary')]

    async def go():
        await page.open_hub()
        frame = _frame_of(page)
        for shown, title, color in states:
            monkeypatch.setattr(manager, 'jobs', shown)
            manager.bump()
            with page.client:
                frame.tick()
            assert frame._run_card.visible == (title is not None) == frame._rings[0][0].visible
            if title:
                assert frame._run_title.text == title and frame._run_bar.visible == (title == 'Runs')
                assert frame._rings[0][1].props['color'] == color
    asyncio.run(go())


def test_what_has_no_retry_leaves_the_card_once_the_list_was_opened(monkeypatch):
    new_look()
    page = Hub(monkeypatch, repo_rows())
    plain = [Job(1, 'Move', status='error'), Job(2, 'Upload', status='interrupted', no_retry='browser')]
    monkeypatch.setattr(manager, 'jobs', list(plain))

    async def go():
        await page.open_hub()
        frame = _frame_of(page)

        async def tick():
            with page.client:
                frame.tick()
            await asyncio.sleep(0.05)  # the list is drawn a moment later
        await tick()
        assert frame._run_title.text == '2 jobs did not finish' and not any(j.seen for j in plain)
        await page.send(frame._run_card, 'click')
        await tick()
        assert all(j.seen for j in plain) and not frame._run_card.visible and not frame._rings[0][0].visible
        manager.jobs.append(Job(3, 'Delete', status='error'))  # while it is open
        manager.bump()
        await tick()
        await tick()
        assert not frame._run_card.visible
        with page.client:
            frame.close_activity()
        manager.jobs.append(Job(4, 'Delete', status='error'))
        manager.bump()
        await tick()
        assert frame._run_card.visible and frame._run_title.text == '1 job did not finish'
        manager.jobs[-1] = Job(5, 'Push', status='error', redo=redo())  # its Retry is only there
        await page.send(frame._run_card, 'click')
        await tick()
        assert frame._run_card.visible
    asyncio.run(go())


# ---------------------------------------------------------------- the account

@pytest.mark.parametrize('op, before, now, text', [
    ('upload', 'bob', 'eve', 'This ran as bob, and you are signed in as eve now.'),
    ('download', 'bob', 'eve', 'This ran as bob, and you are signed in as eve now.'),
    ('download', 'bob', '', 'This ran as bob, and there is no token now.'),
    ('upload', '', 'eve', 'This ran without a token, and you are signed in as eve now.'),
    ('upload', 'bob', None, 'Could not check which Hugging Face account you use now.'),
    ('download', 'bob', None, 'Could not check which Hugging Face account you use now.'),
    ('push', None, 'bob', 'It is not known which Hugging Face account this ran with.'),
    ('download', None, 'bob', 'It is not known which Hugging Face account this ran with.')])
def test_another_account_is_refused(tab, monkeypatch, op, before, now, text):
    tab.user = now
    monkeypatch.setattr(hub, 'current_token', lambda: 'token' if now != '' else None)
    old = failed(tab, op, account=before)

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert len(tab.said) == 1 and tab.said[0].startswith(f'Not started. {text}')
    assert manager.jobs == [old] and not tab.ran


def test_a_download_without_a_token_can_be_retried_by_anyone(tab):
    failed(tab, account='', paths=['a.bin'])
    tab.user, Repo.there = None, {'a.bin': 5}

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert [s['op'] for s in tab.ran] == ['download']


def test_in_the_same_run_the_same_token_is_enough(tab):
    """The first try failed because the Hub could not be reached, so nobody could say whose token it was."""
    one = failed(tab, account=None, paths=['a.bin'])
    one.token_mark = jobs.token_mark('now')
    tab.user, Repo.there = None, {'a.bin': 5}

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert len(tab.ran) == 1
    one.token_mark = jobs.token_mark('another')
    with pytest.raises(retry.Refused):
        retry.check_account(one)


def test_the_account_is_looked_at_again_after_the_question(tab, tmp_path):
    old = failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'))

    async def go():
        client = tab.open()
        task = tab.press(client)
        await tab.question(client)
        tab.user = 'eve'
        tab.press(client, 'Upload')
        await tab.done(task)
    asyncio.run(go())
    assert 'signed in as eve' in tab.said[-1] and manager.jobs == [old] and not tab.ran


class Child:
    """In place of a transfer's process: notes the token it would have been given."""
    tokens: list = []

    def __init__(self, spec, job, tmp, token):
        self.tokens.append(token)

    def wait(self):
        return None


@pytest.mark.parametrize('token, user, text', [
    ('now', 'bob', None), ('refreshed', 'bob', None),
    ('other', 'eve', 'This was to run as bob, and you are signed in as eve now.'),
    ('other', None, 'Could not check which Hugging Face account you use now.'),
    (None, '', 'This was to run as bob, and there is no token now.')])
@pytest.mark.parametrize('op', ['upload', 'download'])
def test_the_account_is_looked_at_again_when_the_transfer_takes_its_token(tab, tmp_path, monkeypatch, op, token, user,
                                                                          text):
    """It can wait for hours for its turn, and the login can change meanwhile."""
    monkeypatch.setattr(transfers, 'execute', transfers.in_child)
    monkeypatch.setattr(transfers, '_Child', Child)
    monkeypatch.setattr(Child, 'tokens', [])
    monkeypatch.setattr(manager, '_max', 1)
    Repo.there = {'a.bin': 5}
    failed(tab, op, **({'files': local_files(tmp_path / 'f', a=b'1')} if op == 'upload' else
                       {'paths': ['a.bin'], 'target': str(tmp_path / 'dl')}))

    async def go():
        gate = asyncio.Event()

        async def busy(fn, *a):
            await gate.wait()
        real = jobs.run.io_bound
        monkeypatch.setattr(jobs.run, 'io_bound', lambda fn, *a: (
            busy(fn) if a and getattr(a[0], 'title', '') == 'blocker' else real(fn, *a)))
        manager.submit('blocker', lambda job: None)
        await asyncio.sleep(0)
        client = tab.open()
        task = tab.press(client)
        if op == 'upload':
            await tab.question(client)
            tab.press(client, 'Upload')
        await asyncio.wait_for(task, 10)
        new = manager.jobs[0]
        assert (new.status, new.account, new.pinned) == ('queued', 'bob', True)
        monkeypatch.setattr(hub, 'current_token', lambda: token)
        tab.user = user
        gate.set()
        await tab.done()
        assert new.account == 'bob'  # who it is for, also in the file and for the next Retry
        if text:
            assert (new.status, Child.tokens) == ('error', []) and new.can_retry
            assert new.error == f'Not started, and nothing was sent. {text}'
        else:
            assert (new.status, Child.tokens) == ('done', [token])
    asyncio.run(go())


def test_a_retry_whose_account_was_never_known_ends_when_the_token_changes(monkeypatch):
    monkeypatch.setattr(hub, 'account', lambda token: 'bob')
    one = Job(1, 'x', redo=redo(), pinned=True, account=None, token_mark=jobs.token_mark('a'))
    with pytest.raises(hub.FriendlyError, match='token was changed while this waited'):
        one.runs_as('b')


@pytest.mark.parametrize('user', ['bob', 'eve'])
def test_cancel_while_the_account_is_looked_up_starts_nothing(monkeypatch, user):
    monkeypatch.setattr(transfers, '_Child', Child)
    monkeypatch.setattr(Child, 'tokens', [])
    monkeypatch.setattr(hub, 'current_token', lambda: 'b')
    one = Job(1, 'x', redo=redo('copy_to'), pinned=True, account='bob', token_mark=jobs.token_mark('a'))

    def account(token):
        one.cancelling = True
        return user
    monkeypatch.setattr(hub, 'account', account)
    with pytest.raises(jobs.JobCancelled):
        transfers.in_child({'op': 'copy_to', 'args': {}}, one)
    assert Child.tokens == []


def test_a_job_that_ran_without_a_token_and_gets_one_is_not_known_yet(monkeypatch):
    asked = threading.Event()
    monkeypatch.setattr(hub, 'account', lambda token: asked.wait(10) and 'bob')
    fields: list = []
    one = Job(1, 'x', redo=redo('download'), account='', token_mark=jobs.token_mark(None))
    one.save = lambda **f: fields.append(f)
    one.runs_as('b')
    assert one.account is None and fields == [{'user': None}]
    asked.set()
    wait(lambda: one.account == 'bob')


def test_a_first_start_notes_the_account_of_the_token_it_takes(monkeypatch):
    monkeypatch.setattr(transfers, '_Child', Child)
    monkeypatch.setattr(Child, 'tokens', [])
    monkeypatch.setattr(hub, 'current_token', lambda: 'b')
    monkeypatch.setattr(hub, 'account', lambda token: {'a': 'alice', 'b': 'bob'}[token])
    one = Job(1, 'x', redo=redo('copy_to'), account='alice', token_mark=jobs.token_mark('a'))
    transfers.in_child({'op': 'copy_to', 'args': {}}, one)
    wait(lambda: one.account == 'bob')
    assert Child.tokens == ['b']


# ---------------------------------------------------------------- downloads

def test_a_download_starts_again_with_the_free_space_check(tab, tmp_path):
    old = failed(tab, paths=['d/', 'a.bin'], target=str(tmp_path / 'dl'))
    Repo.there, tab.free = {'d/x.bin': 6 * GB, 'a.bin': GB}, 2 * GB

    async def go():
        client = tab.open()
        task = tab.press(client)
        texts = await tab.question(client)
        assert texts[0] == 'Not enough free space' and 'This needs 7.0 GB' in texts[1]
        tab.press(client, 'Cancel')
        await tab.done(task)
        assert manager.jobs == [old] and not tab.ran  # still there
        await asyncio.sleep(0.7)
        task = tab.press(client)
        await tab.question(client)
        tab.press(client, 'Download anyway')
        await tab.done(task)
    asyncio.run(go())
    (new,), (spec,) = manager.jobs, tab.ran
    assert (new.status, new.title, new.need_bytes, new.volume) == ('done', 'download it', 7 * GB, '7')
    assert [(e['path'], e['is_dir'], e['size']) for e in spec['args']['entries']] == [('d', True, None),
                                                                                     ('a.bin', False, GB)]
    assert new.result == tmp_path / 'dl' and tab.said[-1] == f'Saved to {tmp_path / "dl"}'


@pytest.mark.parametrize('kind', ['model', 'bucket'])
@pytest.mark.parametrize('op, button', [('download', 'Download'), ('copy_to', 'Copy')])
def test_everything_that_is_no_longer_on_the_hub_is_named(tab, op, button, kind):
    paths = ['keep/', 'gone-1/', 'a.bin', 'gone-2/', 'gone.bin']
    failed(tab, op, paths=paths).redo['kind'] = kind
    Repo.there = {'a.bin': 5, 'keep/x.bin': 1, 'gone-10/x.bin': 1}

    async def go():
        texts = await answer(tab, tab.open(), button)
        assert 'No longer on the Hub and left out (3 of the 5 chosen):' in texts
        assert 'gone-1/\ngone-2/\ngone.bin' in texts and any('2 file(s), 6 B' in t for t in texts)
    asyncio.run(go())
    assert [e['path'] for e in tab.ran[0]['args']['entries']] == ['keep', 'a.bin']


def test_what_is_gone_from_the_hub_is_looked_for_again_at_the_next_retry(tab, monkeypatch):
    failed(tab, paths=['a.bin', 'gone.bin'])
    Repo.there = {'a.bin': 5}

    def fail(spec, job, tmp):
        raise RuntimeError('no')
    monkeypatch.setattr(transfers, 'execute', fail)

    async def go():
        await answer(tab, tab.open(), 'Download')
    asyncio.run(go())
    assert manager.jobs[0].status == 'error' and manager.jobs[0].redo['paths'] == ['a.bin', 'gone.bin']


def test_the_hub_out_of_reach_does_not_read_as_gone(tab, monkeypatch):
    def offline(self, folder=''):
        raise hf_errors.LocalEntryNotFoundError('offline')
    monkeypatch.setattr(Repo, 'list_files', offline)
    old = failed(tab, paths=['d/'])

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert manager.jobs == [old] and 'any more' not in tab.said[0] and tab.said[0].startswith('Not started.')


def test_what_a_crash_left_is_removed_before_a_retry(tab, tmp_path):
    """The drive was off when the app started."""
    left = tmp_path / 'a.bin.rulz-0123abcd.part'
    left.write_bytes(b'x')
    old = failed(tab, paths=['a.bin'], target=str(tmp_path))
    old.mark, old.parts, Repo.there = '0123abcd', {str(tmp_path): ['a.bin']}, {'a.bin': 5}

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert len(tab.ran) == 1 and not left.exists()


@pytest.mark.parametrize('op', ['download', 'copy_to'])
def test_a_folder_that_is_gone_from_the_hub_is_said(tab, op):
    old = failed(tab, op, paths=['d/'])

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert tab.said == ['Not started. There are no files there on the Hub any more.'] and manager.jobs == [old]


def test_a_bucket_download_leaves_out_what_the_first_try_finished(tab, tmp_path):
    since = time.time() - 5000
    for name, size, when in (('whole.bin', 4, since + 10), ('old.bin', 4, since - 10), ('other.bin', 3, since + 10)):
        (tmp_path / name).write_bytes(b'x' * size)
        os.utime(tmp_path / name, (when, when))
    Repo.there = {'whole.bin': 4, 'old.bin': 4, 'other.bin': 4, 'missing.bin': 4}
    Repo.uploaded = datetime.fromtimestamp(since - 1000, timezone.utc)
    paths = list(Repo.there)
    failed(tab, paths=paths, target=str(tmp_path), since=since).redo['kind'] = 'bucket'

    async def go():
        await tab.done(tab.press(tab.open()))
        assert [e['path'] for e in tab.ran[0]['args']['entries']] == ['old.bin', 'other.bin', 'missing.bin']
        for name in paths:
            (tmp_path / name).write_bytes(b'full')
        failed(tab, paths=paths, target=str(tmp_path), since=since).redo['kind'] = 'bucket'
        client = tab.open()
        await tab.done(tab.press(client))
        assert len(tab.ran) == 1 and tab.said[-1].startswith('Nothing left to download')
        assert manager.jobs[-1].can_retry  # only the user takes a card away
        manager.jobs.clear()
        Repo.uploaded = datetime.now(timezone.utc)  # new ones on the Hub, of the same size
        failed(tab, paths=paths, target=str(tmp_path), since=since).redo['kind'] = 'bucket'
        await tab.done(tab.press(tab.open()))
        assert len(tab.ran[1]['args']['entries']) == 4
    asyncio.run(go())


# ---------------------------------------------------------------- uploads

async def answer(tab, client, button: str) -> list[str]:
    """Press Retry, read the question, answer it."""
    task = tab.press(client)
    texts = await tab.question(client)
    tab.press(client, button)
    await tab.done(task)
    return texts


@pytest.mark.parametrize('private, text', [
    (True, None), (False, 'This repo is public: anyone can see these files.'),
    (RuntimeError('offline'), 'Could not check whether this repo is public. If it is, anyone can see these files.')])
def test_an_upload_asks_with_everything_looked_up_again(tab, tmp_path, private, text):
    files = local_files(tmp_path / 'f', same=b'1', edited=b'22', gone=b'333')
    (tmp_path / 'f/edited.bin').write_bytes(b'23')
    os.utime(tmp_path / 'f/edited.bin', (5e8, 5e8))
    (tmp_path / 'f/gone.bin').unlink()
    old = failed(tab, 'upload', files=files, message='My words', create_pr=True)
    Repo.there, tab.private = {'lora/same.bin': 1}, private

    async def go():
        client = tab.open()
        texts = await answer(tab, client, 'Upload')
        assert texts[:3] == ['Retry this upload?', '2 file(s), 3 B from this computer', 'Destination: u/m / lora']
        for part in ('1 file(s) are gone from this computer and are left out:', 'lora/gone.bin',
                     '1 file(s) changed since the last try, e.g. "lora/edited.bin". They are uploaded as they are '
                     'now.',
                     '1 file(s) already exist and will be overwritten.', retry.SECOND_PR):
            assert part in texts
        assert [t for t in texts if 'public' in t] == ([text] if text else [])
    asyncio.run(go())
    (new,), (spec,) = manager.jobs, tab.ran
    assert new is not old and new.title == 'Upload 2 file(s) to u/m' and new.status == 'done'
    assert spec['args'] == {'pairs': [[f[0], f[1]] for f in files[:2]], 'message': 'My words', 'create_pr': True}


def test_nothing_is_written_when_the_question_is_answered_with_no(tab, tmp_path):
    ops = {'upload': {'files': local_files(tmp_path / 'f', a=b'1')}, 'push': {'local_dir': str(tmp_path / 'f')},
           'sync_up': {'local_dir': str(tmp_path / 'f')}, 'copy_to': {'paths': ['a.bin']}}
    Repo.there, Repo.planned = {'a.bin': 1}, [op('upload', 'a')]

    async def go():
        for name, args in ops.items():
            manager.jobs.clear()
            old = failed(tab, name, **args)
            texts = await answer(tab, tab.open(), 'Cancel')
            assert texts[0].startswith('Retry this') and manager.jobs == [old]
    asyncio.run(go())
    assert not tab.ran


def test_a_first_try_that_never_began_opened_no_pull_request(tab, tmp_path):
    failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'), create_pr=True, started=None)

    async def go():
        assert retry.SECOND_PR not in await answer(tab, tab.open(), 'Upload')
    asyncio.run(go())


def test_a_retry_of_a_retry_that_waited_still_warns_of_a_second_pull_request(tab, tmp_path):
    failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'), create_pr=True)

    async def go():
        monkeypatched = manager.submit
        client = tab.open()
        try:
            manager.submit = lambda *a, **kw: _cancelled(monkeypatched(*a, **kw))
            await answer(tab, client, 'Upload')
        finally:
            del manager.submit
        (waited,) = manager.jobs
        assert (waited.status, waited.started, waited.tried) == ('cancelled', None, True) and not tab.ran
        assert retry.SECOND_PR in await answer(tab, tab.open(), 'Upload')
    asyncio.run(go())


def _cancelled(job: Job) -> Job:
    assert manager.cancel(job)
    return job


def test_files_that_are_gone_are_tried_again_by_the_next_retry(tab, tmp_path, monkeypatch):
    files = local_files(tmp_path / 'f', a=b'1', b=b'22', c=b'333')
    failed(tab, 'upload', files=files)
    away = tmp_path / 'away'
    away.mkdir()
    for name in 'bc':
        (tmp_path / f'f/{name}.bin').rename(away / f'{name}.bin')  # the drive is off

    def fail(spec, job, tmp):
        tab.ran.append(spec)
        raise RuntimeError('no')
    monkeypatch.setattr(transfers, 'execute', fail)

    async def go():
        texts = await answer(tab, tab.open(), 'Upload')
        assert '2 file(s) are gone from this computer and are left out:' in texts and 'lora/b.bin\nlora/c.bin' in texts
        (job,) = manager.jobs
        assert sorted(job.redo['files']) == files and job.redo['left_out'] == ['lora/b.bin', 'lora/c.bin']
        assert unfinished.checked(job.redo)
        (away / 'b.bin').rename(tmp_path / 'f/b.bin')
        texts = await answer(tab, tab.open(), 'Upload')  # one of them is back
        assert '1 file(s) that the last try left out are there again, e.g. "lora/b.bin".' in texts
        assert '1 file(s) are gone from this computer and are left out:' in texts and 'lora/c.bin' in texts
        assert not any('changed' in t for t in texts)
        assert manager.jobs[0].redo['left_out'] == ['lora/c.bin']
    asyncio.run(go())
    assert [len(s['args']['pairs']) for s in tab.ran] == [1, 2]


def test_an_upload_whose_files_are_all_gone_is_refused(tab, tmp_path):
    files = local_files(tmp_path / 'f', a=b'1')
    (tmp_path / 'f/a.bin').unlink()
    failed(tab, 'upload', files=files)

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert tab.said == ['Not started. None of its files is on this computer any more.']


def test_a_repo_that_is_gone_is_said(tab, tmp_path):
    failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'))
    tab.private = hf_errors.RepositoryNotFoundError('404', response=NS(
        headers={}, request=NS(url=''), status_code=404, text=''))

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert tab.said == ['Not started. Repository not found, or your token cannot access it.']


def test_a_model_card_is_read_and_checked_again(tab, tmp_path, monkeypatch):
    card = tmp_path / 'card'
    files = local_files(card, a=b'1', b=b'2')
    monkeypatch.setattr(hub, 'read_card_manifest', lambda folder: {'from': folder})
    monkeypatch.setattr(hub, 'card_upload_pairs', lambda folder, m: [(card / 'a.bin', 'lora/a.bin')])
    monkeypatch.setattr(hub, 'card_warnings', lambda folder, m: ['The image holds a prompt.'])
    failed(tab, 'upload', files=files, card=str(card))

    async def go():
        client = tab.open()
        task = tab.press(client)
        texts = await tab.question(client)
        assert '1 file(s), 1 B from a model card' in texts and 'The image holds a prompt.' in texts
        # b.bin is still in the folder, but the card does not name it any more
        assert '1 file(s) are no longer in the model card and are left out:' in texts and 'lora/b.bin' in texts
        assert not any('gone from this computer' in t for t in texts)
        assert not tab.buttons(client, 'Upload')[-1].enabled  # until "Upload anyway" is ticked
        tab.press(client, 'Cancel')
        await tab.done(task)

        def bad(folder):
            raise ValueError('it was changed by hand')
        monkeypatch.setattr(hub, 'read_card_manifest', bad)
        await asyncio.sleep(0.7)
        await tab.done(tab.press(client))
    asyncio.run(go())
    assert tab.said[-1] == 'Not started. The model card cannot be uploaded: it was changed by hand' and not tab.ran


def test_a_model_card_s_helper_files_stay_here_on_a_retry_too(tab, tmp_path):
    folder = tmp_path / 'card'
    local_files(folder, a=b'1')
    (folder / 'card.json').write_text('{}')
    failed(tab, 'upload', files=unfinished.files_of([(folder / n, n) for n in ('a.bin', 'card.json')]))

    async def go():
        assert browser.card_helpers_note(1) in await answer(tab, tab.open(), 'Upload')
    asyncio.run(go())
    assert [d for _, d in tab.ran[0]['args']['pairs']] == ['a.bin']


# ---------------------------------------------------------------- push, sync, copy to

@pytest.mark.parametrize('edited', [False, True])
def test_a_push_asks_again_and_says_when_the_folder_changed(tab, tmp_path, edited):
    local_files(tmp_path / 'run', a=b'1', b=b'22')
    files, size, digest = hub.push_state(tmp_path / 'run')
    failed(tab, 'push', local_dir=str(tmp_path / 'run'), dest='d', count=len(files), size=size, digest=digest)
    if edited:  # the same size, another time
        os.utime(tmp_path / 'run/a.bin', (5e8, 5e8))
    Repo.there, tab.private = {'d/a.bin': 1}, False

    async def go():
        texts = await answer(tab, tab.open(), 'Push')
        assert texts[0] == 'Retry this push?'
        assert f'From: {tmp_path / "run"}\n2 file(s), 3 B\nTo: u/m / d' in texts[1] and 'As a pull request' in texts[1]
        assert '1 file(s) are there already' in texts[1] and 'd/a.bin' in texts and 'd/b.bin' not in texts
        assert 'This repo is public: anyone can see these files.' in texts and retry.SECOND_PR in texts
        changed = [t for t in texts if t.startswith('The folder has changed')]
        assert changed == (['The folder has changed since the last try: it had 2 file(s), 3 B, and has 2, 3 B now. '
                            'It is pushed as it is now.'] if edited else [])
    asyncio.run(go())
    assert tab.ran[0]['args'] == {'local_dir': str(tmp_path / 'run'), 'dest': 'd', 'message': 'm', 'mirror': False,
                                  'create_pr': True}


@pytest.mark.parametrize('folder, text', [('gone', 'Local folder not found'), ('empty', 'Nothing to push')])
def test_a_push_of_a_folder_that_is_gone_or_empty_is_refused(tab, tmp_path, folder, text):
    (tmp_path / 'empty').mkdir()
    failed(tab, 'push', local_dir=str(tmp_path / folder))

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert text in tab.said[0] and not tab.ran


@pytest.mark.parametrize('kind, button', [('push', 'Push'), ('sync_up', 'Run sync')])
def test_the_next_retry_compares_with_the_folder_as_it_was_at_this_one(tab, tmp_path, monkeypatch, kind, button):
    local_files(tmp_path / 'run', a=b'1')
    failed(tab, kind, local_dir=str(tmp_path / 'run'))
    Repo.planned = [op('upload', 'a.bin')]

    def fail(spec, job, tmp):
        raise RuntimeError('no')
    monkeypatch.setattr(transfers, 'execute', fail)

    async def go():
        for changed in (True, False):
            texts = await answer(tab, tab.open(), button)
            assert any(t.startswith('The folder has changed') for t in texts) == changed
            assert manager.jobs[0].redo['count'] == 1 and unfinished.checked(manager.jobs[0].redo)
    asyncio.run(go())


def plans() -> list[Path]:
    return list(Path(tempfile.gettempdir()).glob('rulz-hf-plan-*'))


def op(action: str, path: str, reason: str = 'new file', size: int = 1) -> NS:
    return NS(action=action, path=path, size=size, reason=reason,
              local_mtime=None if action == 'delete' else '2026-01-01T00:00:00+00:00')


def state(*ops) -> dict:
    return dict(zip(('count', 'size', 'digest'), hub.sync_state(NS(operations=ops))))


@pytest.mark.parametrize('changed', [False, True])
def test_a_sync_is_planned_again_and_shown(tab, tmp_path, changed):
    Repo.planned = [op('upload', 'new.bin'), op('upload', 'old.bin', 'size differs'),
                    op('skip', 'same.bin', 'identical')]
    # What happened on the Hub since is no change of the folder.
    before = [op('upload', 'new.bin'), op('upload', 'old.bin'), op('upload', 'same.bin', size=3 if changed else 1)]
    failed(tab, 'sync_up', local_dir=str(tmp_path), remote='d', **state(*before))
    tab.private = False

    async def go():
        client = tab.open()
        task = tab.press(client)
        texts = await tab.question(client)
        assert f'From: {tmp_path}\nTo: u/m / d' in texts and '2 uploads' in texts
        assert '1 file(s) are there already and are replaced. A bucket keeps no earlier version.' in texts
        assert 'This bucket is public: anyone can see these files.' in texts
        assert [t for t in texts if 'changed' in t] == ([
            'The folder has changed since the last try: it had 3 file(s), 5 B, and has 3, 3 B now. What is '
            'missing in the bucket is looked at as the folder is now.'] if changed else [])
        table = next(e for e in client.elements.values() if isinstance(e, ui.table))
        assert [r['path'] for r in table.rows] == ['new.bin', 'old.bin'] and len(plans()) == 1
        tab.press(client, 'Run sync')
        await tab.done(task)
    asyncio.run(go())
    assert Repo.synced == [(str(tmp_path), 'd', 'up', False, ['*.bin'], [])]
    assert [s['op'] for s in tab.ran] == ['sync_up'] and not plans()


def test_a_sync_state_tells_any_change_of_a_file():
    one = [op('upload', 'a'), op('skip', 'b')]
    assert state(*one) == state(op('skip', 'a'), op('upload', 'b')) and state(*one)['count'] == 2
    later = op('skip', 'b')
    later.local_mtime = '2026-01-02T00:00:00+00:00'
    others = [state(one[0]), state(one[0], op('skip', 'c')), state(one[0], op('skip', 'b', size=2)),
              state(one[0], later)]
    assert len({s['digest'] for s in [state(*one), *others]}) == 5


def test_a_sync_that_would_delete_now_is_refused(tab, tmp_path):
    failed(tab, 'sync_up', local_dir=str(tmp_path))
    Repo.planned = [op('delete', 'x')]

    async def go():
        client = tab.open()
        await tab.done(tab.press(client))
        assert tab.said == ['Not started. This sync would now delete files. Open Sync and preview it again.']
    asyncio.run(go())
    assert not tab.ran and not plans()


@pytest.mark.parametrize('planned, args, text', [
    ([], {}, 'Not started. There are no files in "{}" now. Is its drive connected?'),
    ([], {'include': ['*.bin']}, 'Not started. There are no files that the patterns take in "{}" now. Is its drive '
                                 'connected?'),
    ([op('skip', 'a')], state(op('upload', 'a')), 'The preview found nothing to upload from {}.'),
    ([op('skip', 'a')], state(op('upload', 'a'), op('upload', 'b')),
     'The preview found nothing to upload from {}. The folder has changed since the last try: it had 2 file(s), 2 B, '
     'and has 1, 1 B now. What is missing in the bucket is looked at as the folder is now.')])
def test_a_sync_with_nothing_to_upload_keeps_its_card(tab, tmp_path, planned, args, text):
    """The folder of a drive that is off can be there and empty: the user must not think that all of it is uploaded."""
    old = failed(tab, 'sync_up', local_dir=str(tmp_path), **{'include': [], **args})
    Repo.planned = planned

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert tab.said == [text.format(tmp_path)]
    assert manager.jobs == [old] and old.can_retry and not tab.ran and not plans()


def test_a_real_sync_plan_of_a_missing_or_empty_folder(tab, tmp_path, monkeypatch):
    from huggingface_hub import HfApi
    api = HfApi(endpoint='http://127.0.0.1:9', token='t')
    monkeypatch.setattr(api, 'list_bucket_tree', lambda *a, **kw: [], raising=False)
    monkeypatch.setattr(hub, 'api', lambda: api)
    monkeypatch.setattr(Repo, 'sync', hub.BucketFS.sync)
    failed(tab, 'sync_up', local_dir=str(tmp_path / 'run'), include=[])

    async def go(expected):
        await tab.done(tab.press(tab.open()))
        assert expected in tab.said[-1] and len(manager.jobs) == 1 and not tab.ran and not plans()
        await asyncio.sleep(0.7)
    asyncio.run(go('Local folder not found'))
    (tmp_path / 'run').mkdir()
    asyncio.run(go('There are no files in'))
    local_files(tmp_path / 'run', a=b'1', b=b'22')
    plan = Repo('bucket', 'u/b').sync(str(tmp_path / 'run'), '', 'up', False, None, None, str(tmp_path / 'plan'))
    assert hub.sync_state(plan)[:2] == (2, 3)  # the library gives what is needed for it


def test_a_sync_whose_tab_is_closed_during_the_look_leaves_no_plan(tab, tmp_path, monkeypatch):
    failed(tab, 'sync_up', local_dir=str(tmp_path))
    Repo.planned, real = [op('upload', 'x')], Repo.sync
    began, go_on = threading.Event(), threading.Event()

    def slow(*a):
        began.set()
        go_on.wait(10)
        return real(*a)
    monkeypatch.setattr(Repo, 'sync', slow)

    async def go():
        client = tab.open()
        task = tab.press(client)
        await asyncio.to_thread(began.wait, 10)
        client.delete()
        go_on.set()
        await tab.done(task)
    asyncio.run(go())
    assert not plans() and not tab.ran


def test_a_sync_that_is_cancelled_while_it_waits_leaves_no_plan(tab, tmp_path):
    failed(tab, 'sync_up', local_dir=str(tmp_path))
    Repo.planned = [op('upload', 'x')]

    async def go():
        real = manager.submit
        try:
            manager.submit = lambda *a, **kw: _cancelled(real(*a, **kw))
            await answer(tab, tab.open(), 'Run sync')
        finally:
            del manager.submit
        for _ in range(300):
            if not plans():
                break
            await asyncio.sleep(0.01)
    asyncio.run(go())
    assert manager.jobs[0].status == 'cancelled' and not plans() and not tab.ran


def test_a_sync_whose_question_is_answered_with_no_leaves_no_plan(tab, tmp_path):
    failed(tab, 'sync_up', local_dir=str(tmp_path))
    Repo.planned = [op('upload', 'x')]

    async def go():
        await answer(tab, tab.open(), 'Cancel')
    asyncio.run(go())
    assert not plans() and not tab.ran


def test_a_copy_asks_with_the_target_and_what_is_there(tab):
    failed(tab, 'copy_to', paths=['d/', 'a.bin'],
           dest_kind='bucket', dest_id='u/b', dest_folder='x', dest_revision=None)
    Repo.there = {'d/1.bin': 5, 'd/.gitattributes': 1, 'a.bin': 4, 'x/a.bin': 4}
    tab.private = False

    async def go():
        texts = await answer(tab, tab.open(), 'Copy')
        assert texts[1] == ('From: u/m\n3 file(s), 10 B\nTo: bucket u/b / x\n'
                            '1 file(s) are there already and are replaced:') and 'x/a.bin' in texts
        assert 'This bucket is public: anyone can see these files.' in texts
    asyncio.run(go())
    args = tab.ran[0]['args']
    assert (args['dest_kind'], args['dest_id'], args['dest_folder']) == ('bucket', 'u/b', 'x')


def test_a_copy_through_this_computer_checks_the_free_space(tab):
    failed(tab, 'copy_to', paths=['a.bin']).redo['kind'] = 'bucket'
    Repo.there, tab.free = {'a.bin': 5 * GB}, GB

    async def go():
        client = tab.open()
        task = tab.press(client)
        await tab.question(client)
        tab.press(client, 'Copy')
        for _ in range(300):
            if 'Not enough free space' in tab.dialog(client):
                break
            await asyncio.sleep(0.01)
        tab.press(client, 'Download anyway')
        await tab.done(task)
    asyncio.run(go())
    assert manager.jobs[0].need_bytes == 5 * GB and len(tab.ran) == 1


# ---------------------------------------------------------------- one job, from any page

def test_two_clicks_and_two_tabs_make_one_job(tab, tmp_path):
    failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'))

    async def go():
        one, two = tab.open(), tab.open('/t-1200-b')
        tasks = [tab.press(one), tab.press(one), tab.press(two)]
        await tab.question(one)
        said = len(tab.said)
        tab.press(one)
        tasks.append(tab.press(two))
        await asyncio.sleep(0.05)
        assert tab.said[said:] == ['Its Retry is already open in another tab.'] and not tab.dialog(two)
        tab.press(one, 'Upload')
        for t in tasks:
            await tab.done(t)
        await asyncio.sleep(0.7)
        await tab.done(tab.press(two))  # its card is still the old one
    asyncio.run(go())
    assert len(tab.ran) == len(manager.jobs) == 1


def test_a_tab_that_closes_during_the_question_does_not_block_the_next(tab, tmp_path):
    failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'))

    async def go():
        one = tab.open()
        task = tab.press(one)
        await tab.question(one)
        one.delete()
        await tab.done(task)
        assert not tab.ran and len(manager.jobs) == 1
        await asyncio.sleep(0.7)
        await answer(tab, tab.open('/t-1200-b'), 'Upload')
    asyncio.run(go())
    assert len(tab.ran) == 1


@pytest.mark.parametrize('kind, button', [('upload', 'Upload'), ('push', 'Push'), ('sync_up', 'Run sync'),
                                          ('copy_to', 'Copy')])
def test_the_tabs_that_show_the_repo_are_refreshed_and_no_others(tab, tmp_path, kind, button):
    refreshed: list = []
    files = local_files(tmp_path / 'f', a=b'1')
    args = {'upload': {'files': files}, 'copy_to': {'paths': ['a.bin'], 'dest_id': 'u/m'}}
    failed(tab, kind, **args.get(kind, {'local_dir': str(tmp_path / 'f')})).redo['kind'] = 'model'
    Repo.there, Repo.planned = {'a.bin': 1}, [op('upload', 'a')]

    async def go():
        for name, repo in (('/a', ('model', 'u/m')), ('/b', ('dataset', 'u/m')), ('/c', ('model', 'u/other'))):
            with Client(ui.page('/t-1200' + name)):
                common.shows_repo(*repo, lambda name=name: refreshed.append(name))
        closed = Client(ui.page('/t-1200/d'))
        with closed:
            common.shows_repo('model', 'u/m', lambda: refreshed.append('closed'))
        closed.delete()
        await answer(tab, tab.open(), button)
    asyncio.run(go())
    assert refreshed == ['/a']


@pytest.mark.parametrize('client_gone', [False, True])
def test_a_retried_job_can_be_cancelled_while_it_runs(tab, tmp_path, monkeypatch, client_gone):
    failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'))
    monkeypatch.setattr(transfers, 'execute', lambda spec, job, tmp: until_cancelled(job))

    def until_cancelled(job):
        wait(lambda: job.cancelling)
        if job.cancelling:
            raise jobs.JobCancelled

    async def go():
        client = tab.open()
        if client_gone:
            monkeypatch.setattr(browser, 'run_job', None)  # not used without the page
            real = retry.run_download
            monkeypatch.setattr(retry, 'run_download', lambda c, *a, **kw: real(NS(is_deleted=True), *a, **kw))
        task = tab.press(client)
        await tab.question(client)
        tab.press(client, 'Upload')
        await task
        (new,) = manager.jobs
        for _ in range(300):
            if new.status == 'running':
                break
            await asyncio.sleep(0.01)
        assert new.pinned and manager.cancel(new)
        await tab.done()
        assert new.status == 'cancelled'
    asyncio.run(go())


# ---------------------------------------------------------------- what the file browser saves for it

@pytest.mark.parametrize('action, expected', [
    (from_this_computer, 'upload'), (from_the_browser, 'browser'), (push, 'push'), (copy_to, 'copy_to'),
    (through_the_browser, 'zip')])
def test_every_start_says_how_to_do_it_again(download_page, monkeypatch, tmp_path, action, expected):  # noqa: F811
    page = download_page
    page.free = 200 * GB
    page.fs.existing = lambda paths: set()
    made = submitted(page, monkeypatch)

    async def go():
        await page.open_browser()
        await action(page, monkeypatch, tmp_path)
        await asyncio.sleep(0.3)
    asyncio.run(go())
    (_title, _fn, kw), = made
    if expected in ('browser', 'zip'):
        assert kw['no_retry'] == expected and not kw.get('redo')
        return
    again = kw['redo']
    assert unfinished.checked(again) == again and again['op'] == expected and not kw.get('no_retry')
    if expected == 'upload':
        st = (tmp_path / 'm.bin').stat()
        assert again['files'] == [[str(tmp_path / 'm.bin'), 'm.bin', 1, st.st_mtime_ns]] and again['card'] is None
        assert again['left_out'] == []
    elif expected == 'push':
        files, size, digest = hub.push_state(tmp_path / 'run')
        assert (again['count'], again['size'], again['digest']) == (len(files), size, digest)


def test_a_mirror_push_has_no_retry(download_page, monkeypatch, tmp_path):  # noqa: F811
    page = download_page
    made = submitted(page, monkeypatch)
    (tmp_path / 'run').mkdir()
    (tmp_path / 'run/m.bin').write_bytes(b'x')

    async def go():
        await page.open_browser()
        item = next(i for i in page.find(ui.menu_item)
                    if any('Push a whole folder' in getattr(c, 'text', '') for c in i.descendants()))
        opened = asyncio.ensure_future(page.press(item))
        await asyncio.sleep(0.1)
        page.find(ui.input, lambda e: e.props.get('label') == 'Local folder')[0].value = str(tmp_path / 'run')
        page.find(ui.checkbox, lambda e: 'Mirror' in e.text)[0].value = True
        await page.press(page.button('Push'))
        await asyncio.sleep(0.3)
        await page.press(page.button('Mirror'))
        await opened
    asyncio.run(go())
    (_title, _fn, kw), = made
    assert kw['no_retry'] == 'mirror' and kw['redo'] is None


@pytest.mark.parametrize('direction, delete, expected', [
    ('up', False, None), ('up', True, 'sync'), ('down', False, 'sync_down'), ('down', True, 'sync_down')])
def test_only_a_sync_up_that_deletes_nothing_has_a_retry(download_page, monkeypatch, tmp_path,  # noqa: F811
                                                         direction, delete, expected):
    page = download_page
    page.fs, page.free = Bucket(), 20 * GB
    planned = op('upload', 'a.bin', size=4)
    if direction == 'up':
        page.fs.sync = lambda *a, **kw: NS(operations=[planned], summary=lambda: {'uploads': 1})
    made = submitted(page, monkeypatch)
    (tmp_path / 'sync').mkdir()

    async def go():
        await page.open(browser.browse_page, 'bucket', 'u', 'b')
        text = 'Sync a folder...' if direction == 'up' else 'Sync bucket folder to this computer...'
        item = next(i for i in page.find(ui.menu_item) if text in [getattr(c, 'text', '') for c in i.descendants()])
        opened = asyncio.ensure_future(page.press(item))
        await asyncio.sleep(0.1)
        page.find(ui.input, lambda e: e.props.get('label') == 'Local folder')[0].value = str(tmp_path / 'sync')
        page.find(ui.input, lambda e: e.props.get('label') == 'Exclude patterns')[0].value = '*.tmp, logs/*'
        page.find(ui.checkbox, lambda e: 'mirror' in e.text)[0].value = delete
        await page.press(page.button('Preview changes'))
        await page.press(page.button('Run sync'))
        await opened
    asyncio.run(go())
    (_title, _fn, kw), = made
    if expected:
        assert kw['no_retry'] == expected and 'redo' not in kw
    else:
        assert unfinished.checked(kw['redo']) == kw['redo'] == unfinished.make(
            'sync_up', 'bucket', 'u/b', None, local_dir=str(tmp_path / 'sync'), remote='', include=[],
            exclude=['*.tmp', 'logs/*'], **state(planned))
