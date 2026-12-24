"""1.20.0: the Retry button: what it looks at again, what it asks, and when it refuses."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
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
from test_audit_1213_ui import callback_of, fresh_settings  # noqa: E402,F401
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

    def files_for_download(self, entries):
        return [f for e in entries for f in ([e] if not e.is_dir else [
            hub.Entry(p, False, size=s, uploaded=self.uploaded, raw=True) for p, s in self.there.items()
            if p.startswith(e.path + '/')])]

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
            with client:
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


def test_the_new_look_keeps_the_way_to_a_retry_open(monkeypatch):
    """Its Activity card is left out while nothing runs, and there is no other way to the list."""
    new_look()
    page = Hub(monkeypatch, repo_rows())
    states = [([], None), ([Job(1, 'x', status='done'), Job(2, 'x', status='cancelled')], None),
              ([Job(1, 'x', status='interrupted', redo=redo())], '1 job did not finish'),
              ([Job(1, 'x', status='cancelled', redo=redo()), Job(2, 'x', status='error')], '2 jobs did not finish'),
              ([Job(3, 'Runs', status='running'), Job(1, 'x', status='error')], 'Runs')]

    async def go():
        await page.open_hub()
        frame = _frame_of(page)
        for shown, title in states:
            monkeypatch.setattr(manager, 'jobs', shown)
            manager.bump()
            with page.client:
                frame.tick()
            assert frame._run_card.visible == (title is not None) == frame._rings[0][0].visible
            if title:
                assert frame._run_title.text == title and frame._run_bar.visible == (title == 'Runs')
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


def test_a_file_that_is_no_longer_on_the_hub_is_said(tab):
    failed(tab, paths=['a.bin', 'gone.bin'])
    Repo.there = {'a.bin': 5}

    async def go():
        await tab.done(tab.press(tab.open()))
    asyncio.run(go())
    assert tab.said == ['Not started. "gone.bin" is no longer on the Hub (1 of 2 file(s) missing).'] and not tab.ran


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
        assert not any(j.can_retry for j in manager.jobs)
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
        for part in ('1 file(s) are gone from this computer and are left out, e.g. "lora/gone.bin".',
                     '1 file(s) changed since the first try, e.g. "lora/edited.bin". They are uploaded as they are '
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
    Repo.there, Repo.planned = {'a.bin': 1}, [NS(action='upload', path='a', size=1, reason='new file')]

    async def go():
        for op, args in ops.items():
            manager.jobs.clear()
            old = failed(tab, op, **args)
            texts = await answer(tab, tab.open(), 'Cancel')
            assert texts[0].startswith('Retry this') and manager.jobs == [old]
    asyncio.run(go())
    assert not tab.ran


def test_a_first_try_that_never_began_opened_no_pull_request(tab, tmp_path):
    failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'), create_pr=True, started=None)

    async def go():
        assert retry.SECOND_PR not in await answer(tab, tab.open(), 'Upload')
    asyncio.run(go())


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
        assert '1 file(s) are gone from this computer and are left out, e.g. "lora/b.bin".' in texts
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
        assert changed == (['The folder has changed since the first try: it had 2 file(s), 3 B. It is pushed as it is '
                            'now.'] if edited else [])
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


def plans() -> list[Path]:
    return list(Path(tempfile.gettempdir()).glob('rulz-hf-plan-*'))


def test_a_sync_is_planned_again_and_shown(tab, tmp_path):
    failed(tab, 'sync_up', local_dir=str(tmp_path), remote='d')
    Repo.planned = [NS(action='upload', path='new.bin', size=1, reason='new file'),
                    NS(action='upload', path='old.bin', size=1, reason='size differs'),
                    NS(action='skip', path='same.bin', size=1, reason='identical')]
    tab.private = False

    async def go():
        client = tab.open()
        task = tab.press(client)
        texts = await tab.question(client)
        assert f'From: {tmp_path}\nTo: u/m / d' in texts and '2 uploads' in texts
        assert '1 file(s) are there already and are replaced. A bucket keeps no earlier version.' in texts
        assert 'This bucket is public: anyone can see these files.' in texts
        table = next(e for e in client.elements.values() if isinstance(e, ui.table))
        assert [r['path'] for r in table.rows] == ['new.bin', 'old.bin'] and len(plans()) == 1
        tab.press(client, 'Run sync')
        await tab.done(task)
    asyncio.run(go())
    assert Repo.synced == [(str(tmp_path), 'd', 'up', False, ['*.bin'], [])]
    assert [s['op'] for s in tab.ran] == ['sync_up'] and not plans()


def test_a_sync_that_would_delete_now_is_refused(tab, tmp_path):
    failed(tab, 'sync_up', local_dir=str(tmp_path))
    Repo.planned = [NS(action='delete', path='x', size=1, reason='')]

    async def go():
        client = tab.open()
        await tab.done(tab.press(client))
        assert tab.said == ['Not started. This sync would now delete files. Open Sync and preview it again.']
        Repo.planned = []
        await asyncio.sleep(0.7)
        await tab.done(tab.press(client))
    asyncio.run(go())
    assert tab.said[-1].startswith('Nothing left to sync') and not manager.jobs and not tab.ran and not plans()


def test_a_sync_whose_question_is_answered_with_no_leaves_no_plan(tab, tmp_path):
    failed(tab, 'sync_up', local_dir=str(tmp_path))
    Repo.planned = [NS(action='upload', path='x', size=1, reason='new file')]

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
        tasks.append(tab.press(two))
        assert not tab.dialog(two)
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


def test_the_tabs_that_show_the_repo_are_refreshed_and_no_others(tab, tmp_path):
    refreshed: list = []
    failed(tab, 'upload', files=local_files(tmp_path / 'f', a=b'1'))

    async def go():
        for name, repo in (('/a', ('model', 'u/m')), ('/b', ('dataset', 'u/m')), ('/c', ('model', 'u/other'))):
            with Client(ui.page('/t-1200' + name)):
                common.shows_repo(*repo, lambda name=name: refreshed.append(name))
        closed = Client(ui.page('/t-1200/d'))
        with closed:
            common.shows_repo('model', 'u/m', lambda: refreshed.append('closed'))
        closed.delete()
        await answer(tab, tab.open(), 'Upload')
    asyncio.run(go())
    assert refreshed == ['/a']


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
            exclude=['*.tmp', 'logs/*'])
