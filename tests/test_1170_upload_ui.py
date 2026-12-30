"""HF Manager 1.17.0, the pages of "Save from the instance": the picker and its ticks, the Save dialog and what it
waits for, the cards, Retry with its questions, and the upload token in Settings. No network, no ssh."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from nicegui import Client, background_tasks, ui

from rulz_hf_manager import config, hub, remote_agent, vast
from rulz_hf_manager.ui import browser, common, settings_page, vast_page
from test_audit_1213_ui import (Page, double_click, fresh_settings, fresh_warnings,  # noqa: F401 (fixtures)
                                press_in_slot, vast_harness)

A = vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='A 111')
B = vast.Conn(host='2.2.2.2', port=40002, route='direct', instance_id=222, label='B 222')
NORMAL, LIMITED = 'hf_normal0000000000000000abcd', 'hf_limited000000000000000wxyz'
FILES = [{'src': '/workspace/out/a.png', 'rel': 'out/a.png', 'size': 3, 'mtime': 1.0},
         {'src': '/workspace/b.txt', 'rel': 'b.txt', 'size': 4, 'mtime': 1.0}]
HIDDEN = {'src': '/workspace/out/.x', 'rel': 'out/.x', 'size': 1, 'mtime': 1.0}


def ls(path='/workspace', dirs=(), files=(), **kw) -> dict:
    return {'path': path, 'exists': True, 'dirs': [{'name': d, 'mtime': 1.0} for d in dirs],
            'files': [{'name': f, 'size': 5, 'mtime': 1.0} for f in files], 'more': False, 'unreadable': 0, **kw}


def run_now(awaitable, *, name='', context=None) -> None:
    """NiceGUI keeps async change handlers for the server's start, which a test client never has: run them."""
    async def run():
        with context or contextlib.nullcontext():
            await awaitable
    TASKS.append(asyncio.ensure_future(run()))


TASKS: list = []


class World:
    """A pretend Hub and instance behind the page harness of the older vast.ai tests."""

    def __init__(self, monkeypatch) -> None:
        self.page = vast_harness(monkeypatch)
        TASKS.clear()
        monkeypatch.setattr(background_tasks, 'create_or_defer', run_now)
        self.page.hook = self.answer
        self.monkeypatch = monkeypatch
        self.private = {'me/bucket': True, 'me/model': False, 'me/other': True}
        self.taken: dict[str, dict] = {}
        self.role, self.created, self.starts, self.retries = 'write', [], [], []
        self.listings = {'': ls(dirs=['out'], files=['b.txt']), '/workspace': ls(dirs=['out'], files=['b.txt']),
                         '/workspace/out': ls('/workspace/out', files=['a.png', '.x'])}
        self.left: dict = {}
        self.blocked: list = []
        self.start_error: list = []
        config.get().token = NORMAL
        monkeypatch.setattr(vast_page, '_last_save_folder', {})
        monkeypatch.setattr(hub, 'whoami', lambda force=False: hub.Identity('me', token_role=self.role))
        monkeypatch.setattr(hub, 'list_namespace', lambda ns, kinds=hub.KINDS: [
            hub.RepoRow('bucket', 'me/bucket', 'private'), hub.RepoRow('model', 'me/model', 'public'),
            hub.RepoRow('bucket', 'me/other', 'private')])
        monkeypatch.setattr(hub, 'repo_summary', self.summary)
        monkeypatch.setattr(hub, 'create_repo', self.create)
        monkeypatch.setattr(vast, 'existing_files', lambda kind, repo, dests: {
            d: h for d, h in self.taken.get(repo, {}).items() if d in dests})
        real = vast.start_upload

        def start(*args, **kw):
            self.starts.append((args, kw))
            time.sleep(0.05)  # as slow as a call: time for a second click
            if self.start_error:
                raise self.start_error.pop(0)
            return real(*args, **kw)
        monkeypatch.setattr(vast, 'start_upload', start)

    def summary(self, kind, repo) -> dict:
        found = self.private[repo]
        if isinstance(found, Exception):
            raise found
        return {'private': found}

    def create(self, kind, repo, private, sdk=None) -> str:
        self.created.append((kind, repo, private))
        self.private[repo] = private
        return ''

    def answer(self, cmd, conn, args):
        if cmd == 'ls':
            return self.listings[args['path']]
        if cmd == 'scan':
            files = FILES + ([HIDDEN] if args['hidden'] else [])
            return {'files': files, 'count': len(files), 'bytes': 7, 'at': 77.5, 'left_out': self.left,
                    'blocked': self.blocked}
        return None

    def sent(self, cmd: str) -> list:
        return [(conn, args) for c, conn, args in self.page.calls if c == cmd]

    # ---- finding things
    def one(self, kind, text: str):
        found = self.page.find(kind, lambda e: text in str(getattr(e, 'text', '') or '') or
                               text in str(e.props.get('label') or '') or text in str(e.props.get('placeholder') or ''))
        assert len(found) == 1, (text, len(found))
        return found[0]

    def shown(self, text: str) -> bool:
        def visible(e) -> bool:
            while e is not None:
                if not e.visible:
                    return False
                e = e.parent_slot.parent if e.parent_slot else None
            return True
        return any(text in e.text and visible(e) for e in self.page.find(ui.label))

    @property
    def save(self):
        return self.page.button('Save')

    async def wait(self, test, what='') -> None:
        for _ in range(200):
            if test():
                return
            await self.page.settle()
        raise AssertionError(f'never happened: {what} {self.page.texts()}')

    async def pick(self, **options) -> asyncio.Task:
        self.page.client = Client(ui.page(f'/t-1170-{time.monotonic_ns()}'))

        async def run():
            with self.page.client:
                return await vast_page.pick_vast_items(A)
        task = asyncio.ensure_future(run())
        await asyncio.sleep(0.02)
        await self.page.settle()
        return task

    async def dialog(self, target: str | None = 'bucket:me/bucket', attached=A, **kw) -> asyncio.Task:
        vast.save_attached(attached)
        self.page.client = Client(ui.page(f'/t-1170-{time.monotonic_ns()}'))

        async def run():
            with self.page.client:
                await vast_page.save_dialog(A, ['/workspace/out', '/workspace/b.txt'], **kw)
        task = asyncio.ensure_future(run())
        await asyncio.sleep(0.02)
        await self.page.settle()
        if target:
            await self.choose(target)
        return task

    async def send(self, element, event_type: str, args) -> None:
        await Page.send(self, element, event_type, args)
        await self.page.settle()

    handler = Page.handler

    @property
    def client(self):
        return self.page.client

    async def choose(self, key: str) -> None:
        with self.page.client:
            self.one(ui.select, 'Your models').value = key
        await asyncio.sleep(0.02)
        await self.wait(lambda: not self.shown('Checking...'), 'the lookups')

    async def set(self, element, value) -> None:
        with self.page.client:
            element.value = value
        await asyncio.sleep(0.05)
        await self.wait(lambda: not self.shown('Checking...') and not self.shown('not read yet'), 'the lookups')

    async def finish(self, task) -> None:
        for d in self.page.dialogs():
            d.submit(None)
        await asyncio.wait_for(task, 5)


@pytest.fixture
def world(monkeypatch):
    yield World(monkeypatch)
    assert [t.exception() for t in TASKS if t.done() and not t.cancelled() and t.exception()] == []


# ---------------------------------------------------------------- the picker

def test_ticks_stay_when_another_folder_is_opened(world):
    async def main():
        task = await world.pick()
        table = world.page.find(common.KeySelectTable)[0]

        async def tick(*names):
            rows = [r for r in table.rows if r['name'] in names]
            await world.send(table, 'selection', {'added': True, 'rows': rows, 'keys': [r['path'] for r in rows]})
        assert not world.page.button('Next').enabled
        await tick('b.txt')
        await world.send(table, 'enter', {'path': '/workspace/out', 'is_dir': True, 'name': 'out'})
        assert [r['name'] for r in table.rows] == ['a.png'] and table.selected == []
        assert world.shown('1 hidden item here is not shown.')
        await tick('a.png')
        assert world.shown('2 ticked')
        await world.send(table, 'enter', {'path': '/workspace', 'is_dir': True, 'name': ''})
        assert [r['name'] for r in table.selected] == ['b.txt']  # its tick is back
        await world.page.press(world.page.button('Next'))
        assert await task == (['/workspace/b.txt', '/workspace/out/a.png'], False)
    asyncio.run(main())


def test_hidden_files_are_shown_and_wanted_together(world):
    async def main():
        world.listings[''] = world.listings['/workspace/out']
        task = await world.pick()
        table = world.page.find(common.KeySelectTable)[0]
        with world.page.client:
            world.one(ui.checkbox, 'Hidden files too').value = True
        assert [r['name'] for r in table.rows] == ['a.png', '.x'] and not world.shown('hidden item')
        assert len(world.sent('ls')) == 1  # no second ssh login for it
        await world.send(table, 'enter', {'path': '/workspace/out/.x', 'is_dir': False, 'name': '.x'})
        await world.page.press(world.page.button('Next'))
        assert await task == (['/workspace/out/.x'], True)
    asyncio.run(main())


def test_the_picker_says_what_a_tick_on_all_does_not_cover():
    rows, notes = vast_page.listing_rows(ls(dirs=['d'], files=['ok', '.env', 'bad\ufffd'], more=True, unreadable=2),
                                         False)
    assert [r['name'] for r in rows] == ['d', 'ok'] and rows[1]['path'] == '/workspace/ok'
    assert 'too many items' in notes[0] and notes[1].startswith('1 hidden') and notes[2].startswith('3 items cannot')
    assert vast_page.listing_rows(ls(files=['ok']), False)[1] == []


def test_a_folder_inside_a_ticked_one_is_covered():
    picked = {'/w/out': {'is_dir': True}, '/w/f': {'is_dir': False}}
    assert vast_page.ticked_above('/w/out', picked) == vast_page.ticked_above('/w/out/a/b', picked) == '/w/out'
    assert vast_page.ticked_above('/w/output', picked) == vast_page.ticked_above('/w/f', picked) == ''
    assert vast_page.ticked_above('/', picked) == ''
    twice = [{'src': '/w/out/a', 'rel': 'a'}, {'src': '/w/out/a', 'rel': 'out/a'}, {'src': '/w/f', 'rel': 'f'}]
    assert [f['rel'] for f in vast_page.one_of_each(twice)] == ['out/a', 'f']


def test_the_row_under_the_mouse_can_be_read():
    """Quasar puts the row's hover colour in a layer over the cell. The app's colours are not see-through, so they go
    under the text, and that layer stays empty (looked at in a browser, in both looks and both themes)."""
    from rulz_hf_manager.ui import theme
    from rulz_hf_manager.ui.new import style
    css = Path(theme.__file__).read_text(encoding='utf-8') + Path(style.__file__).read_text(encoding='utf-8')
    layers = re.findall(r'(\.q-table[^{}]*tr[^{}]*:hover[^{}]*td[^{}]*:before)\s*\{([^}]*)\}', css)
    assert layers and all('background: transparent' in rule for _, rule in layers)
    assert 'tr:not(.q-tr--no-hover):hover > td:not(.q-td--no-hover) { background: var(--rz-hover); }' in css


# ---------------------------------------------------------------- the Save dialog

def test_a_double_click_starts_one_save_with_what_the_dialog_showed(world):
    world.left = {'hidden': {'count': 1, 'names': ['out/.x']}}
    world.blocked = [{'path': '/workspace/.ssh', 'why': 'It is never uploaded: ssh keys.'}]
    started = []

    async def main():
        task = await world.dialog(on_started=lambda: started.append(1))
        assert world.shown('Left out, NOT saved') and world.shown('/workspace/.ssh: It is never uploaded')
        assert world.shown('1 hidden file or folder: out/.x')
        assert world.shown('Your normal Hugging Face token goes to the instance')
        await world.set(world.one(ui.input, 'Folder there'), 'runs/1')
        assert world.save.enabled
        await double_click(world.save)
        await asyncio.wait_for(task, 5)
        (conn, args), = world.sent('start')
        job = args['job']
        assert conn == A and args['token'] == NORMAL and args['token_kind'] == 'normal'
        assert job['target'] == {'kind': 'bucket', 'repo': 'me/bucket'} and job['folder'] == 'runs/1'
        assert [i['dest'] for i in job['items']] == ['runs/1/out/a.png', 'runs/1/b.txt']
        assert job['paths'] == ['/workspace/out', '/workspace/b.txt'] and job['hidden'] is False
        assert job['listed_at'] == 77.5  # the instance looks for newer files with these at the end
        assert job['left_out'] == world.left and not job['replace'] and not job['public_ok']
        assert started == [1] and len(world.page.follows) == 1
        assert config.get().vast_upload_target == {'kind': 'bucket', 'repo': 'me/bucket', 'folder': 'runs/1'}
    asyncio.run(main())


def test_a_save_whose_tab_was_closed_meanwhile_is_followed(world, monkeypatch):
    """Else no card and no alert would ever say how it ended."""
    from rulz_hf_manager.ui import follows
    followed = []
    monkeypatch.setattr(follows, 'start', lambda *args: followed.append(args))

    async def main():
        task = await world.dialog()
        monkeypatch.setattr(vast, 'start_upload',
                            lambda *a, **kw: setattr(world.page.client, '_deleted', True) or {'id': 'u1'})
        await world.page.press(world.save)
        await asyncio.wait_for(task, 5)
        assert followed == [('u1', 'From vast.ai: out and 1 more', A, True)] and world.page.follows == []
    asyncio.run(main())


@pytest.mark.parametrize('private, text', [(False, 'This model is public'),
                                           (OSError('off'), 'Could not check whether')])
def test_a_target_not_known_to_be_private_needs_its_own_tick(world, private, text):
    world.private['me/model'] = private

    async def main():
        task = await world.dialog('model:me/model')
        tick = next(c for c in world.page.find(ui.checkbox) if 'public' in c.text)
        assert world.shown(text) and not world.save.enabled
        await world.page.press(world.save)  # a click that was on its way
        assert world.starts == []
        await world.set(tick, True)
        assert world.save.enabled
        await world.choose('bucket:me/bucket')
        await world.choose('model:me/model')
        assert tick.value is False and not world.save.enabled  # asked again for each choice
        await world.set(tick, True)
        await world.page.press(world.save)
        await asyncio.wait_for(task, 5)
        assert world.sent('start')[0][1]['job']['public_ok'] is True
    asyncio.run(main())


def test_replace_is_asked_for_each_place(world):
    world.taken = {'me/bucket': {'b.txt': 'xet:1'}, 'me/other': {'b.txt': 'xet:2'}}

    async def main():
        task = await world.dialog()
        replace = world.one(ui.checkbox, 'Replace the files')
        assert world.shown('1 of the 2 names exist there already') and world.shown('keeps no earlier version')
        await world.set(replace, True)
        await world.choose('bucket:me/other')
        assert replace.value is False
        await world.set(replace, True)
        world.taken['me/other']['b.txt'] = 'xet:3'  # changed since: the yes was for the version the dialog saw
        await world.page.press(world.save)
        await asyncio.wait_for(task, 5)
        job = world.sent('start')[0][1]['job']
        assert job['replace'] is True and [i['seen'] for i in job['items']] == ['', 'xet:2']
    asyncio.run(main())


def test_the_answer_for_an_earlier_target_is_dropped(world):
    gate = threading.Event()
    real = world.summary

    def summary(kind, repo):
        if repo == 'me/bucket':
            gate.wait(5)
        return real(kind, repo)
    world.monkeypatch.setattr(hub, 'repo_summary', summary)

    async def main():
        task = await world.dialog(None)
        select = world.one(ui.select, 'Your models')
        with world.page.client:
            select.value = 'bucket:me/bucket'  # private, answers late
        await asyncio.sleep(0.05)
        with world.page.client:
            select.value = 'model:me/model'
        await world.wait(lambda: world.shown('This model is public'))
        gate.set()
        await asyncio.sleep(0.1)
        assert world.shown('This model is public') and not world.save.enabled
        await world.finish(task)
    asyncio.run(main())


def test_it_became_public_between_the_look_and_save(world):
    for answer in (False, True):
        async def main():
            world.private['me/bucket'] = True
            task = await world.dialog()
            world.private['me/bucket'] = False
            world.page.answer = answer
            await world.page.press(world.save)
            assert 'me/bucket is public' in world.page.asked[-1][1]
            if answer:
                await asyncio.wait_for(task, 5)
                assert world.sent('start')[0][1]['job']['public_ok'] is True
            else:
                assert world.sent('start') == [] and world.save.enabled
                await world.finish(task)
        asyncio.run(main())


def test_a_read_only_token_is_refused_unless_there_is_an_upload_token(world, monkeypatch):
    world.role = 'read'
    asked = []

    async def main():
        task = await world.dialog()
        assert world.shown('can only read') and not world.save.enabled
        await world.page.press(world.save)
        assert world.starts == []
        await world.finish(task)
        config.get().vast_upload_token = LIMITED
        monkeypatch.setattr(vast, 'token_role', lambda t, force=False: asked.append(t) or ('up', 'fineGrained'))
        task = await world.dialog()
        assert world.shown('The upload token from Settings goes') and world.save.enabled and asked == [LIMITED]
        await world.page.press(world.save)
        await asyncio.wait_for(task, 5)
        assert world.sent('start')[0][1]['token'] == LIMITED
    asyncio.run(main())


def test_another_token_than_the_one_named_never_goes(world, monkeypatch):
    config.get().vast_upload_token = LIMITED
    monkeypatch.setattr(vast, 'token_role', lambda t, force=False: ('up', 'fineGrained'))

    async def main():
        task = await world.dialog()
        config.get().vast_upload_token = ''  # removed in the Settings of another tab
        await world.page.press(world.save)
        assert world.starts == [] and world.shown('Your normal Hugging Face token goes') and world.save.enabled
        await world.finish(task)
    asyncio.run(main())


@pytest.mark.parametrize('now, text', [(B, 'changed to'), (None, 'was detached')])
def test_a_tab_whose_instance_was_switched_is_refused(world, now, text):
    async def main():
        task = await world.dialog()
        vast.save_attached(now)
        await world.page.press(world.save)
        assert world.sent('start') == [] and text in world.page.errors[-1]
        assert not task.done() and world.save.enabled
        await world.finish(task)
        vast.save_attached(A)
        await world.page.open('/t-1170-switched')
        vast.save_attached(now)
        before, own = len(world.page.calls), world.page.dialogs()
        await world.page.press(world.page.button('Pick files to save...'))
        assert 'nothing was opened' in world.page.errors[-1] and len(world.page.calls) == before
        assert not world.shown('Pick what to save') and world.page.dialogs() == own  # only the page's own dialogs
    asyncio.run(main())


def test_hidden_files_are_read_again_and_take_the_ticks_back(world):
    world.private['me/model'] = False
    world.taken = {'me/model': {'b.txt': 'blob:1'}}

    async def main():
        task = await world.dialog('model:me/model')
        public = next(c for c in world.page.find(ui.checkbox) if 'public' in c.text)
        replace = world.one(ui.checkbox, 'Replace the files')
        await world.set(public, True)
        await world.set(replace, True)
        await world.set(world.one(ui.checkbox, 'Save hidden files too'), True)
        assert world.shown('3 files') and public.value is False and replace.value is False
        assert [a['hidden'] for _, a in world.sent('scan')] == [False, True]
        await world.set(public, True)
        await world.set(replace, True)
        await world.page.press(world.save)
        assert world.sent('start')[0][1]['job']['hidden'] is True
        await world.finish(task)
    asyncio.run(main())


def test_a_new_bucket_is_private_and_chosen(world, monkeypatch):
    async def prompt(*args, validation=None, **kw):
        assert validation('no-owner') and validation('me/new') is None
        return 'me/new'
    monkeypatch.setattr(vast_page, 'prompt', prompt)

    async def main():
        task = await world.dialog(None)
        assert not world.save.enabled and world.shown('Choose where to save.')
        await double_click(world.page.button('New private bucket...'))
        await world.wait(lambda: world.save.enabled)
        assert world.created == [('bucket', 'me/new', True)]
        assert world.one(ui.select, 'Your models').value == 'bucket:me/new'
        await world.finish(task)
    asyncio.run(main())


def test_a_failed_lookup_or_an_impossible_folder_keeps_save_off(world, monkeypatch):
    async def main():
        task = await world.dialog()
        await world.set(world.one(ui.input, 'Folder there'), 'a/../b')
        assert world.shown('is not a folder name') and not world.save.enabled
        await world.set(world.one(ui.input, 'Folder there'), 'a')
        assert world.save.enabled

        def fails(*a):
            raise vast.VastError('Could not look up which files')
        monkeypatch.setattr(vast, 'existing_files', fails)
        await world.set(world.one(ui.input, 'Folder there'), 'c')
        assert world.shown('Could not look up') and not world.save.enabled
        await world.finish(task)
    asyncio.run(main())


def test_a_start_that_failed_can_be_pressed_again_and_the_list_is_read(world):
    world.start_error = [vast.VastError('A did not answer within 120 s.')]
    started = []

    async def main():
        task = await world.dialog(on_started=lambda: started.append(1))
        await world.page.press(world.save)
        assert 'did not answer' in world.page.errors[-1] and world.save.enabled and world.page.follows == []
        await world.finish(task)
        assert started == [1]  # it may run all the same: the transfer list shows it
    asyncio.run(main())


def test_a_settings_file_that_cannot_be_written_does_not_hide_a_save_that_runs(world, monkeypatch):
    def full(*a):
        raise OSError('disk full')
    monkeypatch.setattr(vast, 'remember_upload_target', full)

    async def main():
        task = await world.dialog()
        await world.page.press(world.save)
        await asyncio.wait_for(task, 5)
        assert not world.page.errors and len(world.page.follows) == 1
    asyncio.run(main())


def test_the_last_target_is_offered_again(world):
    config.get().vast_upload_target = {'kind': 'bucket', 'repo': 'me/bucket', 'folder': 'runs'}

    async def main():
        task = await world.dialog(None)
        await world.wait(lambda: world.save.enabled)
        assert world.one(ui.select, 'Your models').value == 'bucket:me/bucket'
        await world.finish(task)
        config.get().vast_upload_target = {'kind': 'space', 'repo': 5}
        task = await world.dialog(None)
        assert world.shown('No place chosen yet.')
        await world.finish(task)
    asyncio.run(main())


def test_the_folder_of_the_last_save_stays_with_its_place(world, monkeypatch):
    config.get().vast_upload_target = {'kind': 'bucket', 'repo': 'me/bucket', 'folder': 'runs'}

    async def main():
        task = await world.dialog(None)
        folder = world.one(ui.input, 'Folder there')
        await world.wait(lambda: world.save.enabled)
        assert folder.value == 'runs'
        await world.choose('bucket:me/other')
        assert folder.value == '' and world.save.enabled
        await world.set(folder, 'mine')  # typed by the user: it is meant for wherever the files go
        await world.choose('model:me/model')
        assert folder.value == 'mine'
        paste = world.one(ui.input, 'or a link or id')
        with world.page.client:
            paste.value = 'https://huggingface.co/datasets/me/other/tree/main/deep/er'
        await world.page.press(world.page.button('Use'))
        await world.wait(lambda: folder.value == 'deep/er', 'the pasted folder')
        await world.choose('bucket:me/bucket')
        assert folder.value == ''
        await world.set(folder, 'deep/er')  # the same name as the pasted one, but typed for this place
        await world.page.press(world.page.button('Check again'))
        await world.wait(lambda: world.save.enabled)
        assert folder.value == 'deep/er'
        await world.finish(task)
    asyncio.run(main())


def test_check_again_after_a_change_in_settings(world, monkeypatch):
    """A token that could only read, and an instance that did not answer: both are put right without a new pick."""
    world.role = 'read'
    real, broken, forced = world.answer, [True], []
    monkeypatch.setattr(hub, 'whoami', lambda force=False: forced.append(force) or
                        hub.Identity('me', token_role=world.role))

    def answer(cmd, conn, args):
        if cmd == 'scan' and broken:
            raise vast.VastError('The instance did not answer.')
        return real(cmd, conn, args)
    world.page.hook = answer

    async def main():
        task = await world.dialog()
        assert world.shown('can only read') and world.shown('did not answer') and world.shown('Press Check again.')
        assert not world.save.enabled
        world.role = 'write'
        broken.clear()
        forced.clear()
        await double_click(world.page.button('Check again'))
        await world.wait(lambda: world.save.enabled)
        assert forced.count(True) == 1 and len(world.sent('scan')) == 2  # one more look, and one that asks the Hub anew
        assert world.shown('2 files') and world.shown('Your normal Hugging Face token goes')
        assert world.one(ui.select, 'Your models').value == 'bucket:me/bucket'
        assert world.page.button('Check again').enabled
        await world.page.press(world.save)
        await asyncio.wait_for(task, 5)
        assert len(world.sent('start')) == 1
    asyncio.run(main())


def test_only_a_bucket_gets_the_warning_about_two_saves_at_once(world):
    async def main():
        task = await world.dialog()
        assert world.shown('do not save the same names into it from two places at once')
        await world.choose('model:me/model')
        assert not world.shown('two places at once')
        await world.finish(task)
    asyncio.run(main())


@pytest.mark.parametrize('text, found', [
    ('https://huggingface.co/me/model/tree/main/a/b', ('model', 'me/model', 'a/b')),
    ('https://huggingface.co/datasets/me/d/blob/main/a/f.png', ('dataset', 'me/d', 'a')),
    ('hf://buckets/me/b/a/f.png', ('bucket', 'me/b', 'a')),
    ('buckets/me/b', ('bucket', 'me/b', '')),
    ('spaces/me/s', 'Space'), ('https://huggingface.co/me/model/tree/dev', 'main branch')])
def test_a_pasted_target(monkeypatch, text, found):
    monkeypatch.setattr(hub, 'bucket_path_is_folder', lambda bucket, path: False)
    if isinstance(found, tuple):
        assert vast_page.target_from_text(text) == found
    else:
        with pytest.raises(ValueError, match=found):
            vast_page.target_from_text(text)


def test_one_organization_that_fails_does_not_hide_the_rest(monkeypatch):
    monkeypatch.setattr(hub, 'whoami', lambda force=False: hub.Identity('me', orgs=['org']))

    def listing(ns, kinds):
        assert 'space' not in kinds
        if ns == 'org':
            raise OSError('no')
        return [hub.RepoRow('bucket', 'me/b')]
    monkeypatch.setattr(hub, 'list_namespace', listing)
    name, rows, problem = vast_page.own_targets()
    assert name == 'me' and [r.id for r in rows] == ['me/b'] and 'org' in problem


# ---------------------------------------------------------------- the cards

BASE = {'id': 'u1', 'title': 'out', 'direction': 'up', 'mode': 'upload', 'dest': 'hf://buckets/me/bucket',
        'target': {'kind': 'bucket', 'repo': 'me/bucket'}, 'token_sent': True, 'token_kind': 'normal',
        'files_total': 5, 'files_done': 5, 'bytes_total': 100, 'bytes_done': 100, 'spawned': 1.0, 'left_out': {},
        'newer': {'count': 0, 'names': []}}
LEFT = {'linked': {'count': 1, 'names': ['out/models/']}}


def card(st: dict) -> tuple[list[str], list[str], list]:
    follows: list = []
    with Client(ui.page(f'/t-1170-card-{time.monotonic_ns()}')):
        cards = vast_page.TransferCards(ui.column(), lambda *a: follows.append(a), lambda s: None,
                                        lambda s, **k: None, lambda s: None)
        cards.show([st])
        inside = list(cards.box.descendants())
        for b in inside:
            if isinstance(b, ui.button) and b.text == 'Follow':
                next(iter(b._event_listeners.values())).handler(None)
    return ([e.text for e in inside if isinstance(e, ui.label)],
            [b.text for b in inside if isinstance(b, ui.button) and b.text], follows)


def test_only_a_proven_save_is_called_saved():
    texts, buttons, _ = card({**BASE, 'state': 'done', 'verified': 5, 'verified_at': time.time(), 'left_out': LEFT})
    assert 'Saved' in texts and any(t.startswith('All 5 files (100 B) are on the Hub and match') for t in texts)
    assert 'NOT saved: 1 link to a folder: out/models/' in texts and buttons == []
    assert not any('safe' in t.lower() for t in texts)
    for broken in ({'verified': 4, 'verified_at': 1.0}, {'verified': 5, 'verified_at': None}, {}):
        texts, buttons, _ = card({**BASE, 'state': 'done', **broken})
        assert 'Not checked' in texts and buttons == ['Retry'] and not any('All 5' in t for t in texts)
        assert 'Saved' not in texts and not any('saved' in t for t in texts), texts


def test_a_save_with_something_left_out_has_no_green_tick():
    def look(**more):
        with Client(ui.page(f'/t-1170-icon-{time.monotonic_ns()}')):
            cards = vast_page.TransferCards(ui.column(), *[lambda *a, **k: None] * 4)
            cards.show([{**BASE, 'state': 'done', 'verified': 5, 'verified_at': time.time(), **more}])
            return next(e.props['name'] for e in cards.box.descendants() if isinstance(e, ui.icon))
    assert look(left_out=LEFT) == look(newer={'count': 1, 'names': ['x']}) == 'warning'
    assert look() == vast_page.STATE_LOOK['done'][0]


def test_a_failed_save_names_its_files_and_offers_the_plain_retry():
    failed = [{'file': f'f{i}', 'error': 'It changed'} for i in range(5)]
    texts, buttons, _ = card({**BASE, 'state': 'error', 'error': '5 of 5 file(s) are not saved.', 'failed': failed,
                              'files_done': 0, 'token_sent': False})
    assert 'f0: It changed' in texts and '... and 2 more files not saved' in texts
    assert buttons == ['Retry']  # no Retry with token: that one is for downloads


def test_a_running_save_says_what_it_does_and_is_followed_as_a_save(monkeypatch):
    st = {**BASE, 'state': 'running', 'message': 'Checking the copies on the Hub'}
    texts, buttons, follows = card(st)
    assert 'Checking the copies on the Hub' in texts and buttons == ['Follow', 'Cancel']
    assert follows == [('u1', 'From vast.ai: out')]
    live = {**st, 'message': 'Checking all files once more'}
    monkeypatch.setattr(vast, '_watched', {vast._watch_key(A, 'u1'): live})
    assert vast_page.with_live([st], A)[0]['message'] == live['message']
    assert vast_page.transfer_shape(st) == vast_page.transfer_shape(live)
    assert vast_page.transfer_shape(st) != vast_page.transfer_shape({**st, 'token_kind': 'limited'})


def test_a_followed_save_reports_the_proof_and_what_was_left_out(monkeypatch):
    done = {**BASE, 'state': 'done', 'verified': 5, 'verified_at': time.time(), 'left_out': LEFT}
    monkeypatch.setattr(vast, 'follow', lambda job_id, job, conn: done)
    shown, jobs, warnings = [], [], []

    def run_job(title, fn, success=None, after=None, **kw):
        job = SimpleNamespace(result=None, active=False, status='done', set=lambda **k: shown.append(k.get('message')))
        job.result = fn(job)
        warnings.append(job.warning)
        jobs.append(success(job))
        if after:
            after(job)
        return job
    monkeypatch.setattr(vast_page, 'run_job', run_job)
    toasts = []
    monkeypatch.setattr(ui, 'notify', lambda text, **kw: toasts.append((text, kw.get('type'))))
    vast_page.follow_job('u1', 'From vast.ai: out', A)
    assert jobs[0].startswith('Saved: All 5 files') and 'NOT saved' not in jobs[0]
    assert shown[-1].startswith('NOT saved: ') and toasts == [(shown[-1], 'warning')] and warnings == [shown[-1]]
    toasts.clear()
    done.update(newer={'count': 1, 'names': ['out/ckpt-2']}, listed_at=77.5)
    vast_page.follow_job('u1', 'From vast.ai: out', A)  # both: neither hides the other
    assert [t.split(':')[0] for t, _ in toasts] == ['NOT saved', 'NOT saved'] and 'out/ckpt-2' in toasts[0][0]
    assert shown[-1] == warnings[-1] == ' '.join(t for t, _ in toasts)
    done.update(newer={'count': 0, 'names': []}, left_out={})
    vast_page.follow_job('u1', 'From vast.ai: out', A)
    assert warnings[-1] == '' and shown[-1].startswith('All 5 files listed at ') and len(toasts) == 2


def test_newer_files_are_on_the_card_of_a_finished_save():
    st = {**BASE, 'state': 'done', 'verified': 5, 'verified_at': 99.5, 'listed_at': 77.5, 'left_out': LEFT}
    texts, _, _ = card({**st, 'newer': {'count': 2, 'names': ['out/n1', 'out/n2']}})
    (note,) = [t for t in texts if 'NOT saved' in t]
    assert note.startswith('NOT saved: 2 newer files, made or finished after the list was made (')
    assert 'out/n1, out/n2. Start a new save for them.\nNOT saved: 1 link to a folder' in note
    assert any('Files made after the list, or changed after the check, are not included.' in t for t in texts)
    texts, _, _ = card({**st, 'left_out': {}, 'newer': {'error': 'x'}})
    assert any(t.startswith('New files could not be checked: any file made after') for t in texts)
    whole = {**st, 'left_out': {}}
    assert not any('NOT saved' in t for t in card(whole)[0])
    assert vast_page.transfer_shape(whole) != vast_page.transfer_shape({**whole, 'newer': {'count': 1, 'names': ['a']}})


@pytest.mark.parametrize('total, done, listed, more', [(64, 0, 50, 61), (64, 61, 3, 0), (64, 60, 4, 1), (64, 2, 3, 59),
                                                      (64, 0, 0, 0)])
def test_the_files_not_saved_are_counted_and_not_the_list_that_is_cut(total, done, listed, more):
    failed = [{'file': f'f{i}', 'error': 'x'} for i in range(listed)]
    texts, _, _ = card({**BASE, 'state': 'error', 'files_total': total, 'files_done': done, 'failed': failed})
    lines = [t for t in texts if t.startswith('... and')]
    assert lines == ([f'... and {more} more file{"s" if more > 1 else ""} not saved'] if more else [])


def test_a_running_save_counts_only_what_failed_so_far():
    failed = [{'file': f'f{i}', 'error': 'x'} for i in range(50)]
    st = {**BASE, 'state': 'running', 'files_total': 900, 'files_done': 10, 'failed': failed, 'failed_count': 80}
    assert '... and 77 more files not saved' in card(st)[0]
    assert not any('... and' in t for t in card({**st, 'failed': failed[:3], 'failed_count': 3})[0])


def test_a_download_card_is_drawn_anew_only_for_what_it_shows():
    failed = [{'file': f'f{i}', 'error': 'x'} for i in range(9)]
    down = {'id': 'd1', 'state': 'running', 'files_total': 20, 'files_done': 3, 'bytes_total': 9, 'title': 't'}
    assert vast_page.transfer_shape({**down, 'failed': failed[:4]}) == vast_page.transfer_shape({**down,
                                                                                                'failed': failed})
    up = {**BASE, 'state': 'running'}
    assert vast_page.transfer_shape({**up, 'failed': failed[:4]}) != vast_page.transfer_shape({**up, 'failed': failed})


# ---------------------------------------------------------------- Retry

def test_retry_of_a_save_asks_again_and_starts_once(world):
    st = {**BASE, 'state': 'error', 'error': 'x', 'token_kind': 'limited', 'public_ok': True}
    world.page.jobs = [st]
    world.private['me/bucket'] = False

    async def main():
        vast.save_attached(A)
        await world.page.open('/t-1170-retry')
        world.page.answer = False
        await world.page.press(world.page.button('Retry'))
        assert world.sent('retry') == [] and world.page.follows == []
        assert 'me/bucket is public' in world.page.asked[0][1] and 'normal Hugging Face token' in world.page.asked[0][1]
        await asyncio.sleep(0.7)  # the guard against the second click of a double click
        world.page.answer = True
        await double_click(world.page.button('Retry'))
        (conn, args), = world.sent('retry')
        assert conn == A and args['public_ok'] is True and args['token_kind'] == 'normal' and args['token'] == NORMAL
        assert world.page.follows == ['u1'] and len(world.page.asked) == 2
    asyncio.run(main())


@pytest.mark.parametrize('word, ask, sent', [('Retry', 'Retry anyway', 'retry'),
                                             ('Cancel', 'Cancel transfer', 'cancel')])
def test_the_question_of_a_card_outlives_the_card(world, word, ask, sent):
    """The cards are drawn anew when any transfer changes: the question stays, and the answer still counts."""
    world.monkeypatch.setattr(vast_page, 'confirm', common.confirm)  # the real one
    world.private['me/bucket'] = False
    st = {**BASE, 'state': 'error' if word == 'Retry' else 'running'}
    world.page.jobs = [st]

    async def main():
        vast.save_attached(A)
        await world.page.open(f'/t-1170-outlive-{word}')
        card_button = next(b for b in world.page.find(ui.button) if b.text == word)
        asked = asyncio.ensure_future(press_in_slot(card_button))  # in the card's slot, as a click is
        await world.wait(lambda: world.page.button(ask), 'the question')
        world.page.jobs = [{**BASE, 'id': 'u2', 'state': 'done'}, {**st, 'files_total': 6}]
        await world.page.press(next(b for b in world.page.find(ui.button) if b.props.get('icon') == 'refresh'
                                    and b.parent_slot.parent in world.page.find(ui.row)
                                    and any(getattr(e, 'text', '') == 'Transfers on the instance'
                                            for e in b.parent_slot.parent.descendants())))
        gc.collect()
        assert card_button.is_deleted and world.page.button(ask) and not asked.done()
        await world.page.press(world.page.button(ask))
        await asyncio.wait_for(asked, 5)
        assert [a['id'] for _, a in world.sent(sent)] == ['u1']
        assert world.page.follows == (['u1'] if word == 'Retry' else []) and world.page.errors == []
    asyncio.run(main())


def test_retry_with_a_read_only_token_does_not_start(world):
    world.role = 'read'

    async def main():
        vast.save_attached(A)
        with pytest.raises(vast.VastError, match='can only read'):
            await vast_page.retry_save({**BASE, 'state': 'error'}, A)
        assert world.sent('retry') == []
    asyncio.run(main())


def test_cancel_says_what_stays(world, monkeypatch):
    world.page.jobs = [{**BASE, 'state': 'running'}]
    warnings = []

    async def confirm(title, message='', **kw):
        warnings.append(kw.get('warning'))
        return True
    monkeypatch.setattr(vast_page, 'confirm', confirm)

    async def main():
        vast.save_attached(A)
        await world.page.open('/t-1170-cancel')
        await world.page.press(world.page.button('Cancel'))
        assert warnings == ['Files already saved stay on the Hub; Retry sends the rest.']
        assert [a['id'] for _, a in world.sent('cancel')] == ['u1']
    asyncio.run(main())


# ---------------------------------------------------------------- the token

def test_what_speaks_against_the_token(monkeypatch):
    answers: dict = {}

    class Api:
        def __init__(self, token, **kw):
            self.token = token

        def whoami(self):
            found = answers[self.token]
            if isinstance(found, Exception):
                raise found
            return {'auth': {'accessToken': {'displayName': 'up', 'role': found}}}
    monkeypatch.setattr(hub, 'HfApi', Api)
    monkeypatch.setattr(vast, '_token_roles', {})
    monkeypatch.setattr(hub, 'whoami', lambda force=False: hub.Identity('me', token_role='read'))
    monkeypatch.setattr(vast, 'hf_token', lambda: config.get().token)
    assert vast.upload_token_problem() == ('', vast.upload_token_note())
    config.get().token = NORMAL
    assert vast.upload_token_problem()[0] == 'normal' and 'can only read' in vast.upload_token_problem()[1]
    config.get().vast_upload_token = LIMITED
    answers[LIMITED] = 'fineGrained'
    assert vast.upload_token_problem() == ('limited', '')
    answers[LIMITED] = 'read'
    assert vast.upload_token_problem() == ('limited', '')  # the answer is kept for a while
    vast._token_roles.clear()
    assert 'can only read' in vast.upload_token_problem()[1]
    vast._token_roles.clear()
    answers[LIMITED] = OSError('offline')
    assert vast.upload_token_problem() == ('limited', '')
    refused = OSError('401')
    refused.response = SimpleNamespace(status_code=401)
    answers[LIMITED] = refused
    assert 'does not accept the upload token' in vast.upload_token_problem()[1]


@pytest.mark.parametrize('look', ['old', 'new'])
def test_the_upload_token_in_settings_is_masked_and_can_be_removed(monkeypatch, look):
    page = Page(monkeypatch, f'/t-1170-settings-{look}')
    s = config.get()
    s.ui, s.token, s.vast_upload_token = look, NORMAL, LIMITED
    monkeypatch.setattr(vast, 'token_role', lambda t, force=False: ('up', 'write'))
    errors = []
    monkeypatch.setattr(settings_page, 'notify_error', lambda e, prefix='': errors.append(str(e)))

    def box():
        return page.find(ui.input, lambda e: e.props.get('label') == 'Upload token')[0]

    async def main():
        await page.open(settings_page.settings_page)
        assert 'hf_...wxyz' in box().props['placeholder'] and box().value == ''
        assert not any(LIMITED in str(e._to_dict()) for e in page.client.elements.values())
        save = page.find(ui.button, lambda e: e.text == 'Save & test')[1]
        box().value = NORMAL
        await page.press(save)
        assert s.vast_upload_token == LIMITED and 'your normal token' in errors[0]
        box().value = ' hf_new00000000000000000000mnop '
        await page.press(save)
        assert s.vast_upload_token == 'hf_new00000000000000000000mnop' and box().value == ''
        assert 'hf_new00000000000000000000mnop' in config.settings_path().read_text(encoding='utf-8')
        assert any('can write to everything' in e.text for e in page.find(ui.label))
        remove = page.button('Remove upload token')
        assert remove.visible
        await page.press(remove)
        assert s.vast_upload_token == '' and s.token == NORMAL and not remove.visible
        assert LIMITED not in config.settings_path().read_text(encoding='utf-8')
    asyncio.run(main())


# ---------------------------------------------------------------- the page

@pytest.mark.parametrize('look', ['old', 'new'])
def test_the_page_has_the_way_in_and_one_picker_opens(world, look):
    config.get().ui = look

    async def main():
        vast.save_attached(A)
        await world.page.open(f'/t-1170-page-{look}')
        clicks = [asyncio.ensure_future(double_click(world.page.button(text)))
                  for text in ('Pick files to save...', 'Save files')]
        await asyncio.sleep(0.05)
        await world.page.settle()
        pickers = [d for d in world.page.dialogs() if any(e.text == 'Pick what to save' for e in d.descendants()
                                                          if isinstance(e, ui.label))]
        assert len(pickers) == 1
        await world.page.press(world.page.button('Test'))  # draws the attached card anew: the picker stays
        assert not pickers[0].is_deleted
        pickers[0].submit(None)
        await asyncio.wait_for(asyncio.gather(*clicks), 5)
    asyncio.run(main())


def test_the_public_warning_names_the_place():
    assert browser.public_warning is common.public_warning and browser.repo_privacy is common.repo_privacy
    assert common.public_warning(False, 'bucket') == 'This bucket is public: anyone can see these files.'
    assert common.public_warning(None, 'model').startswith('Could not check whether this model is public.')
    assert common.public_warning(True, 'model') is None


def test_the_picker_uses_what_the_helper_lists(tmp_path):
    (tmp_path / 'out').mkdir()
    (tmp_path / '.env').write_text('x')
    (tmp_path / 'a.txt').write_text('hello')
    rows, notes = vast_page.listing_rows(remote_agent.cmd_ls({'path': str(tmp_path), 'hidden': True}), False)
    assert [(r['name'], r['is_dir'], r.get('size')) for r in rows] == [('out', True, None), ('a.txt', False, 5)]
    assert notes == ['1 hidden item here is not shown.']
