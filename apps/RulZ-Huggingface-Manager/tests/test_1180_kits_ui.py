"""HF Manager 1.18.0, the screens of setup kits: the card on the vast.ai page, "Save as kit" in the Send dialog, and a
Send filled in from a kit. No network, no ssh."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx2
import pytest
from huggingface_hub import HfApi, errors
from nicegui import Client, ui

from fake_hub import FakeHub
from rulz_hf_manager import config, hub, kits, vast
from rulz_hf_manager.ui import vast_page
from test_audit_1213_ui import (callback_of, fresh_settings, fresh_warnings,  # noqa: F401 (fixtures)
                                no_ui_warnings, press_in_slot, vast_harness)

A = vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='A 111')
HOME = '/workspace/.hf_home'
SHA = '0123456789abcdef0123456789abcdef01234567'
FILES = {'u/a': [('unet/x.safetensors', 10), ('readme.md', 1)], 'u/b': [('vae/y.safetensors', 20)]}
REAL_LIST = vast.list_source_files


def hub_error(kind=errors.RepositoryNotFoundError, status=404):
    """An error as huggingface_hub raises it for an HTTP answer."""
    response = httpx2.Response(status, request=httpx2.Request('GET', 'https://huggingface.co/api'))
    return kind('boom', response=response)


class World:
    """The vast.ai page harness of the older tests, with a Hub of two repos and an instance that knows its folders."""

    def __init__(self, monkeypatch) -> None:
        self.page = vast_harness(monkeypatch)
        self.page.hook = self.answer
        self.files: dict = dict(FILES)  # repo -> [(path, size)], or the error its listing raises
        self.private: set = set()
        self.token_asked: list = []
        self.sent: list = []
        self.planned: list = []  # (kind, repo, revision) of each file of each send
        self.listed: list = []  # the repo of each listing asked for
        self.folders = {'/workspace/models', '/workspace/ComfyUI/models', HOME, '/workspace/own-cache'}
        self.notes: list = []
        self.names: list = []  # what the name prompts answer, one each
        self.prompts: list = []
        monkeypatch.setattr(vast, 'list_source_files', self.listing)
        monkeypatch.setattr(vast, 'hf_token', lambda: 'hf_x')
        monkeypatch.setattr(vast, 'token_check', self.check_token)
        monkeypatch.setattr(vast, 'start_transfer', self.start)
        monkeypatch.setattr(ui, 'notify', lambda message, **kw: self.notes.append(str(message)))
        monkeypatch.setattr(vast_page, 'notify_ok', self.notes.append)
        monkeypatch.setattr(vast_page, 'prompt', self.prompt)
        monkeypatch.setattr(vast_page, 'BASKET', [])
        vast.save_attached(A)

    def answer(self, cmd, conn, args):
        if cmd == 'info':
            return {'gpus': ['RTX'], 'workspace': {'free': 10**12, 'total': 2 * 10**12}, 'hf_home': [HOME]}
        if cmd == 'df':
            return {'free': 10**12, 'exists': args['path'] in self.folders}
        return None

    def listing(self, source):
        self.listed.append(source.repo_id)
        found = self.files[source.repo_id]
        if isinstance(found, Exception):
            raise found
        under = [(p, s) for p, s in found
                 if source.whole or any(p == q or p.startswith(q + '/') for q in source.paths)]
        return [(p, s, p, {}) for p, s in under]

    def check_token(self, sources):
        repos = [s.repo_id for s in sources]
        self.token_asked.append(repos)
        return bool(self.private & set(repos)), None

    def start(self, plan, path, mode, title, conn, send_token):
        self.sent.append(dict(path=path, mode=mode, title=title, token=send_token,
                              files=sorted((i.repo, i.path, i.dest) for i in plan.items)))
        self.planned.append(sorted({(i.kind, i.repo, i.rev or '') for i in plan.items}))
        return {'id': 'j1'}

    async def prompt(self, title, label='', value='', *, validation=None, **kw):
        self.prompts.append((title, value, validation))
        return self.names.pop(0)

    # ---- the page and its dialog
    async def open(self) -> None:
        await self.page.open('/t-kits')

    def texts(self, root=None) -> list[str]:
        items = (root or self.page.client.layout).descendants()
        return [e.text for e in items if isinstance(e, ui.label) and shown(e)]

    def says(self, text: str, root=None) -> bool:
        return any(text in t for t in self.texts(root))

    def buttons(self, key: str, root=None) -> list:
        """Buttons by their text, or by their icon for those without one."""
        return [e for e in (root or self.page.client.layout).descendants() if isinstance(e, ui.button) and shown(e)
                and (e.text == key or not e.text and e.props.get('icon') == key)]

    def send_dialogs(self) -> list:
        return [d for d in self.page.find(ui.dialog) if any(
            isinstance(e, ui.label) and e.text in ('Send to vast.ai', 'No vast.ai instance attached')
            for e in d.descendants())]

    @property
    def dialog(self):
        found = self.send_dialogs()
        assert len(found) == 1, len(found)
        return found[0]

    def button(self, text: str):
        found = self.buttons(text, self.dialog)
        assert len(found) == 1, (text, len(found))
        return found[0]

    def field(self, kind, key: str = ''):
        """The dialog's folder box (no key), or its input labelled ``key``; else its only element of ``kind``."""
        found = [e for e in self.dialog.descendants() if isinstance(e, kind)
                 and (kind is not ui.input or e.props.get('label') == (key or None))
                 and (kind is not ui.expansion or e.text == (key or 'Only some files'))]
        assert len(found) == 1, (kind, key, len(found))
        return found[0]

    async def send_kit(self, nth: int = 0) -> asyncio.Task:
        task = asyncio.ensure_future(press_in_slot(self.buttons('Send')[nth]))
        await self.settle()
        return task

    async def send_plain(self, *sources) -> asyncio.Task:
        async def run():
            with self.page.client:
                await vast_page.send_dialog(list(sources))
        self.page.client = Client(ui.page('/t-kits-plain'))
        task = asyncio.ensure_future(run())
        await self.settle()
        return task

    async def settle(self) -> None:
        await asyncio.sleep(0.03)
        await self.page.settle()

    async def set(self, element, value) -> None:
        with self.page.client:
            element.value = value
        await self.settle()

    async def press(self, element) -> None:
        await press_in_slot(element)
        await self.settle()

    async def close(self, task) -> None:
        self.dialog.submit(None)
        await asyncio.wait_for(task, 5)


def shown(element) -> bool:
    while element is not None:
        if not element.visible:
            return False
        element = element.parent_slot.parent if element.parent_slot else None
    return True


@pytest.fixture
def world(monkeypatch, no_ui_warnings):  # noqa: F811
    return World(monkeypatch)


def saved(name='Comfy', **kw) -> kits.Kit:
    kw.setdefault('sources', [vast.Source('model', 'u/a'), vast.Source('model', 'u/b')])
    return kits.save(kits.Kit(name, **kw))


# ---------------------------------------------------------------- a Send from a kit

def test_a_kit_fills_the_send_dialog_and_sends_nothing_by_itself(world):
    saved(layout='flat', include='*.safetensors', exclude='vae/*', dest='/workspace/ComfyUI/models')
    config.get().vast_layout = 'repo'
    config.get().vast_recent_dests = ['/workspace/elsewhere']

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.field(ui.input).value == '/workspace/ComfyUI/models'
        assert world.field(ui.radio).value == 'flat'
        assert world.field(ui.input, 'Only files matching').value == '*.safetensors'
        assert world.field(ui.input, 'Skip files matching').value == 'vae/*'
        assert world.field(ui.expansion).value is True  # the filters are in sight
        assert world.says('Setup kit: Comfy') and world.says('1 file(s)')
        assert world.button('Send').enabled and not world.sent
        assert config.get().vast_layout == 'repo'  # opening a kit is not choosing a layout
        await world.press(world.button('Send'))
        await task
        assert world.sent == [dict(path='/workspace/ComfyUI/models', mode='flat', title='2 items', token=False,
                                   files=[('u/a', 'unet/x.safetensors', 'x.safetensors')])]
        assert config.get().vast_layout == 'repo' and vast_page.BASKET == []
    asyncio.run(main())


def test_a_send_without_a_kit_is_as_before(world):
    config.get().vast_layout = 'flat'
    config.get().vast_recent_dests = ['/workspace/new-folder']
    saved(dest='/workspace/ComfyUI/models', include='nothing')

    async def main():
        task = await world.send_plain(vast.Source('model', 'u/a'))
        assert world.field(ui.input).value == '/workspace/new-folder' and world.field(ui.radio).value == 'flat'
        assert world.field(ui.input, 'Only files matching').value == ''
        assert world.field(ui.expansion).value is False
        assert not world.says('Setup kit') and world.says('(the folder is created)') and not world.says('not on this')
        assert world.button('Send').enabled and world.button('Add to transfer list')
        await world.press(world.button('Send'))
        await task
        assert world.sent == [dict(path='/workspace/new-folder', mode='flat', title='u/a (whole model)', token=False,
                                   files=[('u/a', 'readme.md', 'readme.md'),
                                          ('u/a', 'unet/x.safetensors', 'x.safetensors')])]
        assert config.get().vast_recent_dests[0] == '/workspace/new-folder' and config.get().vast_layout == 'flat'
        # A repo that cannot be listed: named, Send stays off, and there is nothing to go on with.
        world.files['u/b'] = vast.VastError('Not found in u/b: z')
        task = await world.send_plain(vast.Source('model', 'u/a'), vast.Source('model', 'u/b'))
        assert world.says('u/b: Not found in u/b: z') and not world.button('Send').enabled
        assert not world.buttons('Go on with the rest', world.dialog)
        await world.close(task)
    asyncio.run(main())


def test_without_an_instance_a_kit_says_to_attach_one(world):
    saved(layout='flat', dest='/workspace/models')
    vast.save_attached(None)

    async def main():
        await world.open()
        await asyncio.wait_for(await world.send_kit(), 5)
        assert world.notes == ['Attach an instance first, then send the kit.']
        assert not world.send_dialogs() and vast_page.BASKET == []  # the list would lose folder and filters
    asyncio.run(main())


def test_a_folder_that_is_not_on_the_instance_is_said(world):
    saved(dest='/workspace/not-here')
    config.get().vast_recent_dests = ['/workspace/models']

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.says('this folder is not on this instance yet: it will be made')
        # The same dialog, a folder that is there.
        chip = next(c for c in world.dialog.descendants() if isinstance(c, ui.chip) and c.text == '/workspace/models')
        await world.press(chip)
        assert world.says('free there') and not world.says('it will be made')
        await world.close(task)
    asyncio.run(main())


@pytest.mark.parametrize('dest,last,goes_to', [
    ('', '', HOME), ('', '/workspace/last-cache', HOME), ('/workspace/own-cache', '/workspace/last-cache',
                                                         '/workspace/own-cache')])
def test_a_cache_kit_takes_this_instances_hf_home_unless_it_has_its_own(world, dest, last, goes_to):
    saved(layout='cache', dest=dest, sources=[vast.Source('model', 'u/a')])
    config.get().vast_recent_dests = ['/workspace/models']  # not where a cache belongs
    config.get().vast_cache_dest = last

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.field(ui.input).value == goes_to and world.field(ui.radio).value == 'cache'
        await world.press(world.button('Send'))
        await task
        assert world.sent[0]['path'] == goes_to and world.sent[0]['mode'] == 'cache'
    asyncio.run(main())


# ---------------------------------------------------------------- what is not there any more

def test_what_is_gone_is_named_and_the_user_decides(world):
    saved(sources=[vast.Source('model', 'u/gone'), vast.Source('model', 'u/a'), vast.Source('model', 'u/b')],
          layout='flat', dest='/workspace/models')
    world.files['u/gone'] = hub_error()
    world.private = {'u/gone'}  # it may not decide about the token once it is left out

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.says('u/gone (whole model): Repository not found') and world.says('Not all of this kit')
        assert not world.button('Send').enabled
        # Nothing that redraws the warning may switch Send on behind the user's back.
        await world.set(world.field(ui.input, 'Skip files matching'), 'zzz')
        await world.set(world.field(ui.input), '/workspace/ComfyUI/models')
        assert not world.button('Send').enabled and not world.sent
        await world.press(world.button('Go on with the rest'))
        assert world.says('Left out of this send:') and world.says('u/gone (whole model)')
        assert not world.buttons('Go on with the rest', world.dialog)
        assert world.token_asked[-1] == ['u/a', 'u/b']
        assert world.button('Send').enabled and not world.sent
        await world.press(world.button('Send'))
        await task
        assert world.sent[0]['token'] is False and {f[0] for f in world.sent[0]['files']} == {'u/a', 'u/b'}
        assert len(kits.get('Comfy').sources) == 3  # the kit itself is not touched
    asyncio.run(main())


def test_a_late_token_answer_for_the_whole_kit_does_not_send_the_token(world, monkeypatch):
    saved(sources=[vast.Source('model', 'u/gone'), vast.Source('model', 'u/a')], dest='/workspace/models')
    world.files['u/gone'] = hub_error()
    gate, late = threading.Event(), []

    def check(sources):
        if len(sources) == 2:  # the check of the whole kit: it answers after "Go on" asked for the rest
            gate.wait(5)
            late.append(1)
            return True, None
        return False, None
    monkeypatch.setattr(vast, 'token_check', check)

    async def main():
        await world.open()
        task = asyncio.ensure_future(press_in_slot(world.buttons('Send')[0]))
        await asyncio.sleep(0.03)
        loading = asyncio.ensure_future(world.page.settle())  # it waits for the held check: not awaited yet
        until = time.monotonic() + 5
        while not world.send_dialogs() or not world.buttons('Go on with the rest', world.dialog):
            assert time.monotonic() < until, 'no way on was offered'
            await asyncio.sleep(0.01)
        await press_in_slot(world.button('Go on with the rest'))
        assert not late and world.button('Send').enabled
        gate.set()
        await loading
        await world.settle()
        assert late and world.says('No token is sent')
        await world.press(world.button('Send'))
        await task
        assert world.sent[0]['token'] is False
    asyncio.run(main())


def test_cancel_sends_nothing_when_something_is_gone(world):
    saved(dest='/workspace/models')
    world.files['u/b'] = hub_error()

    async def main():
        await world.open()
        task = await world.send_kit()
        await world.press(world.button('Cancel'))
        await asyncio.wait_for(task, 5)
        assert not world.sent
    asyncio.run(main())


def test_nothing_left_of_a_kit_offers_no_way_on(world):
    saved(sources=[vast.Source('bucket', 'u/b', None, ['old'], ['old'])], dest='/workspace/models')

    async def main():
        await world.open()
        task = await world.send_kit()
        # A bucket folder that is gone lists as nothing, without an error.
        assert world.says('u/b: not there any more: old/') and world.says('Nothing of this kit')
        assert not world.buttons('Go on with the rest', world.dialog) and not world.button('Send').enabled
        await world.close(task)
    asyncio.run(main())


def test_a_gone_folder_among_others_is_named(world):
    saved(sources=[vast.Source('bucket', 'u/b', None, ['vae', 'loras'], ['vae', 'loras'])], dest='/workspace/models')

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.says('u/b: not there any more: loras/') and not world.button('Send').enabled
        await world.press(world.button('Go on with the rest'))
        await world.press(world.button('Send'))
        await task
        assert world.sent[0]['files'] == [('u/b', 'vae/y.safetensors', 'vae/y.safetensors')]
    asyncio.run(main())


# ---------------------------------------------------------------- Save as kit

def test_save_as_kit_keeps_the_dialog_and_asks_before_replacing(world):
    config.get().vast_recent_dests = ['/workspace/models']

    async def main():
        task = await world.send_plain(vast.Source('model', 'u/a'))
        await world.set(world.field(ui.radio), 'repo')
        await world.set(world.field(ui.input), '/workspace/ComfyUI/models ')
        await world.set(world.field(ui.input, 'Only files matching'), '*.safetensors')
        await world.set(world.field(ui.input, 'Skip files matching'), None)  # a cleared box
        world.names = ['Comfy']
        await world.press(world.button('Save as kit'))
        assert kits.get('Comfy') == kits.Kit('Comfy', [vast.Source('model', 'u/a')], 'repo', '*.safetensors', '',
                                             '/workspace/ComfyUI/models')
        assert not world.page.asked and not world.sent and 'Saved the kit "Comfy"' in world.notes
        assert world.prompts[0][2]('  ') == 'Give the kit a name.' and world.prompts[0][2]('x') is None

        await world.set(world.field(ui.radio), 'flat')
        world.names, world.page.answer = ['comfy'], False
        await world.press(world.button('Save as kit'))
        assert world.page.asked[-1][0] == 'Replace the kit?' and world.page.asked[-1][2] == 'Replace'
        assert kits.get('Comfy').layout == 'repo'  # declined: the kit stays as it was
        world.names, world.page.answer = ['comfy'], True
        await world.press(world.button('Save as kit'))
        assert [(k.name, k.layout) for k in kits.list_kits()] == [('comfy', 'flat')]

        world.names = [None]  # the name prompt was cancelled
        await world.press(world.button('Save as kit'))
        assert len(kits.list_kits()) == 1
        await world.close(task)
    asyncio.run(main())


def test_save_as_kit_needs_a_folder(world):
    async def main():
        task = await world.send_plain(vast.Source('model', 'u/a'))
        await world.set(world.field(ui.input), ' ')
        await world.press(world.button('Save as kit'))
        assert world.page.errors == ['Choose where the files should go on the instance.']
        assert not world.prompts and not kits.list_kits()
        await world.close(task)
    asyncio.run(main())


@pytest.mark.parametrize('folder,kept', [
    (None, ''),  # filled in from the instance's HF_HOME
    (HOME + '/', ''),
    ('/workspace/own-cache', '/workspace/own-cache'),
])
def test_a_cache_kit_does_not_keep_the_instances_hf_home(world, folder, kept):
    config.get().vast_layout = 'cache'

    async def main():
        task = await world.send_plain(vast.Source('model', 'u/a'))
        assert world.field(ui.input).value == HOME
        if folder:
            await world.set(world.field(ui.input), folder)
        world.names = ['c']
        await world.press(world.button('Save as kit'))
        assert (kits.get('c').layout, kits.get('c').dest) == ('cache', kept)
        await world.close(task)
    asyncio.run(main())


def test_a_cache_kit_saved_before_the_instance_answers_keeps_no_folder(world, monkeypatch):
    config.get().vast_layout = 'cache'
    config.get().vast_recent_dests = ['/workspace/models']  # in the box until HF_HOME is known

    def answer(cmd, conn, args):
        if cmd == 'info':
            raise vast.VastError('no answer')
        return world.answer(cmd, conn, args)
    world.page.hook = answer

    async def main():
        task = await world.send_plain(vast.Source('model', 'u/a'))
        world.names = ['c']
        await world.press(world.button('Save as kit'))
        assert kits.get('c').dest == ''
        await world.close(task)
    asyncio.run(main())


def test_a_kit_saved_in_the_dialog_is_on_the_card_when_it_closes(world):
    async def main():
        await world.open()
        assert world.says(vast_page.NO_KITS)
        vast_page.BASKET.append(vast.Source('model', 'u/a'))
        button = world.page.find(ui.button, lambda e: e.text == 'Send to vast.ai...')[0]
        button.enable()
        task = asyncio.ensure_future(press_in_slot(button))
        await world.settle()
        world.names = ['From the list']
        await world.press(world.button('Save as kit'))
        await world.close(task)
        assert world.says('From the list') and not world.says(vast_page.NO_KITS)
    asyncio.run(main())


# ---------------------------------------------------------------- the card

def test_the_card_says_what_each_kit_holds(world):
    sources = [vast.Source('model', 'u/a', SHA), vast.Source('model', 'u/b', 'dev', ['vae'], ['vae']),
               vast.Source('model', 'u/c'), vast.Source('model', 'u/d', 'abc1234')]
    saved('Pinned', sources=sources, layout='flat', include='*.gguf', exclude='old/*', dest='/workspace/models')
    saved('Cache', layout='cache', sources=[vast.Source('model', 'u/a')])

    async def main():
        await world.open()
        for text in ('Pinned', 'u/a (whole model)', 'u/b/vae/ (model, version dev)', '... and 1 more (4 items)',
                     'u/a: fixed at commit 0123456', 'u/d: fixed at commit abc1234', 'To: /workspace/models',
                     'files only, no folders | only *.gguf | skips old/*', "To: the instance's own HF_HOME",
                     'into the Hugging Face cache'):
            assert world.says(text), text
        assert not world.says(vast_page.NO_KITS) and not world.says('cannot be read')
        task = await world.send_kit()
        assert world.says('fixed at commit 0123456', world.dialog) and world.says('version dev', world.dialog)
        await world.close(task)
    asyncio.run(main())


@pytest.mark.parametrize('revision,pinned', [
    (None, False), ('main', False), ('dev', False), ('20241001', False), ('decade', False), ('v1.0', False),
    (SHA, True), ('abc1234', True), ('1' * 40, True),
])
def test_only_a_commit_counts_as_a_fixed_version(revision, pinned):
    assert bool(vast_page.fixed_commit(vast.Source('model', 'u/a', revision))) is pinned


def test_an_unreadable_kit_is_mentioned_and_the_page_still_works(world):
    saved('Good', dest='/workspace/models')
    config.get().vast_kits += [{'v': 99, 'name': 'From the future'}, {'name': ['broken']}]

    async def main():
        await world.open()
        assert world.says('Good') and world.says('2 kit(s) cannot be read') and not world.says('From the future')
        assert len(world.buttons('Send')) == 1
    asyncio.run(main())


def test_rename_keeps_the_place_and_never_takes_another_kits_name(world):
    saved('One', dest='/a')
    saved('Two', dest='/b')

    async def main():
        await world.open()
        world.names = ['First']
        await world.press(world.buttons('edit')[0])
        assert [k.name for k in kits.list_kits()] == ['First', 'Two'] and world.says('First')
        validation = world.prompts[-1][2]
        assert world.prompts[-1][1] == 'One' and validation('two') == 'Another kit has this name.'
        assert validation('one') is None and validation('') == 'Give the kit a name.'
        world.names = ['TWO']  # past the validation: the storage refuses it too
        await world.press(world.buttons('edit')[0])
        assert [(k.name, k.dest) for k in kits.list_kits()] == [('First', '/a'), ('Two', '/b')]
        assert 'Another kit has this name.' in world.page.errors[-1]
        world.names = ['FIRST']  # only the letter case of its own name
        await world.press(world.buttons('edit')[0])
        assert [k.name for k in kits.list_kits()] == ['FIRST', 'Two']
    asyncio.run(main())


def test_delete_asks_first(world):
    saved('One', dest='/a')
    saved('Two', dest='/b')

    async def main():
        await world.open()
        world.page.answer = False
        await world.press(world.buttons('delete_outline', kits_card(world))[0])
        assert world.page.asked[-1] == ('Delete this setup kit?', 'One', 'Delete') and len(kits.list_kits()) == 2
        world.page.answer = True
        await world.press(world.buttons('delete_outline', kits_card(world))[0])
        assert [k.name for k in kits.list_kits()] == ['Two'] and not world.says('One')
    asyncio.run(main())


def kits_card(world):
    title = world.page.find(ui.label, lambda e: e.text == 'Setup kits')[0]
    return title.parent_slot.parent.parent_slot.parent


def test_send_takes_the_kit_as_it_is_stored_now(world):
    saved(dest='/workspace/models')

    async def main():
        await world.open()
        kits.delete('Comfy')  # another tab
        await asyncio.wait_for(await world.send_kit(), 5)
        assert world.notes[-1] == 'That kit is not there any more.' and not world.send_dialogs()
        assert world.says(vast_page.NO_KITS)
    asyncio.run(main())


# ---------------------------------------------------------------- only what a kit can keep

def test_a_kit_offers_no_transfer_list_which_would_lose_its_folder_and_filters(world):
    saved(layout='flat', include='*.safetensors', dest='/workspace/ComfyUI/models')

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.button('Send') and not world.buttons('Add to transfer list', world.dialog)
        await world.close(task)
        task = await world.send_plain(vast.Source('model', 'u/a'))
        await world.press(world.button('Add to transfer list'))
        await asyncio.wait_for(task, 5)
        assert [s.repo_id for s in vast_page.BASKET] == ['u/a']
    asyncio.run(main())


# ---------------------------------------------------------------- what only could not be checked

@pytest.mark.parametrize('error,says', [
    (ConnectionError('reset'), 'Could not reach the Hugging Face Hub.'),
    (httpx2.ConnectError('[Errno -3] no name'), 'Could not reach the Hugging Face Hub.'),
    (httpx2.ReadTimeout('timed out'), 'did not answer in time.'),
    (hub_error(errors.HfHubHTTPError, 429), 'Rate limited by the Hub (429).'),
    (hub_error(errors.HfHubHTTPError, 503), 'The Hugging Face Hub has a problem right now (503).'),
    (hub_error(errors.HfHubHTTPError, 401), 'Your Hugging Face token was rejected (401). Check it in Settings.'),
    (errors.LocalEntryNotFoundError('offline'), 'Could not reach the Hugging Face Hub.'),
    (RuntimeError('odd'), 'u/b (whole model): odd.'),
])
def test_what_could_not_be_checked_keeps_send_off_and_can_be_tried_again(world, error, says):
    saved(dest='/workspace/models')
    world.files['u/b'] = error
    world.private = {'u/b'}

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.says(says) and world.says('Could not check this kit:') and world.says('Could not check all of')
        assert not world.says('All of this item is left out') and not world.says('Not there any more')
        assert not world.buttons('Go on with the rest', world.dialog) and not world.button('Send').enabled
        await world.set(world.field(ui.input, 'Skip files matching'), 'zzz')
        assert not world.button('Send').enabled

        await world.press(world.button('Try again'))  # still failing: the same again
        assert world.says(says) and not world.button('Send').enabled
        world.files['u/b'] = FILES['u/b']
        world.listed.clear()
        asked = len(world.token_asked)
        await world.press(world.button('Try again'))
        assert world.listed == ['u/b']  # what had its answer is not asked for again
        assert len(world.token_asked) == asked + 1
        assert not world.says('Could not check') and not world.buttons('Try again', world.dialog)
        await world.press(world.button('Send'))
        await task
        assert {f[0] for f in world.sent[0]['files']} == {'u/a', 'u/b'} and world.sent[0]['token'] is True
    asyncio.run(main())


@pytest.mark.parametrize('button,error', [('Try again', ConnectionError('reset')),
                                          ('Go on with the rest', hub_error())])
def test_send_waits_for_the_token_to_be_checked_again(world, monkeypatch, button, error):
    saved(dest='/workspace/models')
    world.files['u/b'] = error
    gate, asked = threading.Event(), []

    def check(sources):
        asked.append(len(sources))
        if len(asked) == 1:
            return None, 'u/b'  # not known the first time: no token
        gate.wait(5)
        return True, None
    monkeypatch.setattr(vast, 'token_check', check)

    async def main():
        await world.open()
        task = await world.send_kit()
        world.files['u/b'] = FILES['u/b']
        pressing = asyncio.ensure_future(press_in_slot(world.button(button)))
        until = time.monotonic() + 5
        while len(asked) < 2:
            assert time.monotonic() < until, asked
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # the listing is back; the token's answer is not
        assert not world.button('Send').enabled
        gate.set()
        await pressing
        await world.settle()
        await world.press(world.button('Send'))
        await task
        assert world.sent[0]['token'] is True
    asyncio.run(main())


def test_a_second_try_does_not_wait_for_the_token_check_of_the_first(world, monkeypatch):
    saved(dest='/workspace/models')
    world.files['u/b'] = ConnectionError('reset')
    gate = threading.Event()

    async def main():
        await world.open()
        task = await world.send_kit()
        monkeypatch.setattr(vast, 'token_check', lambda sources: gate.wait(10) and (False, None))
        tries = [asyncio.ensure_future(press_in_slot(world.button('Try again')))]
        await asyncio.sleep(0.3)  # the listing failed again; the token's answer is not there
        world.files['u/b'] = FILES['u/b']
        tries.append(asyncio.ensure_future(press_in_slot(world.button('Try again'))))
        await asyncio.sleep(0.3)
        assert not world.buttons('Try again', world.dialog)
        gate.set()
        await asyncio.gather(*tries)
        await world.settle()
        assert world.button('Send').enabled
        await world.close(task)
    asyncio.run(main())


def test_a_problem_and_a_loss_together_offer_only_another_try(world):
    saved(sources=[vast.Source('model', 'u/gone'), vast.Source('model', 'u/a'), vast.Source('model', 'u/b')],
          dest='/workspace/models')
    world.files['u/gone'] = hub_error()
    world.files['u/b'] = ConnectionError('reset')

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.says('u/b (whole model): Could not reach') and world.says('u/gone (whole model): Repository not')
        assert not world.buttons('Go on with the rest', world.dialog) and not world.button('Send').enabled
        world.files['u/b'] = FILES['u/b']
        world.listed.clear()
        await world.press(world.button('Try again'))
        assert world.listed == ['u/b'] and world.says('Not there any more, or no access:')
        await world.press(world.button('Go on with the rest'))
        await world.press(world.button('Send'))
        await task
        assert {f[0] for f in world.sent[0]['files']} == {'u/a', 'u/b'}
    asyncio.run(main())


@pytest.mark.parametrize('error', [
    hub_error(errors.RepositoryNotFoundError, 401), hub_error(errors.GatedRepoError, 403),
    hub_error(errors.BucketNotFoundError), hub_error(errors.RevisionNotFoundError),
    hub_error(errors.HfHubHTTPError, 403), hub_error(errors.RemoteEntryNotFoundError),
    errors.EntryNotFoundError('no'),
])
def test_not_found_no_access_and_gated_count_as_gone(world, error):
    saved(dest='/workspace/models')
    world.files['u/b'] = error

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.says('All of this item is left out.') and world.says('Not there any more, or no access:')
        assert world.button('Go on with the rest') and not world.buttons('Try again', world.dialog)
        await world.close(task)
    asyncio.run(main())


def test_go_on_twice_in_a_row_is_the_same_as_once(world):
    saved(sources=[vast.Source('model', 'u/gone'), vast.Source('model', 'u/a'), vast.Source('model', 'u/b')],
          dest='/workspace/models')
    world.files['u/gone'] = hub_error()

    async def main():
        await world.open()
        task = await world.send_kit()
        button = world.button('Go on with the rest')
        fn = callback_of(button)
        with button.parent_slot:
            first, second = fn(), fn()  # both clicks arrived before either was handled
        await asyncio.gather(first, second)
        await world.settle()
        await world.press(world.button('Send'))
        await task
        assert {f[0] for f in world.sent[0]['files']} == {'u/a', 'u/b'}
    asyncio.run(main())


# ---------------------------------------------------------------- single files and folders that are gone (real listing)

class TreeHub(FakeHub):
    """Answers 404 for a folder that is not there, and names a folder asked about by its path, as the Hub does."""

    def __init__(self, files) -> None:
        super().__init__(files)

        def more(handler, path, body) -> bool:
            parts = path.strip('/').split('/')
            files = self.files.get('/'.join(parts[2:4]))
            if parts[0] == 'api' and files is not None and parts[4:5] == ['paths-info']:
                out = []
                for p in parse_qs(body.decode())['paths']:
                    if p in files:
                        out.append(self.info(files, p))
                    elif any(f.startswith(p + '/') for f in files):
                        out.append({'type': 'directory', 'path': p, 'oid': 'd' * 40})
                handler.answer(json.dumps(out).encode())
                return True
            if parts[0] == 'api' and len(parts) > 6 and parts[4] == 'tree':
                under = '/'.join(parts[6:]) + '/'
                if files is not None and not any(p.startswith(under) for p in files):
                    handler.answer(b'{"error":"no"}', 404, {'X-Error-Code': 'EntryNotFound'})
                    return True
            return False
        self.more = more

    def asked(self, what: str) -> int:
        return sum(f'/{what}' in path for _, path in self.requests)


@pytest.fixture
def tree(monkeypatch):
    fake = TreeHub({'u/d': {'vae/v.safetensors': b'v', 'unet/a.safetensors': b'aa', 'unet/b.bin': b'b',
                            'top.json': b'{}'}})
    monkeypatch.setattr(hub, 'api', lambda: HfApi(endpoint=fake.url, token='hf_test'))
    yield fake
    fake.close()


def picked(paths, dirs=(), kind='dataset', revision='dev', repo='u/d') -> vast.Source:
    return vast.Source(kind, repo, revision, list(paths), list(dirs))


def test_gone_files_and_folders_are_named_and_only_they_are_left_out(world, tree, monkeypatch):
    monkeypatch.setattr(vast, 'list_source_files', REAL_LIST)
    source = picked(['vae', 'loras', 'unet/a.safetensors', 'unet/old.safetensors', 'top.json'], ['vae', 'loras'])
    saved(sources=[source], layout='repo', dest='/workspace/models')

    async def main():
        await world.open()
        task = await world.send_kit()
        until = time.monotonic() + 10
        while not world.buttons('Go on with the rest', world.dialog):
            assert time.monotonic() < until, world.texts(world.dialog)
            await world.settle()
        assert world.says('u/d: not there any more: loras/, unet/old.safetensors')
        assert not world.says('All of this item') and not world.button('Send').enabled
        await world.press(world.button('Go on with the rest'))
        await world.press(world.button('Send'))
        await task
        assert world.sent[0]['files'] == [('u/d', 'top.json', 'd/top.json'),
                                          ('u/d', 'unet/a.safetensors', 'd/a.safetensors'),
                                          ('u/d', 'vae/v.safetensors', 'd/vae/v.safetensors')]
        assert world.planned == [[('dataset', 'u/d', 'dev')]]  # the kind and the branch come with it
        assert kits.get('Comfy').sources == [source]
    asyncio.run(main())


def test_a_source_that_is_all_there_costs_no_extra_request(tree):
    rows, gone = vast.list_kit_files(picked(['vae', 'top.json'], ['vae']))
    assert [r[0] for r in rows] == ['vae/v.safetensors', 'top.json'] and gone == []
    assert tree.asked('paths-info') == 1 and tree.asked('tree') == 1 and tree.asked('revision') == 1


def test_many_gone_files_take_one_question(tree):
    rows, gone = vast.list_kit_files(picked([f'x/{i}' for i in range(400)] + ['top.json']))
    assert [r[0] for r in rows] == ['top.json'] and len(gone) == 400
    assert tree.asked('paths-info') <= 3


def test_a_source_of_which_everything_is_gone_never_becomes_the_whole_repo(tree):
    source = picked(['loras', 'gone.bin'], ['loras'])
    assert vast.list_kit_files(source) == ([], ['loras', 'gone.bin'])
    assert tree.asked('tree') == 0
    assert vast.without_paths(source, ['loras', 'gone.bin']) is None
    assert vast_page.kit_losses([source], [([], ['loras', 'gone.bin'])]) == (
        [], ['u/d: not there any more: loras/, gone.bin'], [])


def test_a_folder_that_is_a_file_now_is_named(tree):
    rows, gone = vast.list_kit_files(picked(['top.json', 'vae'], ['top.json']))
    assert [r[0] for r in rows] == ['vae/v.safetensors'] and gone == ['top.json']


def test_a_repo_that_cannot_be_listed_still_raises(tree):
    with pytest.raises(errors.RepositoryNotFoundError):
        vast.list_kit_files(vast.Source('model', 'u/none'))
    with pytest.raises(errors.RepositoryNotFoundError):
        vast.list_kit_files(picked(['a'], repo='u/none'))


def test_a_second_question_that_fails_is_not_taken_for_a_loss(tree, monkeypatch):
    def cut(fs, paths):
        if len(paths) > 1:  # the question about what is gone, not the listing's own about its files
            raise ConnectionError('reset')
        return real(fs, paths)
    real = vast._paths_info
    monkeypatch.setattr(vast, '_paths_info', cut)
    with pytest.raises(ConnectionError):
        vast.list_kit_files(picked(['loras', 'top.json'], ['loras']))


def test_in_a_bucket_too_only_what_is_gone_is_left_out(monkeypatch):
    held = ['vae/v.safetensors', 'a.bin']

    def entry(path):
        return SimpleNamespace(type='file', path=path, size=1, mtime=None, uploaded_at=None, xet_hash='h')

    class Api:
        def get_bucket_paths_info(self, bucket, paths):
            return [entry(p) for p in paths if p in held]

        def list_bucket_tree(self, bucket, prefix=None, recursive=False):
            return [entry(p) for p in held if not prefix or p.startswith(prefix + '/')]
    monkeypatch.setattr(hub, 'api', lambda: Api())
    source = vast.Source('bucket', 'u/k', None, ['loras', 'vae', 'a.bin', 'old.bin'], ['loras', 'vae'])
    rows, gone = vast.list_kit_files(source)
    assert [r[0] for r in rows] == ['vae/v.safetensors', 'a.bin'] and gone == ['loras', 'old.bin']


def test_thousands_of_picked_folders_are_not_compared_with_every_file(monkeypatch):
    dirs = [f'd{i:05}' for i in range(2000)]
    monkeypatch.setattr(vast, 'list_source_files',
                        lambda s: [(f'{d}/sub/f{j}', 1, '', {}) for d in dirs for j in range(25)])
    began = time.perf_counter()
    rows, gone = vast.list_kit_files(vast.Source('model', 'u/a', None, dirs + ['gone'], dirs + ['gone']))
    assert gone == ['gone'] and time.perf_counter() - began < 2  # folder by folder over all rows took 5 s


def test_a_kits_listings_do_not_run_on_the_event_loop(world, monkeypatch):
    saved(dest='/workspace/models')
    threads: list = []

    def listing(source):
        threads.append(threading.current_thread() is threading.main_thread())
        return world.listing(source), []
    monkeypatch.setattr(vast, 'list_kit_files', listing)

    async def main():
        await world.open()
        task = await world.send_kit()
        assert threads == [False, False]
        await world.close(task)
    asyncio.run(main())


@pytest.mark.parametrize('layout,dests', [
    ('keep', ['unet/x.safetensors', 'vae/y.safetensors']),
    ('repo', ['a/unet/x.safetensors', 'b/vae/y.safetensors']),
])
def test_a_kit_sends_in_its_layout_with_its_kind_and_version(world, layout, dests):
    saved(sources=[vast.Source('dataset', 'u/a', 'dev', ['unet/x.safetensors']), vast.Source('model', 'u/b', SHA)],
          layout=layout, dest='/workspace/models')

    async def main():
        await world.open()
        task = await world.send_kit()
        await world.press(world.button('Send'))
        await task
        assert sorted(f[2] for f in world.sent[0]['files']) == dests
        assert world.planned == [[('dataset', 'u/a', 'dev'), ('model', 'u/b', SHA)]]
    asyncio.run(main())


# ---------------------------------------------------------------- kits that cannot be read

OVERRIDDEN = {'v': 1, 'name': 'Newer', 'sources': [vast.Source('model', 'u/a').to_dict()], 'layout': 'flat',
              'dest': '/workspace/models',
              'overrides': [{'kind': 'model', 'repo_id': 'u/a', 'path': 'readme.md', 'dest': 'x/readme.md'}]}


def test_a_kit_with_a_damaged_place_is_neither_sent_nor_written_over(world):
    config.get().vast_kits = [dict(OVERRIDDEN)]
    assert kits.list_kits() == [] and kits.unreadable() == 1 and kits.get('Newer') is None
    with pytest.raises(ValueError, match='damaged'):
        kits.save(kits.Kit('Other', [vast.Source('model', 'u/a')], overrides=OVERRIDDEN['overrides']))
    kits.rename_ref('model', 'u/a', 'u/new')
    assert not kits.delete('Newer') and not kits.rename('Newer', 'Mine')
    assert vast_page.kit_name_error('newer') == vast_page.kit_name_error('newer', 'Mine') == kits.TAKEN
    saved('Mine', dest='/a')
    assert config.get().vast_kits[0] == OVERRIDDEN and len(config.get().vast_kits) == 2

    async def main():
        await world.open()
        assert world.says('1 kit(s) cannot be read') and len(world.buttons('Send')) == 1
    asyncio.run(main())


# ---------------------------------------------------------------- Save as kit: only what can be sent

async def refused(world, task, why: str) -> None:
    await world.press(world.button('Save as kit'))
    assert why in world.page.errors[-1], world.page.errors
    assert not world.prompts and not kits.list_kits()
    await world.close(task)


def test_save_as_kit_refuses_a_bucket_for_the_cache(world):
    config.get().vast_layout = 'cache'

    async def main():
        task = await world.send_plain(vast.Source('bucket', 'u/b'))
        await refused(world, task, 'u/b is a bucket: buckets cannot go into the Hugging Face cache.')
    asyncio.run(main())


def test_save_as_kit_refuses_files_that_would_land_on_one_name(world):
    config.get().vast_layout = 'flat'
    world.files['u/b'] = [('other/readme.md', 1)]

    async def main():
        task = await world.send_plain(vast.Source('model', 'u/a'), vast.Source('model', 'u/b'))
        await refused(world, task, '1 file(s) would get the same name (e.g. readme.md)')
    asyncio.run(main())


def test_save_as_kit_waits_for_the_files_before_it_judges(world, monkeypatch):
    config.get().vast_layout = 'flat'
    world.files['u/b'] = [('other/readme.md', 1)]
    gate = threading.Event()

    def listing(source):
        gate.wait(5)
        return world.listing(source)
    monkeypatch.setattr(vast, 'list_source_files', listing)

    async def main():
        async def run():
            with world.page.client:
                await vast_page.send_dialog([vast.Source('model', 'u/a'), vast.Source('model', 'u/b')])
        world.page.client = Client(ui.page('/t-kits-wait'))
        task = asyncio.ensure_future(run())
        await asyncio.sleep(0.05)
        loading = asyncio.ensure_future(world.page.settle())
        await asyncio.sleep(0.15)
        pressing = asyncio.ensure_future(press_in_slot(world.button('Save as kit')))
        await asyncio.sleep(0.1)
        assert not pressing.done() and not world.prompts and not world.page.errors
        gate.set()
        await asyncio.wait_for(asyncio.gather(pressing, loading), 5)
        assert 'would get the same name' in world.page.errors[-1] and not world.prompts and not kits.list_kits()
        await world.close(task)
    asyncio.run(main())


# ---------------------------------------------------------------- Save as kit over a fuller kit

def test_replacing_a_kit_after_go_on_names_what_it_would_lose(world):
    whole = [vast.Source('model', 'u/gone'), vast.Source('model', 'u/a'),
             vast.Source('bucket', 'u/b', None, ['vae', 'loras'], ['vae', 'loras'])]
    saved(sources=whole, dest='/workspace/models')
    world.files['u/gone'] = hub_error()

    async def main():
        await world.open()
        task = await world.send_kit()
        await world.press(world.button('Go on with the rest'))
        world.names, world.page.answer = ['Comfy'], False
        await world.press(world.button('Save as kit'))
        title, question, ok = world.page.asked[-1]
        assert (title, ok) == ('Replace the kit?', 'Replace')
        assert question.endswith('The kit would no longer have:\nu/gone (whole model)\nu/b: loras/')
        assert kits.get('Comfy').sources == whole  # declined: nothing is lost
        world.names, world.page.answer = ['Comfy'], True
        await world.press(world.button('Save as kit'))
        assert kits.get('Comfy').sources == [vast.Source('model', 'u/a'),
                                             vast.Source('bucket', 'u/b', None, ['vae'], ['vae'])]
        await world.close(task)
    asyncio.run(main())


def test_replacing_a_kit_by_the_same_list_names_no_loss(world):
    saved(dest='/workspace/models')

    async def main():
        await world.open()
        task = await world.send_kit()
        world.names = ['Comfy']
        await world.press(world.button('Save as kit'))
        assert 'no longer have' not in world.page.asked[-1][1]
        await world.close(task)
    asyncio.run(main())


def test_what_a_new_kit_drops():
    def s(paths=(), dirs=(), repo='u/a', rev=None, kind='model'):
        return vast.Source(kind, repo, rev, list(paths), list(dirs))
    assert vast_page.kit_dropped([s(), s(['x'])], [s()]) == []  # the whole repo has every part of it
    assert vast_page.kit_dropped([s(['d/f'])], [s(['d'], ['d'])]) == []  # and a folder its files
    assert vast_page.kit_dropped([s(rev='main')], [s()]) == []
    assert vast_page.kit_dropped([s()], [s(['x'])]) == ['u/a (whole model): only a part of it stays']
    assert vast_page.kit_dropped([s(rev='dev')], [s()]) == ['u/a (whole model) (version dev)']
    assert vast_page.kit_dropped([s(kind='dataset')], [s()]) == ['u/a (whole dataset)']
    assert vast_page.kit_dropped([s(['d', 'f'], ['d'])], [s(['f'])]) == ['u/a: d/']


def test_one_source_with_many_losses_names_the_first():
    old = [vast.Source('model', 'u/a', None, [f'f{i}' for i in range(300)])]
    assert vast_page.kit_dropped(old, []) == ['u/a (300 items)']
    assert vast_page.kit_dropped(old, [vast.Source('model', 'u/a', None, ['f0'])]) == [
        'u/a: f1, f2, f3, f4, f5 and 294 more']


@pytest.mark.parametrize('token', ['hf_x', ''])
def test_a_rejected_token_is_not_a_repo_that_is_gone(monkeypatch, token):
    monkeypatch.setattr(hub, 'configured_token', lambda: token)
    monkeypatch.setattr(hub, 'external_token', lambda: '')
    assert hub.is_gone(hub_error(errors.RepositoryNotFoundError, 401)) is not bool(token)
    assert hub.is_gone(hub_error(errors.RepositoryNotFoundError, 404))


def test_a_long_list_of_losses_is_cut_short_in_the_question(world):
    saved(sources=[vast.Source('model', f'u/{i}') for i in range(14)])

    async def main():
        task = await world.send_plain(vast.Source('model', 'u/a'))
        world.names, world.page.answer = ['Comfy'], False
        await world.press(world.button('Save as kit'))
        assert world.page.asked[-1][1].endswith('u/9 (whole model)\n... and 4 more')
        await world.close(task)
    asyncio.run(main())


# ---------------------------------------------------------------- small texts and what is remembered

@pytest.mark.parametrize('revision,note', [
    (None, ''), ('main', ''), ('v1.0', 'version v1.0'), ('refs/pr/1', 'pull request #1'),
    (SHA, 'fixed at commit 0123456'),
])
def test_a_tag_or_a_pull_request_is_not_called_a_branch(revision, note):
    assert vast_page.version_note(vast.Source('model', 'u/a', revision)) == note


def test_the_card_says_what_kind_a_picked_file_is_from(world):
    saved('One', sources=[vast.Source('dataset', 'u/a', 'v1.0', ['x.bin'])])
    saved('Two', sources=[vast.Source('bucket', 'u/b', None, ['x', 'y'])])

    async def main():
        await world.open()
        assert world.says('u/a/x.bin (dataset, version v1.0)') and world.says('u/b (2 items) (bucket)')
    asyncio.run(main())


def test_a_loss_line_ends_before_the_next_sentence():
    source = vast.Source('model', 'u/a')
    _, lines, _ = vast_page.kit_losses([source], [hub_error(errors.HfHubHTTPError, 404)])
    assert lines[0].endswith('. All of this item is left out.') and not lines[0].endswith('.. All of this item is '
                                                                                         'left out.')
    problems, lines, _ = vast_page.kit_losses([source], [errors.EntryNotFoundError('x')])
    assert lines == ['u/a (whole model): File not found on the Hub. All of this item is left out.'] and not problems
    assert vast_page.sentence('Network problem: reset') == 'Network problem: reset.'


@pytest.mark.parametrize('layout,dest', [('flat', '/workspace/ComfyUI/models'), ('cache', ''),
                                         ('cache', '/workspace/own-cache')])
def test_a_kits_own_folder_does_not_become_the_next_sends_default(world, layout, dest):
    saved(layout=layout, dest=dest, sources=[vast.Source('model', 'u/a')])
    config.get().vast_recent_dests = ['/workspace/mine']
    config.get().vast_cache_dest = '/workspace/last-cache'

    async def main():
        await world.open()
        task = await world.send_kit()
        await world.press(world.button('Send'))
        await task
        assert config.get().vast_recent_dests == ['/workspace/mine']
        assert config.get().vast_cache_dest == '/workspace/last-cache'
    asyncio.run(main())


def test_a_folder_typed_into_a_kit_send_is_remembered(world):
    saved(dest='/workspace/ComfyUI/models')

    async def main():
        await world.open()
        task = await world.send_kit()
        await world.set(world.field(ui.input), '/workspace/typed')
        await world.press(world.button('Send'))
        await task
        assert config.get().vast_recent_dests[0] == '/workspace/typed'
    asyncio.run(main())


def test_send_takes_an_edit_made_in_another_tab(world):
    saved(dest='/workspace/models')

    async def main():
        await world.open()
        saved(layout='flat', dest='/workspace/own-cache', sources=[vast.Source('model', 'u/b')])
        task = await world.send_kit()
        assert world.field(ui.input).value == '/workspace/own-cache' and world.field(ui.radio).value == 'flat'
        await world.press(world.button('Send'))
        await task
        assert [f[0] for f in world.sent[0]['files']] == ['u/b']
    asyncio.run(main())


def test_the_new_look_has_the_kits_in_its_send_view(world):
    config.get().ui, config.get().look_chosen = 'new', True
    saved(dest='/workspace/models')

    async def main():
        await world.open()
        element = kits_card(world)
        while element is not None and not isinstance(element, ui.tab_panel):
            element = element.parent_slot.parent if element.parent_slot else None
        assert element is not None and element.props['name'] == 'send'
    asyncio.run(main())
