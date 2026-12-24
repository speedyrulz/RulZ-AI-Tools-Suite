"""HF Manager 1.18.0, the screens of setup kits: the card on the vast.ai page, "Save as kit" in the Send dialog, and a
Send filled in from a kit. No network, no ssh."""

from __future__ import annotations

import asyncio
import threading

import pytest
from nicegui import Client, ui

from rulz_hf_manager import config, kits, vast
from rulz_hf_manager.ui import vast_page
from test_audit_1213_ui import (fresh_settings, fresh_warnings, no_ui_warnings,  # noqa: F401 (fixtures)
                                press_in_slot, vast_harness)

A = vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='A 111')
HOME = '/workspace/.hf_home'
SHA = '0123456789abcdef0123456789abcdef01234567'
FILES = {'u/a': [('unet/x.safetensors', 10), ('readme.md', 1)], 'u/b': [('vae/y.safetensors', 20)]}


class World:
    """The vast.ai page harness of the older tests, with a Hub of two repos and an instance that knows its folders."""

    def __init__(self, monkeypatch) -> None:
        self.page = vast_harness(monkeypatch)
        self.page.hook = self.answer
        self.files: dict = dict(FILES)  # repo -> [(path, size)], or the error its listing raises
        self.private: set = set()
        self.token_asked: list = []
        self.sent: list = []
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
                 and (kind is not ui.input or e.props.get('label') == (key or None))]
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
        assert world.button('Send').enabled
        await world.close(task)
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
    world.files['u/gone'] = vast.VastError('Repository not found, or your token cannot access it.')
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
    world.files['u/gone'] = vast.VastError('gone')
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
        while not world.send_dialogs() or not world.buttons('Go on with the rest', world.dialog):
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
    world.files['u/b'] = vast.VastError('gone')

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
        assert world.says('u/b/old/: there are no files there any more.') and world.says('Nothing of this kit')
        assert not world.buttons('Go on with the rest', world.dialog) and not world.button('Send').enabled
        await world.close(task)
    asyncio.run(main())


def test_a_gone_folder_among_others_is_named(world):
    saved(sources=[vast.Source('bucket', 'u/b', None, ['vae', 'loras'], ['vae', 'loras'])], dest='/workspace/models')

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.says('u/b: no files any more in loras') and not world.button('Send').enabled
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
        for text in ('Pinned', 'u/a (whole model)', 'u/b/vae/ (branch dev)', '... and 1 more (4 items)',
                     'u/a: fixed at commit 0123456', 'u/d: fixed at commit abc1234', 'To: /workspace/models',
                     'files only, no folders | only *.gguf | skips old/*', "To: the instance's own HF_HOME",
                     'into the Hugging Face cache'):
            assert world.says(text), text
        assert not world.says(vast_page.NO_KITS) and not world.says('cannot be read')
        task = await world.send_kit()
        assert world.says('fixed at commit 0123456', world.dialog) and world.says('branch dev', world.dialog)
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
