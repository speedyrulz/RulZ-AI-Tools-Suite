"""HF Manager 1.25.0, "Where each file goes" in the Send dialog. No network, no ssh."""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.events import handle_event

from rulz_hf_manager import config, kits, vast
from rulz_hf_manager.ui import vast_page
from rulz_hf_manager.ui.places import PlacesBox
from test_1180_kits_ui import World, hub_error, shown
from test_audit_1213_ui import fresh_settings, fresh_warnings, no_ui_warnings  # noqa: F401 (fixtures)

A = vast.Source('model', 'u/a')
B = vast.Source('model', 'u/b')
X, Y, README = 'unet/x.safetensors', 'vae/y.safetensors', 'readme.md'


def place(path: str, dest: str, repo: str = 'u/a') -> dict:
    return {'kind': 'model', 'repo_id': repo, 'revision': None, 'path': path, 'dest': dest}


class Dialog(World):
    """The Send dialog, and the section in it."""

    def __init__(self, monkeypatch) -> None:
        super().__init__(monkeypatch)
        self.boxes: list[PlacesBox] = []
        self.asked: list[str] = []
        self.answers: list[bool] = []

        class Kept(PlacesBox):
            def __init__(box, *args) -> None:
                super().__init__(*args)
                self.boxes.append(box)
        monkeypatch.setattr(vast_page, 'PlacesBox', Kept)

        async def confirm(title, text='', **kw) -> bool:
            self.asked.append(f'{title}\n{text}')
            return self.answers.pop(0)
        monkeypatch.setattr(vast_page, 'confirm', confirm)
        config.get().vast_recent_dests = ['/workspace/models']
        config.get().vast_layout = 'keep'

    @property
    def box(self) -> PlacesBox:
        return self.boxes[-1]

    async def open_box(self) -> None:
        await self.set(self.box.box, True)

    async def fire(self, element, kind: str, args=None) -> None:
        """What the browser reports of ``element``, through the listener it has for that."""
        (listener,) = [x for x in element._event_listeners.values() if x.type == kind]
        with element.parent_slot:
            handle_event(listener.handler, SimpleNamespace(args=args, sender=element, client=self.page.client))
        await self.settle()

    def rows(self) -> dict[str, str]:
        return {r['name']: r['dest'] for r in self.box.table.rows}

    async def tick(self, *names: str, on: bool = True) -> None:
        """As the browser says it: the numbers of the rows that were (un)ticked."""
        keys = [r['id'] for r in self.box.table.rows if r['name'] in names]
        assert len(keys) == len(names), (names, self.rows())
        table = self.box.table
        listener = next(x for x in table._event_listeners.values() if x.type == 'selection')
        with self.page.client:
            listener.handler(SimpleNamespace(args={'added': on, 'keys': keys, 'rows': keys}, sender=table,
                                             client=self.page.client))
        await self.settle()

    async def put(self, folder: str) -> None:
        with self.page.client:
            self.box.put(folder)
        await self.settle()

    async def ask(self, **pages) -> None:
        await self.fire(self.box.table, 'request', {'page': 1, 'rowsPerPage': 25, 'sortBy': None, 'descending': False,
                                                    **pages})

    def sent_files(self) -> dict[str, str]:
        return {path: dest for _repo, path, dest in self.sent[-1]['files']}


@pytest.fixture
def world(monkeypatch, no_ui_warnings):  # noqa: F811
    return Dialog(monkeypatch)


def test_ticked_files_go_where_the_table_says(world):
    async def main():
        task = await world.send_plain(A, B)
        assert world.box.box.value is False and world.box.table.rows == []  # nothing is drawn while it is closed
        assert world.box.box.props['caption'] == 'All as set under "How"'
        await world.open_box()
        assert world.rows() == {f'u/a/{X}': X, f'u/a/{README}': README, f'u/b/{Y}': Y}
        assert not world.box.put_btn.enabled
        await world.tick(f'u/a/{X}', f'u/b/{Y}')
        assert world.box.ticks.text == '2 of 3 files ticked' and world.box.put_btn.enabled
        await world.put('loras/flux')
        shows = world.rows()
        assert shows == {f'u/a/{X}': 'loras/flux/x.safetensors', f'u/a/{README}': README,
                         f'u/b/{Y}': 'loras/flux/y.safetensors'}
        assert world.box.box.props['caption'] == '2 files with a place of their own, 1 without: as set under "How"'
        assert not world.box.ticked and world.box.table.selected == []
        await world.press(world.button('Send'))
        await task
        assert world.sent[-1]['files'] == sorted([('u/a', X, 'loras/flux/x.safetensors'), ('u/a', README, README),
                                                  ('u/b', Y, 'loras/flux/y.safetensors')])
    asyncio.run(main())


def test_the_folder_menu_has_comfyuis_folders_and_the_base_folder(world):
    from rulz_hf_manager.remote_agent import COMFY_DIRS

    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        items = [e for e in world.box.put_btn.descendants() if isinstance(e, ui.item)]
        assert len(items) == len(COMFY_DIRS) + 1
        for item, folder in zip(items, [f'{name}/' for name in COMFY_DIRS] + ['']):
            await world.tick(X)
            await world.fire(item, 'click')
            assert world.rows()[X] == f'{folder}x.safetensors'
        await world.close(task)
    asyncio.run(main())


@pytest.mark.parametrize('typed', ['/etc', '../x', 'a//b', 'C:\\models', 'a\\b', '.', '   '])
def test_a_folder_that_will_not_do_is_said_and_changes_nothing(world, typed):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick(X)
        await world.set(world.box.folder, typed)
        await world.press(world.box.typed_btn)
        assert world.box.said.text and 'rz-err' in world.box.said.classes
        assert world.rows()[X] == X and world.box.ticked and not world.box.chosen
        await world.set(world.box.folder, 'loras/')
        await world.press(world.box.typed_btn)
        assert world.rows()[X] == 'loras/x.safetensors' and 'rz-err' not in world.box.said.classes
        await world.tick(X)
        await world.set(world.box.folder, 'vae/sub')
        await world.fire(world.box.folder, 'keydown.enter')
        assert world.rows()[X] == 'vae/sub/x.safetensors'
        await world.close(task)
    asyncio.run(main())


def test_reset_of_ticked_files_and_of_all(world):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick(X, README)
        await world.put('vae')
        await world.tick(X)
        await world.press(world.box.reset_btn)
        assert world.rows() == {X: X, README: 'vae/readme.md'}
        await world.press(world.box.reset_all_btn)
        assert world.rows() == {X: X, README: README} and not world.box.reset_all_btn.enabled
        await world.close(task)
    asyncio.run(main())


@pytest.mark.parametrize('folder, name', [('vae', Y), ('', 'vae')])
def test_send_stays_off_while_two_files_are_in_each_others_way(world, folder, name):
    """The same place twice, or a file where another one needs a folder."""
    world.files['u/a'] = [(Y, 1), ('deep/y.safetensors', 2), ('deep/vae', 3)]
    ticked = 'deep/y.safetensors' if folder else 'deep/vae'

    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        assert world.button('Send').enabled
        await world.tick(ticked)
        await world.put(folder)
        assert not world.button('Send').enabled and world.says(name, world.dialog)
        assert [r['name'] for r in world.box.table.rows if r['bad']]
        assert await save(world, 'Kit') == [] and name in world.page.errors[-1]
        await world.press(world.box.reset_all_btn)
        assert world.button('Send').enabled
        await world.close(task)
    asyncio.run(main())


async def save(world, name: str) -> list[kits.Kit]:
    world.names.append(name)
    await world.press(world.button('Save as kit'))
    return kits.list_kits()


def test_save_as_kit_keeps_the_places_and_the_kit_fills_them_in(world):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick(X)
        await world.put('loras/flux')
        (kit,) = await save(world, 'Comfy')
        assert kit.overrides == [place(X, 'loras/flux/x.safetensors')]
        await world.close(task)
        await world.open()
        assert world.says('1 file with a place of its own')
        task = await world.send_kit()
        assert world.box.box.value is True and world.rows()[X] == 'loras/flux/x.safetensors'  # open: it matters here
        await world.press(world.button('Send'))
        await task
        assert world.sent_files() == {X: 'loras/flux/x.safetensors', README: README}
    asyncio.run(main())


def test_a_saved_place_without_its_file_is_told_kept_and_given_to_no_other(world):
    kits.save(kits.Kit('Comfy', [A], 'flat', dest='/workspace/models', overrides=[
        place(X, 'loras/x.safetensors'), place('gone/readme.md', 'docs/readme.md')]))

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.box.lost.text == '1 saved place matches no file any more.' and shown(world.box.lost)
        assert world.rows() == {X: 'loras/x.safetensors', README: README}
        # The filter leaves the other one out too: told apart, and nothing is forgotten.
        await world.set(world.field(ui.input, 'Skip files matching'), 'unet/*')
        assert world.box.lost.text == ('2 saved places match no file any more (1 of them: left out by the filter).')
        await world.set(world.field(ui.input, 'Skip files matching'), '')
        assert world.rows()[X] == 'loras/x.safetensors' and shown(world.box.forget_btn)
        world.answers.append(True)
        (kit,) = await save(world, 'Comfy')
        assert len(kit.overrides) == 2 and 'would no longer have' not in world.asked[-1]
        # Only the gone one is forgotten by its button, and saving says so.
        await world.press(world.box.forget_btn)
        assert not shown(world.box.lost) and world.rows()[X] == 'loras/x.safetensors'
        world.answers.append(True)
        (kit,) = await save(world, 'Comfy')
        assert len(kit.overrides) == 1 and 'the place chosen for 1 file' in world.asked[-1]
        await world.close(task)
    asyncio.run(main())


def test_a_place_that_only_the_filter_hides_cannot_be_forgotten_and_is_called_what_it_is(world):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick(X)
        await world.put('loras')
        await world.set(world.field(ui.input, 'Skip files matching'), 'unet/*')
        assert world.box.lost.text == '1 chosen place matches no file any more (left out by the filter).'  # not saved
        assert shown(world.box.lost) and not shown(world.box.forget_btn)
        await world.close(task)
    asyncio.run(main())


def test_the_places_of_a_repo_that_was_left_out_leave_the_kit_with_it(world):
    """Kept, they could never be used again, and a repo renamed to that id later would get them."""
    kits.save(kits.Kit('Comfy', [A, B], 'flat', dest='/workspace/models', overrides=[
        place(X, 'loras/x.safetensors'), place('gone.bin', 'z/gone.bin'), place(Y, 'vae/y.safetensors', 'u/b')]))
    world.files['u/b'] = hub_error()

    async def main():
        await world.open()
        task = await world.send_kit()
        await world.press(world.button('Go on with the rest'))
        world.answers.append(True)
        (kit,) = await save(world, 'Comfy')
        assert 'the place chosen for 1 file\nu/b (whole model)' in world.asked[-1]
        assert kit.sources == [A] and kit.overrides == [place(X, 'loras/x.safetensors'),
                                                        place('gone.bin', 'z/gone.bin')]
        assert not world.dialog.props.get('persistent')  # the kit has what can be kept
        await world.close(task)
    asyncio.run(main())


def test_escape_does_not_throw_away_places_that_no_kit_has(world):
    """The dialog then ignores Escape and a click beside it (Quasar's "persistent")."""
    def stays() -> bool:
        return bool(world.dialog.props.get('persistent'))

    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        assert not stays()
        await world.tick(X)
        await world.put('loras')
        assert stays()
        await world.press(world.box.reset_all_btn)
        assert not stays()
        await world.tick(X)
        await world.put('vae')
        await world.set(world.field(ui.radio), 'cache')
        await save(world, 'Cache')
        assert stays()  # that kit has no places
        await world.set(world.field(ui.radio), 'keep')
        await save(world, 'Comfy')
        assert not stays()
        await world.close(task)
        await world.open()
        task = await world.send_kit(1)
        assert world.box.chosen and not stays()  # as the kit has them
        await world.press(world.box.reset_all_btn)
        assert stays()
        await world.press(world.button('Cancel'))
        await asyncio.wait_for(task, 5)
    asyncio.run(main())


def test_the_example_wraps_on_a_narrow_screen(world):
    async def main():
        task = await world.send_plain(A)
        (example,) = [e for e in world.dialog.descendants() if isinstance(e, ui.label) and e.text.startswith('e.g. ')]
        assert 'break-all' in example.classes and 'break-all' in world.box.said.classes
        await world.close(task)
    asyncio.run(main())


def test_a_file_that_is_new_goes_where_the_layout_puts_it_and_is_only_counted(world):
    kits.save(kits.Kit('Comfy', [A], 'flat', dest='/workspace/models', overrides=[place(X, 'loras/x.safetensors')]))
    world.files['u/a'] = [(X, 1), (README, 1), ('unet/new.safetensors', 5)]

    async def main():
        await world.open()
        task = await world.send_kit()
        assert world.rows()['unet/new.safetensors'] == 'new.safetensors'
        assert world.box.box.props['caption'] == '1 file with a place of its own, 2 without: as set under "How"'
        assert not world.says('new since') and not world.says('since this kit')
        await world.close(task)
    asyncio.run(main())


def test_the_cache_layout_uses_no_place_keeps_them_in_the_dialog_and_saves_none(world):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick(X)
        await world.put('loras')
        await world.set(world.field(ui.radio), 'cache')
        assert not shown(world.box.table) and 'cache has its own places' in world.box.note.text
        assert '1 place chosen before is not used' in world.box.note.text
        (kit,) = await save(world, 'Cache')
        assert kit.layout == 'cache' and kit.overrides == []
        await world.set(world.field(ui.radio), 'keep')
        assert shown(world.box.table) and world.rows()[X] == 'loras/x.safetensors'
        await world.set(world.field(ui.radio), 'cache')
        await world.press(world.button('Send'))
        await task
        assert world.sent[-1]['mode'] == 'cache' and world.sent_files()[X] != 'loras/x.safetensors'
    asyncio.run(main())


def test_a_kit_saved_over_with_the_cache_layout_names_the_places_it_loses(world):
    kits.save(kits.Kit('Comfy', [A], 'flat', dest='/workspace/models', overrides=[place(X, 'loras/x.safetensors')]))

    async def main():
        await world.open()
        task = await world.send_kit()
        await world.set(world.field(ui.radio), 'cache')
        world.answers.append(False)
        (kit,) = await save(world, 'Comfy')
        assert 'the place chosen for 1 file' in world.asked[-1] and kit.overrides
        await world.close(task)
    asyncio.run(main())


def test_a_bucket_and_the_cache_layout_say_why_nothing_can_be_chosen(world):
    world.files['u/bucket'] = [('w.bin', 1)]

    async def main():
        task = await world.send_plain(vast.Source('bucket', 'u/bucket'))
        await world.open_box()
        await world.set(world.field(ui.radio), 'cache')
        assert 'cache has its own places' in world.box.note.text and shown(world.box.note)
        assert world.says('buckets cannot go into the Hugging Face cache', world.dialog)
        await world.close(task)
    asyncio.run(main())


@pytest.mark.parametrize('layout, advice', [
    ('keep', '"Save as kit" keeps it.'),
    ('cache', 'To keep it, choose another layout and then "Save as kit": a kit for the cache has no places.')])
def test_the_transfer_list_says_how_places_are_kept(world, layout, advice):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick(X)
        await world.put('loras')
        await world.set(world.field(ui.radio), layout)
        world.answers.append(False)
        await world.press(world.button('Add to transfer list'))
        assert world.asked[-1].endswith('would be lost. ' + advice)
        await world.close(task)
    asyncio.run(main())


@pytest.mark.parametrize('go_on', [True, False])
def test_the_transfer_list_says_that_places_do_not_travel(world, go_on):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick(X)
        await world.put('loras')
        world.answers.append(go_on)
        await world.press(world.button('Add to transfer list'))
        assert '1 place chosen' in world.asked[-1] and 'would be lost' in world.asked[-1]
        assert len(vast_page.BASKET) == int(go_on) and bool(world.send_dialogs()) is not go_on
        if not go_on:
            assert world.rows()[X] == 'loras/x.safetensors'
            await world.press(world.box.reset_all_btn)
            await world.press(world.button('Add to transfer list'))  # nothing to lose: nothing is asked
            assert len(world.asked) == 1 and len(vast_page.BASKET) == 1
        await asyncio.wait_for(task, 5)
    asyncio.run(main())


def test_a_kit_does_not_offer_the_transfer_list(world):
    kits.save(kits.Kit('Comfy', [A], 'flat', dest='/workspace/models', overrides=[place(X, 'loras/x.safetensors')]))

    async def main():
        await world.open()
        task = await world.send_kit()
        assert not world.buttons('Add to transfer list', world.dialog)
        await world.close(task)
    asyncio.run(main())


# ---------------------------------------------------------------- thousands of files

MANY = [(f'w/{i:05}.bin', 100_000 - i) for i in range(6000)]


def test_only_one_page_is_ever_in_the_browser(world):
    world.files['u/a'] = MANY

    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        table = world.box.table
        assert len(table.rows) == 25 and table.pagination['rowsNumber'] == 6000
        await world.ask(page=3, rowsPerPage=50)
        assert [r['name'] for r in table.rows][:2] == ['w/00100.bin', 'w/00101.bin'] and len(table.rows) == 50
        assert len(json.dumps(table._to_dict()['props'])) < 30_000
        await world.ask(page=1, sortBy='size', descending=False)
        assert table.rows[0]['name'] == 'w/05999.bin'
        await world.ask(page=999)
        assert table.rows[-1]['name'] == 'w/05999.bin' and table.pagination['page'] == 240  # the last there is
        await world.ask(rowsPerPage=0)  # "all" is not on offer
        assert len(table.rows) == 25
        await world.close(task)
    asyncio.run(main())


def test_what_the_browser_sends_and_draws(world):
    """The two parts of the table that only the browser runs."""
    async def main():
        task = await world.send_plain(A)
        table = world.box.table
        (request,) = [x for x in table._event_listeners.values() if x.type == 'request']
        asks = dict(re.findall(r'(\w+): (e\.pagination\.\w+)', request.js_handler))
        assert asks == {k: f'e.pagination.{k}' for k in ('page', 'sortBy', 'descending', 'rowsPerPage')}
        assert '{{ props.row.dest }}' in table.slots['body-cell-dest'].template
        assert '{{ props.row.name }}' in table.slots['body-cell-name'].template
        await world.close(task)
    asyncio.run(main())


def test_ticks_on_other_pages_stay_and_all_can_be_ticked(world):
    world.files['u/a'] = MANY

    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick('w/00000.bin')
        await world.ask(page=2)
        assert world.box.table.selected == []
        await world.tick('w/00025.bin', 'w/00026.bin')
        await world.tick('w/00026.bin', on=False)
        await world.ask(page=1)
        assert [r['name'] for r in world.box.table.selected] == ['w/00000.bin']
        await world.put('loras')
        assert {k[3] for k in world.box.chosen} == {'w/00000.bin', 'w/00025.bin'}
        await world.press(world.box.all_btn)
        await world.put('vae')
        assert len(world.box.chosen) == 6000 and set(world.box.chosen.values()) >= {'vae/00000.bin', 'vae/05999.bin'}
        await world.press(world.button('Send'))
        await task
        assert len(world.sent_files()) == 6000
    asyncio.run(main())


def test_a_ticked_file_that_the_filter_hides_is_not_moved(world):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        await world.tick(X, README)
        await world.set(world.field(ui.input, 'Skip files matching'), 'unet/*')
        assert world.box.ticks.text == '1 of 1 file ticked'
        await world.put('vae')
        await world.set(world.field(ui.input, 'Skip files matching'), '')
        assert world.rows() == {X: X, README: 'vae/readme.md'}
        await world.close(task)
    asyncio.run(main())


def test_a_tick_that_comes_late_means_no_other_file(world):
    """The browser ticked a row while the server took it away: its number stands for no file that is shown now."""
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        old = next(r['id'] for r in world.box.table.rows if r['name'] == X)
        await world.set(world.field(ui.input, 'Skip files matching'), 'unet/*')
        assert old not in {r['id'] for r in world.box.table.rows}
        table = world.box.table
        listener = next(x for x in table._event_listeners.values() if x.type == 'selection')
        with world.page.client:
            listener.handler(SimpleNamespace(args={'added': True, 'keys': [old], 'rows': [old]}, sender=table,
                                             client=world.page.client))
        assert not world.box.ticked
        await world.close(task)
    asyncio.run(main())


def test_nothing_planned_and_a_late_question_of_the_table(world):
    async def main():
        task = await world.send_plain(A)
        await world.open_box()
        world.box.show(None)
        await world.ask(page=1, sortBy='name')  # no error
        assert world.box.table.rows == [] and not shown(world.box.table)
        await world.close(task)
    asyncio.run(main())


def test_a_row_stays_where_it_is_when_its_place_changes(world):
    async def main():
        world.files['u/a'] = [('a.bin', 1), ('b.bin', 1), ('c.bin', 1)]
        task = await world.send_plain(A)
        await world.open_box()
        await world.ask(sortBy='dest')
        await world.tick('a.bin')
        await world.put('zz')
        assert list(world.rows()) == ['a.bin', 'b.bin', 'c.bin']
        await world.ask(sortBy='dest', descending=True)
        assert list(world.rows())[0] == 'a.bin'
        await world.close(task)
    asyncio.run(main())
