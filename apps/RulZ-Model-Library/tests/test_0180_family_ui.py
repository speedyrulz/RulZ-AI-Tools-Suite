"""0.18.0 in the page: "Base model and kind" in the detail panel of both looks, its two selects, the banner of a choices
file that cannot be read, and the places that show the clean name. A fake Library, then the real one."""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import overrides
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from rulz_model_library.ui import app_page, common, inbox_tab, library_tab
from test_030_f10_ui import Toasts
from test_030_wiring_ui import click
from test_060_ui import all_buttons, find_button, labels
from test_090_ui import until
from test_fileops_service import no_real_detection  # noqa: F401
from test_ui_actions import WIN_KEY, _page
from test_ui_new_look import open_page
from test_ui_pages import FakeLibrary

BOTH_LOOKS = ('old', 'new')
HOSTILE = '<img src=x onerror=alert(1)>'


class LibFamily(FakeLibrary):
    def __init__(self, look: str = 'old') -> None:
        super().__init__()
        self._settings.ui = look
        self.rev = 1
        self.family_calls: list[tuple[str, dict]] = []
        self.refuse = ''
        self.state = {'state': 'ok', 'detail': '', 'read_only': False, 'backup_ok': True}
        self.notice_list: list[dict] = []
        self.restored = 0
        rec = self.file(WIN_KEY)
        rec.update(hash_state='done', sha256='c' * 64, override_ok=True, kind_auto=rec['kind'], kind_from='folder',
                   base_model='FLUX.1 dev', base_model_auto='FLUX.1 dev', base_model_from='modelspec',
                   base_model_raw='flux-1-dev/lora', meta={'ss_network_dim': '16', 'rz_v': 1, 'rz_family': 'FLUX.1'})

    def view_version(self) -> tuple:
        return (self.rev,)

    def set_override(self, key: str, kind: str | None = None, base_model: str | None = None) -> dict:
        given = {k: v for k, v in (('kind', kind), ('base_model', base_model)) if v is not None}
        self.family_calls.append((key, given))
        if self.refuse:
            raise ValueError(self.refuse)
        rec = self.file(key)
        for field, value in given.items():
            rec[field] = value or rec[field + '_auto']
            rec[field + '_from'] = 'you' if value else ('folder' if field == 'kind' else 'modelspec')
        self.rev += 1
        return dict(given)

    def family_choices(self) -> list[str]:
        return ['FLUX.1 dev', 'SDXL']

    def overrides_status(self) -> dict:
        return dict(self.state)

    def notices(self) -> list[dict]:
        return list(self.notice_list)

    def restore_overrides_backup(self) -> None:
        self.restored += 1
        self.notice_list = []


async def _open(user: Any, lib: LibFamily) -> Any:
    h = await (open_page if lib._settings.ui == 'new' else _page)(user, lib)
    h['page'].library_tab.select_file(WIN_KEY)
    return h


def selects(tab: Any) -> dict[str, Any]:
    return {e.props.get('label'): e for e in tab._detail_box.descendants() if isinstance(e, ui.select)}


def emit(el: Any, event: str) -> None:
    for listener in list(el._event_listeners.values()):
        if listener.type in (event, event.replace('-s', 'S').replace('-h', 'H')):
            el._handle_event({'listener_id': listener.id, 'args': {}})


def test_every_kind_that_can_be_set_has_a_label() -> None:
    assert set(overrides.KINDS) <= set(common.KIND_LABELS)
    assert common.kind_label('ipadapter') == 'IP-Adapter'
    assert common.kind_label('latent_upscaler') == 'Latent upscaler'


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_the_section_says_the_values_where_they_come_from_and_hides_our_own_keys(look) -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _open(user, LibFamily(look))
            tab = h['page'].library_tab
            said = labels(tab._detail_box)
            boxes = selects(tab)
            assert boxes['Base model'].options[''] == 'Automatic (FLUX.1 dev)' and boxes['Base model'].value == ''
            assert boxes['Base model'].props.get('new-value-mode') == 'add-unique'
            assert boxes['Kind'].options[''] == 'Automatic (LoRA)' and boxes['Kind'].value == ''
            assert boxes['Kind'].options['ipadapter'] == 'IP-Adapter'
            assert all(b.enabled for b in boxes.values())
            for line in ('Base model and kind', "From the file's header", 'From the folder',
                         'In the file: flux-1-dev/lora'):
                assert line in said
            assert 'rz_v' not in said and 'rz_family' not in said and 'ss_network_dim' in said
            if look == 'new':
                fold = [e for e in tab._detail_box.descendants() if isinstance(e, ui.expansion)]
                assert fold[0]._props.get('label') == 'Header metadata (1)'
            else:
                assert 'Header metadata (1)' in said
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


@pytest.mark.parametrize('source,line', [('civitai', 'From Civitai'), ('layers', 'From the layer names'),
                                         ('run', 'From the linked Trainer run'), ('you', 'Set by you'),
                                         ('raw', "From the file's header"), ('', 'Nothing says which.')])
def test_each_source_has_its_line(source, line) -> None:
    async def _run() -> None:
        lib = LibFamily()
        lib.file(WIN_KEY).update(base_model_from=source)
        async with user_simulation() as user:
            h = await _open(user, lib)
            assert line in labels(h['page'].library_tab._detail_box)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_long_automatic_name_is_cut_and_untrusted_text_stays_text() -> None:
    async def _run() -> None:
        lib = LibFamily()
        lib.file(WIN_KEY).update(base_model=HOSTILE, base_model_auto=HOSTILE + 'x' * 200, base_model_from='raw',
                                 base_model_raw=HOSTILE + 'x' * 200)
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            auto = selects(tab)['Base model'].options['']
            assert auto.startswith('Automatic (' + HOSTILE) and auto.endswith('...)') and len(auto) < 75
            assert not [e for e in tab._detail_box.descendants() if isinstance(e, ui.html)]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_a_choice_is_saved_at_once_with_only_that_field(look) -> None:
    async def _run() -> None:
        lib = LibFamily(look)
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab

            async def pick(label: str, value: str) -> None:
                box = selects(tab)[label]
                box.set_value(value)
                await until(lambda: selects(tab)[label] is not box)  # saved, and the panel drawn again

            await pick('Base model', 'SDXL')
            assert lib.family_calls == [(WIN_KEY, {'base_model': 'SDXL'})]
            assert 'Set by you' in labels(tab._detail_box) and selects(tab)['Base model'].value == 'SDXL'
            await pick('Kind', 'vae')
            await pick('Base model', '')  # automatic again
            assert lib.family_calls[1:] == [(WIN_KEY, {'kind': 'vae'}), (WIN_KEY, {'base_model': ''})]
            assert selects(tab)['Kind'].value == 'vae' and selects(tab)['Base model'].value == ''
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_refused_name_is_said_once_and_the_select_goes_back(monkeypatch) -> None:
    async def _run() -> None:
        lib = LibFamily()
        lib.refuse = 'A base model name can be at most 60 characters long.'
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            toasts = Toasts(monkeypatch, library_tab)
            box = selects(tab)['Base model']
            typed = 'y' * 61
            box.options[typed] = typed  # what typing and Enter does to the list
            box.set_value(typed)
            await until(lambda: toasts.err)
            await until(lambda: selects(tab)['Base model'] is not box)
            await asyncio.sleep(0.2)
            assert toasts.err == [lib.refuse] and len(lib.family_calls) == 1
            assert selects(tab)['Base model'].value == '' and typed not in selects(tab)['Base model'].options
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


@pytest.mark.parametrize('case', ['not hashed', 'read-only'])
def test_the_selects_are_off_with_the_reason(case) -> None:
    async def _run() -> None:
        lib = LibFamily()
        if case == 'not hashed':
            lib.file(WIN_KEY).update(override_ok=False, hash_state='none', sha256=None)
            why = 'Hash this file first: the base model and kind you set belong to the content of a file.'
        else:
            lib.state.update(read_only=True, detail='The file is damaged.')
            why = 'The base models and kinds you set are read-only this time: The file is damaged.'
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            assert [b.enabled for b in selects(tab).values()] == [False, False]
            assert why in labels(tab._detail_box)
            tips = [e.text for e in tab._detail_box.descendants() if isinstance(e, ui.tooltip)]
            assert tips.count(why) == 2
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


@pytest.mark.parametrize('event', ['focus', 'popup-show'])
def test_the_poll_does_not_replace_a_select_the_user_is_in(event, monkeypatch) -> None:
    async def _run() -> None:
        monkeypatch.setattr(library_tab, 'BLUR_WAIT', 0.05)
        lib = LibFamily()
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            box = selects(tab)['Base model']
            emit(box, event)
            lib.file(WIN_KEY)['base_model_from'] = 'civitai'  # something changed meanwhile
            tab.refresh_detail(force=False)
            tab.set_busy(True)
            assert selects(tab)['Base model'] is box
            emit(box, 'blur' if event == 'focus' else 'popup-hide')
            await until(lambda: selects(tab)['Base model'] is not box)  # drawn once the user has left
            assert 'From Civitai' in labels(tab._detail_box)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


@pytest.mark.parametrize('field', ['kind', 'base_model'])
def test_a_filter_whose_value_is_gone_is_dropped(field) -> None:
    async def _run() -> None:
        lib = LibFamily()
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            setattr(tab, field, 'gone since')
            tab.refresh()
            assert getattr(tab, field) == '' and tab._table.rows
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_filter_is_kept_while_a_scan_fills_the_list() -> None:
    async def _run() -> None:
        lib = LibFamily()
        scan = dict(lib.scan_status(), running=True)
        lib.scan_status = lambda: dict(scan)
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            tab.base_model, tab.kind = 'Qwen-Image', 'gligen'
            tab._render_chips()
            assert (tab.base_model, tab.kind) == ('Qwen-Image', 'gligen')
            assert tab._base_select.value == 'Qwen-Image'  # in view, so it can be taken off
            assert tab._base_select.options['Qwen-Image'] == 'Qwen-Image (0)'
            scan['running'] = False
            tab._render_chips()
            assert (tab.base_model, tab.kind) == ('', '')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_second_pick_while_the_first_is_being_saved_is_kept() -> None:
    class Slow(LibFamily):
        def set_override(self, key, kind=None, base_model=None):
            time.sleep(0.3)
            return super().set_override(key, kind, base_model)

    async def _run() -> None:
        lib = Slow()
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            box = selects(tab)['Base model']
            box.set_value('SDXL')
            await asyncio.sleep(0.05)
            box.set_value('')
            await until(lambda: len(lib.family_calls) == 2)
            assert [c[1] for c in lib.family_calls] == [{'base_model': 'SDXL'}, {'base_model': ''}]
            await until(lambda: selects(tab)['Base model'] is not box)
            assert selects(tab)['Base model'].value == ''
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_kind_picked_while_the_base_model_is_being_saved_stays_in_view() -> None:
    class Slow(LibFamily):
        def set_override(self, key, kind=None, base_model=None):
            time.sleep(0.3)
            return super().set_override(key, kind, base_model)

    async def _run() -> None:
        lib = Slow()
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            first = selects(tab)
            first['Base model'].set_value('SDXL')
            first['Kind'].set_value('vae')
            await until(lambda: len(lib.family_calls) == 1 and lib.file(WIN_KEY)['base_model'] == 'SDXL')
            await asyncio.sleep(0.1)
            assert selects(tab)['Kind'].value == 'vae'
            await until(lambda: selects(tab)['Kind'] is not first['Kind'])
            assert (selects(tab)['Kind'].value, selects(tab)['Base model'].value) == ('vae', 'SDXL')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_filter_is_kept_while_the_library_has_nothing_yet() -> None:
    async def _run() -> None:
        lib = LibFamily()
        async with user_simulation() as user:
            h = await _open(user, lib)
            tab = h['page'].library_tab
            lib._records = []
            tab.base_model = 'SDXL'
            tab.refresh()
            assert tab.base_model == 'SDXL'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_the_banner_offers_the_clean_backup(look, monkeypatch) -> None:
    async def _run() -> None:
        lib = LibFamily(look)
        lib.notice_list = [{'id': 'overrides-problem', 'kind': 'warn', 'state': 'damaged', 'detail': 'It is damaged.',
                            'backup_ok': True}]
        async with user_simulation() as user:
            h = await _open(user, lib)
            toasts = Toasts(monkeypatch, app_page)
            box = h['page']._notice_box
            assert 'could not be read; they are read-only' in labels(box) and 'It is damaged.' in labels(box)
            click(find_button(box, 'Use the backup'))
            await until(lambda: toasts.ok)
            assert lib.restored == 1 and not all_buttons(box)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_inbox_shows_the_clean_name_before_civitais_own() -> None:
    row = {'kind': 'lora', 'base_model': 'FLUX.1 dev', 'civitai': {'model': 'M', 'base_model': 'Flux.1 D'}}
    assert inbox_tab.InboxTab._kind_text(row) == 'M · FLUX.1 dev'


@pytest.mark.parametrize('look', BOTH_LOOKS)
def test_with_the_real_library_a_choice_reaches_the_table_and_the_filter(tmp_path, make_st, look,
                                                                         no_real_detection) -> None:
    async def _run() -> None:
        loras = tmp_path / 'models' / 'loras'
        loras.mkdir(parents=True)
        path = make_st(loras / 'a.safetensors', metadata={'modelspec.architecture': 'flux-1-dev/lora'})
        roots = [Root('a', 'Models', 'win', str(tmp_path / 'models'), 'comfyui')]
        lib = Library(Settings(roots=roots, hash_auto=False, ui=look), data_dir=tmp_path / 'data')
        try:
            await until(lib._ready.is_set, 30)
            await until(lambda: not lib.action_status()['running'], 30)
            lib.rescan()
            await until(lambda: not lib.scan_status()['running'] and lib.files(), 30)
            lib.start_hashing()
            await until(lambda: lib.files()[0]['override_ok'], 30)
            key = lib.files()[0]['key']
            async with user_simulation() as user:
                h = await (open_page if look == 'new' else _page)(user, lib)
                tab = h['page'].library_tab
                tab.select_file(key)
                assert selects(tab)['Base model'].options[''] == 'Automatic (FLUX.1 dev)'
                selects(tab)['Base model'].set_value('SDXL')
                await until(lambda: tab._table.rows[0]['base_model'] == 'SDXL')
                selects(tab)['Kind'].set_value('ipadapter')
                await until(lambda: tab._table.rows[0]['kind_display'] == 'IP-Adapter')
                assert lib.file(key)['base_model_from'] == 'you' and lib.file(key)['kind_from'] == 'you'
                said = labels(tab._detail_box)
                assert 'Set by you' in said and 'In the file: flux-1-dev/lora' in said
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                assert overrides.OverridesStore(tmp_path / 'data').get(sha)['base_model'] == 'SDXL'
                h['client'].__exit__(None, None, None)
        finally:
            lib.close()

    asyncio.run(_run())
