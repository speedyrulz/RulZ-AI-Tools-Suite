"""UI smoke and interaction tests using a fake Library implementation."""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass, field
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import (
    ModelLibraryPage,
    common,
    duplicates_tab,
    library_tab,
    problems_tab,
    register_pages,
    settings_tab,
    theme,
)


@dataclass
class FakeRoot:
    id: str
    label: str
    side: str
    path: str
    kind: str
    enabled: bool = True
    detected: bool = True


@dataclass
class FakeSettings:
    host: str = '127.0.0.1'
    port: int = 8785
    dark: bool = True
    wsl_distro: str = ''
    roots: list[FakeRoot] = field(default_factory=list)
    hash_auto: bool = True
    civitai_auto: bool = False
    holding_days: int = 30
    ui: str = 'old'  # 0.12.0: the look


class FakeLibrary:
    """In-memory fake matching the Library contract in docs/contract.md."""

    def __init__(self) -> None:
        self._roots = [
            FakeRoot(
                id='wsl-comfyui',
                label='ComfyUI models (WSL)',
                side='wsl',
                path='/home/user/ComfyUI/models',
                kind='comfyui',
            ),
            FakeRoot(
                id='win-llm',
                label='LLM Suite models',
                side='win',
                path=r'C:\LLM',
                kind='llm',
            ),
        ]
        self._settings = FakeSettings(roots=list(self._roots))
        self._active_distro = 'Ubuntu'
        self._started_with = ''
        self._records: list[dict[str, Any]] = [
            {
                'key': 'wsl:/home/user/ComfyUI/models/loras/style_v1.safetensors',
                'side': 'wsl',
                'path': '/home/user/ComfyUI/models/loras/style_v1.safetensors',
                'name': 'style_v1.safetensors',
                'folder': '/home/user/ComfyUI/models/loras',
                'root_id': 'wsl-comfyui',
                'root_label': 'ComfyUI models (WSL)',
                'rel': 'loras/style_v1.safetensors',
                'size': 157_286_400,
                'mtime': 1733000000.0,
                'format': 'safetensors',
                'kind': 'lora',
                'base_model': 'FLUX.2 Klein 9B',
                'meta': {'ss_base_model_version': 'FLUX.2 Klein 9B', 'ss_network_dim': '16'},
                'tensors': 312,
                'header_ok': True,
                'error': '',
                'is_link': False,
                'real_path': '/home/user/ComfyUI/models/loras/style_v1.safetensors',
                'sha256': 'a' * 64,
                'hash_state': 'done',
                'hf': None,
                'civitai': {
                    'model': 'Style V1',
                    'version': 'v1.0',
                    'base_model': 'FLUX.2 Klein 9B',
                    'url': 'https://civitai.com/models/1?modelVersionId=2',
                    'checked_at': 1733000100.0,
                },
                'run': {
                    'run_id': 'run-42',
                    'job': 'style_v1_train',
                    'started': 1732990000.0,
                    'trigger_word': 'stlv1',
                    'arch': 'flux',
                    'how': 'folder',
                },
                'flags': ['duplicate'],
                'actions_allowed': False,
            },
            {
                'key': r'win:C:\LLM\style_v1_copy.safetensors',
                'side': 'win',
                'path': r'C:\LLM\style_v1_copy.safetensors',
                'name': 'style_v1_copy.safetensors',
                'folder': r'C:\LLM',
                'root_id': 'win-llm',
                'root_label': 'LLM Suite models',
                'rel': 'style_v1_copy.safetensors',
                'size': 157_286_400,
                'mtime': 1733000200.0,
                'format': 'safetensors',
                'kind': 'lora',
                'base_model': 'FLUX.2 Klein 9B',
                'meta': {},
                'tensors': 312,
                'header_ok': True,
                'error': '',
                'is_link': False,
                'real_path': r'C:\LLM\style_v1_copy.safetensors',
                'sha256': 'a' * 64,
                'hash_state': 'done',
                'hf': None,
                'civitai': None,
                'run': None,
                'flags': ['duplicate'],
                'actions_allowed': False,
            },
            {
                'key': r'win:C:\LLM\broken.gguf',
                'side': 'win',
                'path': r'C:\LLM\broken.gguf',
                'name': 'broken.gguf',
                'folder': r'C:\LLM',
                'root_id': 'win-llm',
                'root_label': 'LLM Suite models',
                'rel': 'broken.gguf',
                'size': 4_294_967_296,
                'mtime': 1733000300.0,
                'format': 'gguf',
                'kind': 'llm',
                'base_model': '',
                'meta': {},
                'tensors': None,
                'header_ok': False,
                'error': 'Invalid GGUF magic header',
                'is_link': False,
                'real_path': r'C:\LLM\broken.gguf',
                'sha256': None,
                'hash_state': 'none',
                'hf': {
                    'repo': 'org/test-llm',
                    'file': 'broken.gguf',
                    'expected_sha256': 'b' * 64,
                    'ok': False,
                },
                'civitai': None,
                'run': None,
                'flags': ['damaged?', 'hash mismatch'],
                'actions_allowed': False,
            },
        ]
        self._scan = {'running': False, 'root': '', 'files': 3, 'errors': [], 'finished_at': 1733000500.0}
        self._hash = {
            'running': False,
            'paused': False,
            'current': '',
            'done_bytes': 0,
            'total_bytes': 0,
            'queue': 0,
            'errors': [],
        }
        self.calls: list[tuple[str, Any]] = []
        self._act: dict[str, Any] = {'running': False, 'op': '', 'name': '', 'phase': '', 'done': 0, 'total': 0,
                                     'message': '', 'error': '', 'error_code': '', 'last': None}
        self._held: list[dict[str, Any]] = []
        self.plan: dict[str, Any] = {'ok': True, 'refusal': '', 'target': '', 'cross': False, 'needs_hash': False,
                                     'warnings': [], 'fingerprint': 'fp-1',
                                     'files': [{'path': '/x/a.safetensors', 'size': 100, 'model': True}]}
        self.refuse_start = ''
        self.refuse_changed = 0  # this many starts are refused as 'changed' (the files changed since the plan)
        self.fingerprints: list[Any] = []

    def plan_action(self, op: str, key: str = '', new_name: str = '', root_id: str = '', folder: str = '',
                    entry: str = '') -> dict[str, Any]:
        self.calls.append(('plan_action', (op, key, new_name, root_id, folder, entry)))
        return dict(self.plan)

    def _start(self, op: str, *args: Any, fingerprint: Any = None) -> None:
        self.fingerprints.append((op, fingerprint))
        if self.refuse_changed:
            self.refuse_changed -= 1
            err = ValueError('The files changed since you looked: check the new list and confirm again.')
            err.code = 'changed'  # type: ignore[attr-defined]
            raise err
        if self.refuse_start:
            raise ValueError(self.refuse_start)
        self.calls.append((op, args))
        self._act.update(running=True, op=op, name='x')

    def rename(self, key: str, new_name: str, fingerprint: Any = None) -> None:
        self._start('rename', key, new_name, fingerprint=fingerprint)

    def move(self, key: str, root_id: str, folder: str, fingerprint: Any = None) -> None:
        self._start('move', key, root_id, folder, fingerprint=fingerprint)

    def delete(self, key: str, fingerprint: Any = None) -> None:
        self._start('delete', key, fingerprint=fingerprint)

    def restore(self, entry: str, new_name: str = '', fingerprint: Any = None) -> None:
        self._start('restore', entry, new_name, fingerprint=fingerprint)

    def empty(self, entries: list[str], fingerprint: Any = None) -> None:
        self._start('empty', list(entries), fingerprint=fingerprint)

    def held(self) -> list[dict[str, Any]]:
        self.calls.append(('held', None))
        return list(self._held)

    def action_status(self) -> dict[str, Any]:
        return dict(self._act)

    def cancel_action(self) -> None:
        self.calls.append(('cancel_action', None))

    def settings(self) -> FakeSettings:
        return self._settings

    def save_settings(self, s: FakeSettings) -> None:
        self._settings = s
        self._roots = list(s.roots)
        self.calls.append(('save_settings', s))

    def update_settings(self, **changes: Any) -> None:
        self.save_settings(dataclasses.replace(self._settings, **changes))

    def set_wsl_distro(self, name: str) -> None:
        self.calls.append(('set_wsl_distro', name))
        self.update_settings(wsl_distro=name)

    def set_root_enabled(self, root_id: str, enabled: bool) -> None:
        roots = [dataclasses.replace(r, enabled=enabled) if r.id == root_id else r for r in self._roots]
        self.save_settings(dataclasses.replace(self._settings, roots=roots))

    def add_detected_roots(self, found: list[FakeRoot]) -> int:
        self.save_settings(dataclasses.replace(self._settings, roots=list(self._roots) + list(found)))
        return len(found)

    def roots(self) -> list[FakeRoot]:
        return list(self._roots)

    def detect_roots(self) -> list[FakeRoot]:
        self.calls.append(('detect_roots', None))
        return [
            FakeRoot(id='win-hf', label='Hugging Face cache', side='win', path=r'C:\hf\hub', kind='hf_cache'),
        ]

    def add_root(self, side: str, path: str, label: str = '') -> FakeRoot:
        if 'missing' in path:
            raise ValueError('Folder does not exist')
        r = FakeRoot(
            id=f'custom-{len(self._roots) + 1}',
            label=label or path,
            side=side,
            path=path,
            kind='custom',
            detected=False,
        )
        self._roots.append(r)
        self._settings.roots = list(self._roots)
        self.calls.append(('add_root', (side, path, label)))
        return r

    def remove_root(self, root_id: str) -> None:
        self._roots = [r for r in self._roots if r.id != root_id]
        self._settings.roots = list(self._roots)
        self.calls.append(('remove_root', root_id))

    def wsl_distros(self) -> list[str]:
        return ['Ubuntu', 'Ubuntu-24.04']

    def active_distro(self) -> str:
        return self._active_distro

    def distro_restart_needed(self) -> bool:
        return self._settings.wsl_distro != self._started_with

    def rescan(self, root_ids: list[str] | None = None) -> None:
        self._scan['running'] = True
        self._scan['root'] = 'ComfyUI models (WSL)'
        self.calls.append(('rescan', root_ids))

    def scan_status(self) -> dict[str, Any]:
        return dict(self._scan)

    def files(
        self,
        search: str = '',
        root_id: str = '',
        kind: str = '',
        base_model: str = '',
        flag: str = '',
        linked_only: bool = False,
    ) -> list[dict[str, Any]]:
        out = []
        q = search.lower()
        for r in self._records:
            if q and q not in r['name'].lower() and q not in r['path'].lower() and q not in r['base_model'].lower():
                continue
            if root_id and r['root_id'] != root_id:
                continue
            if kind and r['kind'] != kind:
                continue
            if base_model and r['base_model'] != base_model:
                continue
            if flag and flag not in r['flags']:
                continue
            if linked_only and not r['run']:
                continue
            out.append(r)
        return out

    def file(self, key: str) -> dict[str, Any] | None:
        for r in self._records:
            if r['key'] == key:
                return r
        return None

    def facets(self) -> dict[str, dict[str, int]]:
        kinds: dict[str, int] = {}
        bases: dict[str, int] = {}
        roots: dict[str, int] = {}
        flags: dict[str, int] = {}
        for r in self._records:
            kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
            if r['base_model']:
                bases[r['base_model']] = bases.get(r['base_model'], 0) + 1
            roots[r['root_id']] = roots.get(r['root_id'], 0) + 1
            for f in r['flags']:
                flags[f] = flags.get(f, 0) + 1
        return {'kinds': kinds, 'base_models': bases, 'roots': roots, 'flags': flags}

    def totals(self) -> dict[str, int]:
        return {
            'files': len(self._records),
            'bytes': sum(r['size'] for r in self._records),
            'hashed': sum(1 for r in self._records if r['hash_state'] == 'done'),
            'duplicate_bytes': 157_286_400,
        }

    def duplicates(self) -> list[dict[str, Any]]:
        dups = [r for r in self._records if r['sha256'] == 'a' * 64]
        return [
            {
                'sha256': 'a' * 64,
                'size': 157_286_400,
                'count': len(dups),
                'wasted': 157_286_400 * (len(dups) - 1),
                'files': dups,
            }
        ]

    def problems(self) -> list[dict[str, Any]]:
        return [r for r in self._records if any(f != 'duplicate' for f in r['flags'])]

    def start_hashing(self, keys: list[str] | None = None) -> None:
        self._hash['running'] = True
        self._hash['paused'] = False
        self._hash['current'] = 'broken.gguf'
        self._hash['done_bytes'] = 1_073_741_824
        self._hash['total_bytes'] = 4_294_967_296
        self._hash['queue'] = 1
        self.calls.append(('start_hashing', keys))

    def pause_hashing(self) -> None:
        self._hash['paused'] = True
        self.calls.append(('pause_hashing', None))

    def hash_status(self) -> dict[str, Any]:
        return dict(self._hash)

    def civitai_lookup(self, key: str) -> dict[str, Any]:
        self.calls.append(('civitai_lookup', key))
        rec = self.file(key)
        if not rec or not rec.get('sha256'):
            raise ValueError('File is not hashed yet')
        res = {
            'model': 'Looked Up Model',
            'version': 'v2',
            'base_model': 'FLUX.2 Klein 9B',
            'url': 'https://civitai.com/models/99',
            'checked_at': 1733000999.0,
        }
        rec['civitai'] = res
        return res

    def civitai_lookup_all(self) -> None:
        self.calls.append(('civitai_lookup_all', None))

    def open_folder(self, key: str) -> None:
        self.calls.append(('open_folder', key))

    def windows_path(self, key: str) -> str:
        rec = self.file(key)
        if not rec:
            return ''
        if rec['side'] == 'wsl':
            return r'\\wsl.localhost\Ubuntu' + rec['path'].replace('/', '\\')
        return rec['path']

    def close(self) -> None:
        self.calls.append(('close', None))


def test_formatters_and_labels() -> None:
    assert common.fmt_size(0) == '0 B'
    assert common.fmt_size(157_286_400) == '150.0 MB'
    assert common.fmt_size(4_294_967_296) == '4.0 GB'
    assert common.fmt_size(None) == ''
    assert len(common.fmt_date(1733000000.0)) == 16
    assert common.fmt_date(None) == ''

    assert common.flag_label('damaged?') == 'Damaged?'
    assert common.flag_label('copies differ') == 'Copies differ'
    assert common.flag_label('hash mismatch') == 'Hash mismatch'
    assert common.flag_label('duplicate') == 'Duplicate'

    assert common.hash_state_label('done') == 'Hashed'
    assert common.hash_state_label('none') == 'Not hashed'
    assert common.kind_label('lora') == 'LoRA'
    assert common.kind_label('diffusion_model') == 'Diffusion model'


def test_table_row_conversion() -> None:
    lib = FakeLibrary()
    row = library_tab._to_row(lib._records[0])
    assert row['name'] == 'style_v1.safetensors'
    assert row['kind_display'] == 'LoRA'
    assert row['size_display'] == '150.0 MB'
    assert row['hash_display'] == 'Hashed'
    assert row['run_display'] == 'style_v1_train'
    assert row['flags_display'] == 'Duplicate'


def test_full_page_renders_and_interacts() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            theme.setup()
            page_holder: dict[str, ModelLibraryPage] = {}

            @ui.page('/')
            def _test_index() -> None:
                page = ModelLibraryPage(lib)
                page_holder['page'] = page
                page_holder['client'] = ui.context.client
                page.build()

            await user.open('/')

            # Header and tabs present
            await user.should_see('AI TOOLS SUITE')
            await user.should_see('Model Library')
            await user.should_see('Rescan')
            await user.should_see('Hash all')
            await user.should_see('Library')
            await user.should_see('Duplicates')
            await user.should_see('Problems')
            await user.should_see('Settings')

            # Totals line and safety messages present
            await user.should_see('3 files')
            await user.should_see('Delete this copy sends it to the holding folder on its drive.')
            await user.should_see("Only the file's SHA-256 is sent to civitai.com.")

            page = page_holder['page']
            # Handlers called directly (not through a click) need the page's client as their context in NiceGUI 4.
            page_holder['client'].__enter__()

            # Select a file and inspect detail panel
            page.library_tab.select_file(lib._records[0]['key'])
            await user.should_see('Style V1')
            await user.should_see('stlv1')
            await user.should_see('ss_network_dim')

            # Filter by linked_only
            page.library_tab._toggle_linked()
            assert len(page.library_tab._table.rows) == 1
            page.library_tab._clear_filters()
            assert len(page.library_tab._table.rows) == 3

            # Trigger rescan and verify progress strip updates
            page._on_rescan()
            assert ('rescan', None) in lib.calls
            assert page._progress_card.visible is True

            # Finish scan, start hashing, then pause
            lib._scan['running'] = False
            page.poll_status()
            page._on_hash_toggle()
            assert ('start_hashing', None) in lib.calls
            assert page._progress_card.visible is True
            page._on_hash_toggle()
            assert ('pause_hashing', None) in lib.calls

            # Theme toggle persists via Settings.dark
            assert lib.settings().dark is True
            await page.look.toggle()  # saved off the event loop (audit B18)
            assert lib.settings().dark is False
            assert any(c[0] == 'save_settings' for c in lib.calls)

            # Settings tab: add folder and detect folders
            page.settings_tab._path_input.value = r'C:\CustomModels'
            page.settings_tab._label_input.value = 'Custom'
            await page.settings_tab._add_folder()
            assert any(c[0] == 'add_root' for c in lib.calls)

            await page.settings_tab._detect_folders()
            assert ('detect_roots', None) in lib.calls
            page_holder['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_register_pages_smoke() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            register_pages(lib)
            await user.open('/')
            await user.should_see('Model Library')
            await user.should_see('Select a model file')

    asyncio.run(_run())


def test_settings_distro_dropdown_follows_the_background_list_saves_a_copy_and_shows_the_restart_note() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        listed: list[str] = []
        lib.wsl_distros = lambda: list(listed)  # type: ignore[method-assign]
        async with user_simulation() as user:
            theme.setup()
            holder: dict[str, Any] = {}

            @ui.page('/')
            def _p() -> None:
                holder['look'] = theme.PageLook(lib)
                tab = settings_tab.SettingsTab(lib, holder['look'])
                holder['tab'] = tab
                holder['client'] = ui.context.client
                tab.build()

            await user.open('/')
            tab = holder['tab']
            holder['client'].__enter__()
            assert list(tab._distro_select.options) == ['']  # the lookup has not finished
            assert tab._distro_timer is not None
            listed.extend(['Ubuntu', 'Debian'])  # the background lookup arrives
            tab._poll_distros()
            assert list(tab._distro_select.options) == ['', 'Ubuntu', 'Debian']
            assert tab._distro_timer is None  # no more polling once the list is there
            assert not any(c[0] == 'save_settings' for c in lib.calls)  # refreshing the options saved nothing
            # a change the library cannot save: the dropdown goes back to what is saved
            def refuse(name: str) -> None:
                raise ValueError('disk full')

            real_save = lib.set_wsl_distro
            lib.set_wsl_distro = refuse  # type: ignore[method-assign]
            tab._distro_select.value = 'Debian'  # the dropdown's own change handler runs
            await asyncio.sleep(0.5)
            assert (tab._distro_select.value or '') == '' and lib.settings().wsl_distro == ''
            assert tab._distro_note.visible is False
            # a saved change: the live settings object is not edited in place, and the restart note appears
            live = lib.settings()
            lib.set_wsl_distro = real_save  # type: ignore[method-assign]
            await tab._save_wsl_distro('Debian')
            assert live.wsl_distro == '' and lib.settings().wsl_distro == 'Debian' and lib.settings() is not live
            assert tab._distro_note.visible is True
            assert 'Restart RulZ Model Library to use this distro.' in tab._distro_note.text
            # back to the distro in use: the note goes away
            await tab._save_wsl_distro('')
            assert tab._distro_note.visible is False
            holder['client'].__exit__(None, None, None)

    asyncio.run(_run())
