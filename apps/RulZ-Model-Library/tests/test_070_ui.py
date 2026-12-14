"""0.7.0 in the page: the "Used by" lines in the detail panel, the Never used chip, Check a workflow (the dialog and its
upload), and the Workflow folders section of Settings. NiceGUI user simulation, fake Library."""
from __future__ import annotations

import asyncio
import dataclasses
import threading
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import library_tab, settings_tab
from test_030_f10_ui import Toasts
from test_030_wiring_ui import click
from test_060_ui import all_buttons, find_button, labels
from test_ui_actions import WIN_KEY, _page
from test_ui_pages import FakeLibrary

WSL_KEY = 'wsl:/home/user/ComfyUI/models/loras/style_v1.safetensors'


@dataclasses.dataclass
class WF:
    id: str
    label: str
    side: str
    path: str
    enabled: bool = True
    detected: bool = True


USED = [{'workflow': 'Alpha', 'side': 'win', 'path': r'C:\w\Alpha.json', 'folder_id': 'wf-1', 'match': 'yes'},
        {'workflow': 'Beta', 'side': 'wsl', 'path': '/w/Beta.json', 'folder_id': 'wf-1', 'match': 'possible'}]

CHECK = {
    'ok': True, 'name': 'mine.json', 'kind': 'ui', 'error': '', 'have': 2, 'missing': 1,
    'items': [
        {'name': 'flux/style.safetensors', 'node': 'LoraLoader', 'directory': 'loras', 'url': '', 'status': 'have',
         'have': [{'key': WSL_KEY, 'name': 'style.safetensors', 'side': 'wsl',
                   'path': '/home/user/ComfyUI/models/loras/flux/style.safetensors', 'match': 'yes'}],
         'not_same_place': False, 'links': []},
        {'name': 'near.safetensors', 'node': 'VAELoader', 'directory': 'vae', 'url': '', 'status': 'possible',
         'have': [{'key': WIN_KEY, 'name': 'near.safetensors', 'side': 'win', 'path': r'C:\LLM\near.safetensors',
                   'match': 'possible'}], 'not_same_place': True, 'links': []},
        {'name': 'ghost.safetensors', 'node': 'CheckpointLoaderSimple', 'directory': 'checkpoints', 'url': '',
         'status': 'missing', 'have': [], 'not_same_place': False,
         'links': [{'label': 'Search on Civitai', 'url': 'https://civitai.com/search/models?query=ghost'},
                   {'label': 'Search on Hugging Face', 'url': 'https://huggingface.co/models?search=ghost'}]}],
}


class Lib70(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self.never_calls: list[Any] = []
        self.never_count: int | None = 1
        self.check_calls: list[Any] = []
        self.check_threads: list[int] = []
        self.check_result: dict[str, Any] = CHECK
        self.check_error = ''
        self.folders: list[WF] = [WF('wf-1', 'ComfyUI workflows (WSL)', 'wsl', '/home/user/ComfyUI/user/default/workflows'),
                                  WF('wf-2', 'My workflows', 'win', r'C:\workflows', enabled=False, detected=False)]
        self.wf_calls: list[Any] = []
        self.rev = 1
        for r in self._records:
            r['used_by'] = None
        self._records[1]['used_by'] = []
        self._records[0]['used_by'] = list(USED)

    def view_version(self) -> tuple:
        return (self.rev,)

    def facets(self) -> dict[str, Any]:
        out = super().facets()
        if self.never_count is not None:
            out['workflows'] = {'never_used': self.never_count}
        return out

    def files(self, search: str = '', root_id: str = '', kind: str = '', base_model: str = '', flag: str = '',
              linked_only: bool = False, never_used: bool = False, **kw: Any) -> list[dict[str, Any]]:
        self.never_calls.append(never_used)
        out = super().files(search, root_id, kind, base_model, flag, linked_only)
        return [r for r in out if r.get('used_by') == []] if never_used else out

    def export_csv(self, never_used: bool = False, **kw: Any) -> bytes:
        self.wf_calls.append(('export', never_used))
        return b'x'

    def check_workflow(self, data: bytes, name: str = '') -> dict[str, Any]:
        self.check_threads.append(threading.get_ident())
        self.check_calls.append((data, name))
        if self.check_error:
            raise ValueError(self.check_error)
        return self.check_result

    # workflow folders
    def workflow_folders(self) -> list[WF]:
        return list(self.folders)

    def set_workflow_folder_enabled(self, folder_id: str, enabled: bool) -> None:
        self.wf_calls.append(('enable', folder_id, enabled))
        self.folders = [dataclasses.replace(f, enabled=enabled) if f.id == folder_id else f for f in self.folders]

    def add_workflow_folder(self, side: str, path: str, label: str = '') -> WF:
        if 'missing' in path:
            raise ValueError('That folder does not exist: ' + path)
        self.wf_calls.append(('add', side, path, label))
        f = WF('wf-%d' % (len(self.folders) + 1), label or path, side, path, detected=False)
        self.folders.append(f)
        return f

    def remove_workflow_folder(self, folder_id: str) -> None:
        self.wf_calls.append(('remove', folder_id))
        self.folders = [f for f in self.folders if f.id != folder_id]

    def rescan_workflow_folder(self, folder_id: str) -> None:
        self.wf_calls.append(('rescan', folder_id))

    def detect_workflow_folders(self) -> list[WF]:
        self.wf_calls.append(('detect',))
        return [WF('wf-found-1', 'ComfyUI subgraphs (WSL)', 'wsl', '/home/user/ComfyUI/user/default/subgraphs')]

    def add_detected_workflow_folders(self, found: list[WF]) -> int:
        self.wf_calls.append(('add-detected', len(found)))
        for f in found:
            self.folders.append(dataclasses.replace(f, id='wf-%d' % (len(self.folders) + 1)))
        return len(found)

    def rescan(self, root_ids: list[str] | None = None, workflow_ids: list[str] | None = None) -> None:
        if workflow_ids is not None:
            self.wf_calls.append(('rescan-ids', list(workflow_ids)))
            return
        super().rescan(root_ids)


def upload_of(box: Any) -> Any:
    return next(e for e in box.descendants() if isinstance(e, ui.upload))


def small(name: str, data: bytes) -> Any:
    return ui.upload.SmallFileUpload(name=name, content_type='application/octet-stream', _data=data)


async def settle(cond: Any, tries: int = 100) -> None:
    for _ in range(tries):
        if cond():
            return
        await asyncio.sleep(0.03)
    raise AssertionError('timed out')


# ---------------------------------------------------------------- the detail panel and the Never used chip

def test_the_detail_panel_says_which_workflows_use_the_file() -> None:
    async def _run() -> None:
        lib = Lib70()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab.select_file(WSL_KEY)
            box = tab._detail_box
            text = labels(box)
            assert 'Used by 2 workflows' in text and 'Alpha' in text and 'Beta' in text
            possible = [e.text for e in box.descendants() if isinstance(e, ui.label) and e.text == 'possible']
            assert possible == ['possible']  # only Beta is a possible match
            lib._records[0]['used_by'] = [USED[0]]
            tab.refresh_detail()
            assert 'Used by 1 workflow' in labels(box) and 'Used by 2' not in labels(box)
            lib._records[1]['used_by_complete'] = False  # a folder was read only in part
            tab.select_file(WIN_KEY)  # no workflow names it
            assert 'Not found in the workflows read so far' in labels(box)
            lib._records[1]['used_by_complete'] = True
            tab.refresh_detail()
            assert 'Not used by any workflow in your workflow folders' in labels(box)
            lib._records[1]['used_by'] = None  # no workflow folder is read: nothing at all
            tab.refresh_detail()
            assert 'Used by' not in labels(box) and 'workflow' not in labels(box).lower()
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_long_list_of_workflows_is_cut_with_a_count() -> None:
    async def _run() -> None:
        lib = Lib70()
        lib._records[0]['used_by'] = [dict(USED[0], workflow='W%02d' % i) for i in range(27)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab.select_file(WSL_KEY)
            text = labels(tab._detail_box)
            assert 'Used by 27 workflows' in text and 'W19' in text and 'W20' not in text and '... and 7 more' in text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_never_used_chip_is_shown_only_when_workflows_were_read_and_filters() -> None:
    async def _run() -> None:
        lib = Lib70()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            chip = find_button(tab._flags_box, 'Never used (1)')
            assert 'rz-chip' in chip.classes
            tip = next(e for e in tab._flags_box.descendants() if type(e).__name__ == 'Tooltip'
                       and e.props.get('target') == '#' + chip.html_id).text
            for want in ('workflow folders listed in Settings', 'prompt text', 'custom nodes'):
                assert want in tip
            click(chip)
            assert tab.never_used and lib.never_calls[-1] is True
            assert [row['name'] for row in tab._table.rows] == ['style_v1_copy.safetensors']
            assert 'rz-on' in find_button(tab._flags_box, 'Never used (1)').classes
            assert 'Clear filters' in {b.text for b in all_buttons(tab._flags_box)}
            click(find_button(tab._flags_box, 'Clear filters'))
            assert not tab.never_used and len(tab._table.rows) == 3
            # no workflow folder read: no chip
            lib.never_count = None
            tab.refresh()
            assert 'Never used' not in {b.text.split(' (')[0] for b in all_buttons(tab._flags_box)}
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_export_follows_the_never_used_filter(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib70()
        downloads: list[Any] = []
        monkeypatch.setattr(library_tab.ui, 'download', lambda *a, **k: downloads.append(a))
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab._export_csv()
            tab.never_used = True
            tab._export_csv()
            assert lib.wf_calls[-1] == ('export', True) and len(downloads) == 2
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Check a workflow

def test_the_button_sits_beside_the_export_button_and_only_with_a_library_that_can_check() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, Lib70())
            tab = h['page'].library_tab
            check = find_button(tab._export_btn.parent_slot.parent, 'Check a workflow')
            assert check.props.get('outline') is not None or 'outline' in str(check.props)
            primary = [b for b in all_buttons(h['page'].library_tab._chips_box.parent_slot.parent)
                       if 'color=primary' in str(b._props) or b.props.get('color') == 'primary']
            assert check not in primary
            h['client'].__exit__(None, None, None)
        async with user_simulation() as user:  # an older Library: no button, nothing breaks
            h = await _page(user, FakeLibrary())
            tab = h['page'].library_tab
            assert 'Check a workflow' not in {b.text for b in all_buttons(tab._export_btn.parent_slot.parent)}
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_checking_a_file_lists_have_possible_and_missing_with_links() -> None:
    async def _run() -> None:
        lib = Lib70()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            click(find_button(tab._export_btn.parent_slot.parent, 'Check a workflow'))
            await asyncio.sleep(0.1)
            dialog = tab._check_dialog
            intro = labels(dialog)
            assert 'Check a workflow' in intro and '32 MB' in intro and 'not saved' in intro
            up = upload_of(dialog)
            assert up.props.get('max-file-size') == 32 * 1024 * 1024 and '.json' in up.props.get('accept', '')
            await up.handle_uploads([small('mine.json', b'{"nodes": []}')])
            await settle(lambda: lib.check_calls)
            assert lib.check_calls == [(b'{"nodes": []}', 'mine.json')] and lib.check_threads[0] != threading.get_ident()
            await settle(lambda: 'Missing' in labels(tab._check_box))
            text = labels(tab._check_box)
            for want in ('mine.json', '3 model names: 2 found, 1 missing', 'flux/style.safetensors', 'Have',
                         'Possible match', 'Missing', 'WSL: /home/user/ComfyUI/models/loras/flux/style.safetensors',
                         r'Windows: C:\LLM\near.safetensors (possible match)', 'Not in the same place as ComfyUI',
                         'Node: LoraLoader', 'ghost.safetensors'):
                assert want in text, want
            links = [e for e in tab._check_box.descendants() if isinstance(e, ui.link)]
            assert [l.props['href'] for l in links] == ['https://civitai.com/search/models?query=ghost',
                                                        'https://huggingface.co/models?search=ghost']
            assert [l.props.get('target') for l in links] == ['_blank', '_blank']
            # the next file replaces the answer
            lib.check_result = dict(CHECK, name='other.json', items=[], have=0, missing=0)
            await up.handle_uploads([small('other.json', b'{}')])
            await settle(lambda: 'This workflow names no model files.' in labels(tab._check_box))
            assert 'ghost.safetensors' not in labels(tab._check_box)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_file_that_cannot_be_read_says_why_and_a_big_one_is_refused_before_it_is_read(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib70()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab._open_check()
            up = upload_of(tab._check_dialog)
            lib.check_result = {'ok': False, 'name': 'x.json', 'kind': 'unknown', 'items': [], 'have': 0, 'missing': 0,
                                'error': 'The file is damaged or is not JSON (boom).'}
            await up.handle_uploads([small('x.json', b'{')])
            await settle(lambda: 'damaged or is not JSON' in labels(tab._check_box))
            assert 'This workflow names no model files.' not in labels(tab._check_box)
            before = len(lib.check_calls)
            monkeypatch.setattr(library_tab, 'CHECK_MAX_BYTES', 10)
            await up.handle_uploads([small('big.json', b'x' * 11)])
            await settle(lambda: 'over 32 MB' in labels(tab._check_box))
            assert len(lib.check_calls) == before  # not given to the Library
            monkeypatch.setattr(library_tab, 'CHECK_MAX_BYTES', 32 * 1024 * 1024)
            lib.check_error = 'disk on fire'
            await up.handle_uploads([small('y.json', b'{}')])
            await settle(lambda: 'Could not check that file: disk on fire' in labels(tab._check_box))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_dialog_is_reopened_empty() -> None:
    async def _run() -> None:
        lib = Lib70()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab._open_check()
            await upload_of(tab._check_dialog).handle_uploads([small('mine.json', b'{}')])
            await settle(lambda: 'ghost.safetensors' in labels(tab._check_box))
            first = tab._check_dialog
            tab._open_check()
            assert tab._check_dialog is first and 'ghost.safetensors' not in labels(tab._check_box)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Settings: Workflow folders

def test_the_workflow_folders_section_lists_the_folders_and_hides_without_support() -> None:
    async def _run() -> None:
        lib = Lib70()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            text = labels(h['page'].tabs.parent_slot.parent)
            for want in ('Workflow folders', 'ComfyUI workflows (WSL)', 'My workflows', '/home/user/ComfyUI/user/default/workflows',
                         r'C:\workflows', 'Added', 'Add a folder'):
                assert want in text, want
            assert {b.text for b in all_buttons(tab._wf_box)} == {'Rescan', 'Remove'}
            assert tab._wf_find_button.text == 'Find workflow folders' and tab._wf_add_button.text == 'Add a folder'
            # sentence case, and no primary colour on the section's buttons
            for b in [tab._wf_find_button, tab._wf_add_button] + all_buttons(tab._wf_box):
                assert 'color=primary' not in str(b._props) and b.props.get('color') in (None, '')
            # a folder that is off cannot be rescanned
            assert [b.enabled for b in tab._wf_rescan_buttons.values()] == [True, False]
            h['client'].__exit__(None, None, None)
        async with user_simulation() as user:
            h = await _page(user, FakeLibrary())
            assert h['page'].settings_tab._wf_box is None and 'Workflow folders' not in labels(h['page'].tabs.parent_slot.parent)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_switch_add_remove_find_and_rescan_call_the_library(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib70()
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            await tab._toggle_workflow_folder('wf-2', True)
            assert ('enable', 'wf-2', True) in lib.wf_calls and ('rescan-ids', ['wf-2']) in lib.wf_calls  # read at once
            await tab._toggle_workflow_folder('wf-2', False)
            assert lib.wf_calls[-1] == ('enable', 'wf-2', False)  # turning off needs no scan
            tab._wf_side_select.value, tab._wf_path_input.value, tab._wf_label_input.value = 'win', r'C:\more', 'More'
            await tab._add_workflow_folder()
            assert ('add', 'win', r'C:\more', 'More') in lib.wf_calls and ('rescan-ids', ['wf-3']) in lib.wf_calls
            assert tab._wf_path_input.value == '' and 'More' in labels(tab._wf_box)
            tab._wf_path_input.value = r'C:\missing'
            await tab._add_workflow_folder()
            assert toasts.err[-1] == r'That folder does not exist: C:\missing'
            tab._wf_path_input.value = ''
            await tab._add_workflow_folder()
            assert toasts.err[-1] == 'Enter a folder path to add.'
            await tab._find_workflow_folders()
            assert ('add-detected', 1) in lib.wf_calls and 'ComfyUI subgraphs (WSL)' in labels(tab._wf_box)
            assert ('rescan-ids', ['wf-4']) in lib.wf_calls
            await tab._find_workflow_folders()  # the fake offers the same folder again: nothing new is claimed
            await tab._remove_workflow_folder('wf-1')
            assert ('remove', 'wf-1') in lib.wf_calls and 'ComfyUI workflows (WSL)' not in labels(tab._wf_box)
            assert any('not touched' in t for t in toasts.ok)
            tab._rescan_workflow_folder('wf-2')
            assert lib.wf_calls[-1] == ('rescan', 'wf-2')
            lib.rescan_workflow_folder = lambda fid: (_ for _ in ()).throw(ValueError('Turn the folder on first.'))
            tab._rescan_workflow_folder('wf-2')
            assert toasts.err[-1] == 'Turn the folder on first.'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_workflow_rescan_buttons_follow_the_running_scan() -> None:
    async def _run() -> None:
        lib = Lib70()
        lib.folders[1].enabled = True
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            assert all(b.enabled for b in tab._wf_rescan_buttons.values())
            lib._scan['running'] = True
            tab.set_busy(True)
            assert not any(b.enabled for b in tab._wf_rescan_buttons.values())
            lib._scan['running'] = False
            tab.set_busy(False)
            assert all(b.enabled for b in tab._wf_rescan_buttons.values())
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
