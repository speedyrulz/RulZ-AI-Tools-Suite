"""0.8.0 in the page: the Update available chip, the lines in the detail panel, the Settings switch and the Check for
updates now button with its status line. NiceGUI user simulation, fake Library."""
from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import library_tab, settings_tab
from test_030_f10_ui import Toasts
from test_030_wiring_ui import click
from test_060_ui import all_buttons, find_button, labels
from test_ui_actions import _page
from test_ui_pages import FakeLibrary, FakeSettings

WSL_KEY = 'wsl:/home/user/ComfyUI/models/loras/style_v1.safetensors'

UPDATE = {'version': 'v3.0', 'version_id': 300, 'date': '2025-04-09T08:00:00.000Z', 'base_model': 'SDXL 1.0',
          'other_base': False, 'newer_count': 1, 'url': 'https://civitai.com/models/1?modelVersionId=300'}


@dataclasses.dataclass
class Settings80(FakeSettings):
    civitai_previews: bool = False
    civitai_updates: bool = False


class Lib80(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self._settings = Settings80(roots=list(self._roots))
        self.update_count = 1
        self.update_calls: list[Any] = []
        self.check_calls = 0
        self.check_error = ''
        self.status: dict[str, Any] = {'running': False, 'done': 0, 'total': 0, 'errors': 0, 'stopped': '',
                                       'last_run': None}
        self.rev = 1
        self._records[0]['update'] = dict(UPDATE)

    def view_version(self) -> tuple:
        return (self.rev,)

    def facets(self) -> dict[str, Any]:
        out = super().facets()
        out['update'] = self.update_count
        return out

    def files(self, search: str = '', root_id: str = '', kind: str = '', base_model: str = '', flag: str = '',
              linked_only: bool = False, update: bool = False, **kw: Any) -> list[dict[str, Any]]:
        self.update_calls.append(update)
        out = super().files(search, root_id, kind, base_model, flag, linked_only)
        return [r for r in out if r.get('update')] if update else out

    def check_updates(self) -> None:
        if self.check_error:
            raise ValueError(self.check_error)
        self.check_calls += 1

    def updates_status(self) -> dict[str, Any]:
        return dict(self.status)


def chip_names(tab: Any) -> set[str]:
    return {b.text for b in all_buttons(tab._flags_box)}


# ---------------------------------------------------------------- the chip

def test_the_update_chip_shows_its_count_filters_and_clears() -> None:
    async def _run() -> None:
        lib = Lib80()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            chip = find_button(tab._flags_box, 'Update available (1)')
            assert 'rz-chip' in chip.classes
            click(chip)
            assert tab.update_only and lib.update_calls[-1] is True
            assert [row['name'] for row in tab._table.rows] == ['style_v1.safetensors']
            assert 'rz-on' in find_button(tab._flags_box, 'Update available (1)').classes
            assert 'Clear filters' in chip_names(tab)
            click(find_button(tab._flags_box, 'Clear filters'))
            assert not tab.update_only and len(tab._table.rows) == 3
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_no_chip_when_there_is_no_update_and_a_stuck_filter_is_dropped() -> None:
    async def _run() -> None:
        lib = Lib80()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            click(find_button(tab._flags_box, 'Update available (1)'))
            assert tab.update_only
            lib.update_count = 0  # the setting was turned off, or the update was downloaded
            lib._records[0]['update'] = None
            tab.refresh()
            assert not tab.update_only
            assert not [n for n in chip_names(tab) if n.startswith('Update available')]
            assert len(tab._table.rows) == 3
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_library_without_the_facet_has_no_chip() -> None:
    async def _run() -> None:
        lib = FakeLibrary()  # no 'update' in its facets
        async with user_simulation() as user:
            h = await _page(user, lib)
            assert not [n for n in chip_names(h['page'].library_tab) if n.startswith('Update available')]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_export_follows_the_update_filter(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib80()
        calls: list[Any] = []
        lib.export_csv = lambda **kw: calls.append(kw) or b'x'  # type: ignore[method-assign]
        monkeypatch.setattr(library_tab.ui, 'download', lambda *a, **k: None)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab._export_csv()
            tab.update_only = True
            tab._export_csv()
            assert 'update' not in calls[0] and calls[1].get('update') is True
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- the detail panel

def test_the_detail_panel_says_what_is_new_and_links_to_it() -> None:
    async def _run() -> None:
        lib = Lib80()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab.select_file(WSL_KEY)
            box = tab._detail_box
            text = labels(box)
            assert 'Newer version on Civitai: v3.0 (2025-04-09)' in text
            assert not any(line.startswith('+') for line in text.split('\n'))
            assert 'Different base model' not in text
            link = next(e for e in box.descendants() if isinstance(e, ui.link) and e.text == 'Open the new version')
            assert link.props['href'] == UPDATE['url'] and link.props.get('target') == '_blank'
            rec = lib._records[0]
            rec['update'] = dict(UPDATE, newer_count=3, other_base=True, base_model='Flux.1 D')
            tab.refresh_detail()
            text = labels(box)
            assert '+2 more' in text and 'Different base model: Flux.1 D' in text
            rec['update'] = None  # off, or nothing newer
            tab.refresh_detail()
            text = labels(box)
            assert 'Newer version' not in text and 'Open the new version' not in text and 'more' not in text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_file_without_an_update_key_shows_nothing_extra() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab.select_file(WSL_KEY)
            assert 'Newer version' not in labels(tab._detail_box)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Settings

def test_the_switch_saves_and_has_its_help_line(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib80()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            sw = tab._civitai_updates_switch
            assert sw.text == 'Check Civitai for newer versions' and sw.value is False
            assert ('Sends the Civitai model number of files already found on Civitai to civitai.com, at most once a '
                    'day per model.') in {e.text for e in tab._civitai_updates_switch.parent_slot.parent.descendants()
                                          if isinstance(e, ui.label)}
            sw.set_value(True)
            await asyncio.sleep(0.4)
            assert 'save_settings' in [c[0] for c in lib.calls] and lib.settings().civitai_updates is True
            sw.set_value(False)
            await asyncio.sleep(0.4)
            assert lib.settings().civitai_updates is False
            lib.update_settings(civitai_updates=True)  # another browser tab saved
            tab.refresh()
            await asyncio.sleep(0.3)
            assert sw.value is True
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_check_now_starts_the_check_and_says_why_it_cannot(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib80()
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            assert tab._updates_button.text == 'Check for updates now'
            click(tab._updates_button)
            assert lib.check_calls == 1 and toasts.ok and not toasts.err
            lib.check_error = 'Turn on "Check Civitai for newer versions" first.'
            click(tab._updates_button)
            assert lib.check_calls == 1 and toasts.err[-1].endswith('Turn on "Check Civitai for newer versions" first.')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_status_line_shows_progress_then_the_last_run() -> None:
    async def _run() -> None:
        lib = Lib80()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            label = tab._updates_status
            tab._poll_updates()
            assert not label.visible  # nothing yet
            lib.status.update(running=True, done=3, total=10, errors=1)
            tab._poll_updates()
            assert label.visible and label.text == 'Checked 3 of 10 models, 1 failed'
            lib.status.update(running=False, last_run={'at': 1733000000.0, 'checked': 10, 'errors': 0, 'stopped': ''})
            tab._poll_updates()
            assert label.text.startswith('Last check: 20') and label.text.endswith('10 models checked')
            assert 'rz-warn' not in label.classes
            lib.status.update(last_run={'at': 1733000000.0, 'checked': 1, 'errors': 1,
                                        'stopped': 'Civitai asked to slow down three times.'})
            tab._poll_updates()
            assert '1 model checked, 1 failed. Civitai asked to slow down three times.' in label.text
            assert 'rz-warn' in label.classes
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())

