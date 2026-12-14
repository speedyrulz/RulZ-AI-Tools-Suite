"""0.3.0, F10 (small conveniences), the page: Rescan on each folder, the "rescan automatically" number, the Holding tab's
free-space line, search and History, and the Library tab's Export CSV. NiceGUI user simulation with a fake Library."""

from __future__ import annotations

import asyncio
import codecs
import csv
import dataclasses
import io
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import holding_tab, library_tab, settings_tab
from rulz_model_library.ui.actions import DEBOUNCE_SECONDS
from test_ui_actions import _page, held_entry, texts
from test_ui_pages import FakeLibrary, FakeSettings

WAIT = DEBOUNCE_SECONDS + 0.4


@dataclasses.dataclass
class Settings2(FakeSettings):
    auto_rescan_minutes: int = 0


class F10Library(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self._settings = Settings2(roots=list(self._roots))
        self.problem = False
        self.refuse_rescan = ''
        self.history: list[dict[str, Any]] = []
        self.history_error = ''
        self.csv_calls: list[dict[str, Any]] = []

    def view_version(self) -> tuple:
        return (1,)

    def settings_status(self) -> dict[str, Any]:
        return {'state': 'damaged' if self.problem else 'ok', 'problem': self.problem, 'invalid_fields': [],
                'resolved': ''}

    def rescan(self, root_ids: list[str] | None = None) -> None:
        if self.refuse_rescan:
            raise ValueError(self.refuse_rescan)
        super().rescan(root_ids)

    def action_history(self) -> list[dict[str, Any]]:
        self.calls.append(('action_history', None))
        if self.history_error:
            raise RuntimeError(self.history_error)
        return list(self.history)

    def export_csv(self, **filters: Any) -> bytes:
        self.csv_calls.append(filters)
        return codecs.BOM_UTF8 + b'"name"\r\n"x"\r\n'


class Toasts:
    def __init__(self, monkeypatch: Any, *modules: Any) -> None:
        self.ok: list[str] = []
        self.err: list[str] = []
        for m in modules:
            monkeypatch.setattr(m, 'notify_ok', self.ok.append, raising=False)
            monkeypatch.setattr(m, 'notify_error', self.err.append, raising=False)


def visible(el: Any) -> bool:
    while el is not None:
        if not el.visible:
            return False
        parent = getattr(el, 'parent_slot', None)
        el = parent.parent if parent is not None else None
    return True


def rescan_calls(lib: F10Library) -> list[Any]:
    return [c[1] for c in lib.calls if c[0] == 'rescan']


# ---------------------------------------------------------------- Settings: Rescan one folder

def test_every_folder_has_a_rescan_button_that_scans_only_that_folder(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            assert set(tab._rescan_buttons) == {'wsl-comfyui', 'win-llm'}
            assert all(b.enabled for b in tab._rescan_buttons.values())
            tab._rescan_root('win-llm')
            assert rescan_calls(lib) == [['win-llm']]
            assert toasts.ok == ['Scan started.']
            assert not any(b.enabled for b in tab._rescan_buttons.values())  # a scan is running now
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_button_calls_the_same_function_as_a_click(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            btn = tab._rescan_buttons['wsl-comfyui']
            assert btn.text == 'Rescan'
            for listener in btn._event_listeners.values():
                if listener.type == 'click':
                    btn._handle_event({'listener_id': listener.id, 'args': {}})
            assert rescan_calls(lib) == [['wsl-comfyui']]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_refusal_is_shown_like_the_top_rescan_does(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib.refuse_rescan = 'A file action is running: scan when it has finished.'
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            tab._rescan_root('win-llm')
            assert toasts.err == ['A file action is running: scan when it has finished.'] and toasts.ok == []
            assert all(b.enabled for b in tab._rescan_buttons.values())  # nothing started
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_off_for_a_folder_that_is_turned_off_and_back_on_when_it_is_turned_on(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            await tab._toggle_root('win-llm', False)
            assert not tab._rescan_buttons['win-llm'].enabled and tab._rescan_buttons['wsl-comfyui'].enabled
            tab.refresh()  # drawn again from the saved settings
            assert not tab._rescan_buttons['win-llm'].enabled and tab._rescan_buttons['wsl-comfyui'].enabled
            await tab._toggle_root('win-llm', True)
            assert tab._rescan_buttons['win-llm'].enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_off_while_a_scan_or_a_file_action_runs(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page, tab = h['page'], h['page'].settings_tab
            lib._scan['running'] = True  # a scan of anything, started elsewhere
            page.poll_status()
            assert not any(b.enabled for b in tab._rescan_buttons.values())
            lib._scan['running'] = False
            page.poll_status()
            assert all(b.enabled for b in tab._rescan_buttons.values())
            lib._act['running'] = True
            page.poll_status()
            assert not any(b.enabled for b in tab._rescan_buttons.values())
            lib._act['running'] = False
            page.poll_status()
            assert all(b.enabled for b in tab._rescan_buttons.values())
            lib._scan['running'] = True
            tab.refresh()  # a tab drawn while a scan runs starts with them off
            assert not any(b.enabled for b in tab._rescan_buttons.values())
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_off_while_the_settings_have_a_problem(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib.problem = True
        Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            assert tab._rescan_buttons and not any(b.enabled for b in tab._rescan_buttons.values())
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Settings: rescan automatically

def saves(lib: F10Library) -> list[Any]:
    return [c for c in lib.calls if c[0] == 'save_settings']


def not_saved_rows(tab: Any) -> list[Any]:
    return [e for e in tab._auto_rescan_input.client.elements.values()
            if isinstance(e, ui.label) and e.text == 'Not saved' and visible(e)
            and e.parent_slot.parent is tab._auto_state_row]


def test_the_field_shows_the_saved_number_next_to_the_hashing_options(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib._settings.auto_rescan_minutes = 20
        Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            inp = tab._auto_rescan_input
            assert inp.value == 20 and inp.props['label'] == 'Rescan automatically every N minutes (0 = never)'
            assert inp.parent_slot.parent is tab._hash_auto_switch.parent_slot.parent  # the same card
            assert not not_saved_rows(tab)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_typed_number_is_not_saved_until_enter_or_save(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            inp = tab._auto_rescan_input
            assert inp.value == 0
            inp.value = 1  # on the way to 15
            assert len(not_saved_rows(tab)) == 1
            inp.value = 15
            await asyncio.sleep(1.2)
            assert lib.settings().auto_rescan_minutes == 0 and saves(lib) == []
            await tab._save_auto_rescan()
            assert lib.settings().auto_rescan_minutes == 15 and len(saves(lib)) == 1
            assert toasts.ok == ['Saved.'] and not not_saved_rows(tab)
            await tab._save_auto_rescan()  # the same number again: nothing to write
            assert len(saves(lib)) == 1
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_zero_and_the_limits_are_accepted(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            for value in (5, 1440, 0):
                tab._auto_rescan_input.value = value
                await tab._save_auto_rescan()
                assert lib.settings().auto_rescan_minutes == value
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_wrong_number_is_refused_and_the_field_goes_back(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib._settings.auto_rescan_minutes = 30
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            for bad in (1, 4, 1441, -1, 2.5, None):
                tab._auto_rescan_input.value = bad
                await tab._save_auto_rescan()
                assert lib.settings().auto_rescan_minutes == 30 and tab._auto_rescan_input.value == 30, bad
                assert not not_saved_rows(tab)
            assert len(toasts.err) == 6 and 'from 5 to 1440' in toasts.err[0] and saves(lib) == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_undo_and_a_number_saved_elsewhere(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            tab._auto_rescan_input.value = 45
            assert len(not_saved_rows(tab)) == 1
            tab._undo_auto_rescan()
            assert tab._auto_rescan_input.value == 0 and not not_saved_rows(tab)
            lib.update_settings(auto_rescan_minutes=10)  # another browser tab saved
            lib.calls.clear()
            tab.refresh()
            assert tab._auto_rescan_input.value == 10 and saves(lib) == []
            tab._auto_rescan_input.value = 90  # being typed: shown again, not overwritten
            lib.update_settings(auto_rescan_minutes=25)
            lib.calls.clear()
            tab.refresh()
            assert tab._auto_rescan_input.value == 90 and len(not_saved_rows(tab)) == 1 and saves(lib) == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_field_is_off_while_the_settings_have_a_problem(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib.problem = True
        Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            assert not h['page'].settings_tab._auto_rescan_input.enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Holding: free space, search, History

def held_pair() -> list[dict[str, Any]]:
    return [held_entry(1, size=100 * 1024 ** 2),
            held_entry(2, size=300 * 1024 ** 2,
                       files=[{'name': 'Second_Style.safetensors', 'orig_path': 'D:\\Art\\LoRAs\\Second_Style.safetensors',
                               'size': 300 * 1024 ** 2, 'present': True}]),
            held_entry(3, size=50 * 1024 ** 2, state='orphan', emptiable=False, problem='No journal.')]


def free_text(tab: Any) -> str:
    return tab._free_label.text


def row_names(tab: Any) -> list[str]:
    return [t for t in texts(tab._list_box) if t.endswith('.safetensors') and chr(92) not in t]


def test_it_says_how_much_emptying_all_would_free_counting_only_what_empty_all_removes(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib._held = held_pair()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            await tab.refresh_async()
            assert free_text(tab) == 'Emptying all would free 400.0 MB of all held files'  # 100 + 300, not the orphan
            assert visible(tab._free_label)
            lib._held = []
            await tab.refresh_async()
            assert not visible(tab._free_label)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_an_entry_without_the_flag_counts_unless_its_state_says_it_is_unusable() -> None:
    assert holding_tab.empty_all_size([{'size': 5}, {'size': 7, 'state': 'damaged'}, {'size': 11, 'state': 'held'},
                                       {'size': 13, 'state': 'orphan'}, {'size': 17, 'emptiable': False},
                                       {'size': 19, 'emptiable': True, 'state': 'moving'}]) == 5 + 11 + 19


def test_the_search_filters_by_name_or_original_path_while_typing_and_the_figure_stays(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib._held = held_pair()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            await tab.refresh_async()
            assert len(row_names(tab)) == 3
            box = tab._search_input
            box.value = 'SECOND'  # case does not matter; it is applied after the typing stops
            await asyncio.sleep(0.05)
            assert len(row_names(tab)) == 3
            await asyncio.sleep(WAIT)
            assert row_names(tab) == ['Second_Style.safetensors']
            assert free_text(tab) == 'Emptying all would free 400.0 MB of all held files'
            assert 'Showing 1 of 3' in tab._summary.text
            box.value = 'art\\loras'  # the original path
            await asyncio.sleep(WAIT)
            assert row_names(tab) == ['Second_Style.safetensors']
            box.value = 'old_1 safetensors'  # every word must be there
            await asyncio.sleep(WAIT)
            assert row_names(tab) == ['old_1.safetensors']
            box.value = 'zzz'
            await asyncio.sleep(WAIT)
            assert row_names(tab) == [] and 'No held file matches the search.' in texts(tab._list_box)
            box.value = ''  # emptying the box applies at once
            assert len(row_names(tab)) == 3 and 'Showing' not in tab._summary.text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_enter_applies_at_once_and_a_refresh_keeps_the_search(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib._held = held_pair()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            await tab.refresh_async()
            tab._search_input.value = 'old_3'
            tab._search_now()
            assert row_names(tab) == ['old_3.safetensors']
            await tab.refresh_async()  # the list is read again: the filter stays
            assert row_names(tab) == ['old_3.safetensors']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_empty_all_still_takes_every_held_entry_whatever_is_searched() -> None:
    async def _run() -> None:
        lib = F10Library()
        lib._held = held_pair()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            await tab.refresh_async()
            asked: list[Any] = []
            tab.actions.open_empty = lambda entries, all_=False: asked.append(  # type: ignore[method-assign]
                [e['id'] for e in entries] if all_ else None)  # 0.9.0: Empty all says so (pending entries left out)
            tab._search_input.value = 'old_3'
            tab._search_now()
            tab._empty_all()
            assert len(asked) == 1 and len(asked[0]) == 3
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def history_rows() -> list[dict[str, Any]]:
    return [
        {'time': 1733000000.0, 'op': 'delete', 'label': 'Delete', 'name': 'gone.safetensors', 'from': 'C:\\m\\gone.safetensors',
         'to': 'C:\\.hold', 'result': 'done', 'reason': 'Moved.'},
        {'time': 1732990000.0, 'op': 'move', 'label': 'Move', 'name': 'x.safetensors', 'from': 'C:\\m\\x.safetensors',
         'to': 'D:\\x.safetensors', 'result': 'failed', 'reason': 'The copy did not match.'},
        {'time': 1732980000.0, 'op': 'rename', 'label': 'Rename', 'name': 'y.safetensors', 'from': '', 'to': '',
         'result': 'unfinished', 'reason': ''},
        {'time': 1732970000.0, 'op': 'restore', 'label': 'Restore', 'name': 'z.safetensors', 'from': '', 'to': 'C:\\z',
         'result': 'running', 'reason': ''},
    ]


def test_history_opens_a_read_only_table_of_past_actions(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        lib.history = history_rows()
        Toasts(monkeypatch, holding_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            assert tab._history_btn.text == 'History'
            await tab._open_history()
            rows = tab._history_table.rows
            assert [r['what'] for r in rows] == ['Delete', 'Move', 'Rename', 'Restore']
            assert [r['result'] for r in rows] == ['Done', 'Failed: The copy did not match.', 'Never finished', 'Running']
            assert rows[0]['name'] == 'gone.safetensors' and rows[0]['frm'] == 'C:\\m\\gone.safetensors'
            assert rows[0]['to'] == 'C:\\.hold' and rows[0]['when']
            assert [c['label'] for c in holding_tab.HISTORY_COLUMNS] == ['When', 'Action', 'File', 'From', 'To', 'Result']
            body = texts(tab._history_dialog)
            assert 'History of file actions' in body
            # read-only: no button but Close, and the Library was only asked to read
            buttons = [e.text for e in tab._history_dialog.descendants() if isinstance(e, ui.button)]
            assert buttons == ['Close']
            assert [c[0] for c in lib.calls if c[0] not in ('held', 'detect_roots')] == ['action_history']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_history_with_nothing_and_with_a_read_error(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        toasts = Toasts(monkeypatch, holding_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            await tab._open_history()
            assert tab._history_table is None and 'No file action has been done yet.' in texts(tab._history_dialog)
            lib.history_error = 'the log is locked'
            tab._history_dialog = None
            await tab._open_history()
            assert toasts.err == ['Could not read the history: the log is locked'] and tab._history_dialog is None
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_history_button_on_a_library_without_a_history_says_so(monkeypatch) -> None:
    async def _run() -> None:
        lib = FakeLibrary()  # the plain fake: no action_history
        toasts = Toasts(monkeypatch, holding_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            await h['page'].holding_tab._open_history()
            assert toasts.err == ['The history is not available.']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Library: Export CSV

def test_export_csv_downloads_the_list_as_filtered_now(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            assert tab._export_btn.text == 'Export CSV'
            tab._export_csv()
            assert lib.csv_calls[-1] == {'search': '', 'root_id': '', 'kind': '', 'base_model': '', 'flag': '',
                                         'linked_only': False}
            res = await user.download.next()
            assert res.content == codecs.BOM_UTF8 + b'"name"\r\n"x"\r\n'
            tab.search, tab.root_id, tab.kind = 'style', 'win-llm', 'lora'
            tab.base_model, tab.flag, tab.linked_only = 'FLUX.2 Klein 9B', 'duplicate', True
            tab._export_csv()
            assert lib.csv_calls[-1] == {'search': 'style', 'root_id': 'win-llm', 'kind': 'lora',
                                         'base_model': 'FLUX.2 Klein 9B', 'flag': 'duplicate', 'linked_only': True}
            await user.download.next()
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_export_csv_names_the_file_and_the_button_sits_beside_the_totals(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        seen: list[tuple] = []
        monkeypatch.setattr(ui, 'download', lambda *a, **k: seen.append((a, k)))
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab._export_csv()
            (args, _kw), = seen
            assert args[1] == 'model-library.csv' and args[2] == 'text/csv' and isinstance(args[0], bytes)
            assert tab._export_btn.parent_slot.parent is tab._totals_label.parent_slot.parent
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_export_csv_failure_is_a_message_not_a_crash(monkeypatch) -> None:
    async def _run() -> None:
        lib = F10Library()
        toasts = Toasts(monkeypatch, library_tab)

        def boom(**kw: Any) -> bytes:
            raise OSError('no memory')

        lib.export_csv = boom  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            h['page'].library_tab._export_csv()
            assert toasts.err == ['Could not export the list: no memory']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_real_library_csv_round_trips_through_the_button(tmp_path, monkeypatch) -> None:
    """The button with the real Library: the file it hands to the browser is the Library's CSV for the filter."""
    from rulz_model_library import sources
    from rulz_model_library.config import Settings
    from rulz_model_library.service import Library
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    lib = Library(Settings(roots=[], hash_auto=False), data_dir=tmp_path / 'data')

    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, lib)
            h['page'].library_tab._export_csv()
            res = await user.download.next()
            rows = list(csv.reader(io.StringIO(res.content[3:].decode('utf-8'), newline='')))
            assert res.content.startswith(codecs.BOM_UTF8) and len(rows) == 1 and rows[0][0] == 'name'
            h['client'].__exit__(None, None, None)

    try:
        asyncio.run(_run())
    finally:
        lib.close()
