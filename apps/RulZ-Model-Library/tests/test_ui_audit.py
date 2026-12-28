"""UI audit fixes (B14-B30): nothing slow on the event loop, errors are shown, the detail panel keeps the box the
user types in, the Duplicates and Problems tabs are not rebuilt for nothing, dialogs are removed when they close.
NiceGUI user simulation with the fake Library."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import app_page, common, library_tab
from test_030_f10_ui import Toasts
from test_030_wiring_ui import WiringLibrary, rec_of
from test_ui_actions import WIN_KEY, _page, texts

OTHER_KEY = r'win:C:\LLM\broken.gguf'


def fire(el: Any, event: str) -> None:
    for listener in list(el._event_listeners.values()):
        if listener.type == event:
            el._handle_event({'listener_id': listener.id, 'args': {}})


def on_main() -> bool:
    return threading.current_thread() is threading.main_thread()


def images(page: Any) -> list[Any]:
    return [e for e in page.library_tab._detail_box.descendants() if isinstance(e, ui.image)]


def dialogs(h: dict[str, Any]) -> list[Any]:
    return [e for e in h['client'].elements.values() if isinstance(e, ui.dialog)]


async def settle(seconds: float = 0.4) -> None:
    await asyncio.sleep(seconds)


# ---- B14: the picture list is made off the event loop, once per file and view version

class SpyLibrary(WiringLibrary):
    def __init__(self) -> None:
        super().__init__()
        self.listed: list[tuple[str, bool]] = []  # (key, was it on the event loop's thread)
        self.gate: dict[str, threading.Event] = {}
        self.by_key: dict[str, list[dict[str, Any]]] = {}

    def preview_list(self, key: str) -> list[dict[str, Any]]:
        self.listed.append((key, on_main()))
        gate = self.gate.get(key)
        if gate is not None:
            gate.wait(3)
        return [dict(p) for p in self.by_key.get(key, [])]


def test_b14_the_picture_list_is_off_the_loop_and_not_repeated_by_polls() -> None:
    """Fails on the old code: preview_list ran on the loop thread, again on every poll refresh."""
    async def _run() -> None:
        lib = SpyLibrary()
        lib.by_key[WIN_KEY] = [{'n': 0, 'source': 'run', 'mature': False, 'rev': 1}]
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.library_tab.select_file(WIN_KEY)
            await settle()
            assert lib.listed == [(WIN_KEY, False)]
            assert len(images(page)) == 1  # the answer redrew the panel
            for _ in range(3):  # the status poll
                page.library_tab.refresh_detail(force=False)
                page.library_tab.refresh(force=False)
            await settle()
            assert len(lib.listed) == 1
            lib.rev += 1  # the Library says something changed
            page.library_tab.refresh_detail(force=False)
            await settle()
            assert len(lib.listed) == 2 and not any(main for _, main in lib.listed)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_b14_an_answer_for_a_file_that_is_no_longer_selected_is_dropped() -> None:
    async def _run() -> None:
        lib = SpyLibrary()
        lib.gate[WIN_KEY] = threading.Event()
        lib.by_key[WIN_KEY] = [{'n': 0, 'source': 'run', 'mature': False, 'rev': 1}]
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.library_tab.select_file(WIN_KEY)  # its list is slow
            await settle(0.1)
            page.library_tab.select_file(OTHER_KEY)  # the user moves on
            await settle(0.2)
            lib.gate[WIN_KEY].set()  # the slow answer arrives late
            await settle()
            assert images(page) == []  # not the first file's picture
            assert page.library_tab._pics_cache[0][0] == OTHER_KEY
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- B15: scan errors and the hash error are shown

def test_b15_scan_errors_are_shown_first_five_and_the_rest_counted(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        toasts = Toasts(monkeypatch, app_page)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            lib._scan['errors'] = ['WSL did not answer'] + [f'folder not found: D:\\m{i}' for i in range(6)]
            page.poll_status()
            page.poll_status()  # reported once, not on every poll
            assert len(toasts.err) == 1
            msg = toasts.err[0]
            assert 'WSL did not answer' in msg and 'D:\\m3' in msg and 'D:\\m4' not in msg and 'and 2 more' in msg
            lib._scan['errors'] = []
            page.poll_status()
            lib._scan['errors'] = ['scan failed: boom']
            page.poll_status()
            assert len(toasts.err) == 2 and 'scan failed: boom' in toasts.err[1]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_b15_a_hash_error_is_shown_in_the_detail_panel() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        rec_of(lib, hash_state='error', hash_error='Permission denied: C:\\LLM\\x', sha256=None)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.library_tab.select_file(WIN_KEY)
            assert 'Permission denied: C:\\LLM\\x' in '\n'.join(texts(page.library_tab._detail_box))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- B16: automatic redraws keep the note box the user types in

def test_b16_busy_and_other_redraws_keep_the_note_box_and_its_text() -> None:
    """Fails on the old code: set_busy rebuilt the panel (a new box, the typed text gone from it)."""
    async def _run() -> None:
        lib = WiringLibrary()
        rec_of(lib, notes_ok=True, note='', tags=[], favourite=False)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            tab = page.library_tab
            tab.select_file(WIN_KEY)
            await settle()
            box = next(e for e in tab._detail_box.descendants() if isinstance(e, ui.textarea))
            box.set_value('half a thought')
            tab.set_busy(True)
            tab._set_revealed(WIN_KEY, True)
            lib.hint.update(can_download=True)
            await tab._download_preview(WIN_KEY)
            now = next(e for e in tab._detail_box.descendants() if isinstance(e, ui.textarea))
            assert now is box and box.value == 'half a thought'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_b16_without_unsaved_text_busy_still_redraws_the_buttons() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        rec_of(lib, actions_allowed=True, notes_ok=True, note='', tags=[], favourite=False)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            tab.select_file(WIN_KEY)
            await settle()
            tab.set_busy(True)
            delete = next(e for e in tab._detail_box.descendants() if isinstance(e, ui.button) and e.text == 'Delete')
            assert not delete.enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- B17: Duplicates and Problems are not rebuilt when nothing changed

def test_b17_duplicates_and_problems_keep_their_cards_until_the_data_changes() -> None:
    """Fails on the old code: every refresh cleared and rebuilt all cards."""
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            for name, tab in (('duplicates', page.duplicates_tab), ('problems', page.problems_tab)):
                page._switch_tab(name)  # 0.13.3: the cards are drawn when their tab is opened
                before = [c.id for c in tab._list_box.descendants()]
                assert before
                tab.refresh()
                tab.refresh()
                assert [c.id for c in tab._list_box.descendants()] == before
            lib._records[1]['name'] = 'renamed.safetensors'
            lib._records[2]['error'] = 'another error'
            for tab in (page.duplicates_tab, page.problems_tab):
                before = [c.id for c in tab._list_box.descendants()]
                tab.refresh()
                assert [c.id for c in tab._list_box.descendants()] != before
            page.duplicates_tab.set_busy(True)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- B18: the theme is saved off the loop

def test_b18_the_theme_is_saved_off_the_event_loop() -> None:
    """Fails on the old code: toggle() was synchronous (awaiting it is an error) and saved on the loop."""
    async def _run() -> None:
        lib = WiringLibrary()
        saved: list[tuple[Any, bool]] = []
        real = lib.update_settings

        def update(**changes: Any) -> None:
            saved.append((changes, on_main()))
            real(**changes)

        lib.update_settings = update  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            await page.look.toggle()
            assert saved == [({'dark': False}, False)] and lib.settings().dark is False
            await page.settings_tab._on_theme_toggle('dark')
            assert saved[-1] == ({'dark': True}, False) and lib.settings().dark is True
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- B25: one save per folder switch at a time

def test_b25_quick_toggles_are_saved_one_at_a_time_and_end_as_the_last_click() -> None:
    """Fails on the old code: both saves ran at once (and could land in either order)."""
    async def _run() -> None:
        lib = WiringLibrary()
        running = {'now': 0, 'max': 0}
        order: list[bool] = []
        real = lib.set_root_enabled

        def slow(root_id: str, enabled: bool) -> None:
            running['now'] += 1
            running['max'] = max(running['max'], running['now'])
            time.sleep(0.15)
            order.append(enabled)
            real(root_id, enabled)
            running['now'] -= 1

        lib.set_root_enabled = slow  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            await asyncio.gather(tab._toggle_root('win-llm', False), tab._toggle_root('win-llm', True))
            assert running['max'] == 1 and order == [False, True]
            assert next(r for r in lib.settings().roots if r.id == 'win-llm').enabled is True
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- B26: dialogs made on a click are removed when they close

def test_b26_the_history_and_way_out_dialogs_are_deleted_when_hidden() -> None:
    """Fails on the old code: every click left a dialog on the page."""
    async def _run() -> None:
        lib = WiringLibrary()
        lib.history = []
        lib.action_history = lambda: []  # type: ignore[attr-defined]
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            base = len(dialogs(h))
            for _ in range(2):
                await page.holding_tab._open_history()
                (dlg,) = [d for d in dialogs(h) if d is page.holding_tab._history_dialog]
                fire(dlg, 'hide')
            page._confirm_way_out('reset', {'state': 'damaged'})
            fire(dialogs(h)[-1], 'hide')
            assert len(dialogs(h)) == base
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- B29: a double click on the Civitai lookup sends one request

def test_b29_a_second_lookup_while_one_runs_is_ignored(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        Toasts(monkeypatch, library_tab)
        looked: list[str] = []
        real = lib.civitai_lookup

        def slow(key: str) -> dict[str, Any]:
            looked.append(key)
            time.sleep(0.2)
            return real(key)

        lib.civitai_lookup = slow  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].library_tab
            await asyncio.gather(tab._lookup_civitai(WIN_KEY), tab._lookup_civitai(WIN_KEY))
            assert looked == [WIN_KEY]
            await tab._lookup_civitai(WIN_KEY)  # once it is over, a new lookup is fine
            assert len(looked) == 2
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- B30: the path is looked up off the loop

def test_b30_copy_path_and_open_folder_ask_the_library_off_the_loop(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        threads: list[bool] = []
        real_path, real_open = lib.windows_path, lib.open_folder

        def path(key: str) -> str:
            threads.append(on_main())
            return real_path(key)

        def open_folder(key: str) -> None:
            threads.append(on_main())
            real_open(key)

        lib.windows_path = path  # type: ignore[method-assign]
        lib.open_folder = open_folder  # type: ignore[method-assign]
        Toasts(monkeypatch, common)
        monkeypatch.setattr(common.ui, 'run_javascript', lambda *a, **k: None)
        async with user_simulation() as user:
            h = await _page(user, lib)
            await common.copy_path(lib, WIN_KEY)
            await common.open_in_explorer(lib, WIN_KEY)
            assert threads == [False, False]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
