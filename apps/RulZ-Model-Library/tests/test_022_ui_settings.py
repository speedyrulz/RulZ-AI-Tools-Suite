"""0.2.2 (B18): the Settings tab: a number is never shown as saved when it is not, Remove folder off the page's
thread, values read again when shown, WSL paths compared with case."""

from __future__ import annotations

import asyncio
import inspect
import threading
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from test_ui_actions import _page
from test_ui_pages import FakeLibrary, FakeRoot


def shown(el: Any) -> bool:
    """The element and every parent are visible."""
    while el is not None:
        if not el.visible:
            return False
        parent = getattr(el, 'parent_slot', None)
        el = parent.parent if parent is not None else None
    return True


def not_saved_visible(tab: Any) -> bool:
    return any(isinstance(e, ui.label) and e.text == 'Not saved' and shown(e) for e in tab._holding_days_input.client.elements.values())


def button(tab: Any, text: str) -> Any:
    return next(e for e in tab._holding_days_input.client.elements.values()
                if isinstance(e, ui.button) and e.text == text and shown(e))


def saves(lib: FakeLibrary) -> list[Any]:
    return [c for c in lib.calls if c[0] == 'save_settings']


def test_a_typed_or_arrow_number_shows_not_saved_and_is_not_saved_until_enter_or_save() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            inp = tab._holding_days_input
            assert not not_saved_visible(tab)
            inp.value = 1  # "14" passes through "1"
            assert not_saved_visible(tab)
            inp.value = 14
            await asyncio.sleep(1.5)  # not even after a pause
            assert lib.settings().holding_days == 30 and saves(lib) == []
            assert not_saved_visible(tab)
            button(tab, 'Save'), button(tab, 'Undo')  # both are offered next to the number
            await tab._save_holding_days()  # Enter
            assert lib.settings().holding_days == 14
            assert not not_saved_visible(tab)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_undo_puts_the_saved_number_back_and_a_bad_number_is_refused() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            inp = tab._holding_days_input
            inp.value = 5
            assert not_saved_visible(tab)
            tab._undo_holding_days()
            assert inp.value == 30 and not not_saved_visible(tab)
            for bad in (-1, 4000, 2.5, None):
                inp.value = bad
                assert not_saved_visible(tab), bad
                await tab._save_holding_days()
                assert lib.settings().holding_days == 30 and inp.value == 30 and not not_saved_visible(tab)
            assert saves(lib) == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_leaving_the_field_does_not_save() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            inp = tab._holding_days_input
            inp.value = 14
            for lst in list(inp._event_listeners.values()):
                if lst.type == 'blur':  # the browser's blur event reaches every handler on it
                    inp._handle_event({'listener_id': lst.id, 'args': {}})
            await asyncio.sleep(0.5)
            assert lib.settings().holding_days == 30 and saves(lib) == []
            assert not_saved_visible(tab)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_remove_folder_runs_off_the_pages_thread_and_redraws() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        threads: list[int] = []
        real = lib.remove_root

        def remove(root_id: str) -> None:
            threads.append(threading.get_ident())
            real(root_id)

        lib.remove_root = remove  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            result = tab._remove_root('win-llm')
            if inspect.isawaitable(result):
                await result
            assert threads and threads[0] != threading.get_ident()
            assert [r.id for r in lib.roots()] == ['wsl-comfyui']
            texts = [e.text for e in tab._roots_box.descendants() if isinstance(e, ui.label)]
            assert 'LLM Suite models' not in texts
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_settings_changed_elsewhere_are_shown_when_the_tab_is_shown() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            assert tab._hash_auto_switch.value is True and tab._holding_days_input.value == 30
            lib.update_settings(hash_auto=False, civitai_auto=True, holding_days=5)  # another browser tab saved
            lib.calls.clear()
            tab.refresh()  # what a switch to the tab does
            await asyncio.sleep(0.3)
            assert tab._hash_auto_switch.value is False
            assert tab._civitai_auto_switch.value is True
            assert tab._holding_days_input.value == 5
            assert not not_saved_visible(tab)
            assert saves(lib) == []  # showing values writes nothing
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_number_being_typed_is_not_overwritten_when_the_tab_is_shown_again() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            tab._holding_days_input.value = 14  # typed, not saved
            lib.update_settings(holding_days=5)
            lib.calls.clear()
            tab.refresh()
            assert tab._holding_days_input.value == 14
            assert not_saved_visible(tab)  # 14 is not the saved 5
            assert saves(lib) == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_wsl_paths_that_differ_only_in_case_are_two_folders_windows_paths_are_not() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._roots.append(FakeRoot(id='wsl-models', label='Models', side='wsl', path='/home/user/Models', kind='custom'))
        lib._settings.roots = list(lib._roots)
        found = [FakeRoot(id='wsl-models2', label='models', side='wsl', path='/home/user/models', kind='custom'),
                 FakeRoot(id='win-llm2', label='LLM again', side='win', path=r'c:\llm', kind='llm')]
        lib.detect_roots = lambda: list(found)  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            await tab._detect_folders()
            paths = [(r.side, r.path) for r in lib.roots()]
            assert ('wsl', '/home/user/models') in paths  # a different folder on Linux
            assert ('win', r'c:\llm') not in paths  # the same folder as C:\LLM on Windows
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
