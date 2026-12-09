"""0.2.2 (B17): the lifecycle of the action dialogs: closing, double clicks, unexpected errors, the opened list."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from test_ui_actions import WIN_KEY, _page, held_entry
from test_ui_pages import FakeLibrary


def allowed_library() -> FakeLibrary:
    lib = FakeLibrary()
    lib._records[1]['actions_allowed'] = True
    return lib


def open_dialogs(client: Any) -> list[Any]:
    return [e for e in client.elements.values() if isinstance(e, ui.dialog) and e.value]


def test_closing_a_dialog_while_its_plan_is_worked_out_renders_nothing_into_it() -> None:
    async def _run() -> None:
        lib = allowed_library()
        gate = threading.Event()
        real_plan = lib.plan_action

        def slow_plan(*a: Any, **k: Any) -> dict[str, Any]:
            gate.wait(5)
            return real_plan(*a, **k)

        lib.plan_action = slow_plan  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_delete(WIN_KEY)
            assert pd is not None
            await asyncio.sleep(0.3)  # the plan is being worked out, off the loop
            assert pd.pending
            rendered: list[Any] = []
            pd.render = lambda plan: rendered.append(plan)  # type: ignore[method-assign]
            pd.dialog.close()
            pd.dialog.delete()  # what the dialog's hide handler does in the browser
            gate.set()
            await asyncio.wait_for(pd.initial, 5)  # the plan task ends without an error
            assert rendered == []
            assert pd.confirm_btn is not None and not pd.confirm_btn.enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_double_click_opens_one_dialog() -> None:
    async def _run() -> None:
        lib = allowed_library()
        lib._held = [held_entry(1)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            actions = h['page'].actions
            entry = lib._held[0]
            for name, call in (('rename', lambda: actions.open_rename(WIN_KEY)),
                               ('move', lambda: actions.open_move(WIN_KEY)),
                               ('delete', lambda: actions.open_delete(WIN_KEY)),
                               ('restore', lambda: actions.open_restore(entry)),
                               ('empty', lambda: actions.open_empty([entry]))):
                first = call()
                second = call()
                assert first is not None, name
                assert len(open_dialogs(h['client'])) == 1, name
                assert second is None, name
                await first.initial
                first.dialog.close()
                first.dialog.delete()
                assert open_dialogs(h['client']) == [], name
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_confirm_stays_off_after_an_unexpected_error() -> None:
    async def _run() -> None:
        lib = allowed_library()
        starts: list[str] = []

        def boom(key: str, fingerprint: Any = None) -> None:
            starts.append(key)
            raise RuntimeError('the index is broken')

        lib.delete = boom  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_delete(WIN_KEY)
            await pd.initial
            assert pd.confirm_btn.enabled
            await pd._confirm()
            assert starts == [WIN_KEY]
            assert not pd.confirm_btn.enabled
            await pd.replan()  # a new plan (an input changed) does not make it trustworthy again
            assert not pd.confirm_btn.enabled
            await pd._confirm()
            assert starts == [WIN_KEY]  # nothing was started a second time
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_refused_start_still_lets_the_user_try_again() -> None:
    async def _run() -> None:
        lib = allowed_library()
        lib.refuse_start = 'Another action is running.'
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_delete(WIN_KEY)
            await pd.initial
            await pd._confirm()
            assert pd.confirm_btn.enabled  # a plain refusal (ValueError) is not an unexpected error
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_list_of_opened_dialogs_does_not_grow() -> None:
    async def _run() -> None:
        lib = allowed_library()
        async with user_simulation() as user:
            h = await _page(user, lib)
            actions = h['page'].actions
            for _ in range(3):
                pd = actions.open_delete(WIN_KEY)
                await pd.initial
                assert len(actions.dialogs) == 1
                pd.dialog.close()
                pd.dialog.delete()
                assert actions.dialogs == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
