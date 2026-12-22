"""0.13.2: the bugs an audit found in the page. NiceGUI user simulation with a fake Library; each test fails on
0.13.0. The dialogs and the narrow window were also looked at in a real browser."""
from __future__ import annotations

import asyncio
import gc
import re
from typing import Any

from nicegui import background_tasks, context, ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import holding_tab, inbox_tab, runs_tab, settings_tab, space_tab
from rulz_model_library.ui.new import style
from test_0100_ui import COMFY2, DL, LORA, Lib100, field, row, tab_of
from test_030_wiring_ui import button, click
from test_060_ui import Lib60, all_buttons, find_button
from test_090_ui import COPY, Lib90, run_with, until
from test_ui_actions import WIN_KEY, _page, texts
from test_ui_new_look import new_lib, open_page


def simulate(body: Any) -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            await body(user)

    asyncio.run(_run())


async def redrawn() -> None:
    """After a redraw NiceGUI deletes the dialogs made in the elements that are gone (weakref finalizers)."""
    for _ in range(5):
        gc.collect()
        await asyncio.sleep(0.02)


def test_the_confirm_dialog_of_keep_one_copy_stays_when_the_first_dialog_goes() -> None:
    async def body(user: Any) -> None:
        lib = Lib90()
        h = await _page(user, lib)
        kd = h['page'].actions.open_keep_one()
        await until(lambda: not kd.pending)
        click(kd.continue_btn)
        await until(lambda: lib.plan_calls)
        bd = h['page'].actions.dialogs[-1]
        await until(lambda: not bd.pending)
        kd.dialog.delete()  # what happens once its closing animation is over
        await redrawn()
        assert not bd.dialog.is_deleted and bd.dialog.value
        click(find_button(bd.dialog, 'Move to Holding'))
        await until(lambda: lib.run_calls)
        assert lib.run_calls[0][0] == [COPY]
        h['client'].__exit__(None, None, None)

    simulate(body)


def test_an_open_dialog_survives_a_redraw_of_the_detail_panel() -> None:
    async def body(user: Any) -> None:
        lib = Lib60()
        h = await _page(user, lib)
        page = h['page']
        lib._records[1]['actions_allowed'] = True
        page.library_tab.select_file(WIN_KEY)
        page.library_tab.refresh_detail()
        for text in ('Rename', 'Move', 'Delete'):
            click(button(page, text))
            pd = page.actions.dialogs[-1]
            lib._records[1]['size'] += 1  # e.g. it was hashed, or a scan ended
            page.library_tab.refresh_detail()
            await redrawn()
            assert not pd.dialog.is_deleted and pd.dialog.value, text
        h['client'].__exit__(None, None, None)

    simulate(body)


def test_accept_the_new_contents_can_be_asked_again_after_a_redraw_of_problems() -> None:
    async def body(user: Any) -> None:
        lib = Lib60()
        lib.make_changed()
        h = await _page(user, lib)
        page = h['page']
        tab = page.problems_tab
        tab.refresh()
        for _ in range(2):
            click(find_button(page.problems_tab._list_box, 'Accept the new contents'))
            dialog = tab._accept_dialog
            assert dialog.value and not dialog.is_deleted
            dialog.close()
            tab._drawn_sig = None
            tab.refresh()
            await redrawn()
            assert not dialog.is_deleted
        h['client'].__exit__(None, None, None)

    simulate(body)


def test_keep_one_copy_opens_without_a_folder_to_choose() -> None:
    async def body(user: Any) -> None:
        lib = Lib90()
        lib._roots.clear()
        lib._settings.roots.clear()
        h = await _page(user, lib)
        kd = h['page'].actions.open_keep_one()
        assert kd is not None and kd.folder_select.value is None
        await until(lambda: not kd.pending)
        h['client'].__exit__(None, None, None)

    simulate(body)


def test_the_error_of_a_background_read_is_shown(monkeypatch: Any) -> None:
    """A background task has no page of its own: ui.notify needs the tab's slot, else it raises and nothing shows."""
    async def body(user: Any) -> None:
        shown: list[tuple[str, Any]] = []

        def notify(message: str) -> None:
            shown.append((message, context.client))  # raises like ui.notify does when there is no slot

        for m in (holding_tab, inbox_tab, runs_tab, settings_tab, space_tab):
            monkeypatch.setattr(m, 'notify_error', notify)

        class Lib(Lib100):
            runs_view = Lib90.runs_view
            runs: list = []
            space = Lib60.space
            space_data: dict = {'total': {'files': 0, 'bytes': 0}}
            space_threads: list = []
            space_calls = 0

        lib = Lib()
        lib.inbox_path = DL
        h = await _page(user, lib)
        page, client = h['page'], h['client']

        def fail(*a: Any) -> Any:
            raise RuntimeError('locked')

        for name in ('held', 'runs_view', 'space', 'inbox_list', 'set_inbox_target'):
            setattr(lib, name, fail)
        client.__exit__(None, None, None)
        for tab, args in ((page.holding_tab, ()), (page.runs_tab, (True,)), (page.space_tab, ()), (page.inbox_tab, (True,))):
            shown.clear()
            task = background_tasks.create(tab.refresh_async(*args))
            await asyncio.wait([task])
            assert task.exception() is None and shown and shown[0][1] is client and 'locked' in shown[0][0], tab
        shown.clear()
        st = page.settings_tab
        st._target_wanted = COMFY2
        task = background_tasks.create(st._target_loop())
        await asyncio.wait([task])
        assert task.exception() is None and 'locked' in shown[0][0]

    simulate(body)


def test_a_growing_download_does_not_cut_off_the_typing_in_the_inbox() -> None:
    async def body(user: Any) -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        lib.waiting = [{'name': 'big.safetensors', 'path': DL + r'\big.safetensors', 'size': 10, 'why': 'Growing'}]
        h, tab = await tab_of(user, lib)
        (box,) = field(tab, 'Subfolder')
        lib.waiting = [dict(lib.waiting[0], name='bigger.safetensors', size=20)]
        await tab.refresh_async()
        assert field(tab, 'Subfolder') == [box]  # the same element: the cursor stays in it
        assert 'bigger.safetensors' in '\n'.join(texts(tab._box))
        # another file is ready while the user is in the box: it is drawn when they leave it
        for name, seen in (('focus', 1), ('blur', 2)):
            for listener in list(box._event_listeners.values()):
                if listener.type == name:
                    box._handle_event({'listener_id': listener.id, 'args': {}})
            lib.rows = [row(LORA), row(DL.join(['win:', r'\second.safetensors']))]
            await tab.refresh_async()
            assert len(field(tab, 'Subfolder')) == seen
        h['client'].__exit__(None, None, None)

    simulate(body)


def tips(btn: Any) -> list[str]:
    """The tooltips of a button that can show: those in it, and those aimed at it (Element.tooltip())."""
    inside = {e.id for e in btn.descendants()}
    return [e.text for e in btn.client.elements.values() if isinstance(e, ui.tooltip) and e.visible
            and (e.id in inside or e.props.get('target') == f'#{btn.html_id}')]


def test_the_move_buttons_have_one_tooltip_that_is_true_now() -> None:
    async def body(user: Any) -> None:
        lib = Lib90()
        lib.runs = [run_with(3)]
        h = await _page(user, lib)
        tab = h['page'].runs_tab
        await tab.refresh_async(True)
        next(e for e in tab._box.descendants() if isinstance(e, ui.checkbox)).set_value(False)
        btn = find_button(tab._box, 'Move the others to Holding')
        for busy in (True, False, True, False):
            tab.busy = busy
            tab._update_run('r1')
            assert btn.enabled is not busy and len(tips(btn)) == int(busy)
        h['client'].__exit__(None, None, None)

    simulate(body)


def test_the_inbox_button_has_one_tooltip_only_while_busy() -> None:
    async def body(user: Any) -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        h, tab = await tab_of(user, lib)
        for busy in (True, False, True, False):
            tab.busy = busy
            tab._update_summary()
            assert tab._move_btn.enabled is not busy and tips(tab._move_btn) == ([inbox_tab.BUSY_TEXT] if busy else [])
        h['client'].__exit__(None, None, None)

    simulate(body)


def test_the_first_note_does_not_redraw_the_panel_under_the_user() -> None:
    async def body(user: Any) -> None:
        lib = Lib60()
        state = {'state': 'missing', 'read_only': False}
        lib.notes_status = lambda: dict(state)
        h = await _page(user, lib)
        tab = h['page'].library_tab
        before = tab._detail_state(WIN_KEY)
        state['state'] = 'ok'  # the first note made notes.json
        assert tab._detail_state(WIN_KEY) == before
        state['read_only'] = True
        assert tab._detail_state(WIN_KEY) != before
        h['client'].__exit__(None, None, None)

    simulate(body)


# ---------------------------------------------------------------- the new look in a narrow window

def test_the_search_button_is_not_hidden_after_the_narrow_rules_show_it() -> None:
    css = style.css()
    hide = css.index('body.rz-new .rz-search-btn { display: none !important; }')
    assert css.count('.rz-search-btn { display: none') == 1
    assert hide < css.index('@media (max-width: 1239px)')  # same weight: the later rule wins
    band = css[css.index('@media (min-width: 700px) and (max-width: 1239px)'):]
    assert re.search(r'rz-search-open \.rz-rail-search \{\s*display: block !important', band)


def test_the_narrow_window_can_cancel_and_pause() -> None:
    async def body(user: Any) -> None:
        lib = new_lib()
        cancelled: list[int] = []
        lib.cancel_action = lambda *a, **k: cancelled.append(1)
        lib._act.update(running=True, op='move', name='big.safetensors', phase='copy', done=1, total=9)
        h = await open_page(user, lib)
        page = h['page']
        page.poll_status()
        rings = [e for e in h['client'].elements.values()
                 if 'rz-run-ring' in e._classes or 'rz-top-ring' in e._classes]
        assert len(rings) == 2
        for ring in rings:
            assert ring.tag == 'button' and ring.visible
            assert any('big.safetensors' in t for t in texts(ring))
            shown = [b for b in all_buttons(ring) if b.visible]
            assert [b.text for b in shown] == ['Cancel']
            click(shown[0])
            await until(lambda: cancelled)
            cancelled.clear()
        h['client'].__exit__(None, None, None)

    simulate(body)
