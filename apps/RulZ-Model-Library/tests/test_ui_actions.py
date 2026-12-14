"""UI tests for the file actions (dialogs, Holding tab, progress strip, settings) with the fake Library."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import ModelLibraryPage, actions, holding_tab, theme
from test_ui_pages import FakeLibrary

WIN_KEY = r'win:C:\LLM\style_v1_copy.safetensors'


def texts(element: Any) -> list[str]:
    return [e.text for e in element.descendants() if isinstance(e, ui.label)]


def buttons(page: ModelLibraryPage, label: str) -> list[Any]:
    out = []
    for el in page.library_tab._detail_box.descendants():
        if isinstance(el, ui.button) and el.text == label:
            out.append(el)
    return out


def held_entry(n: int = 1, **over: Any) -> dict[str, Any]:
    now = time.time()
    e = {'entry': f'win|C:\\.rulz-model-trash|2026120{n}T101010Z-0000000{n}', 'side': 'win',
         'id': f'2026120{n}T101010Z-0000000{n}', 'reason': 'delete', 'held_at': now - 86400,
         'expires_at': now + 86400 * 29, 'root_id': 'win-llm', 'size': 157_286_400 * n,
         'files': [{'name': f'old_{n}.safetensors', 'orig_path': f'C:\\LLM\\old_{n}.safetensors',
                    'size': 157_286_400 * n, 'present': True}], 'problem': ''}
    e.update(over)
    return e


async def settle(pd: Any, timeout: float = 5.0) -> None:
    """Wait until the plan for the latest input is on screen (Confirm stays off until then)."""
    end = time.monotonic() + timeout
    while pd.pending and time.monotonic() < end:
        await asyncio.sleep(0.05)
    assert not pd.pending


async def _page(user: Any, lib: FakeLibrary) -> dict[str, Any]:
    theme.setup()
    holder: dict[str, Any] = {}

    @ui.page('/')
    def _p() -> None:
        page = ModelLibraryPage(lib)
        holder['page'] = page
        holder['client'] = ui.context.client
        page.build()

    await user.open('/')
    holder['client'].__enter__()
    return holder


def test_action_buttons_are_off_with_a_reason_and_on_when_allowed() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.library_tab.select_file(WIN_KEY)
            for label in ('Rename', 'Move', 'Delete'):
                (btn,) = buttons(page, label)
                assert not btn.enabled
            # the HF-cache reason comes from the source
            lib._roots[1].kind = 'hf_cache'
            assert actions.action_block_reason(lib, lib._records[1]) == 'Hugging Face cache files are look-only.'
            lib._roots[1].kind = 'llm'
            lib._records[1]['actions_allowed'] = True
            page.library_tab.refresh_detail()
            for label in ('Rename', 'Move', 'Delete'):
                (btn,) = buttons(page, label)
                assert btn.enabled
            # a running action or scan turns them off again
            page.library_tab.set_busy(True)
            assert not buttons(page, 'Delete')[0].enabled
            page.library_tab.set_busy(False)
            assert buttons(page, 'Delete')[0].enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_download_that_may_be_unfinished_offers_only_delete() -> None:
    """0.10.0 (Grok review): move_allowed False turns Rename and Move off; Delete stays."""
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            lib._records[1]['actions_allowed'] = True
            lib._records[1]['move_allowed'] = False
            page.library_tab.select_file(WIN_KEY)
            page.library_tab.refresh_detail()
            assert not buttons(page, 'Rename')[0].enabled and not buttons(page, 'Move')[0].enabled
            assert buttons(page, 'Delete')[0].enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_delete_dialog_shows_the_plan_and_starts_the_action() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib.plan = {'ok': True, 'refusal': '', 'target': r'C:\.rulz-model-trash', 'cross': False,
                    'needs_hash': False, 'warnings': ['Delete frees no space until the holding folder is emptied.'],
                    'files': [{'path': r'C:\LLM\a.png', 'size': 10, 'model': False},
                              {'path': r'C:\LLM\a.safetensors', 'size': 1000, 'model': True}]}
        started: list[int] = []
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.actions.on_started = lambda: started.append(1)
            pd = page.actions.open_delete(WIN_KEY)
            await pd.initial
            await pd.replan()
            body = texts(pd.dialog)
            assert any('frees no space yet' in t and 'removed for good after 30 days' in t for t in body)
            assert any(t.startswith('2 files') for t in body)
            assert any('Delete frees no space' in t for t in body)
            assert 'Target' in body
            paths = [t for t in body if t.startswith('C:\\LLM\\a.')]
            assert paths == [r'C:\LLM\a.safetensors', r'C:\LLM\a.png']  # model first
            assert pd.confirm_btn.enabled
            await pd._confirm()
            assert ('delete', (WIN_KEY,)) in lib.calls and started == [1]
            assert page.actions.last_key == WIN_KEY
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_delete_dialog_with_a_refusal_has_no_confirm_and_zero_days_wording() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib.plan = {'ok': False, 'refusal': 'Hugging Face cache files are look-only.', 'files': [], 'target': '',
                    'cross': False, 'needs_hash': False, 'warnings': []}
        lib.update_settings(holding_days=0)
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_delete(WIN_KEY)
            await pd.initial
            await pd.replan()
            body = texts(pd.dialog)
            assert 'Hugging Face cache files are look-only.' in body
            assert any('kept until you empty them' in t for t in body)
            assert not pd.confirm_btn.enabled
            await pd._confirm()  # does nothing without an ok plan
            assert not any(c[0] == 'delete' for c in lib.calls)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_refused_start_shows_the_message_and_keeps_the_dialog() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib.refuse_start = 'A scan is running: wait for it to finish.'
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_delete(WIN_KEY)
            await pd.initial
            await pd.replan()
            await pd._confirm()
            assert pd.confirm_btn.enabled  # can try again
            assert not any(c[0] == 'delete' for c in lib.calls)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_rename_keeps_the_extension_and_move_sends_root_and_folder() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            acts = h['page'].actions
            pd = acts.open_rename(WIN_KEY)
            await pd.initial
            fields = [e for e in pd.dialog.descendants() if isinstance(e, ui.input)]
            assert fields[0].value == 'style_v1_copy'
            fields[0].value = 'renamed'
            await pd.initial
            await pd.replan()
            await settle(pd)
            assert lib.calls[-1] == ('plan_action', ('rename', WIN_KEY, 'renamed.safetensors', '', '', ''))
            await pd._confirm()
            assert ('rename', (WIN_KEY, 'renamed.safetensors')) in lib.calls

            assert acts.open_rename(WIN_KEY) is None  # busy: refused until the action ends
            lib._act['running'] = False
            h['page'].poll_status()
            pm = acts.open_move(WIN_KEY)
            await pm.initial
            sel = [e for e in pm.dialog.descendants() if isinstance(e, ui.select)][0]
            folder = [e for e in pm.dialog.descendants() if isinstance(e, ui.input)][0]
            assert sel.value == 'wsl-comfyui'  # first source other than the file's own
            folder.value = 'loras/styles'
            await pm.initial
            await pm.replan()
            await settle(pm)
            assert lib.calls[-1] == ('plan_action', ('move', WIN_KEY, '', 'wsl-comfyui', 'loras/styles', ''))
            await pm._confirm()
            assert ('move', (WIN_KEY, 'wsl-comfyui', 'loras/styles')) in lib.calls
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_move_dialog_shows_copy_and_verify_notice() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib.plan = {'ok': True, 'refusal': '', 'target': '/home/user/x.safetensors', 'cross': True,
                    'needs_hash': True, 'warnings': [],
                    'files': [{'path': r'C:\LLM\x.safetensors', 'size': 5 * 1024 ** 3, 'model': True}]}
        async with user_simulation() as user:
            h = await _page(user, lib)
            pm = h['page'].actions.open_move(WIN_KEY)
            await pm.initial
            await pm.replan()
            body = texts(pm.dialog)
            assert 'Copy and verify' in body
            assert any('hashed first' in t for t in body)
            assert any('can take minutes' in t for t in body)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_holding_tab_lists_entries_and_empty_all_shows_the_total() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._held = [held_entry(1), held_entry(2, reason='move-source', problem='A file is missing.',
                                               expires_at=None)]
        lib.plan = {'ok': True, 'refusal': '', 'files': [{'path': r'C:\.t\a', 'size': 157_286_400, 'model': True}],
                    'target': '', 'cross': False, 'needs_hash': False,
                    'warnings': ['This removes the files for good. It cannot be undone.']}
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            tab: holding_tab.HoldingTab = page.holding_tab
            await tab.refresh_async()
            body = texts(tab._list_box)
            assert 'old_1.safetensors' in body and 'old_2.safetensors' in body
            assert 'Deleted' in body and 'Moved: original' in body
            assert 'A file is missing.' in body
            assert 'Not removed automatically' in body  # entry 2 has a problem (was: 'Kept until you empty it')
            assert any(t.startswith('Removed for good on ') for t in body)
            assert r'C:\LLM\old_1.safetensors' in body
            assert page._hold_badge.text == '2' and page._hold_badge.visible
            summary = tab._summary.text
            assert '2 held' in summary and '450.0 MB' in summary and r'C:\.rulz-model-trash' in summary

            pd = page.actions.open_empty(list(tab.entries))
            await pd.initial
            await pd.replan()
            assert 'Remove 2 held entries for good' in texts(pd.dialog)
            body = texts(pd.dialog)
            assert any(t.startswith('2 files') and '300.0 MB' in t for t in body)
            assert any('cannot be undone' in t for t in body)
            await pd._confirm()
            assert ('empty', ([e['entry'] for e in lib._held],)) in lib.calls
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_holding_restore_dialog_has_a_new_name_field() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._held = [held_entry(1)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            await page.holding_tab.refresh_async()
            pd = page.actions.open_restore(lib._held[0])
            await pd.initial
            field = [e for e in pd.dialog.descendants() if isinstance(e, ui.input)][0]
            field.value = 'old_1_b.safetensors'
            await pd.initial
            await pd.replan()
            await settle(pd)
            call = [c for c in lib.calls if c[0] == 'plan_action'][-1]
            assert call[1] == ('restore', '', 'old_1_b.safetensors', '', '', lib._held[0]['entry'])
            await pd._confirm()
            assert ('restore', (lib._held[0]['entry'], 'old_1_b.safetensors')) in lib.calls
            assert page.actions.last_root_id == 'win-llm'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_progress_strip_cancel_and_result_with_mismatch_offer() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.actions.last_key = WIN_KEY
            lib._act.update(running=True, op='move', name='big.safetensors', phase='verifying', done=1024 ** 3,
                            total=4 * 1024 ** 3)
            page.poll_status()
            assert page._progress_card.visible and page._cancel_btn.visible
            assert 'Moving big.safetensors' in page._progress_label.text
            assert '1.0 GB of 4.0 GB' in page._progress_sub.text
            assert not page._rescan_btn.enabled
            assert page.library_tab.busy and page.actions.busy
            page._on_cancel_action()
            assert ('cancel_action', None) in lib.calls

            lib._act.update(running=False, error='x', error_code='mismatch',
                            last={'op': 'move', 'ok': False, 'message': 'Copy differs.', 'time': 5.0})
            page.poll_status()
            assert not page._cancel_btn.visible and not page._progress_card.visible
            assert page._result_card.visible
            body = texts(page._result_card)
            assert any('did not match the original' in t and 'Copy differs.' in t for t in body)
            again = [e for e in page._result_card.descendants()
                     if isinstance(e, ui.button) and e.text == 'Hash the original again']
            assert len(again) == 1
            page._hash_again(WIN_KEY)
            assert ('start_hashing', [WIN_KEY]) in lib.calls
            # the same finished action is not announced twice
            page._result_card.set_visibility(False)
            page.poll_status()
            assert not page._result_card.visible
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_finished_action_from_before_the_page_loaded_is_not_announced() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._act['last'] = {'op': 'delete', 'ok': True, 'message': 'Deleted.', 'time': 3.0}
        async with user_simulation() as user:
            h = await _page(user, lib)
            assert not h['page']._result_card.visible
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_rescan_shows_the_library_message_while_an_action_runs() -> None:
    async def _run() -> None:
        lib = FakeLibrary()

        def refuse(root_ids: Any = None) -> None:
            raise ValueError('A file action is running: wait for it to finish.')

        lib.rescan = refuse  # type: ignore[method-assign]
        async with user_simulation() as user:
            h = await _page(user, lib)
            h['page']._on_rescan()  # must not raise
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_duplicates_delete_this_copy_is_hidden_on_the_last_copy() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        for r in lib._records[:2]:
            r['actions_allowed'] = True
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.duplicates_tab.refresh()
            labels = [e for e in page.duplicates_tab._list_box.descendants()
                      if isinstance(e, ui.button) and e.text == 'Delete this copy']
            assert len(labels) == 2 and all(b.enabled for b in labels)
            lib._records = lib._records[:1]  # one copy left: the group is gone from the list
            lib.duplicates = lambda: [{'sha256': 'a' * 64, 'size': 1, 'count': 1, 'wasted': 0,  # type: ignore
                                       'files': [lib._records[0]]}]
            page.duplicates_tab.refresh()
            labels = [e for e in page.duplicates_tab._list_box.descendants()
                      if isinstance(e, ui.button) and e.text == 'Delete this copy']
            assert labels == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_settings_holding_days_is_validated_and_saved() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            inp = tab._holding_days_input
            assert inp.value == 30
            inp.value = 7
            await tab._save_holding_days()
            assert lib.settings().holding_days == 7
            for bad in (-1, 4000, 2.5, None):
                inp.value = bad
                await tab._save_holding_days()
                assert lib.settings().holding_days == 7
                assert inp.value == 7  # put back
            inp.value = 0
            await tab._save_holding_days()
            assert lib.settings().holding_days == 0
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_holding_tab_shows_damaged_and_orphan_entries() -> None:
    """Fix round 1 (A6): entries without a usable journal come with no date, reason or original path."""
    async def _run() -> None:
        lib = FakeLibrary()
        lib._held = [held_entry(1, state='damaged', reason='', held_at=None, expires_at=None, root_id='',
                                problem='This entry cannot be used: the journal cannot be read.',
                                files=[{'name': 'big.safetensors', 'orig_path': '', 'size': 10, 'present': True}]),
                     held_entry(2, state='orphan', reason='', held_at=None, expires_at=None, root_id='',
                                problem='This folder has no journal.',
                                files=[{'name': 'lost.safetensors', 'orig_path': '', 'size': 1, 'present': True}])]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab: holding_tab.HoldingTab = h['page'].holding_tab
            await tab.refresh_async()
            body = texts(tab._list_box)
            assert 'big.safetensors' in body and 'lost.safetensors' in body
            assert any('cannot be used' in t for t in body) and any('no journal' in t for t in body)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_renamed_file_stays_selected_under_its_new_key() -> None:
    """Fix round 1 (UI 5): the Library tab follows the file to its new key."""
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.poll_status()  # nothing finished yet
            page.library_tab.selected_key = WIN_KEY
            new_key = WIN_KEY.replace('style_v1_copy', 'style_v2')
            lib._act.update(running=False, last={'op': 'rename', 'ok': True, 'message': 'Renamed.', 'time': 9.0,
                                                 'key': new_key, 'from_key': WIN_KEY})
            page.poll_status()
            assert page.library_tab.selected_key == new_key
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_settings_switches_go_back_when_saving_fails() -> None:
    """Fix round 1 (B5): settings are saved off the event loop; a failed save puts the control back."""
    async def _run() -> None:
        lib = FakeLibrary()

        def fail(*a: Any, **k: Any) -> None:
            raise PermissionError('settings.json is locked')

        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            before = [(r.id, r.enabled) for r in lib.roots()]
            lib.set_root_enabled = fail  # type: ignore[method-assign]
            lib.update_settings = fail  # type: ignore[method-assign]
            rid = before[0][0]
            await tab._toggle_root(rid, not before[0][1])
            assert [(r.id, r.enabled) for r in lib.roots()] == before
            switch = tab._hash_auto_switch
            old = bool(lib.settings().hash_auto)
            switch.value = not old  # the user flips it; the save fails
            await tab._save_bool('hash_auto', not old, switch)
            assert switch.value == old
            tab._holding_days_input.value = 9
            await tab._save_holding_days()
            assert tab._holding_days_input.value == lib.settings().holding_days
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_holding_tab_shows_the_restore_note() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._held = [held_entry(1, note="Restore needs the source 'LLM' to be listed and on.")]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab: holding_tab.HoldingTab = h['page'].holding_tab
            await tab.refresh_async()
            assert "Restore needs the source 'LLM' to be listed and on." in texts(tab._list_box)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_confirm_sends_the_inputs_and_fingerprint_of_the_plan_on_screen() -> None:
    """Fix round 2 (Codex 1 + 3): the action is bound to the plan the user saw."""
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_rename(WIN_KEY)
            await pd.initial
            assert not pd.pending and pd.confirm_btn.enabled
            field = [e for e in pd.dialog.descendants() if isinstance(e, ui.input)][0]
            field.value = 'typed_but_not_planned'  # an input change: its plan is not on screen yet
            pd.pending = True  # (what schedule() does at once)
            await pd._confirm()
            assert not any(c[0] == 'rename' for c in lib.calls)  # refused while the new plan is pending
            await settle(pd)
            lib.plan = dict(lib.plan, fingerprint='fp-2')
            await pd.replan()
            await pd._confirm()
            assert ('rename', (WIN_KEY, 'typed_but_not_planned.safetensors')) in lib.calls
            assert lib.fingerprints[-1] == ('rename', 'fp-2')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_changed_plan_is_shown_again_and_needs_a_new_confirm() -> None:
    """Fix round 2: the Library says the files changed since the plan: the dialog plans again and stays open."""
    async def _run() -> None:
        lib = FakeLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_delete(WIN_KEY)
            await pd.initial
            lib.refuse_changed = 1
            lib.plan = dict(lib.plan, fingerprint='fp-new', files=[
                {'path': '/x/a.safetensors', 'size': 100, 'model': True},
                {'path': '/x/a.json', 'size': 5, 'model': False}])
            n_plans = sum(1 for c in lib.calls if c[0] == 'plan_action')
            await pd._confirm()
            assert sum(1 for c in lib.calls if c[0] == 'plan_action') == n_plans + 1  # planned again
            assert pd.dialog.value  # still open
            assert any('/x/a.json' in t for t in texts(pd.dialog))  # the new list is shown
            assert not any(c[0] == 'delete' for c in lib.calls)
            await pd._confirm()  # the user confirms the new list
            assert ('delete', (WIN_KEY,)) in lib.calls and lib.fingerprints[-1] == ('delete', 'fp-new')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_empty_sends_one_fingerprint_per_entry() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._held = [held_entry(1), held_entry(2)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_empty(list(lib._held))
            await pd.initial
            await pd._confirm()
            assert lib.fingerprints[-1] == ('empty', ['fp-1', 'fp-1'])
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
