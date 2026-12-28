"""0.10.0 in the page: the Inbox tab, the Downloads inbox card in Settings and the inbox move dialog. NiceGUI user
simulation with a fake Library (never the real Downloads folder)."""
from __future__ import annotations

import asyncio
import time
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.service import PlanChanged
from rulz_model_library.ui import app_page, batch_dialog, inbox_tab
from test_060_ui import find_button
from test_090_ui import until
from test_ui_actions import _page, texts
from test_ui_pages import FakeLibrary

DL = r'C:\Users\Test\Downloads'
LORA = r'win:C:\Users\Test\Downloads\style_v2.safetensors'
CKPT = r'win:C:\Users\Test\Downloads\mystery.safetensors'
HAVE = r'win:C:\Users\Test\Downloads\style_v1.safetensors'
HALF = r'win:C:\Users\Test\Downloads\half.safetensors'
COMFY = 'wsl-comfyui'
COMFY2 = 'win-comfyui'


def row(key: str, **over: Any) -> dict[str, Any]:
    name = key.rsplit('\\', 1)[-1]
    base = {'key': key, 'name': name, 'path': key[4:], 'size': 157_286_400, 'mtime': 1733000000.0, 'kind': 'lora',
            'format': 'safetensors', 'base_model': 'FLUX.2 Klein 9B',
            'civitai': {'model': 'Style V2', 'version': 'v2.0', 'type': 'LORA', 'base_model': 'FLUX.2 Klein 9B',
                        'url': 'https://civitai.com/models/1'},
            'hash_state': 'done', 'sha256': 'c' * 64, 'suggest_kind': 'loras', 'suggest_from': 'civitai',
            'suggest_root_id': COMFY, 'suggest_root_label': 'ComfyUI models (WSL)', 'suggest_folder': 'loras',
            'side_files': [], 'shared': '', 'already_have': [], 'maybe_unfinished': False,
            'ticked_by_default': True, 'why_not_ticked': ''}
    base.update(over)
    return base


class Lib100(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self.inbox_path = ''
        self.target_root = ''
        self.target_why = ''
        self.error = ''
        self.ready = 0
        self.rows: list[dict[str, Any]] = []
        self.waiting: list[dict[str, Any]] = []
        self.plans: list[list[dict[str, Any]]] = []
        self.starts: list[tuple[list[dict[str, Any]], Any]] = []
        self.changed = 0  # this many inbox_move_many calls answer PlanChanged
        self.fp = 'fp-1'
        self.refuse = ''  # set_inbox refuses with this
        self.set_calls: list[str] = []
        self.target_calls: list[str] = []
        self.checked = 0
        self.refused_keys: dict[str, str] = {}
        self.plan_warnings: list[str] = []
        self.downloads = DL
        self.gone_roots: set[str] = set()  # sources that are no longer offered
        self.target_delay = 0.0  # set_inbox_target takes this long (runs off the loop)

    def file(self, key: str) -> Any:
        found = next((r for r in self.rows if r['key'] == key), None)
        return found if found is not None else super().file(key)

    def inbox_settings(self) -> dict[str, Any]:
        effective = self.target_root or (COMFY if not self.target_why else '')
        return {'path': self.inbox_path, 'on': bool(self.inbox_path), 'target_root': self.target_root,
                'target_root_effective': effective, 'target_why': self.target_why,
                'target_choices': [c for c in [{'id': COMFY, 'label': 'ComfyUI models (WSL)', 'side': 'wsl'},
                                               {'id': COMFY2, 'label': 'ComfyUI (Windows)', 'side': 'win'}]
                                   if c['id'] not in self.gone_roots],
                'error': self.error}

    def inbox_status(self) -> dict[str, Any]:
        return {'on': bool(self.inbox_path), 'path': self.inbox_path, 'polling': True,
                'last_poll': 1733000000.0 if self.inbox_path else None, 'ready': self.ready or len(self.rows),
                'waiting': len(self.waiting), 'scanning': False, 'error': self.error}

    def inbox_list(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.rows]

    def inbox_waiting(self) -> list[dict[str, Any]]:
        return [dict(w) for w in self.waiting]

    def downloads_folder(self) -> str:
        return self.downloads

    def set_inbox(self, path: str) -> None:
        self.set_calls.append(path)
        if self.refuse:
            raise ValueError(self.refuse)
        self.inbox_path = path

    def set_inbox_target(self, root_id: str) -> None:
        self.target_calls.append(root_id)
        time.sleep(self.target_delay)
        self.target_root = root_id

    def inbox_check_now(self) -> None:
        self.checked += 1

    def inbox_plan_moves(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        self.plans.append([dict(i) for i in items])
        out = []
        for i in items:
            rec = next((r for r in self.rows if r['key'] == i['key']), {'name': i['key'], 'path': i['key'], 'size': 1})
            refusal = self.refused_keys.get(i['key'], '')
            out.append({'key': i['key'], 'name': rec['name'], 'path': rec['path'], 'size': rec['size'] + 10,
                        'root_id': i['root_id'], 'folder': i['folder'],
                        'target': f'/home/user/ComfyUI/models/{i["folder"]}/{rec["name"]}', 'cross': True,
                        'files': [{'path': rec['path'], 'size': rec['size'], 'model': True},
                                  {'path': rec['path'][:-12] + '.preview.png', 'size': 10, 'model': False}],
                        'refusal': refusal, 'warnings': [], 'included': not refusal})
        inc = [o for o in out if o['included']]
        return {'items': out, 'included': len(inc), 'refused': len(out) - len(inc),
                'total_bytes': sum(o['size'] for o in inc), 'warnings': list(self.plan_warnings),
                'fingerprint': self.fp}

    def inbox_move_many(self, items: list[dict[str, Any]], fingerprint: Any) -> None:
        self.starts.append(([dict(i) for i in items], fingerprint))
        if self.changed:
            self.changed -= 1
            self.fp = 'fp-2'
            raise PlanChanged()
        self._act.update(running=True, op='inbox-batch', name='style_v2.safetensors', done=5, total=10,
                         batch_done=1, batch_total=len(items))

    def finish(self, ok: bool, code: str, message: str, done: list, not_done: list) -> None:
        self._act.update(running=False, op='inbox-batch', name='', done=0, total=0, batch_done=0, batch_total=0)
        self._act['last'] = {'op': 'inbox-batch', 'ok': ok, 'code': code, 'message': message, 'time': time.time(),
                             'done': done, 'not_done': not_done, 'key': None, 'from_key': None}


async def tab_of(user: Any, lib: Lib100) -> tuple[dict[str, Any], Any]:
    h = await _page(user, lib)
    tab = h['page'].inbox_tab
    assert tab is not None
    await tab.refresh_async(True)
    return h, tab


def boxes(tab: Any) -> list[Any]:
    return [e for e in tab._box.descendants() if isinstance(e, ui.checkbox)]


def field(tab: Any, label: str) -> list[Any]:
    return [e for e in tab._box.descendants() if isinstance(e, (ui.input, ui.select)) and e.props.get('label') == label]


def box_text(el: Any) -> str:
    return '\n'.join(texts(el))


# ---------------------------------------------------------------- the tab

def test_the_inbox_tab_sits_after_library_and_a_library_without_the_inbox_has_none() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, Lib100())
            names = [t.props.get('name') for t in h['page'].tabs.default_slot.children]
            assert names[:2] == ['library', 'inbox']
            h['client'].__exit__(None, None, None)
        async with user_simulation() as user:
            h = await _page(user, FakeLibrary())
            names = [t.props.get('name') for t in h['page'].tabs.default_slot.children]
            assert 'inbox' not in names and h['page'].inbox_tab is None
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_off_the_tab_says_where_to_turn_it_on_and_switches_to_settings() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h, tab = await tab_of(user, Lib100())
            text = box_text(tab._box)
            assert 'The Downloads inbox is off.' in text and 'Settings' in text
            assert not any(b.text == 'Move ticked' for b in tab._box.descendants() if isinstance(b, ui.button))
            find_button(tab._box, 'Open Settings')
            h['page']._switch_tab('inbox')
            tab.on_goto('settings')  # what the button does
            assert h['page'].tabs.value == 'settings'
            assert 'off' in tab._status_label.text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_on_with_rows_shows_the_suggestions_ticked_and_the_status_line() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA, side_files=['style_v2.preview.png'])]
        lib.ready = 1
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            text = box_text(tab._box)
            assert 'style_v2.safetensors' in text and '150.0 MB' in text
            assert 'Style V2 v2.0' in text and 'FLUX.2 Klein 9B' in text and 'Hashed' in text
            assert 'Moves with it: style_v2.preview.png' in text
            assert [b.value for b in boxes(tab)] == [True]
            (root,) = field(tab, 'Put into')
            (folder,) = field(tab, 'Subfolder')
            assert root.value == COMFY and folder.value == 'loras'
            assert find_button(tab._box, 'Move ticked').enabled
            assert '1 ticked' in text
            assert '1 ready' in tab._status_label.text and 'Last checked' in tab._status_label.text
            assert h['page']._inbox_badge.text == '1' and h['page']._inbox_badge.visible
            tab._check_now()
            assert lib.checked == 1
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_badge_is_hidden_with_no_ready_files() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            assert not h['page']._inbox_badge.visible
            assert 'No finished downloads yet.' in box_text(tab._box)
            assert not find_button(tab._box, 'Move ticked').enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_already_have_says_where_unticks_and_offers_move_to_holding() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        have_path = r'C:\ComfyUI\models\loras\style_v1.safetensors'
        lib.rows = [row(HAVE, already_have=[{'key': 'win:' + have_path, 'path': have_path, 'root_label': 'ComfyUI'}],
                        ticked_by_default=False, why_not_ticked='You already have this file.')]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            text = box_text(tab._box)
            assert 'You already have it at' in text and have_path in text
            assert [b.value for b in boxes(tab)] == [False] and not boxes(tab)[0].enabled
            assert not find_button(tab._box, 'Move ticked').enabled
            find_button(tab._box, 'Move to Holding')  # the single-file Delete flow, opened for this key
            tab.actions.open_delete(HAVE)
            await until(lambda: any(c[0] == 'plan_action' and c[1][:2] == ('delete', HAVE) for c in lib.calls))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_maybe_unfinished_has_a_warning_badge_and_stays_unticked() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(HALF, maybe_unfinished=True, ticked_by_default=False,
                        why_not_ticked='The file may be shorter than its header says.')]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            text = box_text(tab._box)
            assert 'Maybe unfinished' in text and 'shorter than its header says' in text
            assert [b.value for b in boxes(tab)] == [False] and not boxes(tab)[0].enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_row_without_a_suggestion_needs_a_folder_before_it_can_be_ticked() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.target_why = 'Choose the ComfyUI folder for the inbox in Settings.'
        lib.rows = [row(CKPT, kind='other', civitai=None, suggest_kind='', suggest_from='', suggest_root_id='',
                        suggest_root_label='', suggest_folder='', ticked_by_default=False,
                        why_not_ticked='No folder is suggested.')]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            (cb,) = boxes(tab)
            assert cb.value is False and not cb.enabled
            assert inbox_tab.NO_FOLDER_TEXT in box_text(tab._box)
            (root,) = field(tab, 'Put into')
            (folder,) = field(tab, 'Subfolder')
            folder.set_value('checkpoints')
            assert not cb.enabled  # still no root
            root.set_value(COMFY2)
            assert cb.enabled
            cb.set_value(True)
            assert tab.ticked_items() == [{'key': CKPT, 'root_id': COMFY2, 'folder': 'checkpoints'}]
            folder.set_value('  ')
            assert cb.value is False and not cb.enabled and tab.ticked_items() == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_waiting_list_names_each_file_and_why() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.waiting = [{'name': 'big.safetensors', 'path': DL + r'\big.safetensors', 'size': 5_000_000_000,
                        'reason': 'changing', 'why': 'Still changing: written 10 seconds ago.', 'since': 1.0}]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            text = box_text(tab._box)
            assert [e.props.get('label') for e in tab._box.descendants() if isinstance(e, ui.expansion)] \
                == ['Waiting for downloads to finish (1)']
            assert 'big.safetensors' in text and 'Still changing: written 10 seconds ago.' in text
            assert '1 waiting' in tab._status_label.text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_user_edit_survives_a_refresh_and_a_new_file_starts_as_suggested() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            (folder,) = field(tab, 'Subfolder')
            folder.set_value('loras/mine')
            boxes(tab)[0].set_value(False)
            lib.rows = [row(LORA), row(CKPT, kind='checkpoint', suggest_folder='checkpoints')]
            await tab.refresh_async()
            assert [b.value for b in boxes(tab)] == [False, True]  # the user's untick stays, the new file is ticked
            assert [f.value for f in field(tab, 'Subfolder')] == ['loras/mine', 'checkpoints']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Move ticked

def test_move_ticked_sends_the_edited_rows_and_shows_the_plan() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA, side_files=['style_v2.preview.png']),
                    row(CKPT, kind='checkpoint', suggest_folder='checkpoints'),
                    row(HALF, maybe_unfinished=True, ticked_by_default=False)]
        lib.refused_keys = {CKPT: 'Not enough free space.'}
        lib.plan_warnings = ['The originals go to the holding folder after each copy is verified: the space in '
                             'Downloads (C:) is freed only when the holding folder is emptied.']
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            f1 = field(tab, 'Subfolder')[0]
            r2 = field(tab, 'Put into')[1]
            f1.set_value('loras/styles')
            r2.set_value(COMFY2)
            assert tab.ticked_items() == [{'key': LORA, 'root_id': COMFY, 'folder': 'loras/styles'},
                                          {'key': CKPT, 'root_id': COMFY2, 'folder': 'checkpoints'}]
            find_button(tab._box, 'Move ticked')  # the one primary button of the view
            tab._move_ticked()
            bd = tab.actions.dialogs[-1]
            await until(lambda: not bd.pending)
            assert lib.plans[-1] == tab.ticked_items()
            text = '\n'.join(texts(bd.dialog))
            assert '1 file to move' in text and 'to /home/user/ComfyUI/models/loras/styles/style_v2.safetensors' in text
            assert 'Moves with it: style_v2.preview.png' in text
            assert 'Not enough free space.' in text and 'Left in Downloads (1)' in text
            assert 'freed only when the holding folder is emptied' in text
            assert find_button(bd.dialog, 'Move files').enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_changed_plan_shows_the_new_plan_and_asks_again() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        lib.changed = 1
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            tab._move_ticked()
            bd = tab.actions.dialogs[-1]
            await until(lambda: not bd.pending)
            await bd._start()
            assert lib.starts[-1][1] == 'fp-1' and bd.stage == 'plan'  # nothing ran
            assert batch_dialog.CHANGED_TEXT in '\n'.join(texts(bd.dialog))
            assert len(lib.plans) == 2 and bd.plan['fingerprint'] == 'fp-2'
            assert find_button(bd.dialog, 'Move files').enabled
            await bd._start()
            assert lib.starts[-1][1] == 'fp-2' and bd.stage == 'running'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_progress_cancel_and_the_result_of_an_inbox_move() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA), row(CKPT, kind='checkpoint', suggest_folder='checkpoints')]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            tab._move_ticked()
            bd = tab.actions.dialogs[-1]
            await until(lambda: not bd.pending)
            await bd._start()
            assert bd.stage == 'running' and [i['key'] for i in lib.starts[-1][0]] == [LORA, CKPT]
            bd._poll()
            text = '\n'.join(texts(bd.dialog))
            assert '1 of 2 files' in text and 'Moving style_v2.safetensors' in text
            assert find_button(bd.dialog, 'Cancel').enabled
            bd._cancel_batch()
            assert ('cancel_action', None) in lib.calls
            lib.finish(False, 'cancelled', 'Cancelled.',
                       [{'name': 'style_v2.safetensors', 'path': LORA[4:], 'key': LORA,
                         'to': '/home/user/ComfyUI/models/loras/style_v2.safetensors'}],
                       [{'name': 'mystery.safetensors', 'path': CKPT[4:], 'key': CKPT}])
            bd._poll()
            assert bd.stage == 'result'
            text = '\n'.join(texts(bd.dialog))
            assert 'Stopped' in text and 'Cancelled.' in text  # a cancel is not an error
            assert 'Moved (1)' in text and 'to /home/user/ComfyUI/models/loras/style_v2.safetensors' in text
            assert 'Not moved: the batch stopped (1)' in text and 'mystery.safetensors' in text
            assert find_button(bd.dialog, 'Close').enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_failed_move_says_why_in_the_result() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            tab._move_ticked()
            bd = tab.actions.dialogs[-1]
            await until(lambda: not bd.pending)
            await bd._start()
            lib.finish(False, 'changed', 'The file changed since it was planned.', [],
                       [{'name': 'style_v2.safetensors', 'path': LORA[4:], 'key': LORA}])
            bd._poll()
            text = '\n'.join(texts(bd.dialog))
            assert 'The file changed since it was planned.' in text and 'Not moved: the batch stopped (1)' in text
            assert 'No file was moved.' in text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- the page strip

def test_the_page_strip_says_moving_from_downloads_and_counts_files() -> None:
    async def _run() -> None:
        assert app_page.OP_LABELS['inbox-batch'] == 'Moving from Downloads'
        lib = Lib100()
        lib.inbox_path = DL
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            lib._act.update(running=True, op='inbox-batch', name='style_v2.safetensors', done=500, total=1000,
                            batch_done=1, batch_total=4)
            page.poll_status()
            assert page._progress_label.text == 'Moving from Downloads style_v2.safetensors'
            assert page._progress_sub.text == '1 of 4 files'
            assert abs(page._progress_bar.value - 0.25) < 1e-9
            # a cancel is a stop, not an error
            shown: list[tuple] = []
            lib._act.update(running=False)
            lib._act['last'] = {'op': 'inbox-batch', 'ok': False, 'code': 'cancelled', 'message': 'Cancelled.',
                                'time': time.time() + 5, 'done': [], 'not_done': [{'name': 'a.safetensors'}]}
            import rulz_model_library.ui.app_page as ap
            orig = ap.notify_error
            ap.notify_error = lambda m, *a, **k: shown.append(('error', m))
            try:
                page._show_result(lib._act['last'], 'cancelled')
            finally:
                ap.notify_error = orig
            assert not shown
            assert 'Not moved: a.safetensors' in '\n'.join(texts(page._result_card))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_tab_reads_the_library_at_most_every_five_seconds() -> None:
    assert inbox_tab.REFRESH_SECONDS >= 5

    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            calls = []
            tab.refresh = lambda force=False: calls.append('refresh')  # type: ignore[method-assign]
            tab._update_badge_only = lambda: calls.append('badge')  # type: ignore[method-assign]
            tab._last_tick = 0.0
            tab.tick(True)
            tab.tick(True)
            tab.tick(False)
            assert calls == ['refresh']  # the later ticks are inside the five seconds
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Settings

def settings_input(page: Any) -> Any:
    return next(e for e in page.settings_tab._inbox_input.parent_slot.parent.descendants()
                if isinstance(e, ui.input) and e.props.get('label') == 'Downloads folder')


def test_the_settings_card_is_there_only_for_a_library_with_the_inbox() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, Lib100())
            tab = h['page'].settings_tab
            card_text = '\n'.join(texts(tab._inbox_input.parent_slot.parent))
            assert 'Downloads inbox' in card_text and '60 seconds' in card_text
            for label in ('Save folder', 'Use my Downloads folder', 'Turn off'):
                find_button(tab._inbox_input.parent_slot.parent, label)
            assert not find_button(tab._inbox_input.parent_slot.parent, 'Turn off').enabled  # it is off
            assert tab._inbox_target_select.value == ''
            h['client'].__exit__(None, None, None)
        async with user_simulation() as user:
            h = await _page(user, FakeLibrary())
            assert h['page'].settings_tab._inbox_input is None
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_use_my_downloads_folder_fills_the_field_with_the_patched_folder_and_save_turns_it_on() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.downloads = r'D:\Patched\Downloads'  # never the real folder
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            await tab._use_downloads_folder()
            assert tab._inbox_input.value == r'D:\Patched\Downloads'
            assert lib.set_calls == []  # only filled in
            await tab._save_inbox()
            assert lib.set_calls == [r'D:\Patched\Downloads'] and lib.inbox_path == r'D:\Patched\Downloads'
            assert tab._inbox_off_button.enabled
            await tab._turn_off_inbox()
            assert lib.set_calls[-1] == '' and lib.inbox_path == '' and tab._inbox_input.value == ''
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_refused_folder_shows_the_refusal_and_keeps_the_field() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.refuse = 'That folder is inside a folder the library already scans.'
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            tab._inbox_input.set_value(r'C:\LLM\sub')
            assert await tab._set_inbox(r'C:\LLM\sub', 'on') is False
            assert lib.inbox_path == '' and tab._inbox_input.value == r'C:\LLM\sub'
            await tab._save_inbox()  # the same refusal through the button
            assert lib.set_calls == [r'C:\LLM\sub', r'C:\LLM\sub']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_put_models_into_saves_the_choice_and_explains_when_automatic_cannot_pick() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.target_why = 'Choose the ComfyUI folder for the inbox in Settings.'
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            assert tab._inbox_why.visible and 'Choose the ComfyUI folder' in tab._inbox_why.text
            sel = tab._inbox_target_select
            assert list(sel.options)[0] == '' and COMFY in sel.options
            tab._target_wanted = COMFY2
            await tab._target_loop()
            assert lib.target_calls == [COMFY2] and lib.target_root == COMFY2
            assert not tab._inbox_why.visible  # a chosen folder is a pick
            tab.refresh()  # showing what the Library has writes nothing
            assert lib.target_calls == [COMFY2]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- review fixes

def test_a_tick_is_cleared_when_the_row_becomes_blocked() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA), row(CKPT, kind='checkpoint', suggest_folder='checkpoints')]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            for cb in boxes(tab):
                cb.set_value(False)
                cb.set_value(True)  # the user's own tick on both
            assert len(tab.ticked_items()) == 2
            have = r'C:\ComfyUI\models\loras\style_v2.safetensors'
            lib.rows = [row(LORA, already_have=[{'key': 'win:' + have, 'path': have, 'root_label': 'ComfyUI'}],
                            ticked_by_default=False),
                        row(CKPT, kind='checkpoint', suggest_folder='checkpoints', maybe_unfinished=True,
                            ticked_by_default=False)]
            await tab.refresh_async()
            assert [b.value for b in boxes(tab)] == [False, False]
            assert not any(b.enabled for b in boxes(tab))
            assert tab.ticked_items() == []  # what is shown is what is sent
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_stored_root_that_is_gone_is_cleared_and_the_row_unticked() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            field(tab, 'Put into')[0].set_value(COMFY2)
            assert tab.ticked_items() == [{'key': LORA, 'root_id': COMFY2, 'folder': 'loras'}]
            lib.gone_roots = {COMFY2}
            lib.rows = [row(LORA, suggest_root_id='')]
            await tab.refresh_async()
            assert tab.dest[LORA]['root_id'] == '' and field(tab, 'Put into')[0].value is None
            assert boxes(tab)[0].value is False and not boxes(tab)[0].enabled
            assert tab.ticked_items() == []
            assert not tab._can_tick(tab.rows[0])
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_result_lists_plan_refusals_apart_from_files_that_stopped_and_shows_why() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA), row(CKPT, kind='checkpoint', suggest_folder='checkpoints'), row(HALF)]
        lib.refused_keys = {CKPT: 'Not enough free space.'}
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            tab._move_ticked()
            bd = tab.actions.dialogs[-1]
            await until(lambda: not bd.pending)
            await bd._start()
            lib.finish(False, 'failed', 'Copy failed.', [],
                       [{'name': 'style_v2.safetensors', 'path': LORA[4:], 'key': LORA, 'why': 'Disk error.'},
                        {'name': 'half.safetensors', 'path': HALF[4:], 'key': HALF}])
            bd._poll()
            text = '\n'.join(texts(bd.dialog))
            assert 'Not moved: refused in the plan (1)' in text and 'Not enough free space.' in text
            assert 'Not moved: the batch stopped (2)' in text
            assert 'Disk error.' in text  # the per-file why
            assert text.count('Copy failed.') >= 2  # the message, and the file without a why
            assert 'Every file was moved' not in text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_edits_are_kept_while_a_file_is_waiting_but_not_its_tick_or_across_paths() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.rows = [row(LORA)]
        async with user_simulation() as user:
            h, tab = await tab_of(user, lib)
            field(tab, 'Subfolder')[0].set_value('loras/mine')
            boxes(tab)[0].set_value(False)
            # it goes back to waiting for a moment
            lib.rows = []
            lib.waiting = [{'name': 'style_v2.safetensors', 'path': LORA[4:], 'size': 1, 'reason': 'changing',
                            'why': 'Still changing.', 'since': 1.0}]
            await tab.refresh_async()
            lib.waiting = []
            lib.rows = [row(LORA)]
            await tab.refresh_async()
            assert field(tab, 'Subfolder')[0].value == 'loras/mine'  # the edit stayed
            assert boxes(tab)[0].value is True  # the tick did not: ticked_by_default again
            # gone for good (moved): the edit goes
            lib.rows = []
            await tab.refresh_async()
            assert LORA not in tab._edits
            lib.rows = [row(LORA)]
            await tab.refresh_async()
            assert field(tab, 'Subfolder')[0].value == 'loras'
            # another inbox folder: every edit goes
            field(tab, 'Subfolder')[0].set_value('loras/other')
            lib.inbox_path = r'D:\Other'
            await tab.refresh_async()
            assert tab._edits == {} and field(tab, 'Subfolder')[0].value == 'loras'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_rapid_target_selections_save_one_at_a_time_and_the_latest_wins() -> None:
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.target_delay = 0.2
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            tab._on_inbox_target(COMFY)
            await asyncio.sleep(0.05)  # that save is running now
            tab._on_inbox_target(COMFY2)
            tab._on_inbox_target('')
            tab._on_inbox_target(COMFY2)
            await until(lambda: not tab._target_saving and tab._target_wanted is None, 8)
            assert lib.target_calls == [COMFY, COMFY2]  # never two at once; the middle ones were skipped
            assert lib.target_root == COMFY2
            assert tab._inbox_target_select.value == COMFY2  # shows what was saved
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_saved_target_that_is_gone_does_not_break_the_page() -> None:
    """Grok review: a saved "Put models into" source that was turned off or removed made the select refuse its
    value at page build, so the page never opened. It is shown as no longer available, and showing saves nothing."""
    async def _run() -> None:
        lib = Lib100()
        lib.inbox_path = DL
        lib.target_root = 'gone-root'
        lib.target_why = 'The ComfyUI folder chosen for the inbox is turned off or no longer listed.'
        async with user_simulation() as user:
            h = await _page(user, lib)
            sel = h['page'].settings_tab._inbox_target_select
            assert sel.value == 'gone-root'
            assert 'No longer available' in sel.options['gone-root']
            h['page'].settings_tab._sync_inbox()
            await asyncio.sleep(0.05)
            assert lib.target_calls == []  # nothing was saved by showing it
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
