"""0.17.0 in the page: the Repair button of Problems and its dialog, the running repair, its result, the notice of a
repair that is not finished, and what Holding says of the damaged file. Most tests use a fake Library; the last ones click
through a real Library with a really damaged file in a temp folder."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import repairs
from rulz_model_library.ui import repair_dialog
from rulz_model_library.ui.actions import OP_LABELS, REASON_LABELS
from repair_crash import BAD, GOOD
from test_030_wiring_ui import click
from test_060_ui import Lib60, all_buttons, find_button, labels
from test_090_ui import NOPE, Lib90, until
from test_0100_ui import Lib100
from test_0132_audit_ui import tips
from test_0170_repair import E, X, half_way, lab, second_copy  # noqa: F401  (lab is a fixture)
from test_fileops_service import no_real_detection  # noqa: F401
from test_ui_actions import WIN_KEY, _page, held_entry
from test_ui_new_look import open_page

BOTH_LOOKS = ('old', 'new')
HOSTILE = '<img src=x onerror=alert(1)>.safetensors'
DONOR = 'lib:wsl:/home/user/more/copy.safetensors'
BACKUP = 'backup:' + 'a' * 64
TARGET = r'C:\LLM\style_v1_copy.safetensors'
HOLDING = r'C:\.rulz-model-trash'


class Changed(ValueError):
    code = 'changed'


class LibRepair(Lib60):
    def __init__(self) -> None:
        super().__init__()
        self.make_changed()
        self.donors: list[dict[str, Any]] = [
            {'id': DONOR, 'kind': 'library', 'path': '/home/user/more/' + HOSTILE, 'source': 'Other models',
             'side': 'wsl', 'status': 'Its last re-check was fine', 'warnings': []},
            {'id': BACKUP, 'kind': 'backup', 'path': r'E:\Backups\x.safetensors', 'source': 'Backup', 'side': 'win',
             'status': 'Backup, checked and fine', 'warnings': []}]
        self.refusal = ''
        self.none_text = ''
        self.plan_refusal = ''
        self.changed = 0  # repair() raises PlanChanged this many times
        self.gate: threading.Event | None = None  # repair() waits for it
        self.made: list[tuple] = []
        self.looked = 0
        self.open: list[dict[str, Any]] = []
        self.status: dict[str, Any] = {'running': False}
        self.notice_list: list[dict[str, Any]] = []

    def problems(self) -> list[dict[str, Any]]:
        return [dict(r, repairable=not r['is_link'] and not self.open and 'changed on disk' in r['flags'])
                for r in super().problems()]

    def repair_donors(self, key: str) -> dict[str, Any]:
        self.looked += 1
        rec = self.file(key)
        return {'ok': not self.refusal, 'refusal': self.refusal,
                'file': None if self.refusal else {k: rec[k] for k in ('key', 'name', 'path', 'side', 'size')},
                'donors': [] if self.refusal else list(self.donors), 'none_text': self.none_text}

    def repair_plan(self, key: str, donor_id: str) -> dict[str, Any]:
        self.made.append(('plan', donor_id))
        return {'ok': not self.plan_refusal, 'refusal': self.plan_refusal, 'from': donor_id, 'target': TARGET,
                'holding': HOLDING, 'size': 2048, 'free': 4096, 'warnings': ['This file has 2 names on the disk.'],
                'steps': ['It is read once more.', f'It goes to Holding: {HOLDING}', 'The good copy gets the name.'],
                'fingerprint': 'print-' + donor_id}

    def repair(self, key: str, donor_id: str, fingerprint: str) -> None:
        if self.gate is not None:
            self.gate.wait(5)
        if self.changed:
            self.changed -= 1
            raise Changed('The files changed since the plan was made.')
        self.made.append(('repair', key, donor_id, fingerprint))
        self.status = {'running': True, 'op': 'repair', 'name': 'face.safetensors', 'phase': 'check', 'done': 0,
                       'total': 300}

    def action_status(self) -> dict[str, Any]:
        return dict(self.status)

    def cancel_action(self) -> None:
        self.made.append(('cancel',))

    def repair_open(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.open]

    def repair_try_again(self, repair_id: str) -> None:
        self.made.append(('again', repair_id))

    def repair_stop(self, repair_id: str) -> None:
        self.made.append(('stop', repair_id))
        self.open = []

    def notices(self) -> list[dict[str, Any]]:
        return list(self.notice_list)

    def dismiss_notice(self, notice_id: str) -> None:
        self.made.append(('dismiss', notice_id))


def open_record(state: str = 'stuck', **over: Any) -> dict[str, Any]:
    out = {'id': 'abc123', 'name': HOSTILE, 'path': '/home/user/ComfyUI/' + HOSTILE, 'state': state,
           'held_path': r'C:\.rulz-model-trash\x', 'text': 'The repair stopped half way.', 'can_try': True}
    out.update(over)
    return out


async def open_look(user: Any, lib: Any, look: str) -> dict[str, Any]:
    lib._settings.ui = look
    return await (open_page if look == 'new' else _page)(user, lib)


def done(h: dict[str, Any]) -> None:
    h['client'].__exit__(None, None, None)


async def open_dialog(user: Any, lib: LibRepair, look: str = 'old') -> tuple[dict[str, Any], Any]:
    h = await open_look(user, lib, look)
    page = h['page']
    page._switch_tab('problems')
    click(find_button(page.problems_tab._list_box, 'Repair from a healthy copy'))
    await until(lambda: len(page.actions.dialogs) == 1)
    pd = page.actions.dialogs[0]
    await until(lambda: bool(pd.plan) and not pd.pending)
    return h, pd


def run_both(body: Any) -> None:
    for look in BOTH_LOOKS:
        async def _run(look: str = look) -> None:
            async with user_simulation() as user:
                await body(user, look)

        asyncio.run(_run())


# ---------------------------------------------------------------- the Problems row and the dialog

def test_the_row_offers_repair_first_and_keeps_accept() -> None:
    async def body(user: Any, look: str) -> None:
        h = await open_look(user, LibRepair(), look)
        h['page']._switch_tab('problems')
        box = h['page'].problems_tab._list_box
        names = [b.text for b in all_buttons(box)]
        assert names.index('Repair from a healthy copy') < names.index('Accept the new contents')
        text = labels(box)
        assert 'moves this file to Holding' in text and 'does not repair' not in text
        done(h)

    run_both(body)


def test_a_row_that_cannot_be_repaired_has_no_button_and_says_why() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.open = [open_record()]
        h = await open_look(user, lib, look)
        h['page']._switch_tab('problems')
        box = h['page'].problems_tab._list_box
        assert 'Repair from a healthy copy' not in [b.text for b in all_buttons(box)]
        assert 'A repair of this file is not finished' in labels(box)
        lib.open = []
        lib.file(WIN_KEY)['is_link'] = True
        h['page'].problems_tab.refresh()
        assert 'This is a link: repair the file it points to.' in labels(box)
        done(h)

    run_both(body)


def test_the_dialog_lists_the_copies_and_repairs_from_the_chosen_one() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        h, pd = await open_dialog(user, lib, look)
        assert lib.looked == 1 and lib.made == [('plan', DONOR)]
        text = labels(pd.dialog)
        assert 'Damaged file' in text and 'Changed on disk' in text and TARGET in text
        assert '1. It is read once more.' in text and f'2. It goes to Holding: {HOLDING}' in text
        assert 'This file has 2 names on the disk.' in text and '2.0 KB to copy · 4.0 KB free' in text
        # the choice is plain text (never HTML), the first is preselected
        assert pd.choice.value == DONOR and 'html' not in pd.choice.props
        options = pd.choice.options
        assert options[DONOR] == f'Other models · WSL · Its last re-check was fine\n/home/user/more/{HOSTILE}'
        assert options[BACKUP] == 'Backup, checked and fine\nE:\\Backups\\x.safetensors'
        assert not any(isinstance(e, ui.html) for e in pd.dialog.descendants() if HOSTILE in str(e._text or ''))
        pd.choice.set_value(BACKUP)
        await until(lambda: pd.donor_id == BACKUP and not pd.pending and pd.plan.get('donor_id') == BACKUP)
        assert pd.choice.value == BACKUP and lib.looked == 1
        assert [b.text for b in all_buttons(pd.dialog)] == ['Cancel', 'Repair']
        click(find_button(pd.dialog, 'Repair'))
        await until(lambda: pd.closed)
        assert lib.made[-1] == ('repair', WIN_KEY, BACKUP, 'print-' + BACKUP)
        done(h)

    run_both(body)


def test_no_copy_and_a_refusal_leave_repair_off() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.donors, lib.none_text = [], 'No healthy copy was found. Looked at: the library and the backup folder.'
        h, pd = await open_dialog(user, lib, look)
        assert lib.none_text in labels(pd.dialog) and not pd.confirm_btn.enabled and lib.made == []
        click(find_button(pd.dialog, 'Cancel'))
        await until(lambda: pd.closed)
        lib.refusal = 'This file has no "Changed on disk" result any more: run Re-check on it.'
        click(find_button(h['page'].problems_tab._list_box, 'Repair from a healthy copy'))
        await until(lambda: len(h['page'].actions.dialogs) == 1)
        pd = h['page'].actions.dialogs[0]
        await until(lambda: bool(pd.plan))
        assert lib.refusal in labels(pd.dialog) and not pd.confirm_btn.enabled
        assert TARGET in labels(pd.dialog)  # the file is still named
        done(h)

    run_both(body)


def test_a_refused_plan_shows_why_and_the_next_choice_looks_again() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.plan_refusal = 'Not enough free space next to the file.'
        h, pd = await open_dialog(user, lib, look)
        assert lib.plan_refusal in labels(pd.dialog) and not pd.confirm_btn.enabled
        lib.plan_refusal = ''
        pd.choice.set_value(BACKUP)
        await until(lambda: pd.plan.get('ok') and not pd.pending)
        assert lib.looked == 2 and pd.confirm_btn.enabled
        done(h)

    run_both(body)


def test_changed_files_are_looked_up_and_planned_again_before_anything_starts() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.changed = 1
        h, pd = await open_dialog(user, lib, look)
        click(find_button(pd.dialog, 'Repair'))
        await until(lambda: lib.looked == 2 and not pd.pending and pd.confirm_btn.enabled)
        assert not pd.closed and not [c for c in lib.made if c[0] == 'repair']
        click(find_button(pd.dialog, 'Repair'))
        await until(lambda: pd.closed)
        assert lib.made[-1][0] == 'repair'
        done(h)

    run_both(body)


def test_cancel_while_it_plans_again_stops_the_repair(caplog) -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.gate = threading.Event()
        h, pd = await open_dialog(user, lib, look)
        click(find_button(pd.dialog, 'Repair'))
        await until(lambda: pd._confirming)
        click(find_button(pd.dialog, 'Cancel'))
        await until(lambda: pd.closed)
        assert ('cancel',) not in lib.made
        lib.gate.set()
        await until(lambda: ('cancel',) in lib.made)
        assert [c[0] for c in lib.made] == ['plan', 'repair', 'cancel']
        done(h)

    run_both(body)
    assert not [r for r in caplog.records if r.levelname in ('ERROR', 'CRITICAL')]


def test_cancel_while_any_action_plans_again_stops_it(caplog) -> None:
    """The plain plan dialog too (move, rename, delete, restore, empty, copy back)."""
    async def _run() -> None:
        lib = Lib90()
        go, real = threading.Event(), lib.move
        lib.move = lambda *a: (go.wait(5), real(*a))
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_move(WIN_KEY)
            await until(lambda: pd.confirm_btn.enabled and not pd.pending)
            click(find_button(pd.dialog, 'Move'))
            await until(lambda: pd._confirming)
            click(find_button(pd.dialog, 'Cancel'))
            await until(lambda: pd.closed)
            assert ('cancel_action', None) not in lib.calls
            go.set()
            await until(lambda: ('cancel_action', None) in lib.calls)
            assert [c[0] for c in lib.calls if c[0] in ('move', 'cancel_action')] == ['move', 'cancel_action']
            lib.calls.clear()
            h['page'].actions.busy = False
            pd = h['page'].actions.open_move(WIN_KEY)  # without Cancel nothing is stopped
            await until(lambda: pd.confirm_btn.enabled and not pd.pending)
            click(find_button(pd.dialog, 'Move'))
            await until(lambda: pd.closed and not pd._confirming)
            assert 'cancel_action' not in [c[0] for c in lib.calls]
            done(h)

    asyncio.run(_run())
    assert not [r for r in caplog.records if r.levelname in ('ERROR', 'CRITICAL')]


def test_cancel_while_a_batch_plans_again_stops_the_batch(caplog) -> None:
    async def _run() -> None:
        lib = Lib90()
        go, real = threading.Event(), lib.delete_many
        lib.delete_many = lambda *a: (go.wait(5), real(*a))
        async with user_simulation() as user:
            h = await _page(user, lib)
            bd = h['page'].actions.open_batch([WIN_KEY, NOPE])
            await until(lambda: bd.stage == 'plan' and not bd.pending)
            click(find_button(bd.dialog, 'Move to Holding'))
            await until(lambda: bd._starting)
            click(find_button(bd.dialog, 'Cancel'))
            await until(lambda: bd.closed)
            assert ('cancel_action', None) not in lib.calls
            go.set()
            await until(lambda: ('cancel_action', None) in lib.calls)
            assert lib.run_calls
            done(h)

    asyncio.run(_run())
    assert not [r for r in caplog.records if r.levelname in ('ERROR', 'CRITICAL')]


def test_cancel_while_an_inbox_move_plans_again_stops_the_move(caplog) -> None:
    async def _run() -> None:
        lib = Lib100()
        go = threading.Event()
        started: list[Any] = []
        lib.inbox_move_many = lambda *a: (go.wait(5), started.append(a))
        lib.inbox_plan_moves = lambda items: {'items': [dict(i, name='a', path='a', size=1, refusal='', warnings=[])
                                                       for i in items], 'total_bytes': 1, 'fingerprint': 'f'}
        async with user_simulation() as user:
            h = await _page(user, lib)
            bd = h['page'].actions.open_inbox_move([{'key': WIN_KEY, 'root_id': 'win-llm', 'folder': ''}])
            await until(lambda: bd.stage == 'plan' and not bd.pending)
            click(find_button(bd.dialog, 'Move files'))
            await until(lambda: bd._starting)
            click(find_button(bd.dialog, 'Cancel'))
            await until(lambda: bd.closed)
            go.set()
            await until(lambda: ('cancel_action', None) in lib.calls)
            assert started
            done(h)

    asyncio.run(_run())
    assert not [r for r in caplog.records if r.levelname in ('ERROR', 'CRITICAL')]


# ---------------------------------------------------------------- the running repair and its result

def test_the_words_of_the_running_repair_and_when_cancel_is_there() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        h = await open_look(user, lib, look)
        page = h['page']
        for phase, words, cancel in (('look', 'reading the files to see what is there · 40%', False),
                                     ('check', 'reading the damaged file · 40%', True),
                                     ('copy', 'copying the healthy copy · 40%', True),
                                     ('verify', 'reading back · 40%', True), ('place', 'putting it in place', False),
                                     ('record', 'updating the library list', False), ('', '', False)):
            lib.status = {'running': True, 'op': 'repair', 'name': 'face.safetensors', 'phase': phase, 'done': 120,
                          'total': 300}
            page.poll_status()
            assert page._progress_label.text == 'Repairing face.safetensors'
            assert page._progress_sub.text == words and page._cancel_btn.visible is cancel
        lib.status = {'running': True, 'op': 'repair', 'name': 'an unfinished repair', 'phase': ''}
        page.poll_status()
        assert page._progress_label.text == 'Looking at an unfinished repair'
        lib.status = {'running': True, 'op': 'move', 'name': 'x', 'phase': 'verify'}
        page.poll_status()
        assert page._cancel_btn.visible is True  # other actions keep their Cancel
        done(h)

    run_both(body)


RESULTS = (
    (True, '', 'Repaired from D. The damaged file is in Holding. If ComfyUI has this model loaded, restart it.',
     'Repaired'),
    (True, 'healthy', 'The file reads correctly now, so nothing was changed.', 'Nothing changed'),
    (True, 'stopped', 'The file is there.', 'Not tracked any more'),
    (True, '', 'This repair is not followed any more.', 'Repaired'),  # the code decides, never the text
    (False, 'moved-away', 'There is no file at x any more.', 'Not there any more'),
    (False, 'several', 'x is repaired. y was not repaired.', 'Unfinished repairs'),
    (False, 'unstable', 'x read differently than at the re-check. Nothing was changed.', 'Not repaired'),
    (False, 'repair-donor', 'Not repaired: the healthy copy is damaged too.', 'Not repaired'),
    (False, 'in-use', 'Not repaired: close the program.', 'Not repaired'),
    (False, 'changed', 'Not repaired: the file was changed.', 'Not repaired'),
    (False, 'cancelled', 'Cancelled. The file was not touched.', 'Cancelled'),
    (False, 'unclear', 'It is not known whether it finished.', 'Not known'),
    (False, 'stuck', 'The repair stopped half way.', 'Stopped half way'),
    (False, 'name-taken', 'Another file took the name.', 'Not repaired'),
    (False, 'index', 'x is repaired, but the library list could not be updated.', 'List not updated'),
    (False, 'os', 'The list could not be saved. The repair stays open.', 'Still open'),
)


def test_each_result_is_said_in_a_word_and_never_offers_a_new_hash() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        h = await open_look(user, lib, look)
        page = h['page']
        page.actions.last_key = WIN_KEY
        for n, (ok, code, message, word) in enumerate(RESULTS):
            holding = 'id-1' if n == 0 else ''
            lib.status = {'running': False, 'error_code': '' if ok else code,
                          'last': {'op': 'repair', 'ok': ok, 'code': code, 'message': message, 'time': 10 + n,
                                   'holding_id': holding}}
            page.poll_status()
            card = page._result_card
            said = repair_dialog.without_word(word, message)  # the heading is not said twice
            assert card.visible and labels(card).split('\n')[:2] == [word, said], labels(card)
            assert said[1:] in message and not said.startswith(word + ':') and not said.startswith(word + '.')
            names = [b.text for b in all_buttons(card)]
            assert names == (['Show in Holding', 'Dismiss'] if holding else ['Dismiss']), names
            if holding:
                click(find_button(card, 'Show in Holding'))
                assert page.tabs.value == 'holding'
        done(h)

    run_both(body)


def test_the_look_at_the_start_is_shown_to_a_page_opened_later_until_it_is_closed() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        last = {'op': 'repair', 'ok': False, 'code': 'name-taken', 'message': 'Another file took the name.', 'time': 5}
        lib.status = {'running': False, 'last': dict(last, at_start=True)}
        h = await open_look(user, lib, look)
        card = h['page']._result_card
        assert card.visible and 'Another file took the name.' in labels(card)
        click(find_button(card, 'Dismiss'))
        assert not card.visible and ('dismiss', 'repairs-at-start') in lib.made
        done(h)
        lib.made.clear()
        lib.status = {'running': False, 'last': last}  # any other result that was over before the page loaded
        h = await open_look(user, lib, look)
        assert not h['page']._result_card.visible
        done(h)

    run_both(body)


def test_a_flagged_file_is_never_offered_a_new_hash_after_a_mismatch() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        h = await open_look(user, lib, look)
        page = h['page']
        page.actions.last_key = WIN_KEY
        lib.status = {'running': False, 'error_code': 'mismatch',
                      'last': {'op': 'move', 'ok': False, 'message': 'x', 'time': 5}}
        page.poll_status()
        assert 'Hash the original again' not in [b.text for b in all_buttons(page._result_card)]
        lib.file(WIN_KEY)['flags'] = []
        lib.status['last']['time'] = 6
        page.poll_status()
        assert 'Hash the original again' in [b.text for b in all_buttons(page._result_card)]
        done(h)

    run_both(body)


# ---------------------------------------------------------------- the notices

def test_an_open_repair_stays_on_the_page_with_try_again_and_stop() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.open = [open_record()]
        h = await open_look(user, lib, look)
        page = h['page']
        box = page._notice_box
        text = labels(box)
        assert 'Stopped half way' in text and f'Repair not finished: {HOSTILE}' in text
        assert 'The repair stopped half way.' in text and r'C:\.rulz-model-trash\x' in text
        assert [b.text for b in all_buttons(box)] == ['Try again', 'Stop tracking']  # no way to close it
        click(find_button(box, 'Try again'))
        await until(lambda: ('again', 'abc123') in lib.made)
        click(find_button(box, 'Stop tracking'))
        await until(lambda: any(isinstance(e, ui.dialog) and e.value for e in page.tabs.client.elements.values()))
        dialog = [e for e in page.tabs.client.elements.values() if isinstance(e, ui.dialog) and e.value][-1]
        said = labels(dialog)
        assert 'Stop tracking this repair?' in said and 'gives up the hash' in said
        assert 'read first, which takes a while' in said and 'only when the damaged file was found' in said
        assert not [c for c in lib.made if c[0] == 'stop']  # nothing before the yes
        click(find_button(dialog, 'Stop tracking'))
        await until(lambda: ('stop', 'abc123') in lib.made)
        await until(lambda: 'Repair not finished' not in labels(box))
        done(h)

    run_both(body)


def test_the_notice_while_something_runs_or_nothing_can_be_done() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.open = [open_record('waiting')]
        h = await open_look(user, lib, look)
        page = h['page']
        lib.status = {'running': True, 'op': 'move', 'name': 'x'}
        page.poll_status()
        assert 'Not looked at yet' in labels(page._notice_box)
        assert [b.enabled for b in all_buttons(page._notice_box)] == [False, False]
        lib.status = {'running': False}
        page.poll_status()
        assert [b.enabled for b in all_buttons(page._notice_box)] == [True, True]
        lib.open = [open_record('waiting', can_try=False)]
        page.poll_status()
        assert all_buttons(page._notice_box) == [] and 'cannot be looked at' in labels(page._notice_box)
        done(h)

    run_both(body)


def test_a_list_of_repairs_that_cannot_be_used() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.notice_list = [{'id': 'repairs-problem', 'kind': 'warn', 'state': 'damaged',
                            'detail': 'It is damaged. It was not changed.', 'path': '/data/repairs.json'}]
        h = await open_look(user, lib, look)
        text = labels(h['page']._notice_box)
        assert 'no repair can start' in text and '/data/repairs.json' in text and 'It was not changed.' in text
        done(h)

    run_both(body)


# ---------------------------------------------------------------- Holding and the words elsewhere

def test_holding_keeps_the_damaged_file_and_says_so() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib._held = [held_entry(1, reason='repair', check_pending=True, expires_at=None, state='held')]
        h = await open_look(user, lib, look)
        tab = h['page'].holding_tab
        h['page']._switch_tab('holding')
        await until(lambda: bool(tab.entries) and 'old_1.safetensors' in labels(tab._list_box))
        text = labels(tab._list_box)
        assert 'Repaired: the changed file' in text and 'Kept until you empty it yourself' in text
        assert 'Not checked' not in text and 'Removed for good on' not in text
        assert 'Emptying all would free 0 B' in tab._free_label.text
        done(h)

    run_both(body)


def test_the_labels() -> None:
    assert OP_LABELS['repair'] == 'Repairing' and REASON_LABELS['repair'] == 'Repaired: the changed file'
    assert set(repair_dialog.STATE_WORDS) == \
        set(repairs.TEXTS) - {'back'} | set(repairs.RESULT_STATES) | {'unsaved'}


# ---------------------------------------------------------------- a real Library and a really damaged file

def real_page(lab: Any, look: str) -> Any:  # noqa: F811
    lab.lib.update_settings(ui=look)
    return (open_page if look == 'new' else _page)


def test_a_repair_by_clicking_with_a_real_library(lab) -> None:  # noqa: F811
    lib = lab.flagged()

    async def _run() -> None:
        async with user_simulation() as user:
            h = await real_page(lab, 'old')(user, lib)
            page = h['page']
            page._switch_tab('problems')
            click(find_button(page.problems_tab._list_box, 'Repair from a healthy copy'))
            await until(lambda: len(page.actions.dialogs) == 1)
            pd = page.actions.dialogs[0]
            await until(lambda: pd.confirm_btn is not None and pd.confirm_btn.enabled, 20)
            text = labels(pd.dialog)
            assert str(lab.f) in text and str(lab.hold['win']) in text
            assert pd.choice.options[lab.donor].endswith(str(lab.d))
            click(find_button(pd.dialog, 'Repair'))
            await until(lambda: pd.closed and not lib.action_status()['running'], 20)
            page.poll_status()
            card = labels(page._result_card)
            assert 'Repaired' in card.split('\n') and 'restart it' in card, card
            assert 'Show in Holding' in [b.text for b in all_buttons(page._result_card)]
            page._switch_tab('holding')
            tab = page.holding_tab
            await until(lambda: 'Repaired: the changed file' in labels(tab._list_box), 20)
            assert 'Kept until you empty it yourself' in labels(tab._list_box)
            done(h)

    asyncio.run(_run())
    assert lab.f.read_bytes() == GOOD and [p.read_bytes() for p in lab.held_files()] == [BAD]


def test_an_open_repair_of_a_real_library_is_given_up_by_clicking(lab) -> None:  # noqa: F811
    lab.flagged()
    half_way(lab)
    lib = lab.lib

    async def _run() -> None:
        async with user_simulation() as user:
            h = await real_page(lab, 'old')(user, lib)
            page = h['page']
            assert 'Repair not finished: face.safetensors' in labels(page._notice_box)
            assert 'Not known' in labels(page._notice_box)
            click(find_button(page._notice_box, 'Stop tracking'))
            await until(lambda: any(isinstance(e, ui.dialog) and e.value for e in page.tabs.client.elements.values()))
            dialog = [e for e in page.tabs.client.elements.values() if isinstance(e, ui.dialog) and e.value][-1]
            click(find_button(dialog, 'Stop tracking'))
            await until(lambda: not lib.repair_open() and not lib.action_status()['running'], 20)
            page.poll_status()
            card = labels(page._result_card)
            assert 'Not tracked any more' in card.split('\n') and E in card, card  # the core's words are known here
            assert 'Repair not finished' not in labels(page._notice_box)
            done(h)

    asyncio.run(_run())


# ---------------------------------------------------------------- after the final reviews

def test_a_copy_that_went_away_is_looked_up_again_in_the_dialog() -> None:
    """At the start, and while another copy is chosen: the others are offered and one of them is planned."""
    class Gone(ValueError):
        code = 'donor-gone'

    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        plan = lib.repair_plan
        lib.repair_plan = lambda key, d: plan(key, d) if d in [x['id'] for x in lib.donors] else \
            {'ok': False, 'code': 'donor-gone', 'refusal': repairs.DONOR_GONE}
        real = lib.repair

        def repair(key: str, donor_id: str, fingerprint: str) -> None:
            if donor_id not in [x['id'] for x in lib.donors]:
                raise Gone(repairs.DONOR_GONE)
            real(key, donor_id, fingerprint)
        lib.repair = repair
        h, pd = await open_dialog(user, lib, look)
        gone = lib.donors.pop(0)
        click(find_button(pd.dialog, 'Repair'))
        await until(lambda: lib.looked == 2 and not pd.pending and pd.confirm_btn.enabled)
        assert not pd.closed and pd.donor_id == BACKUP and list(pd.choice.options) == [BACKUP]
        click(find_button(pd.dialog, 'Cancel'))
        await until(lambda: pd.closed)
        lib.donors.insert(0, gone)
        page = h['page']
        click(find_button(page.problems_tab._list_box, 'Repair from a healthy copy'))
        await until(lambda: len(page.actions.dialogs) == 1)
        pd = page.actions.dialogs[0]
        await until(lambda: bool(pd.plan) and not pd.pending)
        lib.donors.pop(1)  # goes before it is chosen
        pd.choice.set_value(BACKUP)
        await until(lambda: lib.looked == 4 and not pd.pending)
        assert pd.donor_id == DONOR and pd.confirm_btn.enabled
        assert repair_dialog.DONOR_WENT in labels(pd.dialog) and repairs.DONOR_GONE not in labels(pd.dialog)
        done(h)

    run_both(body)


def test_a_copy_that_gave_wrong_contents_is_never_preselected() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.donors[0].update(failed=True, status=repairs.GAVE_WRONG)
        h, pd = await open_dialog(user, lib, look)
        assert pd.donor_id == BACKUP and repairs.GAVE_WRONG in pd.choice.options[DONOR]
        click(find_button(pd.dialog, 'Cancel'))
        await until(lambda: pd.closed)
        lib.donors.pop(1)
        lib.made.clear()
        page = h['page']
        click(find_button(page.problems_tab._list_box, 'Repair from a healthy copy'))
        await until(lambda: len(page.actions.dialogs) == 1)
        pd = page.actions.dialogs[0]
        await until(lambda: bool(pd.plan) and not pd.pending)
        assert not pd.donor_id and not pd.choice.value and not pd.confirm_btn.enabled and lib.made == []
        assert repair_dialog.ONLY_FAILED in labels(pd.dialog)
        pd.choice.set_value(DONOR)  # still possible
        await until(lambda: pd.donor_id == DONOR and not pd.pending and pd.confirm_btn.enabled)
        done(h)

    run_both(body)


def test_the_heading_is_not_said_twice() -> None:
    said = repair_dialog.without_word
    assert said('Not repaired', 'Not repaired: the healthy copy is damaged.') == 'The healthy copy is damaged.'
    assert said('Cancelled', 'Cancelled. The file was not touched.') == 'The file was not touched.'
    assert said('Not repaired', 'Not repaired: style.safetensors is open.') == 'style.safetensors is open.'
    assert said('Repaired', 'Repaired from D.') == 'Repaired from D.'
    assert said('Cancelled', 'Cancelled.') == 'Cancelled.'


def test_an_open_repair_switches_everything_else_of_that_file_off(lab) -> None:  # noqa: F811
    """Problems, the detail panel and Rebuild index, by a real Library: off with the reason, on again afterwards."""
    lib = lab.flagged()
    actions = ('Rename', 'Move', 'Delete')

    async def _run() -> None:
        async with user_simulation() as user:
            h = await real_page(lab, 'old')(user, lib)
            page = h['page']

            def look() -> tuple[dict[str, Any], str]:
                page._switch_tab('problems')
                page.problems_tab.refresh()
                btns = {b.text: b for b in all_buttons(page.problems_tab._list_box)}
                page._switch_tab('library')
                page.library_tab.select_file(lab.key)
                btns.update({b.text: b for b in all_buttons(page.library_tab._detail_box) if b.text})
                page._switch_tab('settings')
                page.settings_tab.set_busy(False)
                btns.update({b.text: b for b in all_buttons(page.settings_tab._index_box)})
                return btns, labels(page.library_tab._detail_box)
            btns, detail = look()
            names = ['Hash again', 'Accept the new contents', 'Rebuild index']
            names += [t for t in btns if t.startswith(actions)]
            assert len(names) == 6, list(btns)
            assert all(btns[n].enabled for n in names) and 'The app has not changed the file' in detail
            assert 'You can repair it from a healthy copy' in detail
            await asyncio.to_thread(half_way, lab)
            page.settings_tab.set_busy(False)  # the page's poll, with the tab open or not
            [rebuild] = all_buttons(page.settings_tab._index_box)
            assert rebuild.text == 'Rebuild index' and not rebuild.enabled
            btns, detail = look()
            assert not [n for n in names if btns[n].enabled]
            for n in names:
                assert any('not finished' in t for t in tips(btns[n])), (n, tips(btns[n]))
            assert 'A repair of this file is not finished' in detail
            assert 'has not changed the file' not in detail and 'You can repair it' not in detail
            page._switch_tab('problems')
            assert repairs.OPEN in labels(page.problems_tab._list_box)
            done(h)

    asyncio.run(_run())


def test_a_link_or_a_look_only_file_is_not_offered_a_repair_in_the_detail_panel() -> None:
    async def body(user: Any, look: str) -> None:
        lib = LibRepair()
        lib.file(WIN_KEY)['verify'] = {'state': 'changed', 'at': 1.0, 'found': X, 'expected': E}
        lib.repair_refusal = lambda rec: 'This source is look-only.'
        h = await open_look(user, lib, look)
        page = h['page']
        page._switch_tab('library')
        page.library_tab.select_file(WIN_KEY)
        text = labels(page.library_tab._detail_box)
        assert 'You can accept the new contents on the Problems tab. This source is look-only.' in text, text
        assert 'You can repair it' not in text
        done(h)

    run_both(body)


def test_the_history_and_the_space_card_say_what_a_repair_did(lab) -> None:  # noqa: F811
    from rulz_model_library.ui.holding_tab import history_rows
    row = {'time': 1.0, 'op': 'repair', 'label': 'Repair', 'name': 'a', 'result': 'done'}
    assert [r['result'] for r in history_rows([dict(row, unchanged=True), dict(row, unchanged=False)])] == \
        ['Done: nothing was changed', 'Done']
    lib = lab.flagged()
    assert lab.repair()['ok']

    async def _run() -> None:
        async with user_simulation() as user:
            h = await real_page(lab, 'old')(user, lib)
            page = h['page']
            page.tabs.set_value('space')
            await until(lambda: page.space_tab.data is not None)
            text = labels(page.space_tab._box)
            assert '1 left out of Empty all (' in text and 'the damaged file of a repair' in text, text
            assert 'not checked' not in text
            done(h)

    asyncio.run(_run())
