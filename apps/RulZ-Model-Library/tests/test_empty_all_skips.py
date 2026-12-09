"""B16: "Empty all" removes the entries that can be removed and names the ones it skips (UI only; what the Library
refuses to delete is unchanged). Every Library here is built with injected folders under pytest temp folders."""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from rulz_model_library.ui import actions, holding_tab
from test_ui_actions import _page, held_entry, texts
from test_ui_pages import FakeLibrary


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


class StubLibrary:
    """plan_action('empty', entry=...) answers from a table; empty() records what it is given."""

    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        self.answers = answers
        self.empty_calls: list[tuple[list[str], Any]] = []

    def plan_action(self, op: str, key: str = '', entry: str = '', **kw: Any) -> dict[str, Any]:
        assert op == 'empty'
        return dict(self.answers[entry])

    def empty(self, entries: list[str], fingerprint: Any = None) -> None:
        self.empty_calls.append((list(entries), fingerprint))


def good(n: int) -> dict[str, Any]:
    return {'ok': True, 'refusal': '', 'fingerprint': f'fp-{n}', 'warnings': ['It cannot be undone.'],
            'files': [{'path': f'/h/{n}/f.safetensors', 'size': 10 * n, 'model': True}]}


def refused(why: str) -> dict[str, Any]:
    return {'ok': False, 'refusal': why, 'fingerprint': None, 'warnings': [], 'files': []}


# ---- plan_empty

def test_plan_empty_keeps_the_usable_entries_and_lists_the_refused_one() -> None:
    lib = StubLibrary({'e1': good(1), 'e2': refused('This folder has no journal.'), 'e3': good(3)})
    plan = actions.plan_empty(lib, ['e1', 'e2', 'e3'], names={'e2': 'lost.safetensors'})
    assert plan['ok'] is True and not plan['refusal']
    assert plan['entry_ids'] == ['e1', 'e3']
    assert plan['fingerprint'] == ['fp-1', 'fp-3']
    assert [f['path'] for f in plan['files']] == ['/h/1/f.safetensors', '/h/3/f.safetensors']
    assert plan['warnings'] == ['It cannot be undone.']  # not repeated
    assert plan['skipped'] == [{'entry': 'e2', 'name': 'lost.safetensors', 'reason': 'This folder has no journal.'}]


def test_plan_empty_with_nothing_usable_is_a_refusal() -> None:
    lib = StubLibrary({'e1': refused('one'), 'e2': refused('two')})
    plan = actions.plan_empty(lib, ['e1', 'e2'])
    assert plan['ok'] is False and plan['refusal']
    assert plan['entry_ids'] == [] and [s['entry'] for s in plan['skipped']] == ['e1', 'e2']


def test_plan_empty_for_one_refused_entry_gives_its_own_reason() -> None:
    lib = StubLibrary({'e1': refused('This entry cannot be used: the journal cannot be read.')})
    plan = actions.plan_empty(lib, ['e1'])
    assert plan['ok'] is False
    assert plan['refusal'] == 'This entry cannot be used: the journal cannot be read.'


def test_plan_empty_treats_an_error_while_planning_as_a_refusal_of_that_entry() -> None:
    class Boom(StubLibrary):
        def plan_action(self, op, key='', entry='', **kw):
            if entry == 'e2':
                raise ValueError('The holding folder cannot be read.')
            return super().plan_action(op, key, entry, **kw)

    plan = actions.plan_empty(Boom({'e1': good(1)}), ['e1', 'e2'])
    assert plan['ok'] and plan['entry_ids'] == ['e1']
    assert plan['skipped'][0]['reason'] == 'The holding folder cannot be read.'


# ---- the dialog

class SkipLibrary(FakeLibrary):
    """FakeLibrary whose empty plan answers per entry."""

    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        super().__init__()
        self.answers = answers

    def plan_action(self, op: str, key: str = '', new_name: str = '', root_id: str = '', folder: str = '',
                    entry: str = '') -> dict[str, Any]:
        self.calls.append(('plan_action', (op, key, new_name, root_id, folder, entry)))
        return dict(self.answers[entry])


def test_confirm_sends_exactly_the_usable_entries_and_their_fingerprints() -> None:
    async def _run() -> None:
        held = [held_entry(1), held_entry(2, state='orphan', problem='This folder has no journal.'), held_entry(3)]
        ids = [e['entry'] for e in held]
        lib = SkipLibrary({ids[0]: good(1), ids[1]: refused('This folder has no journal.'), ids[2]: good(3)})
        lib._held = held
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_empty(list(held))
            await pd.initial
            await pd.replan()
            body = texts(pd.dialog)
            assert 'Remove 2 held entries for good' in body  # the number that will really be removed
            assert any('2 of 3 held entries will be removed for good' in t for t in body)
            assert 'old_2.safetensors' in body and 'This folder has no journal.' in body  # the skipped one, named
            assert any(t.startswith('2 files') for t in body)
            assert pd.confirm_btn.enabled
            await pd._confirm()
            assert lib.fingerprints[-1] == ('empty', ['fp-1', 'fp-3'])
            assert ('empty', ([ids[0], ids[2]],)) in lib.calls
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_dialog_with_nothing_usable_has_no_confirm() -> None:
    async def _run() -> None:
        held = [held_entry(1, state='damaged'), held_entry(2, state='orphan')]
        ids = [e['entry'] for e in held]
        lib = SkipLibrary({ids[0]: refused('Damaged.'), ids[1]: refused('Orphan.')})
        lib._held = held
        async with user_simulation() as user:
            h = await _page(user, lib)
            pd = h['page'].actions.open_empty(list(held))
            await pd.initial
            await pd.replan()
            body = texts(pd.dialog)
            assert 'Damaged.' in body and 'Orphan.' in body
            assert not pd.confirm_btn.enabled
            await pd._confirm()
            assert not any(c[0] == 'empty' for c in lib.calls)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- the Holding tab rows

def _buttons(tab: Any, label: str) -> list[Any]:
    return [e for e in tab._list_box.descendants() if isinstance(e, ui.button) and e.text == label]


def test_damaged_and_orphan_rows_have_buttons_off_and_say_not_removed_automatically() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._held = [held_entry(1, state='damaged', reason='', held_at=None, expires_at=None, root_id='',
                                problem='This entry cannot be used: the journal cannot be read.'),
                     held_entry(2, state='orphan', reason='', held_at=None, expires_at=None, root_id='',
                                problem='This folder has no journal.'),
                     held_entry(3, state='held'),
                     held_entry(4, state='held', expires_at=None)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab: holding_tab.HoldingTab = h['page'].holding_tab
            await tab.refresh_async()
            restore, empty = _buttons(tab, 'Restore'), _buttons(tab, 'Empty')
            assert [b.enabled for b in restore] == [False, False, True, True]
            assert [b.enabled for b in empty] == [False, False, True, True]
            body = texts(tab._list_box)
            assert body.count('Not removed automatically') == 2
            assert any(t.startswith('Removed for good on ') for t in body)  # entry 3
            assert body.count('Kept until you empty it') == 1  # entry 4: held, no problem, no expiry
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_held_entry_with_a_problem_is_also_not_removed_automatically() -> None:
    async def _run() -> None:
        lib = FakeLibrary()
        lib._held = [held_entry(1, state='held', problem='A file is missing.')]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab: holding_tab.HoldingTab = h['page'].holding_tab
            await tab.refresh_async()
            body = texts(tab._list_box)
            assert 'Not removed automatically' in body
            assert _buttons(tab, 'Empty')[0].enabled  # the Library decides what it can empty
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- a real Library: Empty all removes the good entry and leaves the orphan alone

def test_empty_all_with_a_real_library_removes_the_good_entry_and_leaves_the_orphan(tmp_path, make_st) -> None:
    models = tmp_path / 'models'
    face = models / 'loras' / 'face.safetensors'
    make_st(face, {'x.lora_A.weight': ('F32', [64])})
    hold = Path(os.environ['RULZ_ML_HOLDING_WIN'])
    lib = Library(Settings(roots=[Root('win-a', 'Models A', 'win', str(models), 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    try:
        lib.rescan()
        end = time.time() + 20
        while lib.scan_status()['running'] and time.time() < end:
            time.sleep(0.02)
        lib.delete('win:' + str(face))
        end = time.time() + 20
        while lib.action_status()['running'] and time.time() < end:
            time.sleep(0.02)
        assert lib.action_status()['last']['ok']
        orphan = hold / '20260101T000000Z-00000002'
        orphan.mkdir(parents=True)
        (orphan / 'lost.safetensors').write_bytes(b'y')
        listed = {e['id']: e for e in lib.held()}
        assert len(listed) == 2 and listed[orphan.name]['state'] == 'orphan'
        good_entry = next(e for e in listed.values() if e['state'] == 'held')

        plan = actions.plan_empty(lib, [e['entry'] for e in lib.held()])
        assert plan['ok'] and plan['entry_ids'] == [good_entry['entry']]
        assert [s['entry'] for s in plan['skipped']] == [listed[orphan.name]['entry']]
        lib.empty(plan['entry_ids'], plan['fingerprint'])
        end = time.time() + 20
        while lib.action_status()['running'] and time.time() < end:
            time.sleep(0.02)
        assert lib.action_status()['last']['ok'], lib.action_status()
        assert [e['id'] for e in lib.held()] == [orphan.name]
        assert (orphan / 'lost.safetensors').read_bytes() == b'y'
    finally:
        lib.close()
