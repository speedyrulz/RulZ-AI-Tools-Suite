"""0.9.0 round 3: the test-isolation guard, and the page side of the review fixes (Not checked in Holding, Empty
all leaving pending entries out, run rows found elsewhere, a Cancel shown as Stopped, a short Not moved strip, Keep
one copy staying open when the batch dialog cannot open). NiceGUI user simulation with fake Libraries."""
from __future__ import annotations

import asyncio
import sys
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import config, fsops
from rulz_model_library.ui import actions as actions_mod
from rulz_model_library.ui import app_page, batch_dialog, holding_tab
from test_090_ui import COPY, KEEPER, Lib90, run_with, until
from test_ui_actions import _page, held_entry, texts


# ---------------------------------------------------------------- D: the guard

def test_the_guard_trips_even_when_the_fixtures_are_undone(monkeypatch, tmp_path):
    real = ('C:\\' if sys.platform.startswith('win') else '/') + fsops.HOLDING_NAME
    monkeypatch.delenv('RULZ_ML_HOLDING_WIN', raising=False)  # as a test that called monkeypatch.undo()
    monkeypatch.delenv('RULZ_ML_HOME', raising=False)
    monkeypatch.setenv('APPDATA', 'C:\\Users\\someone\\AppData\\Roaming')
    monkeypatch.setenv('XDG_CONFIG_HOME', '/home/someone/.config')
    with pytest.raises(fsops.OpError) as ei:
        fsops.held_list([real], 'win')
    assert ei.value.code == 'unsafe'
    for call in (lambda: fsops.empty(real, 'win', '20261201T000000Z-00000001'),
                 lambda: fsops.restore(real, 'win', '20261201T000000Z-00000001', '', [str(tmp_path)]),
                 lambda: fsops.run_op({'op': 'confirm-held', 'side': 'win', 'holding': real,
                                       'id': '20261201T000000Z-00000001', 'nonce': 'a' * 32, 'keeper': real})):
        with pytest.raises(fsops.OpError) as ei:
            call()
        assert ei.value.code == 'unsafe'
    with pytest.raises(RuntimeError, match='outside the test folders'):
        config.data_dir()
    # inside the test folders nothing changes
    assert fsops.held_list([str(tmp_path / 'nothing-here')], 'win') == []
    monkeypatch.setenv('RULZ_ML_HOME', str(tmp_path / 'ml-home'))
    assert config.data_dir() == tmp_path / 'ml-home'


def test_the_guard_is_off_in_a_normal_run(monkeypatch):
    monkeypatch.delenv('RULZ_ML_TEST_ROOT')
    assert not fsops.outside_test_root('C:\\' + fsops.HOLDING_NAME)
    monkeypatch.delenv('RULZ_ML_HOME', raising=False)
    monkeypatch.setenv('APPDATA', 'C:\\Users\\someone\\AppData\\Roaming')
    monkeypatch.setenv('XDG_CONFIG_HOME', '/home/someone/.config')
    assert config.data_dir().name.lower() in ('rulz-model-library',)


# ---------------------------------------------------------------- A5: Holding shows Not checked

class HoldLib(Lib90):
    def __init__(self) -> None:
        super().__init__()
        self._held = [held_entry(1, check_pending=True), held_entry(2)]
        self.empty_calls: list[tuple] = []
        self.plan_calls_empty: list[tuple] = []

    def plan_empty_entries(self, entry_ids, empty_all=False):
        self.plan_calls_empty.append((list(entry_ids), empty_all))
        out = []
        for e in entry_ids:
            pend = e == self._held[0]['entry']
            if pend and empty_all:
                out.append({'ok': False, 'refusal': "Its kept copy was never confirmed after the move, so Empty all "
                                                    'leaves it out.', 'files': [], 'warnings': [], 'fingerprint': ''})
            else:
                out.append({'ok': True, 'refusal': '', 'files': [{'path': 'x', 'size': 1}], 'target': '',
                            'cross': False, 'needs_hash': False, 'warnings': [], 'fingerprint': 'fp-' + e})
        return out

    def empty(self, entries, fingerprint=None, empty_all=False):
        self.empty_calls.append((list(entries), fingerprint, empty_all))


def test_the_holding_tab_marks_a_pending_entry_and_empty_all_leaves_it_out() -> None:
    async def _run() -> None:
        lib = HoldLib()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            await tab.refresh_async()
            text = '\n'.join(texts(tab._list_box))
            assert text.count('Not checked') == 1 and 'Not removed automatically' in text
            assert holding_tab.empty_all_size(lib._held) == lib._held[1]['size']
            pd = h['page'].actions.open_empty(list(tab.entries), all_=True)
            await until(lambda: bool(lib.plan_calls_empty) and not pd.pending)
            assert lib.plan_calls_empty[-1][1] is True
            assert pd.plan['entry_ids'] == [lib._held[1]['entry']]
            assert any('1 held entry is left out' in w for w in pd.plan['warnings'])
            await pd._confirm()
            assert lib.empty_calls[-1] == ([lib._held[1]['entry']], ['fp-' + lib._held[1]['entry']], True)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- B8: run rows found elsewhere

def test_a_copy_found_elsewhere_is_kept_unless_ticked_and_rows_say_how_they_were_found() -> None:
    async def _run() -> None:
        lib = Lib90()
        r = run_with(2)
        r['files'][0]['shared_folder'] = True
        r['files'].append({'key': 'win:D:\\else\\copy.safetensors', 'name': 'copy.safetensors',
                           'path': 'D:\\else\\copy.safetensors', 'side': 'win', 'size': 5, 'mtime': 1733000009.0,
                           'epoch': None, 'step': None, 'how': 'hash', 'found': 'same file elsewhere',
                           'shared_folder': False, 'preview': '', 'samples': []})
        lib.runs = [r]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].runs_tab
            await tab.refresh_async(True)
            text = '\n'.join(texts(tab._box))
            assert 'Same file elsewhere' in text and text.count('In the run folder') == 2
            assert 'given to this run by its modified time' in text
            epoch_boxes = [e for e in tab._box.descendants() if isinstance(e, ui.checkbox) and 'epoch-tick' in e.classes]
            (copy_box,) = [e for e in tab._box.descendants() if isinstance(e, ui.checkbox) and 'copy-tick' in e.classes]
            assert copy_box.value is False
            epoch_boxes[0].set_value(False)
            tab._move_others('r1')
            await until(lambda: lib.plan_calls)
            assert lib.plan_calls[-1][0] == [r['files'][0]['key']]  # the copy elsewhere is not in the list
            h['page'].actions.dialogs[-1].dialog.close()
            await asyncio.sleep(0.1)
            copy_box.set_value(True)
            tab._move_others('r1')
            await until(lambda: len(lib.plan_calls) == 2)
            assert lib.plan_calls[-1][0] == [r['files'][0]['key'], 'win:D:\\else\\copy.safetensors']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- B10, B11

def test_a_cancelled_batch_shows_stopped_not_an_error() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            bd = h['page'].actions.open_batch([COPY])
            await until(lambda: not bd.pending)
            await bd._start()
            lib.finish_batch(False, [], [{'name': 'x', 'path': 'C:\\x', 'key': COPY}], 'Cancelled.')
            lib._act['last']['code'] = 'cancelled'
            bd._poll()
            assert bd.stage == 'result'
            icons = [e for e in bd.dialog.descendants() if isinstance(e, ui.icon)]
            assert not any('rz-err' in e.classes for e in icons)
            assert any(e.props.get('name') == 'info' for e in icons)
            assert 'Stopped' in '\n'.join(texts(bd.dialog))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_not_moved_strip_names_five_then_counts() -> None:
    names = ['f%d.safetensors' % i for i in range(9)]
    assert app_page.not_moved_text(names) == ', '.join(names[:5]) + ' and 4 more'
    assert app_page.not_moved_text(names[:5]) == ', '.join(names[:5])

    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page._show_result({'op': 'batch', 'ok': False, 'message': 'The batch stopped.', 'code': 'os',
                               'not_done': [{'name': n, 'path': n, 'key': n} for n in names]}, 'os')
            text = '\n'.join(texts(page._result_card))
            assert 'and 4 more' in text and 'f8.safetensors' not in text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- B12

def test_keep_one_stays_open_with_its_ticks_when_the_batch_dialog_cannot_open() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            actions = h['page'].actions
            kd = actions.open_keep_one()
            await until(lambda: not kd.pending)
            ticks = dict(kd.ticked)
            actions.busy = True  # another file action started meanwhile
            kd._continue()
            assert not kd.closed and kd.is_open and kd.ticked == ticks
            assert kd.open_error.visible and kd.open_error.text == actions_mod.BUSY_TEXT
            assert not lib.plan_calls
            actions.busy = False
            kd._continue()  # now it opens, and only then does the Keep dialog close
            assert kd.closed
            assert isinstance(actions.dialogs[-1], batch_dialog.BatchDialog)
            await until(lambda: lib.plan_calls)
            assert lib.plan_calls[-1][1] == {COPY: KEEPER}
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
