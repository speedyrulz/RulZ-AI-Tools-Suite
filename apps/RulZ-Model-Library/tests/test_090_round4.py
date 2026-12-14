"""0.9.0 round 4: confirm-held fails closed (cross-side identity, an incomplete plan, the holding folder check, a
journal held by a scanner), the test guard covers the real WSL and the making of holding folders, and the Runs and
Space fixes."""
from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import sys
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import batch, fileops, fsops, space, wsl
from rulz_model_library.config import Settings
from rulz_model_library.service import Library
from rulz_model_library.ui import holding_tab
from test_090_keep_one import (copies, fp_of, journal_of, journal_path, k, libs, log_lines,  # noqa: F401
                               no_real_detection, ready, wait_action)
from test_090_ui import Lib90, until
from test_ui_actions import _page, texts

IS_WIN = sys.platform.startswith('win')


# ---------------------------------------------------------------- a pending entry made by fsops itself

def pending(tmp_path):
    """A model held with check_pending and a nonce, and its keeper (another plain file) in the same root."""
    root = tmp_path / 'root'
    root.mkdir()
    model = root / 'x.safetensors'
    model.write_bytes(b'held' * 100)
    keeper = root / 'keep.safetensors'
    keeper.write_bytes(b'held' * 100)
    holding = tmp_path / 'holding'
    st = os.stat(model)
    nonce = 'ab' * 16
    r = fsops.run_op({'op': 'hold', 'side': 'win', 'path': str(model), 'holding': str(holding), 'root_id': 'r',
                      'reason': 'delete', 'sha256': 'cd' * 32, 'roots': [str(root)], 'expect_size': st.st_size,
                      'expect_mtime': st.st_mtime, 'nonce': nonce, 'check_pending': True})
    kst = os.lstat(keeper)
    req = {'op': 'confirm-held', 'side': 'win', 'holding': str(holding), 'id': r['id'], 'nonce': nonce,
           'expect_size': kst.st_size, 'expect_mtime': kst.st_mtime,
           'keeper_ident': {'size': kst.st_size, 'mtime_ns': kst.st_mtime_ns, 'ino': kst.st_ino}}
    entry = {'holding': str(holding), 'id': r['id']}
    return {'req': req, 'keeper': keeper, 'root': root, 'entry': entry}


def still_pending(p) -> bool:
    return journal_of(p['entry']).get('check_pending') is True


# ---------------------------------------------------------------- 1: a cross-side keeper by its identity

def test_a_cross_side_look_is_judged_by_its_identity_and_keeper_seen_alone_clears_nothing(tmp_path):
    p = pending(tmp_path)
    look = fsops.run_op({'op': 'keeper-look', 'side': 'win', 'path': str(p['keeper']), 'roots': [str(p['root'])]})
    assert look['exists'] and look['plain'] and look['ident'] == p['req']['keeper_ident']
    # the round-3 form: "the caller looked" with nothing to judge
    with pytest.raises(fsops.OpError):
        fsops.run_op(dict(p['req'], keeper_seen=True))
    assert still_pending(p)
    # another file at the keeper's path with the same size and time: another inode
    other = dict(look, ident=dict(look['ident'], ino=look['ident']['ino'] + 1))
    ans = fsops.run_op(dict(p['req'], keeper_look=other))
    assert not ans['confirmed'] and not ans['unverifiable'] and 'not the file that was planned' in ans['reason']
    assert still_pending(p)
    # a look that could not give the identity (an older agent, a link): not confirmed, nothing put back for it
    ans = fsops.run_op(dict(p['req'], keeper_look=dict(look, ident=None)))
    assert not ans['confirmed'] and ans['unverifiable'] and ans['reason'].startswith(fsops.NOT_CONFIRMED)
    ans = fsops.run_op(dict(p['req'], keeper_look=dict(look, plain=False)))
    assert not ans['confirmed'] and 'not a plain file' in ans['reason']
    assert still_pending(p)
    ans = fsops.run_op(dict(p['req'], keeper_look=look))
    assert ans['confirmed'] and ans['cleared'] and not still_pending(p)


class CrossLib:
    """Both sides answered by this machine's fsops (the journal is a Windows one): enough to see which side is
    asked what, in which order."""

    def __init__(self, root):
        self.root = root
        self.calls = []

    def _all_roots(self, side):
        return [str(self.root)]

    def _win_holding_problem(self, holding, create):  # round 5: asked for a WSL entry's holding folder
        self.calls.append(('win', 'holding-check', {'holding': holding}))
        return ''

    def _op(self, side, req):
        self.calls.append((side, req['op'], dict(req)))
        return fsops.run_op(dict(req, side='win'))


@pytest.mark.parametrize('entry_side,keeper_side', [('win', 'wsl'), ('wsl', 'win')])
def test_a_cross_side_keeper_is_looked_at_on_its_own_side_then_confirmed(tmp_path, entry_side, keeper_side):
    p = pending(tmp_path)
    lib = CrossLib(p['root'])
    kst = os.lstat(p['keeper'])
    e = {'item': {'path': 'x', 'key': 'k'}, 'keeper_ident': dict(p['req']['keeper_ident'], dev=1),
         'keeper': {'side': keeper_side, 'path': str(p['keeper']), 'size': kst.st_size, 'mtime': kst.st_mtime}}
    info = {'side': entry_side, 'hold_nonce': p['req']['nonce'], 'row': {'path': 'x'}}
    assert batch._check_after_move(lib, e, info, p['entry'], 'bid') == ('kept', '')
    assert not still_pending(p)
    calls = [(s, op) for s, op, _ in lib.calls if op != 'holding-check']
    assert calls == [(keeper_side, 'keeper-look'), (entry_side, 'confirm-held')]
    conf = [c for _, op, c in lib.calls if op == 'confirm-held'][0]
    assert 'keeper_seen' not in conf and 'keeper' not in conf
    assert conf['keeper_look']['ident'] == p['req']['keeper_ident']


def test_a_cross_side_keeper_swapped_for_another_file_is_not_confirmed(tmp_path):
    p = pending(tmp_path)
    lib = CrossLib(p['root'])
    kst = os.lstat(p['keeper'])
    swapped = p['root'] / 'swap.tmp'
    shutil.copy2(p['keeper'], swapped)  # the same size and modified time, another file
    os.replace(swapped, p['keeper'])
    assert os.lstat(p['keeper']).st_ino != kst.st_ino
    e = {'item': {'path': 'x', 'key': 'k'}, 'keeper_ident': p['req']['keeper_ident'],
         'keeper': {'side': 'wsl', 'path': str(p['keeper']), 'size': kst.st_size, 'mtime': kst.st_mtime}}
    info = {'side': 'win', 'hold_nonce': p['req']['nonce'], 'row': {'path': 'x'}}
    ans = batch._confirm(lib, e, info, p['entry'])
    assert ans['exists'] and not ans['confirmed'] and still_pending(p)


# ---------------------------------------------------------------- 2: no complete plan, no clear

@pytest.mark.parametrize('change', [
    {'keeper_ident': None},
    {'keeper_ident': 'partial'},
    {'keeper_ident': 'str-ino'},
    {'keeper_ident': 'bool-ino'},
    {'keeper_ident': 'float-ino'},
    {'expect_mtime': float('nan')},
    {'expect_size': float('nan')},
    {'expect_size': None},
])
def test_confirm_held_never_clears_without_a_complete_plan(tmp_path, change):
    p = pending(tmp_path)
    req = dict(p['req'])
    ident = dict(req['keeper_ident'])
    what = change.get('keeper_ident', 'keep')
    if what is None:
        req.pop('keeper_ident')
    elif what == 'partial':
        req['keeper_ident'] = {x: ident[x] for x in ('size', 'mtime_ns')}
    elif what == 'str-ino':
        req['keeper_ident'] = dict(ident, ino=str(ident['ino']))
    elif what == 'bool-ino':
        req['keeper_ident'] = dict(ident, ino=True)
    elif what == 'float-ino':
        req['keeper_ident'] = dict(ident, ino=float(ident['ino']) + 0.5)
    for key in ('expect_mtime', 'expect_size'):
        if key in change:
            req[key] = change[key]
    for form in ({'keeper': str(p['keeper']), 'roots': [str(p['root'])]},
                 {'keeper_look': fsops.keeper_look(str(p['keeper']))}):
        ans = fsops.run_op(dict(req, **form))
        assert not ans['confirmed'] and not ans['cleared'] and ans['unverifiable'], ans
        assert ans['reason'].startswith(fsops.NOT_CONFIRMED)
        assert still_pending(p)
    assert math.isfinite(p['req']['expect_mtime'])


def test_a_batch_without_the_keepers_identity_leaves_the_file_held_and_not_checked(libs, tmp_path, copies,
                                                                                    monkeypatch):
    """(Round 5: a plan without the keeper's identity now refuses the pair; the identity lost at the look is the
    run-time case.)"""
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})
    real_look = fsops.keeper_look
    monkeypatch.setattr(fsops, 'keeper_look', lambda path: dict(real_look(path), ident=None))
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] == 'unchecked' and 'Not checked' in last['message']
    assert [r['name'] for r in last['not_checked']] == ['x.safetensors'] and last['done_names'] == ['x.safetensors']
    assert not copies['more'].exists() and copies['models'].exists()  # nothing was put back for it
    (entry,) = lib.held()
    assert entry['check_pending'] and journal_of(entry)['check_pending'] is True
    assert not [x for x in log_lines(tmp_path) if x.get('op') == 'restore']


# ---------------------------------------------------------------- 3: the holding folder is checked

def test_confirm_held_checks_the_holding_folder_first(tmp_path, monkeypatch):
    p = pending(tmp_path)
    req = dict(p['req'], keeper=str(p['keeper']), roots=[str(p['root'])])
    monkeypatch.setattr(fsops, 'holding_problem', lambda h: 'The holding folder is not private (test).')
    with pytest.raises(fsops.OpError) as ei:
        fsops.run_op(req)
    assert ei.value.code == 'unsafe' and still_pending(p)
    monkeypatch.undo()
    assert fsops.run_op(req)['cleared'] and not still_pending(p)


# ---------------------------------------------------------------- 4: a journal held by a scanner

def scanner_on_journal(monkeypatch, times):
    real = os.replace
    hits = []

    def replace(src, dst):
        if str(dst).endswith('.json') and len(hits) < times:
            hits.append(dst)
            raise PermissionError(13, 'in use by another process (test)')
        return real(src, dst)

    monkeypatch.setattr(fsops.os, 'replace', replace)
    monkeypatch.setattr(fsops.time, 'sleep', lambda s: None)
    return hits


@pytest.mark.skipif(not IS_WIN, reason='the retry is for Windows, where a scanner can hold a file')
def test_a_journal_held_for_a_moment_is_still_cleared(tmp_path, monkeypatch):
    p = pending(tmp_path)
    hits = scanner_on_journal(monkeypatch, 2)
    ans = fsops.run_op(dict(p['req'], keeper=str(p['keeper']), roots=[str(p['root'])]))
    assert len(hits) == 2 and ans['confirmed'] and ans['cleared']
    monkeypatch.undo()
    assert not still_pending(p)


def test_a_clear_that_fails_reports_the_file_as_moved_but_not_checked(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})
    real = fsops._write_journal

    def write(holding, eid, data, create):
        if not create and 'check_pending' not in data:  # only the clear of confirm-held
            raise PermissionError(13, 'in use by another process (test)')
        return real(holding, eid, data, create)

    monkeypatch.setattr(fsops, '_write_journal', write)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] == 'unchecked'
    assert 'Not checked' in last['message'] and 'journal could not be updated' in last['message']
    assert [r['name'] for r in last['not_checked']] == ['x.safetensors'] and last['done_names'] == ['x.safetensors']
    (entry,) = lib.held()
    assert entry['check_pending'] and not copies['more'].exists()
    ends = [x for x in log_lines(tmp_path) if x.get('op') == 'batch-check' and x['event'] == 'end']
    assert [(x['ok'], x['code']) for x in ends] == [(False, 'unchecked')]
    (row,) = [h for h in lib.action_history() if h['op'] == 'batch-check']
    assert row['result'] == 'not checked'
    assert holding_tab.history_rows([row])[0]['result'].startswith('Not checked: ')


def test_the_result_strip_and_the_batch_dialog_name_files_not_checked() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            ref = {'name': 'x.safetensors', 'path': 'C:\\x.safetensors', 'key': 'win:C:\\x.safetensors'}
            page._show_result({'op': 'batch', 'ok': False, 'code': 'unchecked', 'message': 'moved, Not checked',
                               'done': [ref], 'not_done': [], 'not_checked': [ref]}, 'unchecked')
            assert 'Not checked: x.safetensors' in '\n'.join(texts(page._result_card))
            bd = page.actions.open_batch([ref['key']])
            await until(lambda: not bd.pending)
            await bd._start()
            lib.finish_batch(False, [ref], [], 'moved, Not checked')
            lib._act['last'].update(code='unchecked', not_checked=[ref])
            bd._poll()
            assert bd.stage == 'result' and 'Not checked (1)' in '\n'.join(texts(bd.dialog))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- 5: the real WSL is never started by a test

def popen_spy(monkeypatch):
    calls = []

    def spy(cmd, *a, **kw):
        calls.append(list(cmd))
        raise OSError('stopped by the test spy')  # never the real thing, before the fix either

    monkeypatch.setattr(wsl.subprocess, 'Popen', spy)
    monkeypatch.setattr(wsl, 'agent_command',
                        lambda distro, args: ['C:\\Windows\\System32\\wsl.exe', '-d', distro, '--exec', 'python3'])
    return calls


def test_the_real_wsl_agent_is_never_started_under_the_tests(monkeypatch):
    calls = popen_spy(monkeypatch)
    got = []
    assert wsl.run_agent('Ubuntu-24.04', ['fileop', '{}'], got.append) == -1
    assert calls == [] and got[-1]['code'] == 'unsafe' and 'Test run' in got[-1]['message']
    with pytest.raises(fileops.OpFailed) as ei:
        fileops.run_wsl('Ubuntu-24.04', {'op': 'hold', 'side': 'wsl', 'path': '/home/u/x.safetensors'})
    assert calls == [] and ei.value.code == 'unsafe' and 'may still have finished' not in ei.value.message
    # a test that means it may allow it (the spy still stands in for wsl.exe here)
    monkeypatch.setenv('RULZ_ML_TEST_ALLOW_WSL', '1')
    wsl.run_agent('Ubuntu-24.04', ['ping'], got.append)
    assert len(calls) == 1 and calls[0][0].endswith('wsl.exe')


def test_a_fake_agent_command_still_runs(monkeypatch):
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-c',
                                                                    'print(\'{"type": "done"}\')'])
    got = []
    assert wsl.run_agent('x', ['ping'], got.append) == 0 and got == [{'type': 'done'}]


# ---------------------------------------------------------------- 6: holding folders are never made outside

def mkdir_spies(monkeypatch):
    calls = []

    def spy(name):
        def f(*a, **kw):
            calls.append((name, a))
            raise OSError('stopped by the test spy')
        return f

    monkeypatch.setattr(fsops, '_win_mkdir_private', spy('_win_mkdir_private'))
    monkeypatch.setattr(fsops.os, 'mkdir', spy('mkdir'))
    monkeypatch.setattr(fsops.os, 'makedirs', spy('makedirs'))
    return calls


OUTSIDE = ('C:\\rulz-ml-guard-test-r4\\' if IS_WIN else '/rulz-ml-guard-test-r4/') + fsops.HOLDING_NAME


def test_holding_folders_outside_the_test_folders_are_never_made(monkeypatch, tmp_path):
    assert fsops.outside_test_root(OUTSIDE)
    calls = mkdir_spies(monkeypatch)
    for call in (lambda: fsops.ensure_holding(OUTSIDE), lambda: fsops.make_holding(OUTSIDE)):
        with pytest.raises(fsops.OpError) as ei:
            call()
        assert ei.value.code == 'unsafe'
    assert calls == []
    monkeypatch.undo()
    inside = tmp_path / 'made' / fsops.HOLDING_NAME
    assert fsops.ensure_holding(str(inside)) == '' and inside.is_dir()  # inside the test folders: as before


@pytest.mark.skipif(not IS_WIN, reason="WSL's /mnt/<x> holding is made from the Windows side")
def test_the_library_never_makes_a_real_drive_holding_for_wsl(monkeypatch, tmp_path):
    lib = Library(Settings(roots=[], hash_auto=False), data_dir=tmp_path / 'data')
    try:
        calls = mkdir_spies(monkeypatch)
        problem = lib._win_holding_problem('/mnt/c/rulz-ml-guard-test-r4/' + fsops.HOLDING_NAME, create=True)
        assert 'outside the test folders' in problem and calls == []
        with pytest.raises(batch.OpFailed) as ei:
            lib._ready_holding('wsl', {'holding': '/mnt/c/rulz-ml-guard-test-r4/' + fsops.HOLDING_NAME}, None)
        assert ei.value.code == 'unsafe' and calls == []
    finally:
        monkeypatch.undo()
        lib.close()


# ---------------------------------------------------------------- 7: held_list skips a bad entry

def test_held_list_skips_a_bad_holding_entry_and_still_refuses_a_real_folder(tmp_path):
    p = pending(tmp_path)
    listed = fsops.held_list(['relative\\holding' if IS_WIN else 'relative/holding', None, p['entry']['holding']],
                             'win')
    assert [e['id'] for e in listed] == [p['entry']['id']]
    with pytest.raises(fsops.OpError) as ei:
        fsops.held_list([p['entry']['holding'], OUTSIDE], 'win')
    assert ei.value.code == 'unsafe'


# ---------------------------------------------------------------- 9: Runs, a run with only copies elsewhere

def elsewhere_only_run():
    files = []
    for n in range(2):
        files.append({'key': f'win:D:\\else\\copy{n}.safetensors', 'name': f'copy{n}.safetensors',
                      'path': f'D:\\else\\copy{n}.safetensors', 'side': 'win', 'size': 5, 'mtime': 1733000009.0 + n,
                      'epoch': None, 'step': None, 'how': 'hash', 'found': 'same file elsewhere',
                      'shared_folder': False, 'preview': '', 'samples': []})
    return {'run_id': 'r1', 'job': 'job', 'started': 1733000000.0, 'trigger_word': '', 'arch': '', 'files': files}


def test_a_run_with_only_copies_elsewhere_can_never_move_them_all() -> None:
    from rulz_model_library.ui import runs_tab

    async def _run() -> None:
        lib = Lib90()
        lib.runs = [elsewhere_only_run()]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].runs_tab
            await tab.refresh_async(True)
            boxes = [e for e in tab._box.descendants() if isinstance(e, ui.checkbox) and 'copy-tick' in e.classes]
            for b in boxes:
                b.set_value(True)  # the user ticks every copy to move
            btn = tab._buttons['r1']
            assert not btn.enabled
            assert runs_tab.NO_RUN_FOLDER_FILE in tab._counts['r1'].text
            tab._move_others('r1')
            await asyncio.sleep(0.2)
            assert not lib.plan_calls  # the same rule as the button: nothing is sent
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- 10: Space leaves Not checked entries out

def test_the_space_card_names_entries_left_out_as_not_checked() -> None:
    from test_060_ui import SPACE, Lib60, labels

    async def _run() -> None:
        lib = Lib60()
        lib.space_data = dict(SPACE, holding=space.holding_total([
            {'size': 1024 ** 3, 'emptiable': True, 'check_pending': False},
            {'size': 2 * 1024 ** 3, 'emptiable': True, 'check_pending': True}]))
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.tabs.set_value('space')
            await until(lambda: page.space_tab.data is not None)
            text = labels(page.space_tab._box)
            assert '1 held entry: Empty all would free 1.0 GB' in text
            assert '1 not checked (2.0 GB)' in text
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
