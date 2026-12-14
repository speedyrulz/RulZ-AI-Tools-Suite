"""0.9.0 round 5: only a look that positively says the kept copy is gone or changed puts a file back; anything else
(a malformed look, an error, an inode of 0, an unsafe WSL /mnt holding folder) leaves it held and Not checked. The
batch fingerprint covers each keeper's identity, and a pair whose keeper has no identity is refused at plan time."""
from __future__ import annotations

import os
import shutil

import pytest

from rulz_model_library import batch, fsops
from rulz_model_library.service import PlanChanged
from test_090_batch import wsl_keep_lib  # noqa: F401
from test_090_keep_one import (copies, fp_of, journal_of, k, libs, no_real_detection, ready,  # noqa: F401
                               wait_action)
from test_090_round4 import CrossLib, pending, still_pending


class NoPutBack(CrossLib):
    """CrossLib that fails the test if anything tries to put the file back."""

    def __init__(self, root, look=None, look_error=None, holding_problem=''):
        super().__init__(root)
        self.look, self.look_error, self.problem = look, look_error, holding_problem

    def _op(self, side, req):
        if req['op'] == 'keeper-look':
            self.calls.append((side, 'keeper-look', dict(req)))
            if self.look_error is not None:
                raise self.look_error
            if self.look is not None:
                return self.look
        return super()._op(side, req)

    def _win_holding_problem(self, holding, create):
        self.calls.append(('win', 'holding-check', {'holding': holding, 'create': create}))
        return self.problem

    def _run_one(self, *a, **kw):
        self.calls.append(('win', 'put-back', {}))
        raise AssertionError('nothing may be put back')


def after_move(p, lib, entry_side='win', keeper_side='wsl'):
    kst = os.lstat(p['keeper'])
    e = {'item': {'path': 'x', 'key': 'k'}, 'keeper_ident': p['req']['keeper_ident'],
         'keeper': {'side': keeper_side, 'path': str(p['keeper']), 'size': kst.st_size, 'mtime': kst.st_mtime}}
    info = {'side': entry_side, 'hold_nonce': p['req']['nonce'], 'row': {'path': 'x'}, 'files': [],
            'name': 'x'}
    return batch._check_after_move(lib, e, info, p['entry'], 'bid')


# ---------------------------------------------------------------- 1: a malformed look is unverifiable

@pytest.mark.parametrize('look', [{}, {'plain': True}, {'exists': 'yes', 'plain': True},
                                  {'exists': True}, {'exists': True, 'plain': None}, None])
def test_a_look_that_is_not_a_complete_answer_is_unverifiable(tmp_path, look):
    p = pending(tmp_path)
    req = dict(p['req'], keeper_look=look) if look is not None else dict(p['req'], keeper_look={'exists': None})
    ans = fsops.run_op(req)
    assert not ans['confirmed'] and ans['unverifiable'] and ans['reason'].startswith(fsops.NOT_CONFIRMED)
    assert still_pending(p)
    lib = NoPutBack(p['root'], look=look if look is not None else {'exists': None})
    state, msg = after_move(p, lib)
    assert state == 'unchecked' and 'Not checked' in msg and still_pending(p)
    assert not [c for c in lib.calls if c[1] == 'put-back']


def test_a_look_that_says_gone_or_not_plain_still_puts_back(tmp_path):
    p = pending(tmp_path)
    for look in ({'exists': False, 'plain': False}, {'exists': True, 'plain': False}):
        ans = fsops.run_op(dict(p['req'], keeper_look=look))
        assert not ans['confirmed'] and not ans['unverifiable']
        lib = NoPutBack(p['root'], look=look)
        state, msg = after_move(p, lib)  # it does try to put it back (refused here: stuck)
        assert state == 'stuck' and 'Putting x back failed' in msg  # a put-back was tried
    assert still_pending(p)


# ---------------------------------------------------------------- 2: an error is not "gone"

@pytest.mark.parametrize('where', ['keeper-look', 'confirm-held'])
def test_an_error_in_the_look_or_the_confirm_leaves_the_file_held(tmp_path, monkeypatch, where):
    p = pending(tmp_path)
    err = batch.OpFailed('os', 'The WSL helper did not answer (test).')
    lib = NoPutBack(p['root'], look_error=err if where == 'keeper-look' else None)
    if where == 'confirm-held':
        real = lib._op

        def op(side, req):
            if req['op'] == 'confirm-held':
                raise err
            return real(side, req)

        monkeypatch.setattr(lib, '_op', op)
    state, msg = after_move(p, lib)
    assert state == 'unchecked' and 'did not answer' in msg and still_pending(p)


# ---------------------------------------------------------------- 3: an inode of 0 names no file

def test_an_inode_of_zero_is_not_an_identity(tmp_path):
    p = pending(tmp_path)
    look = fsops.keeper_look(str(p['keeper']))
    zero = dict(look['ident'], ino=0)
    ans = fsops.run_op(dict(p['req'], keeper_ident=zero, keeper_look=dict(look, ident=zero)))
    assert not ans['confirmed'] and ans['unverifiable'] and still_pending(p)
    ans = fsops.run_op(dict(p['req'], keeper_look=dict(look, ident=zero)))
    assert not ans['confirmed'] and ans['unverifiable'] and still_pending(p)


def test_a_keeper_whose_inode_reads_as_zero_is_refused_at_plan(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    real = fsops.ident_of
    monkeypatch.setattr(fsops, 'ident_of', lambda path: dict(real(path), ino=0))
    (item,) = lib.plan_batch([b], keep={b: a})['items']
    assert not item['included'] and 'cannot be checked' in item['refusal']


# ---------------------------------------------------------------- 4: WSL /mnt holding checked from Windows

def test_an_unsafe_wsl_mnt_holding_leaves_the_file_held_and_confirms_nothing(tmp_path):
    p = pending(tmp_path)
    lib = NoPutBack(p['root'], holding_problem='The holding folder C:\\.rulz-model-trash is not private (test).')
    state, msg = after_move(p, lib, entry_side='wsl', keeper_side='wsl')
    assert state == 'unchecked' and 'not private' in msg and still_pending(p)
    assert [op for _, op, _ in lib.calls] == ['holding-check']  # nothing else ran
    assert lib.calls[0][2] == {'holding': p['entry']['holding'], 'create': False}
    lib = NoPutBack(p['root'])
    assert after_move(p, lib, entry_side='wsl', keeper_side='wsl') == ('kept', '')
    assert not still_pending(p)


# ---------------------------------------------------------------- 5: the fingerprint and the plan

def test_a_keeper_swapped_after_the_confirm_changes_the_plan(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})
    before = os.lstat(copies['models'])
    tmp = tmp_path / 'swap.tmp'
    shutil.copy2(copies['models'], tmp)  # same size and modified time, another file
    os.replace(tmp, copies['models'])
    now = os.lstat(copies['models'])
    assert (now.st_size, now.st_mtime_ns) == (before.st_size, before.st_mtime_ns) and now.st_ino != before.st_ino
    with pytest.raises(PlanChanged):
        lib.delete_many([b], keep={b: a}, fingerprint=fp)
    assert copies['more'].exists() and lib.held() == []


@pytest.mark.parametrize('error', ['', 'The WSL helper did not answer (test).'])
def test_a_wsl_keeper_without_its_identity_is_refused_at_plan(libs, monkeypatch, error):
    fake, lib, (a, b, c) = wsl_keep_lib(libs, monkeypatch)
    real = batch._wsl_dry_runs

    def dry_runs(lib_, rows, keys, keeper_paths):
        hold_dry = real(lib_, rows, keys, keeper_paths)[0]
        return hold_dry, {}, error  # the keepers' identities did not come back

    monkeypatch.setattr(batch, '_wsl_dry_runs', dry_runs)
    ans = lib.plan_batch([b], keep={b: a})
    (item,) = ans['items']
    assert not item['included'] and 'cannot be checked' in item['refusal']
    assert (error or 'could not be read') in item['refusal']
    assert ans['total_bytes'] == 0


def test_a_failed_hold_plan_run_names_its_error_for_the_keepers():
    class Lib:
        def _refusal(self, row):
            return ''

        def _all_roots(self, side):
            return ['/home/u']

        def _op(self, side, req):
            raise batch.OpFailed('os', 'The WSL helper did not answer (test).')

    hold_dry, idents, error = batch._wsl_dry_runs(Lib(), {}, [], ['/home/u/a.safetensors'])
    assert hold_dry == {} and idents == {} and error == 'The WSL helper did not answer (test).'
