"""Tests for review round 3 (Codex): Empty bound to the very file at its own delete, restore bound to each
destination, one owner rule for holding folders."""
import json
import os
import subprocess
import sys

import pytest

from rulz_model_library import fsops
from rulz_model_library.fsops import OpError

IS_WIN = sys.platform.startswith('win')


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / 'root'
    (root / 'loras').mkdir(parents=True)
    model = root / 'loras' / 'face.safetensors'
    model.write_bytes(b'model-bytes' * 1000)
    (root / 'loras' / 'face.json').write_bytes(b'{}')
    return {'root': root, 'model': model, 'holding': tmp_path / 'holding', 'tmp': tmp_path}


def req(op, **kw):
    kw.update(op=op, side='win' if IS_WIN else 'wsl')
    return kw


def hold(tree):
    st = os.stat(tree['model'])
    return fsops.run_op(req('hold', path=str(tree['model']), holding=str(tree['holding']), root_id='r',
                            reason='delete', roots=[str(tree['root'])], expect_size=st.st_size,
                            expect_mtime=st.st_mtime))


def test_empty_rechecks_each_file_right_before_its_own_delete(tree, monkeypatch):
    """A file swapped for another one after the whole-entry check is not deleted (Windows: through its own handle;
    Linux: fstatat on the entry descriptor)."""
    eid = hold(tree)['id']
    entry = tree['holding'] / eid
    real = fsops._check_entry_files

    def swap_after_check(j, lstat_name):
        targets = real(j, lstat_name)
        os.unlink(entry / 'face.json')
        (entry / 'face.json').write_bytes(b'a different file, swapped in after the check')
        return targets

    monkeypatch.setattr(fsops, '_check_entry_files', swap_after_check)
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert res['ok'] is False and res['code'] == 'changed'
    assert (entry / 'face.json').read_bytes() == b'a different file, swapped in after the check'
    assert (tree['holding'] / (eid + '.json')).exists()  # the journal stays: the entry stays listed


def test_empty_still_removes_unchanged_files(tree):
    eid = hold(tree)['id']
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert res['ok'] and not (tree['holding'] / eid).exists()


def test_restore_is_bound_to_each_confirmed_destination(tree):
    eid = hold(tree)['id']
    plan = fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])],
                            dry_run=True))
    verify = [dict(f['ident'], name=os.path.basename(f['from']), dest=f['path']) for f in plan['files']]
    jp = tree['holding'] / (eid + '.json')
    j = json.loads(jp.read_text())
    elsewhere = tree['root'] / 'elsewhere'
    elsewhere.mkdir()
    for f in j['files']:
        if f['name'] == 'face.json':
            f['orig_path'] = str(elsewhere / 'face.json')  # the journal now sends it somewhere else (still free)
    jp.write_text(json.dumps(j))
    with pytest.raises(OpError) as e:
        fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])], verify=verify))
    assert e.value.code == 'changed' and os.listdir(elsewhere) == [] and not tree['model'].exists()
    plan2 = fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])],
                             dry_run=True))
    verify2 = [dict(f['ident'], name=os.path.basename(f['from']), dest=f['path']) for f in plan2['files']]
    fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])], verify=verify2))
    assert tree['model'].exists() and (elsewhere / 'face.json').exists()


@pytest.mark.skipif(not IS_WIN, reason='Windows owner rule')
def test_admin_membership_counts_elevated_or_not():
    """An Administrators-owned holding folder (made by the elevated fallback) is accepted for a member of
    Administrators whether this run is elevated or not; the membership check matches whoami."""
    out = subprocess.run(['whoami', '/groups', '/fo', 'csv'], capture_output=True, text=True).stdout
    assert fsops._win_is_admin() == ('S-1-5-32-544' in out)


@pytest.mark.skipif(not IS_WIN, reason='Windows owner rule')
def test_owner_rule_uses_membership(monkeypatch):
    monkeypatch.setattr(fsops, '_win_is_admin', lambda: True)
    assert fsops._win_owner_ok(fsops.SID_ADMINS) and fsops._win_owner_ok(fsops.win_user_sid())
    monkeypatch.setattr(fsops, '_win_is_admin', lambda: False)
    assert not fsops._win_owner_ok(fsops.SID_ADMINS) and not fsops._win_owner_ok(fsops.SID_SYSTEM)
