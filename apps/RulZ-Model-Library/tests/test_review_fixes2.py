"""Tests for review round 2 (Codex 1-3, Antigravity round 2). Everything in tmp_path; holding folders are temp
folders made by the app (private)."""
import json
import os
import subprocess
import sys
import time

import pytest

from rulz_model_library import fsops, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.fsops import OpError
from rulz_model_library.service import Library, PlanChanged

IS_WIN = sys.platform.startswith('win')


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / 'root'
    (root / 'loras').mkdir(parents=True)
    model = root / 'loras' / 'face.safetensors'
    model.write_bytes(b'model-bytes' * 1000)
    (root / 'loras' / 'face.json').write_bytes(b'{}')
    other = tmp_path / 'other'
    other.mkdir()
    return {'root': root, 'model': model, 'other': other, 'holding': tmp_path / 'holding', 'tmp': tmp_path}


def req(op, **kw):
    kw.update(op=op, side='win')
    return kw


def expect(p):
    st = os.stat(p)
    return {'expect_size': st.st_size, 'expect_mtime': st.st_mtime}


def hold(tree, path=None, **kw):
    path = str(path or tree['model'])
    base = dict(path=path, holding=str(tree['holding']), root_id='r', reason='delete', roots=[str(tree['root'])],
                **expect(path))
    base.update(kw)
    return fsops.run_op(req('hold', **base))


def edit_journal(tree, eid, fn):
    jp = tree['holding'] / (eid + '.json')
    j = json.loads(jp.read_text())
    fn(j)
    jp.write_text(json.dumps(j))


def lib_for(tree, tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_ML_HOLDING_WIN', str(tree['holding']))
    lib = Library(Settings(roots=[Root('r', 'R', 'win', str(tree['root']), 'custom'),
                                  Root('o', 'O', 'win', str(tree['other']), 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    return lib


def wait_action(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()


# ---- Codex 1 + 3: an action is bound to the plan the user confirmed

def test_codex3_delete_refuses_when_a_side_file_appeared_since_the_plan(tree, tmp_path, monkeypatch):
    lib = lib_for(tree, tmp_path, monkeypatch)
    try:
        key = 'win:' + str(tree['model'])
        plan = lib.plan_action('delete', key=key)
        assert plan['ok'] and len(plan['fingerprint']) == 64 and len(plan['files']) == 2
        (tree['root'] / 'loras' / 'face.txt').write_bytes(b'not shown in the dialog')
        with pytest.raises(PlanChanged) as e:
            lib.delete(key, fingerprint=plan['fingerprint'])
        assert e.value.code == 'changed' and 'confirm again' in str(e.value)
        assert tree['model'].exists() and (tree['root'] / 'loras' / 'face.txt').exists()
        plan2 = lib.plan_action('delete', key=key)  # the dialog shows the new list
        assert len(plan2['files']) == 3 and plan2['fingerprint'] != plan['fingerprint']
        lib.delete(key, fingerprint=plan2['fingerprint'])
        assert wait_action(lib)['last']['ok']
    finally:
        lib.close()


def test_codex3_the_plan_fingerprint_follows_the_inputs(tree, tmp_path, monkeypatch):
    lib = lib_for(tree, tmp_path, monkeypatch)
    try:
        key = 'win:' + str(tree['model'])
        a = lib.plan_action('rename', key=key, new_name='a.safetensors')['fingerprint']
        assert a == lib.plan_action('rename', key=key, new_name='a.safetensors')['fingerprint']
        b = lib.plan_action('rename', key=key, new_name='b.safetensors')['fingerprint']
        assert a != b
        with pytest.raises(PlanChanged):  # the fingerprint of the 'a' plan does not start a rename to 'b'
            lib.rename(key, 'b.safetensors', fingerprint=a)
        os.utime(tree['root'] / 'loras' / 'face.json', ns=(1, 1))  # a side file changed
        with pytest.raises(PlanChanged):
            lib.rename(key, 'a.safetensors', fingerprint=a)
        assert tree['model'].exists()
    finally:
        lib.close()


def test_codex3_the_operation_itself_refuses_files_other_than_the_confirmed_ones(tree):
    plan = hold(tree, dry_run=True)
    verify = [dict(f['ident'], name=f['name']) for f in plan['files']]
    (tree['root'] / 'loras' / 'face.txt').write_bytes(b'appeared after the check')
    with pytest.raises(OpError) as e:
        hold(tree, verify=verify)
    assert e.value.code == 'changed' and tree['model'].exists()
    plan = fsops.run_op(req('rename', path=str(tree['model']), new_name='n.safetensors', roots=[str(tree['root'])],
                            dry_run=True, **expect(tree['model'])))
    verify = [dict(f['ident'], name=os.path.basename(f['path'])) for f in plan['files']]
    os.unlink(tree['root'] / 'loras' / 'face.json')  # one vanished: 'changed', not a raw FileNotFoundError
    with pytest.raises(OpError) as e:
        fsops.run_op(req('rename', path=str(tree['model']), new_name='n.safetensors', roots=[str(tree['root'])],
                         verify=verify, **expect(tree['model'])))
    assert e.value.code == 'changed' and tree['model'].exists()


# ---- Codex 1: Empty removes only what the dialog listed

def test_codex1_empty_refuses_a_file_added_to_the_entry_after_the_listing(tree):
    eid = hold(tree)['id']
    entry = fsops.run_op(req('held-list', holding=str(tree['holding'])))['entries'][0]
    expected = [dict(f['ident'], name=f['name']) for f in entry['files'] if f['present']]
    (tree['holding'] / eid / 'face.txt').write_bytes(b'never shown')
    edit_journal(tree, eid, lambda j: j['files'].append(dict(j['files'][1], name='face.txt',
                                                             orig_path=j['files'][1]['orig_path'] + '.txt')))
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid], expect={eid: expected}))['results'][0]
    assert res['ok'] is False and res['code'] == 'changed'
    assert sorted(os.listdir(tree['holding'] / eid)) == ['face.json', 'face.safetensors', 'face.txt']


def test_codex1_library_empty_with_a_stale_fingerprint_is_refused(tree, tmp_path, monkeypatch):
    lib = lib_for(tree, tmp_path, monkeypatch)
    try:
        lib.delete('win:' + str(tree['model']))
        wait_action(lib)
        h = lib.held()[0]
        fp = lib.plan_action('empty', entry=h['entry'])['fingerprint']
        eid = h['id']
        os.utime(tree['holding'] / eid / 'face.json', ns=(5, 5))  # a held file changed after the dialog opened
        with pytest.raises(PlanChanged):
            lib.empty([h['entry']], fingerprint=[fp])
        assert len(os.listdir(tree['holding'] / eid)) == 2
        fp2 = lib.plan_action('empty', entry=h['entry'])['fingerprint']
        lib.empty([h['entry']], fingerprint=[fp2])
        assert wait_action(lib)['last']['ok'] and not (tree['holding'] / eid).exists()
    finally:
        lib.close()


# ---- Codex 2: partials are removed only while they are the very file the copy made

def test_codex2_a_partial_replaced_by_another_file_is_left_alone(tree):
    p = tree['other'] / 'x.safetensors.rulz-partial-0123456789ab'
    p.write_bytes(b'ours')
    st = os.stat(p)
    os.unlink(p)
    p.write_bytes(b'someone elses, same name')  # a new file at the name
    with pytest.raises(OpError) as e:
        fsops.run_op(req('cleanup-partial', path=str(p), roots=[str(tree['other'])], dev=st.st_dev, ino=st.st_ino))
    assert e.value.code == 'changed' and p.read_bytes() == b'someone elses, same name'


def test_codex2_the_copy_reports_the_identity_of_each_partial(tree):
    data = tree['model'].read_bytes()
    seen = []
    import hashlib
    fsops.run_op(req('copy', src=str(tree['model']), dest_dir=str(tree['other']), op_id='0123456789ab',
                     sha256=hashlib.sha256(data).hexdigest(), roots=[str(tree['root']), str(tree['other'])],
                     **expect(tree['model'])),
                 notify=lambda kind, path, ident=None: seen.append((kind, ident)))
    created = [i for k, i in seen if k == 'partial-created']
    # (st_dev, st_ino, gen): gen is the inode generation, None where the file system keeps none (always on Windows)
    assert created and all(isinstance(i, tuple) and len(i) == 3 and isinstance(i[0], int) and i[1]
                           and (i[2] is None or (isinstance(i[2], int) and not isinstance(i[2], bool)))
                           and (i[2] is None or not IS_WIN) for i in created)


# ---- Antigravity 1: the Windows ACL is inspected

@pytest.mark.skipif(not IS_WIN, reason='Windows ACLs')
def test_agy1_an_extra_modify_entry_for_users_makes_the_holding_folder_unsafe(tree):
    hold(tree)
    assert fsops.holding_problem(str(tree['holding'])) == ''
    subprocess.run(['icacls', str(tree['holding']), '/grant', '*S-1-5-32-545:(OI)(CI)M'], capture_output=True,
                   check=True)
    owner, protected, problem = fsops._win_security(str(tree['holding']))
    assert protected and 'S-1-5-32-545' in problem  # still protected, but Users may change it
    assert 'not made by this app' in fsops.holding_problem(str(tree['holding']))
    other = tree['root'] / 'loras' / 'other.safetensors'
    other.write_bytes(b'other')
    with pytest.raises(OpError) as e:
        hold(tree, path=str(other))
    assert e.value.code == 'unsafe' and other.exists()


@pytest.mark.skipif(not IS_WIN, reason='Windows ACLs')
def test_agy1_a_read_only_entry_for_users_is_fine(tree):
    hold(tree)
    subprocess.run(['icacls', str(tree['holding']), '/grant', '*S-1-5-32-545:(OI)(CI)RX'], capture_output=True,
                   check=True)
    assert fsops.holding_problem(str(tree['holding'])) == ''


@pytest.mark.skipif(not IS_WIN, reason='Windows owner rule')
def test_agy1_owner_rule_matches_the_elevated_fallback(monkeypatch):
    me = fsops.win_user_sid()
    monkeypatch.setattr(fsops, '_win_is_admin', lambda: False)
    assert fsops._win_owner_ok(me) and not fsops._win_owner_ok(fsops.SID_ADMINS)
    monkeypatch.setattr(fsops, '_win_is_admin', lambda: True)
    assert fsops._win_owner_ok(fsops.SID_ADMINS) and not fsops._win_owner_ok('S-1-5-32-545')


# ---- Antigravity 3: NaN / Infinity in a journal

@pytest.mark.parametrize('bad', ['NaN', '-Infinity', 'Infinity'])
def test_agy3_nan_or_infinity_in_a_journal_is_never_old_enough(tree, bad):
    eid = hold(tree)['id']
    jp = tree['holding'] / (eid + '.json')
    raw = jp.read_text()
    j = json.loads(raw)
    jp.write_text(raw.replace(json.dumps(j['held_at']), bad, 1))
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid], older_than=time.time()))['results'][0]
    assert res['ok'] is False and (tree['holding'] / eid / 'face.safetensors').exists()
    e = [x for x in fsops.run_op(req('held-list', holding=str(tree['holding'])))['entries'] if x['id'] == eid][0]
    assert e['state'] == 'damaged'


def test_agy3_a_nan_cutoff_is_refused(tree):
    eid = hold(tree)['id']
    with pytest.raises(OpError):
        fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid], older_than=float('nan')))
    assert not fsops._finite_time(float('inf')) and not fsops._finite_time(-1) and fsops._finite_time(1.5)


# ---- Antigravity 4-8

@pytest.mark.skipif(not IS_WIN, reason='Windows path forms')
@pytest.mark.parametrize('path', ['\\models\\x.safetensors', '\\\\?\\C:\\models\\x.safetensors',
                                  '\\\\.\\C:\\models\\x.safetensors', 'C:\\models\\x.safetensors:stream'])
def test_agy4_drive_less_and_device_paths_are_refused(path):
    with pytest.raises(OpError):
        fsops.check_path(path)


def test_agy5_a_side_file_that_would_keep_its_name_is_not_renamed_to_itself(tree):
    pairs, _ = fsops._pairs_for(str(tree['model']), str(tree['root'] / 'loras'), 'face.SAFETENSORS')
    assert [os.path.basename(s) for s, _ in pairs] == ['face.safetensors']


def test_agy6_duplicate_names_in_a_journal_are_refused(tree):
    eid = hold(tree)['id']
    edit_journal(tree, eid, lambda j: j['files'].append(dict(j['files'][1])))
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert res['ok'] is False and 'twice' in res['error']
    assert len(os.listdir(tree['holding'] / eid)) == 2


def test_agy8_restore_refuses_up_front_when_the_original_folder_is_now_a_file(tree):
    eid = hold(tree)['id']
    os.rmdir(tree['root'] / 'loras')
    (tree['root'] / 'loras').write_bytes(b'a file now')
    with pytest.raises(OpError) as e:
        fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])], dry_run=True))
    assert e.value.code == 'exists'


def test_agy8_a_hard_linked_sibling_model_shares_the_side_files(tree):
    try:
        os.link(str(tree['model']), str(tree['root'] / 'loras' / 'face.sft'))
    except OSError:
        pytest.skip('no hard links here')
    sides, shared = fsops.side_files(str(tree['model']))
    assert sides == [] and shared == 'face.sft'


def test_agy8_cleanup_dirs_go_deepest_first(tree):
    a = tree['other'] / 'a'
    b = a / 'b'
    b.mkdir(parents=True)
    res = fsops.run_op(req('cleanup-dirs', paths=[str(a), str(b)], roots=[str(tree['other'])]))
    assert res['left'] == [] and not a.exists()
