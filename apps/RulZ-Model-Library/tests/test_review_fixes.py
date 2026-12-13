"""Tests for the review findings of the 0.2.0 fix round (Codex 1-5, Antigravity part A and B, the security scan S1-S2).

Each test names the finding it covers. Everything runs in tmp_path; holding folders are temp folders."""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import config, fileops, fsops, hashing, scan, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.fsops import OpError
from rulz_model_library.service import Library

IS_WIN = sys.platform.startswith('win')


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    (root / 'loras' / 'face.preview.png').write_bytes(b'png')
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


# ---- Codex 1 / Antigravity A1: Windows drive-qualified names in a journal

@pytest.mark.skipif(not IS_WIN, reason='drive-relative names exist on Windows only')
def test_codex1_a_drive_relative_journal_name_cannot_reach_outside_the_entry(tree, monkeypatch):
    eid = hold(tree)['id']
    cwd = tree['tmp'] / 'cwd'
    cwd.mkdir()
    victim = cwd / 'victim.bin'
    victim.write_bytes(b'keep me')
    monkeypatch.chdir(cwd)  # 'C:victim.bin' means victim.bin in the current folder of drive C:
    drive = os.path.splitdrive(str(tree['tmp']))[0]
    edit_journal(tree, eid, lambda j: j['files'].append(dict(j['files'][1], name=drive + 'victim.bin')))
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert res['ok'] is False and victim.read_bytes() == b'keep me'
    with pytest.raises(OpError):
        fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])]))
    assert victim.read_bytes() == b'keep me'
    with pytest.raises(OpError):
        fsops._plain('face.json:stream')  # an alternate data stream is not a plain name either


def test_side_files_with_the_model_path_in_another_case(tree):
    """On Windows the same file given in another case is the model itself, not a sibling that shares the stem."""
    upper = str(tree['model']).replace('face.safetensors', 'FACE.SAFETENSORS')
    if not os.path.exists(upper):
        pytest.skip('case-sensitive filesystem')
    sides, shared = fsops.side_files(upper)
    assert shared == '' and sorted(os.path.basename(p) for p, _ in sides) == ['face.json', 'face.preview.png']


def test_b4_a_cancelled_distro_search_gives_nothing():
    e = threading.Event()
    e.set()
    assert wsl.distros(e, raise_timeout=True) == []


# ---- Antigravity A2: '..' after a link is judged lexically

def test_a2_paths_with_dotdot_are_refused(tree):
    sneaky = str(tree['root'] / 'loras' / '..' / 'loras' / 'face.safetensors')
    with pytest.raises(OpError) as e:
        fsops.run_op(req('rename', path=sneaky, new_name='x.safetensors', roots=[str(tree['root'])],
                         **expect(tree['model'])))
    assert e.value.code == 'invalid' and tree['model'].exists()
    with pytest.raises(OpError):
        fsops.require_inside(sneaky, [str(tree['root'])])
    with pytest.raises(OpError):
        fsops.run_op(req('cleanup-partial', path=str(tree['root'] / '..' / 'x.rulz-partial-0123456789ab'),
                         roots=[str(tree['tmp'])]))


# ---- Codex 3: the hold after a copy takes exactly the verified files

def _copy_then(tree, change):
    data = tree['model'].read_bytes()
    r = fsops.run_op(req('copy', src=str(tree['model']), dest_dir=str(tree['other']), op_id='0123456789ab',
                         sha256=sha(data), roots=[str(tree['root']), str(tree['other'])], **expect(tree['model'])))
    change()
    before = sorted(os.listdir(tree['root'] / 'loras'))
    with pytest.raises(OpError) as e:
        hold(tree, reason='move-source', verify=r['sources'])
    assert e.value.code == 'changed'
    assert sorted(os.listdir(tree['root'] / 'loras')) == before  # nothing moved
    return r


def test_codex3_a_side_file_that_appears_during_the_copy_stops_the_hold(tree):
    _copy_then(tree, lambda: (tree['root'] / 'loras' / 'face.txt').write_bytes(b'new notes'))


def test_codex3_a_side_file_that_changes_during_the_copy_stops_the_hold(tree):
    def change():
        p = tree['root'] / 'loras' / 'face.json'
        p.write_bytes(b'{"changed": true}')
    _copy_then(tree, change)


def test_codex3_the_unchanged_set_is_held(tree):
    data = tree['model'].read_bytes()
    r = fsops.run_op(req('copy', src=str(tree['model']), dest_dir=str(tree['other']), op_id='0123456789ab',
                         sha256=sha(data), roots=[str(tree['root']), str(tree['other'])], **expect(tree['model'])))
    assert sorted(s['name'] for s in r['sources']) == ['face.json', 'face.preview.png', 'face.safetensors']
    assert hold(tree, reason='move-source', verify=r['sources'])['id']


def test_codex3_library_keeps_both_when_a_side_file_appears_mid_copy(tmp_path, make_st, monkeypatch):
    a, b = tmp_path / 'a', tmp_path / 'b'
    make_st(a / 'm.safetensors', {'w': ('F32', [64])})
    (a / 'm.json').write_bytes(b'{}')
    b.mkdir()
    monkeypatch.setattr(fsops, 'same_fs', lambda x, y: False)
    real = fsops._readinto

    def sneak(f, buf, phase):
        if phase == 'copy' and getattr(f, 'name', '').endswith('m.safetensors') and not (a / 'm.txt').exists():
            (a / 'm.txt').write_bytes(b'appeared')
        return real(f, buf, phase)

    monkeypatch.setattr(fsops, '_readinto', sneak)
    lib = Library(Settings(roots=[Root('a', 'A', 'win', str(a), 'custom'), Root('b', 'B', 'win', str(b), 'custom')],
                           hash_auto=False), data_dir=tmp_path / 'data')
    try:
        lib.rescan()
        wait_until(lambda: not lib.scan_status()['running'])
        lib.move('win:' + str(a / 'm.safetensors'), 'b', '')
        wait_until(lambda: not lib.action_status()['running'])
        st = lib.action_status()
        assert st['last']['ok'] is False and 'Both copies' in st['error']
        assert (a / 'm.safetensors').exists() and (a / 'm.txt').exists() and (b / 'm.safetensors').exists()
        assert lib.file('win:' + str(a / 'm.safetensors')) and lib.file('win:' + str(b / 'm.safetensors'))
    finally:
        lib.close()


# ---- Codex 4: a journal temp-name collision leaves the existing file alone

def test_codex4_journal_temp_collision_keeps_the_existing_file(tree, monkeypatch):
    tree['holding'].mkdir()
    eid = '20261203T000000Z-0badc0de'
    taken = tree['holding'] / ('.%s.json.tmp-00000000' % eid)
    taken.write_bytes(b'not ours')
    monkeypatch.setattr(fsops.os, 'urandom', lambda n: b'\0' * n)
    with pytest.raises(FileExistsError):
        fsops._write_journal(str(tree['holding']), eid, {'x': 1}, create=True)
    assert taken.read_bytes() == b'not ours'


# ---- Codex 5: the auto-empty checks each entry again at the moment of deleting

def test_codex5_empty_with_a_cutoff_rechecks_state_age_and_files(tree):
    now = time.time()
    eid = hold(tree)['id']
    holding = str(tree['holding'])

    def empty_old():
        return fsops.run_op(req('empty', holding=holding, ids=[eid], older_than=now - 86400))['results'][0]

    edit_journal(tree, eid, lambda j: j.update(held_at=now - 40 * 86400, state='moving'))
    assert empty_old()['ok'] is False
    edit_journal(tree, eid, lambda j: j.update(held_at=now - 3600, state='held'))  # too young now
    assert empty_old()['ok'] is False
    edit_journal(tree, eid, lambda j: j.update(held_at=now - 40 * 86400))
    os.rename(tree['holding'] / eid / 'face.json', tree['tmp'] / 'face.json.aside')  # a file went missing
    assert empty_old()['ok'] is False
    assert (tree['holding'] / eid / 'face.safetensors').exists()
    os.rename(tree['tmp'] / 'face.json.aside', tree['holding'] / eid / 'face.json')  # the held file is back
    assert empty_old()['ok'] is True


def test_codex5_auto_empty_with_a_stale_listing_leaves_a_young_entry(tree, tmp_path, monkeypatch):
    eid = hold(tree)['id']  # held just now
    real_list = Library._list_held

    def stale(self, side):
        out = real_list(self, side)
        for e in out:
            e['held_at'] = time.time() - 400 * 86400  # the listing says old; the journal says new
        return out

    monkeypatch.setattr(Library, '_list_held', stale)
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    monkeypatch.setenv('RULZ_ML_HOLDING_WIN', str(tree['holding']))
    lib = Library(Settings(roots=[Root('r', 'R', 'win', str(tree['root']), 'custom')], hash_auto=False,
                           holding_days=30), data_dir=tmp_path / 'data')
    try:
        log = tmp_path / 'data' / 'actions.log'
        wait_until(lambda: log.exists() and 'auto-empty' in log.read_text())
        assert (tree['holding'] / eid / 'face.safetensors').exists()
        line = [json.loads(x) for x in log.read_text().splitlines() if 'auto-empty' in x][0]
        assert line['ok'] is False and 'changed' in line['error']
    finally:
        lib.close()


# ---- S1: restore targets must be inside an enabled root

def test_s1_restore_into_an_existing_folder_outside_the_roots_is_refused(tree):
    eid = hold(tree)['id']
    outside = tree['tmp'] / 'outside'
    outside.mkdir()
    edit_journal(tree, eid, lambda j: [f.update(orig_path=str(outside / f['name'])) for f in j['files']])
    with pytest.raises(OpError) as e:
        fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])]))
    assert e.value.code == 'outside' and os.listdir(outside) == []
    assert len(os.listdir(tree['holding'] / eid)) == 3


# ---- S2: private holding folders

@pytest.mark.skipif(not IS_WIN, reason='Windows ACLs')
def test_s2_a_new_holding_folder_is_private_on_windows(tree):
    hold(tree)
    owner, protected, dacl_problem = fsops._win_security(str(tree['holding']))
    assert owner == fsops.win_user_sid() and protected and dacl_problem == ''
    assert fsops.holding_problem(str(tree['holding'])) == ''
    acl = subprocess.run(['icacls', str(tree['holding'])], capture_output=True, text=True).stdout
    assert 'Authenticated Users' not in acl and 'BUILTIN\\Users' not in acl and 'Everyone' not in acl
    assert '(I)' not in acl.split('\n')[0]  # nothing inherited from the parent


def test_s2_a_holding_folder_not_made_by_the_app_is_refused(tree):
    tree['holding'].mkdir()  # an ordinary folder: inherited ACL (Windows) / ordinary owner check (Linux)
    if not IS_WIN:
        os.chmod(tree['holding'], 0o777)
    assert fsops.holding_problem(str(tree['holding']))
    with pytest.raises(OpError) as e:
        hold(tree)
    assert e.value.code == 'unsafe' and tree['model'].exists()
    assert fsops.run_op(req('held-list', holding=str(tree['holding'])))['entries'] == []


def test_s2_entries_in_a_folder_that_became_shared_are_listed_with_a_problem_and_not_emptied(tree):
    eid = hold(tree)['id']
    if IS_WIN:
        subprocess.run(['icacls', str(tree['holding']), '/inheritance:e'], capture_output=True, check=True)
    else:
        os.chmod(tree['holding'], 0o777)
    e = fsops.run_op(req('held-list', holding=str(tree['holding'])))['entries'][0]
    assert 'not made by this app' in e['problem']
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert res['ok'] is False and res['code'] == 'unsafe'
    assert (tree['holding'] / eid / 'face.safetensors').exists()


# ---- Antigravity A5: links and junctions

def _junction(link: Path, target: Path) -> bool:
    try:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return True
    except (ImportError, OSError, AttributeError):
        return False


@pytest.mark.skipif(not IS_WIN, reason='junctions')
def test_a5_a_junction_destination_leading_outside_is_refused_in_the_dry_run(tree):
    outside = tree['tmp'] / 'outside'
    outside.mkdir()
    if not _junction(tree['root'] / 'jump', outside):
        pytest.skip('cannot make a junction here')
    with pytest.raises(OpError) as e:
        fsops.run_op(req('move', path=str(tree['model']), dest_dir=str(tree['root'] / 'jump'),
                         roots=[str(tree['root'])], dry_run=True, **expect(tree['model'])))
    assert e.value.code == 'outside'


@pytest.mark.skipif(not IS_WIN, reason='junctions')
def test_a5_a_junction_as_holding_folder_is_refused(tree):
    real = tree['tmp'] / 'real-holding'
    fsops.make_holding(str(real))
    if not _junction(tree['holding'], real):
        pytest.skip('cannot make a junction here')
    assert 'link' in fsops.holding_problem(str(tree['holding']))
    with pytest.raises(OpError):
        hold(tree)
    assert tree['model'].exists()


# ---- Antigravity A6: damaged journals and orphan folders are shown

def test_a6_damaged_journals_and_orphan_folders_are_listed_with_a_problem(tree, tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_ML_HOLDING_WIN', str(tree['holding']))
    hold(tree)
    h = tree['holding']
    (h / '20260101T000000Z-00000001.json').write_bytes(b'{not json')
    (h / '20260101T000000Z-00000001').mkdir()
    (h / '20260101T000000Z-00000001' / 'big.safetensors').write_bytes(b'x' * 10)
    (h / '20260101T000000Z-00000002').mkdir()
    (h / '20260101T000000Z-00000002' / 'lost.safetensors').write_bytes(b'y')
    entries = {e['id']: e for e in fsops.run_op(req('held-list', holding=str(h)))['entries']}
    assert entries['20260101T000000Z-00000001']['state'] == 'damaged'
    assert 'cannot be used' in entries['20260101T000000Z-00000001']['problem']
    assert entries['20260101T000000Z-00000001']['files'][0]['name'] == 'big.safetensors'
    assert entries['20260101T000000Z-00000002']['state'] == 'orphan'
    lib = Library(Settings(roots=[Root('r', 'R', 'win', str(tree['root']), 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    try:
        listed ={e['id']: e for e in lib.held()}
        bad = listed['20260101T000000Z-00000002']
        assert bad['problem'] and bad['state'] == 'orphan'
        assert not lib.plan_action('empty', entry=bad['entry'])['ok']
        assert not lib.plan_action('restore', entry=listed['20260101T000000Z-00000001']['entry'])['ok']
    finally:
        lib.close()
    assert (h / '20260101T000000Z-00000002' / 'lost.safetensors').exists()


# ---- Antigravity A7/A8 nits

def test_a8_entry_ids_and_partials_need_an_exact_match(tree):
    eid = hold(tree)['id']
    assert not fsops._match(fsops.ENTRY_ID, eid + '\n') and fsops._match(fsops.ENTRY_ID, eid)
    assert fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid + '\n']))['results'][0]['ok'] is False
    with pytest.raises(OpError):
        fsops.partial_path(str(tree['other']), 'x', '0123456789ab\n')


def test_a8_copy_onto_its_own_folder_is_refused(tree):
    with pytest.raises(OpError) as e:
        fsops.run_op(req('copy', src=str(tree['model']), dest_dir=str(tree['root'] / 'loras'), op_id='0123456789ab',
                         sha256='0' * 64, roots=[str(tree['root'])], dry_run=True, **expect(tree['model'])))
    assert 'already in that folder' in e.value.message


def test_a8_stat_and_free_check_the_roots(tree):
    with pytest.raises(OpError):
        fsops.run_op(req('stat', path=str(tree['model']), roots=[str(tree['other'])]))
    with pytest.raises(OpError):
        fsops.run_op(req('free', path=str(tree['model']), roots=[str(tree['other'])]))
    assert fsops.run_op(req('stat', path=str(tree['model']), roots=[str(tree['root'])]))['exists']


def test_a4_a_failed_cleanup_is_reported_not_swallowed(tree, monkeypatch):
    real = fsops.remove_partial

    def stuck(path, ident=None):
        if path.endswith('.rulz-partial-0123456789ab'):
            raise PermissionError(13, 'in use', path)
        return real(path, ident)

    monkeypatch.setattr(fsops, 'remove_partial', stuck)
    with pytest.raises(OpError) as e:
        fsops.run_op(req('copy', src=str(tree['model']), dest_dir=str(tree['other']), op_id='0123456789ab',
                         sha256='0' * 64, roots=[str(tree['root']), str(tree['other'])], **expect(tree['model'])))
    assert e.value.code == 'mismatch' and 'could not be removed' in e.value.message


# ---- the agent's fileop: a cancel through stdin EOF stops a copy cleanly (no kill needed)

def test_a4_cancel_through_stdin_eof_lets_the_agent_clean_up_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, str(wsl.AGENT), *args])
    root = tmp_path / 'root'
    root.mkdir()
    big = root / 'big.safetensors'
    big.write_bytes(os.urandom(fsops.CHUNK * 24))
    dest = tmp_path / 'dest'
    dest.mkdir()
    lines, cancel = [], threading.Event()

    def on_line(line):
        lines.append(line)
        if line.get('type') == 'partial-created':  # the copy has started: cancel it
            cancel.set()

    st = os.stat(big)
    req_ = {'op': 'copy', 'src': str(big), 'dest_dir': str(dest), 'op_id': '0123456789ab',
            'sha256': sha(big.read_bytes()), 'roots': [str(root), str(dest)], 'expect_size': st.st_size,
            'expect_mtime': st.st_mtime, 'cancel_on_eof': True}
    t0 = time.monotonic()
    wsl.run_agent('x', ['fileop', json.dumps(req_)], on_line, cancel, idle_timeout=60, cancel_grace=20)
    assert time.monotonic() - t0 < 15  # it stopped by itself, well before the grace ran out
    kinds = [x.get('type') for x in lines]
    assert 'partial-created' in kinds and 'partial-removed' in kinds
    assert lines[-1].get('code') == 'cancelled'
    assert os.listdir(dest) == [] and big.exists()


# ---- service: selection key, size change after the commit

def _lib2(tmp_path, a, b):
    return Library(Settings(roots=[Root('a', 'A', 'win', str(a), 'custom'), Root('b', 'B', 'win', str(b), 'custom')],
                            hash_auto=False), data_dir=tmp_path / 'data')


def test_ui5_rename_reports_the_new_key(tmp_path, make_st):
    a, b = tmp_path / 'a', tmp_path / 'b'
    make_st(a / 'm.safetensors')
    b.mkdir()
    lib = _lib2(tmp_path, a, b)
    try:
        lib.rescan()
        wait_until(lambda: not lib.scan_status()['running'])
        lib.rename('win:' + str(a / 'm.safetensors'), 'n.safetensors')
        wait_until(lambda: not lib.action_status()['running'])
        last = lib.action_status()['last']
        assert last['ok'] and last['key'] == 'win:' + str(a / 'n.safetensors')
        assert last['from_key'] == 'win:' + str(a / 'm.safetensors') and lib.file(last['key'])
    finally:
        lib.close()


def test_q2_a_copy_that_changes_size_after_the_commit_is_kept_and_named(tmp_path, make_st, monkeypatch):
    a, b = tmp_path / 'a', tmp_path / 'b'
    make_st(a / 'm.safetensors', {'w': ('F32', [16])})
    b.mkdir()
    monkeypatch.setattr(fsops, 'same_fs', lambda x, y: False)
    real = fileops.run_win

    def grow(req_, progress=None, cancel=None, notify=None):
        out = real(req_, progress, cancel, notify)
        if req_.get('op') == 'copy' and not req_.get('dry_run'):
            with open(out['path'], 'ab') as f:
                f.write(b'extra')
        return out

    monkeypatch.setattr(fileops, 'run_win', grow)
    lib = _lib2(tmp_path, a, b)
    try:
        lib.rescan()
        wait_until(lambda: not lib.scan_status()['running'])
        lib.move('win:' + str(a / 'm.safetensors'), 'b', '')
        wait_until(lambda: not lib.action_status()['running'])
        st = lib.action_status()
        assert st['error_code'] == 'changed' and str(b / 'm.safetensors') in st['error']
        assert (a / 'm.safetensors').exists() and (b / 'm.safetensors').exists()  # both kept, nothing held
        end = [json.loads(x) for x in (tmp_path / 'data' / 'actions.log').read_text().splitlines()][-1]
        assert str(b / 'm.safetensors') in end['message']
    finally:
        lib.close()


# ---- Antigravity part B (0.1.1)

def test_b1_a_second_detected_folder_gets_its_own_id(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    lib = Library(Settings(roots=[Root('win-llm', 'LLM', 'win', str(a), 'llm')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    try:
        assert lib.add_detected_roots([Root('win-llm', 'LLM', 'win', str(b), 'llm')]) == 1
        ids = [r.id for r in lib.roots()]
        assert ids == ['win-llm', 'win-llm-2']
        assert [r.id for r in config.load_settings(tmp_path / 'data').roots] == ids
    finally:
        lib.close()


def test_b2_add_and_remove_root_publish_only_after_a_good_save(tmp_path, monkeypatch):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    lib = Library(Settings(roots=[Root('x', 'X', 'win', str(a), 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    try:
        def fail(*a_, **k):
            raise PermissionError('locked')

        monkeypatch.setattr(config, 'save_settings', fail)
        with pytest.raises(PermissionError):
            lib.add_root('win', str(b))
        assert [r.id for r in lib.roots()] == ['x']
        with pytest.raises(PermissionError):
            lib.remove_root('x')
        assert [r.id for r in lib.roots()] == ['x']
    finally:
        lib.close()


def test_b2_first_start_publishes_only_after_a_good_save(tmp_path, monkeypatch):
    a = tmp_path / 'a'
    a.mkdir()
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [Root('d', 'D', 'win', str(a),
                                                                                         'custom')])

    def fail(*a_, **k):
        raise PermissionError('locked')

    monkeypatch.setattr(config, 'save_settings', fail)
    lib = Library(Settings(roots=[], hash_auto=False), data_dir=tmp_path / 'data')
    try:
        lib._init_thread.join(10)
        assert lib.roots() == [] and not lib.scan_status()['running']
    finally:
        lib.close()


def test_b3_close_waits_for_the_scan_thread_before_closing_the_index(tmp_path, monkeypatch):
    a = tmp_path / 'a'
    a.mkdir()
    entered = threading.Event()

    def slow_scan(root, distro, emit, errors, cancel=None, known=None, has_known=None):
        entered.set()
        cancel.wait(10)
        time.sleep(0.3)  # still busy for a moment after the cancel
        return False

    monkeypatch.setattr(scan, 'scan_root', slow_scan)
    lib = Library(Settings(roots=[Root('x', 'X', 'win', str(a), 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    lib.rescan()
    entered.wait(10)
    t = lib._scan_thread
    lib.close()
    assert not t.is_alive()  # it ended (commit included) before the index closed


def test_b4_a_wsl_list_that_times_out_is_reported_as_not_answering(monkeypatch):
    def slow(*a, **k):
        raise subprocess.TimeoutExpired('wsl.exe', 15)

    monkeypatch.setattr(wsl.subprocess, 'run', slow)
    assert wsl.distros() == []
    with pytest.raises(wsl.WslTimeout):
        wsl.distros(raise_timeout=True)


def test_b4_the_library_says_wsl_did_not_answer_after_a_list_timeout(tmp_path, monkeypatch):
    def timeout(settings, cancel=None):
        raise wsl.WslTimeout('no answer')

    monkeypatch.setattr(Library, '_auto_distro', staticmethod(timeout))
    lib = Library(Settings(roots=[Root('w', 'W', 'wsl', '/home/u/m', 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    try:
        lib.rescan()
        wait_until(lambda: not lib.scan_status()['running'])
        assert any('did not answer' in e for e in lib.scan_status()['errors'])
    finally:
        lib.close()


def test_b5_the_hash_worker_asks_for_the_distro_once_and_a_cancel_ends_its_wait(tmp_path, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda s, cancel=None: (gate.wait(30), 'U')[1]))
    lib = Library(Settings(roots=[Root('w', 'W', 'wsl', '/home/u/m', 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    try:
        lib._index.upsert_file({'key': 'wsl:/home/u/m/a.safetensors', 'side': 'wsl', 'path': '/home/u/m/a.safetensors',
                                'name': 'a.safetensors', 'folder': '/home/u/m', 'root_id': 'w', 'root_label': 'W',
                                'rel': 'a.safetensors', 'size': 5, 'mtime': 1.0, 'format': 'safetensors',
                                'kind': 'other'}, 1)
        lib.start_hashing(['wsl:/home/u/m/a.safetensors'])
        time.sleep(0.5)  # the worker now waits for the startup
        t0 = time.monotonic()
        lib._hash.cancel()
        assert lib._hash.wait_idle(5) and time.monotonic() - t0 < 3
        row = lib._index.get('wsl:/home/u/m/a.safetensors')
        assert row['hash_state'] == 'none' and not row['hash_error']  # nothing written to an unsynced row
    finally:
        gate.set()
        lib.close()
    calls = []
    q = hashing.HashQueue(lib._index.__class__(tmp_path / 'i2.sqlite'), lambda: calls.append(1) or 'U')
    q.index.upsert_file({'key': 'wsl:/x/b.safetensors', 'side': 'wsl', 'path': '/x/b.safetensors',
                         'name': 'b.safetensors', 'folder': '/x', 'root_id': 'w', 'root_label': 'W',
                         'rel': 'b.safetensors', 'size': 5, 'mtime': 1.0, 'format': 'safetensors', 'kind': 'other'}, 1)
    monkeypatch.setattr(wsl, 'run_agent', lambda *a, **k: (a[2]({'type': 'hash', 'sha256': 'a' * 64, 'size': 5,
                                                                  'mtime': 1.0}), 0)[1])
    q.start(['wsl:/x/b.safetensors'])
    q.wait_idle(5)
    assert calls == [1]  # once for the job
    q.index.close()


# ---- follow-up: holding usability at plan time, restore note

def test_volume_info_of_a_temp_folder(tmp_path):
    fs, acls = fsops.volume_info(str(tmp_path / 'not-yet'))
    if IS_WIN:
        assert fs and acls  # the test drive is NTFS (or ReFS): it keeps permissions
    assert fsops.holding_volume_problem(str(tmp_path / 'not-yet')) == ''


def _two_roots(tmp_path, make_st):
    a, b = tmp_path / 'a', tmp_path / 'b'
    make_st(a / 'm.safetensors', {'w': ('F32', [16])})
    (a / 'm.json').write_bytes(b'{}')
    b.mkdir()
    lib = Library(Settings(roots=[Root('a', 'A', 'win', str(a), 'custom'), Root('b', 'B', 'win', str(b), 'custom')],
                           hash_auto=False), data_dir=tmp_path / 'data')
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    return lib, a, b


def test_delete_and_cross_move_are_refused_up_front_on_a_drive_without_permissions(tmp_path, make_st, monkeypatch):
    monkeypatch.setattr(fsops, 'volume_info', lambda path: ('exFAT', False))
    monkeypatch.setattr(fsops, 'same_fs', lambda x, y: False)
    copies = []
    real = fsops.copy_verify
    monkeypatch.setattr(fsops, 'copy_verify', lambda *a, **k: copies.append(a) or real(*a, **k))
    lib, a, b = _two_roots(tmp_path, make_st)
    try:
        key = 'win:' + str(a / 'm.safetensors')
        plan = lib.plan_action('delete', key=key)
        assert not plan['ok'] and plan['refusal'] == fsops.NO_ACLS % 'exFAT'
        assert 'delete is not available here' in plan['refusal']
        with pytest.raises(ValueError, match='cannot hold deleted files'):
            lib.delete(key)
        plan = lib.plan_action('move', key=key, root_id='b')
        assert not plan['ok'] and 'cannot be moved to another drive' in plan['refusal']
        assert 'cannot hold deleted files' in plan['refusal']
        with pytest.raises(ValueError):
            lib.move(key, 'b', '')
        assert copies == [] and os.listdir(b) == [] and (a / 'm.safetensors').exists()
        assert not (tmp_path / 'holding-win').exists()  # nothing was made either
        assert lib.plan_action('move', key=key, root_id='b', folder='')['ok'] is False
    finally:
        lib.close()


def test_a_same_drive_move_needs_no_holding_folder(tmp_path, make_st, monkeypatch):
    monkeypatch.setattr(fsops, 'volume_info', lambda path: ('exFAT', False))
    lib, a, b = _two_roots(tmp_path, make_st)
    try:
        assert lib.plan_action('move', key='win:' + str(a / 'm.safetensors'), root_id='b')['ok']
        assert lib.plan_action('rename', key='win:' + str(a / 'm.safetensors'), new_name='n.safetensors')['ok']
    finally:
        lib.close()


def test_held_notes_when_the_original_source_is_off_or_gone(tmp_path, make_st):
    lib, a, b = _two_roots(tmp_path, make_st)
    try:
        lib.delete('win:' + str(a / 'm.safetensors'))
        wait_until(lambda: not lib.action_status()['running'])
        assert lib.held()[0]['note'] == ''
        lib.set_root_enabled('a', False)
        e = lib.held()[0]
        assert e['note'] == "Restore needs the source 'A' to be listed and on." and e['problem'] == ''
        lib.remove_root('a')
        assert lib.held()[0]['note'] == "Restore needs the source 'a' to be listed and on."
    finally:
        lib.close()
