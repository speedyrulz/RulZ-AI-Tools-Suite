"""The 0.2.0 file actions through the Library: Windows files for real on temp folders, WSL files through a fake
agent. The holding folders are temp folders (conftest sets RULZ_ML_HOLDING_WIN / _WSL); auto-empty is off unless a
test turns it on."""
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import config, fileops, fsops, hashing, hostcheck, service, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index
from rulz_model_library.service import Library

IS_WIN = sys.platform.startswith('win')
NEEDS_WIN_HOST = pytest.mark.skipif(
    not IS_WIN, reason='a copy between Windows and WSL needs a Windows host (drive-letter paths)')


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def wait_action(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()


def scan_and_wait(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])


def hash_and_wait(lib, keys=None):
    lib.start_hashing(keys)
    wait_until(lambda: not lib.hash_status()['running'])


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots, **kw):
        lib = Library(Settings(roots=roots, hash_auto=kw.pop('hash_auto', False), **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


@pytest.fixture
def tree(tmp_path, make_st):
    a = tmp_path / 'models'
    b = tmp_path / 'more'
    make_st(a / 'loras' / 'face.safetensors', {'x.lora_A.weight': ('F32', [64])}, {'ss_seed': '1'})
    (a / 'loras' / 'face.preview.png').write_bytes(b'png')
    (a / 'loras' / 'face.json').write_bytes(b'{}')
    make_st(a / 'loras' / 'other.safetensors', {'y': ('F32', [8])})
    b.mkdir()
    return {'a': a, 'b': b, 'face': a / 'loras' / 'face.safetensors', 'tmp': tmp_path,
            'hold': Path(os.environ['RULZ_ML_HOLDING_WIN'])}


def roots_for(tree):
    return [Root('win-a', 'Models A', 'win', str(tree['a']), 'custom'),
            Root('win-b', 'Models B', 'win', str(tree['b']), 'comfyui')]


def face_key(tree):
    return 'win:' + str(tree['face'])


def log_lines(tmp_path):
    p = tmp_path / 'data' / 'actions.log'
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []


# ---- rename / move / delete on Windows files

def test_rename_moves_side_files_and_keeps_the_hash(libs, tree, tmp_path):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    hash_and_wait(lib)
    before = lib.file(face_key(tree))
    assert before['actions_allowed'] is True and before['hash_state'] == 'done'
    plan = lib.plan_action('rename', key=face_key(tree), new_name='smile.safetensors')
    assert plan['ok'] and plan['refusal'] == '' and len(plan['files']) == 3 and plan['files'][0]['model']
    assert plan['target'].endswith('smile.safetensors') and plan['cross'] is False
    lib.rename(face_key(tree), 'smile.safetensors')
    st = wait_action(lib)
    assert st['last']['ok'], st
    loras = tree['a'] / 'loras'
    assert sorted(os.listdir(loras)) == ['other.safetensors', 'smile.json', 'smile.preview.png', 'smile.safetensors']
    assert lib.file(face_key(tree)) is None
    new = lib.file('win:' + str(loras / 'smile.safetensors'))
    assert new['sha256'] == before['sha256'] and new['hash_state'] == 'done' and new['rel'] == 'loras/smile.safetensors'
    assert new['meta']['ss_seed'] == '1' and new['kind'] == before['kind'] and new['root_id'] == 'win-a'
    lines = log_lines(tmp_path)
    assert [x['event'] for x in lines] == ['start', 'end'] and lines[1]['ok'] is True
    assert lines[0]['action'] == lines[1]['action'] and lines[0]['op'] == 'rename'


@pytest.mark.parametrize('name,why', [
    ('other.safetensors', 'Already there'), ('face.gguf', 'must end with'), ('a/b.safetensors', 'cannot contain'),
    ('CON.safetensors', 'reserved'), ('face.safetensors', 'name it has now'),
])
def test_rename_refusals(libs, tree, name, why):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    plan = lib.plan_action('rename', key=face_key(tree), new_name=name)
    assert plan['ok'] is False and why in plan['refusal']
    with pytest.raises(ValueError, match=why.split()[0]):
        lib.rename(face_key(tree), name)
    assert tree['face'].exists()


def test_side_file_clash_refuses_the_whole_rename(libs, tree):
    (tree['a'] / 'loras' / 'smile.json').write_bytes(b'taken')
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    plan = lib.plan_action('rename', key=face_key(tree), new_name='smile.safetensors')
    assert not plan['ok'] and 'smile.json' in plan['refusal']
    assert tree['face'].exists() and (tree['a'] / 'loras' / 'face.json').exists()


def test_unknown_key_and_changed_file_are_refused(libs, tree):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    with pytest.raises(ValueError, match='not in the library'):
        lib.delete('win:nope')
    tree['face'].write_bytes(tree['face'].read_bytes() + b'more')
    plan = lib.plan_action('delete', key=face_key(tree))
    assert not plan['ok'] and 'rescan' in plan['refusal']


def test_hf_cache_and_disabled_roots_are_look_only(libs, tmp_path, make_st):
    hub = tmp_path / 'hub'
    make_st(hub / 'models--org--name' / 'snapshots' / 'abc' / 'model.safetensors')
    lib = libs([Root('win-hf', 'HF', 'win', str(hub), 'hf_cache')])
    scan_and_wait(lib)
    rec = lib.files()[0]
    assert rec['actions_allowed'] is False
    plan = lib.plan_action('delete', key=rec['key'])
    assert not plan['ok'] and 'look-only' in plan['refusal']
    with pytest.raises(ValueError, match='look-only'):
        lib.rename(rec['key'], 'x.safetensors')


def test_move_into_another_root_and_new_folder(libs, tree):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    hash_and_wait(lib)
    sha = lib.file(face_key(tree))['sha256']
    plan = lib.plan_action('move', key=face_key(tree), root_id='win-b', folder='loras/people')
    assert plan['ok'] and not plan['cross'] and plan['target'] == str(tree['b'] / 'loras' / 'people' / 'face.safetensors')
    assert any('ComfyUI workflows' in w for w in plan['warnings']) is False  # the source root is not a ComfyUI one
    lib.move(face_key(tree), 'win-b', 'loras/people')
    assert wait_action(lib)['last']['ok']
    dest = tree['b'] / 'loras' / 'people'
    assert sorted(os.listdir(dest)) == ['face.json', 'face.preview.png', 'face.safetensors']
    rec = lib.file('win:' + str(dest / 'face.safetensors'))
    assert rec['root_id'] == 'win-b' and rec['rel'] == 'loras/people/face.safetensors' and rec['sha256'] == sha


@pytest.mark.parametrize('folder', ['../escape', '..', 'C:\\x', '/abs', 'a/CON'])
def test_move_folder_checks(libs, tree, folder):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    plan = lib.plan_action('move', key=face_key(tree), root_id='win-b', folder=folder)
    assert not plan['ok'] and plan['refusal']
    assert not (tree['tmp'] / 'escape').exists()


def test_move_into_hf_cache_or_unknown_root_is_refused(libs, tree, tmp_path):
    hub = tmp_path / 'hub'
    hub.mkdir()
    lib = libs(roots_for(tree) + [Root('win-hf', 'HF', 'win', str(hub), 'hf_cache')])
    scan_and_wait(lib)
    assert 'Hugging Face' in lib.plan_action('move', key=face_key(tree), root_id='win-hf')['refusal']
    assert lib.plan_action('move', key=face_key(tree), root_id='nope')['refusal']


def test_delete_holds_then_restore_then_empty(libs, tree, tmp_path):
    lib = libs(roots_for(tree), holding_days=30)
    scan_and_wait(lib)
    hash_and_wait(lib)
    plan = lib.plan_action('delete', key=face_key(tree))
    assert plan['ok'] and plan['target'] == str(tree['hold']) and len(plan['files']) == 3
    assert any('frees no space' in w for w in plan['warnings'])
    lib.delete(face_key(tree))
    assert wait_action(lib)['last']['ok']
    assert not tree['face'].exists() and lib.file(face_key(tree)) is None
    held = lib.held()
    assert len(held) == 1
    h = held[0]
    assert h['side'] == 'win' and h['reason'] == 'delete' and h['problem'] == '' and h['size'] > 0
    assert abs(h['expires_at'] - h['held_at'] - 30 * 86400) < 1 and all(f['present'] for f in h['files'])
    assert h['entry'] == 'win|%s|%s' % (tree['hold'], h['id'])
    # restore puts it back (the next scan lists it again)
    assert lib.plan_action('restore', entry=h['entry'])['ok']
    lib.restore(h['entry'])
    assert wait_action(lib)['last']['ok']
    assert tree['face'].exists() and (tree['a'] / 'loras' / 'face.json').exists()
    assert lib.held() == []
    # hold again and empty for good
    scan_and_wait(lib)
    lib.delete(face_key(tree))
    wait_action(lib)
    h = lib.held()[0]
    plan = lib.plan_action('empty', entry=h['entry'])
    assert plan['ok'] and len(plan['files']) == 3
    lib.empty([h['entry']])
    assert wait_action(lib)['last']['ok']
    assert lib.held() == [] and os.listdir(tree['hold']) == []
    assert any(x.get('event') == 'empty' and x['ok'] for x in log_lines(tmp_path))


def test_entries_must_come_from_the_latest_listing(libs, tree):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    lib.delete(face_key(tree))
    wait_action(lib)
    forged = 'win|%s|20260101T000000Z-deadbeef' % tree['hold']
    with pytest.raises(ValueError, match='latest list'):
        lib.empty([forged])
    with pytest.raises(ValueError, match='latest list'):
        lib.restore('win|C:\\|' + lib.held()[0]['id'] + 'x')


def test_restore_collision_then_new_name(libs, tree):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    lib.delete(face_key(tree))
    wait_action(lib)
    tree['face'].write_bytes(b'a new file took the name')
    h = lib.held()[0]
    plan = lib.plan_action('restore', entry=h['entry'])
    assert not plan['ok'] and 'face.safetensors' in plan['refusal']
    with pytest.raises(ValueError):
        lib.restore(h['entry'])
    lib.restore(h['entry'], 'face-old.safetensors')
    assert wait_action(lib)['last']['ok']
    names = sorted(os.listdir(tree['a'] / 'loras'))
    assert 'face-old.safetensors' in names and 'face-old.json' in names and 'face-old.preview.png' in names
    assert tree['face'].read_bytes() == b'a new file took the name'


def test_holding_inside_a_root_is_refused(libs, tree, monkeypatch):
    monkeypatch.setenv('RULZ_ML_HOLDING_WIN', str(tree['b'] / '.rulz-model-trash'))
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    plan = lib.plan_action('delete', key=face_key(tree))
    assert not plan['ok'] and 'inside a scanned folder' in plan['refusal']


# ---- moves to another filesystem: verified copies

@pytest.fixture
def other_drive(monkeypatch):
    """Pretend win-b is on another drive: moves become verified copies."""
    monkeypatch.setattr(fsops, 'same_fs', lambda a, b: False)


def test_cross_drive_move_copies_verifies_and_holds_the_original(libs, tree, other_drive, tmp_path):
    data = tree['face'].read_bytes()
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    hash_and_wait(lib)
    plan = lib.plan_action('move', key=face_key(tree), root_id='win-b', folder='x')
    assert plan['ok'] and plan['cross'] and plan['needs_hash'] is False
    assert any('holding folder after the copy' in w for w in plan['warnings'])
    lib.move(face_key(tree), 'win-b', 'x')
    st = wait_action(lib)
    assert st['last']['ok'], st
    dest = tree['b'] / 'x' / 'face.safetensors'
    assert dest.read_bytes() == data and not tree['face'].exists()
    assert sorted(os.listdir(tree['b'] / 'x')) == ['face.json', 'face.preview.png', 'face.safetensors']
    rec = lib.file('win:' + str(dest))
    assert rec['hash_state'] == 'done' and rec['sha256'] == hashlib.sha256(data).hexdigest()
    assert rec['root_id'] == 'win-b' and lib.file(face_key(tree)) is None
    h = lib.held()
    assert len(h) == 1 and h[0]['reason'] == 'move-source' and len(h[0]['files']) == 3
    start = [x for x in log_lines(tmp_path) if x['event'] == 'start'][0]
    assert start['partials'] and all('.rulz-partial-' in p for p in start['partials'])


def test_cross_drive_move_hashes_first_when_there_is_no_good_hash(libs, tree, other_drive):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    plan = lib.plan_action('move', key=face_key(tree), root_id='win-b')
    assert plan['ok'] and plan['needs_hash'] is True
    lib.move(face_key(tree), 'win-b', '')
    assert wait_action(lib)['last']['ok']
    rec = lib.file('win:' + str(tree['b'] / 'face.safetensors'))
    assert rec['sha256'] == hashlib.sha256((tree['b'] / 'face.safetensors').read_bytes()).hexdigest()


def test_cross_drive_mismatch_keeps_the_original(libs, tree, other_drive, monkeypatch):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    hash_and_wait(lib)
    real = fsops._readinto

    def corrupt(f, buf, phase):
        n = real(f, buf, phase)
        if n and phase == 'copy' and len(buf) > 1000 and n > 100:
            buf[100] ^= 0xFF
        return n

    monkeypatch.setattr(fsops, '_readinto', corrupt)
    before = sorted(os.listdir(tree['a'] / 'loras'))
    lib.move(face_key(tree), 'win-b', 'x')
    st = wait_action(lib)
    assert st['last']['ok'] is False and st['error_code'] == 'mismatch' and 'original is kept' in st['error']
    assert sorted(os.listdir(tree['a'] / 'loras')) == before
    assert not (tree['b'] / 'x').exists() and lib.held() == []
    assert lib.file(face_key(tree)) is not None


def test_a_wrong_stored_hash_is_a_mismatch_not_a_loss(libs, tree, other_drive):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    hash_and_wait(lib)
    row = lib._index.get(face_key(tree))
    lib._index.set_hash('win', row['real_path'], '0' * 64, row['size'], row['mtime'])  # a hash from bad RAM
    lib.move(face_key(tree), 'win-b', '')
    st = wait_action(lib)
    assert st['error_code'] == 'mismatch' and tree['face'].exists() and os.listdir(tree['b']) == []


def test_cancel_during_a_copy(libs, tree, other_drive, monkeypatch):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    hash_and_wait(lib)
    gate = threading.Event()
    real = fsops._readinto

    def slow(f, buf, phase):
        if phase == 'copy':
            gate.set()
            time.sleep(0.3)
        return real(f, buf, phase)

    monkeypatch.setattr(fsops, '_readinto', slow)
    lib.move(face_key(tree), 'win-b', 'x')
    gate.wait(10)
    lib.cancel_action()
    st = wait_action(lib)
    assert st['error_code'] == 'cancelled' and tree['face'].exists()
    assert not (tree['b'] / 'x').exists() or not any('rulz-partial' in n for n in os.listdir(tree['b'] / 'x'))


def test_a_link_row_cannot_be_moved_across_drives(libs, tree, other_drive):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    lib._index.move_row(face_key(tree), {'key': face_key(tree), 'is_link': True})
    plan = lib.plan_action('move', key=face_key(tree), root_id='win-b')
    assert not plan['ok'] and 'link' in plan['refusal']


# ---- the Library keeps actions, scans and hashing apart

def test_scans_and_actions_exclude_each_other(libs, tree, monkeypatch):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    gate, entered = threading.Event(), threading.Event()
    real = fileops.run_win

    def slow(req, progress=None, cancel=None, notify=None):
        if req.get('op') == 'rename' and not req.get('dry_run'):
            entered.set()
            gate.wait(10)
        return real(req, progress, cancel, notify)

    monkeypatch.setattr(fileops, 'run_win', slow)
    lib.rename(face_key(tree), 'smile.safetensors')
    entered.wait(10)
    with pytest.raises(ValueError, match='file action'):
        lib.rescan()
    with pytest.raises(ValueError, match='Another file action'):
        lib.delete('win:' + str(tree['a'] / 'loras' / 'other.safetensors'))
    gate.set()
    assert wait_action(lib)['last']['ok']
    # and an action is refused while a scan runs
    scan_gate = threading.Event()
    monkeypatch.setattr(service.scan, 'scan_root',
                        lambda *a, **k: (scan_gate.wait(10), True)[1])
    lib.rescan()
    wait_until(lambda: lib.scan_status()['running'])
    with pytest.raises(ValueError, match='scan is running'):
        lib.delete('win:' + str(tree['a'] / 'loras' / 'other.safetensors'))
    scan_gate.set()


def test_the_hash_worker_lets_go_of_the_file_first(libs, tree, monkeypatch):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    hashing_face = threading.Event()
    left = []
    real = hashing.HashQueue._hash_windows

    def held_open(self, path):
        if path == str(tree['face']):
            with open(path, 'rb'):  # an open handle, like a long hash
                hashing_face.set()
                while not self._cancel.is_set():
                    time.sleep(0.01)
            left.append(time.monotonic())
            return None
        return real(self, path)

    monkeypatch.setattr(hashing.HashQueue, '_hash_windows', held_open)
    lib.start_hashing([face_key(tree)])
    hashing_face.wait(10)
    lib.rename(face_key(tree), 'smile.safetensors')
    st = wait_action(lib)
    assert st['last']['ok'], st
    assert left, 'the hash job was cancelled and waited for before the rename'
    assert (tree['a'] / 'loras' / 'smile.safetensors').exists()


def test_release_drops_queued_keys_and_blocks_requeue(tmp_path):
    index = Index(tmp_path / 'i.sqlite')
    q = hashing.HashQueue(index, lambda: '')
    q._pending = {'win:a': 1}
    q._pending_real = {('win', 'a'): 'win:a'}
    q._rows_real = {'win:a': ('win', 'a')}
    assert q.release('win', 'a', 1.0)
    assert q._pending == {} and ('win', 'a') in q._blocked
    q.unblock('win', 'a')
    assert q._blocked == {}
    index.close()


def test_actions_allowed_rules(libs, tree):
    lib = libs(roots_for(tree) + [Root('wsl-x', 'WSL', 'wsl', '/home/u/m', 'custom')])
    scan_and_wait(lib)
    assert all(r['actions_allowed'] for r in lib.files())
    lib._index.move_row(face_key(tree), {'key': face_key(tree), 'is_link': True, 'size': 0})
    lib._index._conn().execute("UPDATE files SET error='missing' WHERE key=?", (face_key(tree),))
    lib._index.commit()
    assert lib.file(face_key(tree))['actions_allowed'] is False


# ---- auto-empty and the action log at start

def _held_entry(tree, name, age_days, state='held'):
    p = tree['a'] / 'loras' / name
    p.write_bytes(b'old ' + name.encode())
    st = os.stat(p)
    r = fsops.run_op({'op': 'hold', 'side': 'win', 'path': str(p), 'holding': str(tree['hold']), 'root_id': 'win-a',
                      'reason': 'delete', 'roots': [str(tree['a'])], 'expect_size': st.st_size,
                      'expect_mtime': st.st_mtime})
    jp = tree['hold'] / (r['id'] + '.json')
    j = json.loads(jp.read_text())
    j['held_at'] = time.time() - age_days * 86400
    j['state'] = state
    jp.write_text(json.dumps(j))
    return r['id']


def test_auto_empty_removes_only_old_held_entries(tree, tmp_path, monkeypatch):
    old = _held_entry(tree, 'old.safetensors', 31)
    young = _held_entry(tree, 'young.safetensors', 2)
    stuck = _held_entry(tree, 'stuck.safetensors', 40, state='moving')
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(Settings(roots=roots_for(tree), hash_auto=False, holding_days=30), data_dir=tmp_path / 'data')
    try:
        wait_until(lambda: any(x.get('event') == 'auto-empty' for x in log_lines(tmp_path)))
        wait_action(lib)
        left = sorted(n for n in os.listdir(tree['hold']) if not n.endswith('.json'))
        assert left == sorted([young, stuck])
        assert [x['id'] for x in log_lines(tmp_path) if x.get('event') == 'auto-empty'] == [old]
        held = {h['id']: h for h in lib.held()}
        assert 'did not finish' in held[stuck]['problem'] and held[young]['problem'] == ''
    finally:
        lib.close()


def test_a_scan_may_run_beside_the_auto_empty_but_actions_may_not(libs, tree):
    """main.py rescans right at start; the auto-empty only touches holding folders, which scans skip."""
    lib = libs(roots_for(tree))
    assert lib._take_slot('auto-empty', 'old held entries', allow_scan=True)
    scan_and_wait(lib)  # no ValueError
    assert lib.files()
    with pytest.raises(ValueError, match='Another file action'):
        lib.delete(face_key(tree))
    with lib._lock:
        lib._act['running'] = False


def test_auto_empty_off_with_zero_days(tree, tmp_path, monkeypatch):
    old = _held_entry(tree, 'old.safetensors', 400)
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(Settings(roots=roots_for(tree), hash_auto=False, holding_days=0), data_dir=tmp_path / 'data')
    try:
        time.sleep(0.5)
        assert (tree['hold'] / old).exists() and lib.held()[0]['expires_at'] is None
    finally:
        lib.close()


def test_unfinished_actions_are_logged_at_start(tmp_path, caplog):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'actions.log').write_text(json.dumps({'event': 'start', 'action': 'a1', 'op': 'move', 'paths': ['x'],
                                                  'partials': ['D:\\m\\x.rulz-partial-0123456789ab']}) + '\n')
    with caplog.at_level('WARNING'):
        lib = Library(Settings(roots=[], hash_auto=False), data_dir=data)
        lib.close()
    assert any('did not finish' in r.message and 'rulz-partial' in r.message for r in caplog.records)


# ---- WSL files through a fake agent

class FakeAgent:
    """Answers scan with one WSL file and records every fileop request."""

    def __init__(self, monkeypatch, path='/home/u/models/loras/w.safetensors', data=b'wsl-bytes' * 10):
        self.path, self.data = path, data
        self.reqs = []
        self.fail_copy = None
        self.notices = []  # partial/dir lines a failing copy prints before its error
        self.graces = []
        monkeypatch.setattr(wsl, 'run_agent', self.run_agent)
        monkeypatch.setattr(service, 'CLEANUP_DELAY', 0.0)

    def run_agent(self, distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None, cancel_grace=0):
        if args[0] == 'scan':
            on_line({'type': 'file', 'root': '/home/u/models', 'path': self.path, 'size': len(self.data),
                     'mtime': 1733000000.5, 'is_link': False, 'real_path': self.path, 'format': 'safetensors',
                     'error': '', 'header': {'metadata': {}, 'tensor_count': 1, 'tensor_hints': {}, 'sig': 's'}})
            on_line({'type': 'done', 'count': 1})
            return 0
        if args[0] == 'hash':
            on_line({'type': 'hash', 'sha256': hashlib.sha256(self.data).hexdigest(), 'size': len(self.data),
                     'mtime': 1733000000.5})
            return 0
        assert args[0] == 'fileop' and len(args) == 2
        req = json.loads(args[1])
        self.reqs.append(req)
        self.graces.append((req['op'], cancel_grace, req.get('cancel_on_eof')))
        if req['op'] == 'copy' and not req.get('dry_run') and self.fail_copy:
            for kind, path, *ident in self.notices:
                line = {'type': kind, 'path': path}
                if ident:
                    line.update(dev=ident[0], ino=ident[1])
                    if len(ident) > 2:  # the inode generation, where the file system keeps one
                        line['gen'] = ident[2]
                on_line(line)
            on_line({'type': 'error', 'message': self.fail_copy, 'code': 'mismatch'})
            return 0
        on_line({'type': 'result', **self.answer(req)})
        return 0

    @staticmethod
    def win_of(mnt):
        return mnt[5].upper() + ':' + mnt[6:].replace('/', '\\')

    def answer(self, req):
        op, dry = req['op'], req.get('dry_run')
        if op == 'rename':
            new = '/home/u/models/loras/' + req['new_name']
            return {'files': [{'path': req['path'], 'target': new, 'size': 90, 'model': True}], 'target': new,
                    'path': new, 'size': 90, 'mtime': 1733000000.5}
        if op == 'hold':
            out = {'holding': req['holding'] or '/home/u/.rulz-model-trash', 'shared': '',
                   'files': [{'orig_path': req['path'], 'name': 'w.safetensors', 'size': 90, 'model': True}]}
            if not dry:
                out.update(id='20261203T000000Z-0badc0de')
            return out
        if op == 'copy':
            final = req['dest_dir'] + '/' + req['src'].rsplit('/', 1)[1]
            out = {'files': [{'path': req['src'], 'target': final, 'size': len(self.data), 'model': True}],
                   'target': final, 'shared': '', 'partials': [final + '.rulz-partial-' + req['op_id']]}
            if not dry:
                win = Path(self.win_of(final)) if final.startswith('/mnt/') else None
                if win is not None:  # the "Windows end" of a WSL -> Windows copy
                    win.parent.mkdir(parents=True, exist_ok=True)
                    win.write_bytes(self.data)
                if req['src'].startswith('/mnt/'):  # a Windows source read through /mnt: its real files and stats
                    src = self.win_of(req['src'])
                    names = [src] + [p for p, _ in fsops.side_files(src)[0]]
                    sources = [{'name': os.path.basename(p), 'size': os.stat(p).st_size,
                                'mtime_ns': os.stat(p).st_mtime_ns, 'ino': 1, 'dev': 2} for p in names]
                else:
                    sources = [{'name': 'w.safetensors', 'size': len(self.data), 'mtime_ns': 1733000000500000000,
                                'ino': 7, 'dev': 8}]
                out.update(path=final, size=req['expect_size'], mtime=1733000001.0, copied=[], sources=sources)
            return out
        if op == 'held-list':
            return {'entries': []}
        if op in ('cleanup-partial', 'cleanup-dirs'):
            return {'removed': True, 'left': []}
        raise AssertionError(op)


WROOT = Root('wsl-m', 'WSL models', 'wsl', '/home/u/models', 'comfyui')


def test_wsl_rename_goes_through_the_agent(libs, monkeypatch):
    fake = FakeAgent(monkeypatch)
    lib = libs([WROOT], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    key = 'wsl:' + fake.path
    assert lib.file(key)['actions_allowed'] is True
    plan = lib.plan_action('rename', key=key, new_name='v.safetensors')
    assert plan['ok'] and any('ComfyUI workflows' in w for w in plan['warnings'])
    lib.rename(key, 'v.safetensors')
    assert wait_action(lib)['last']['ok']
    real = [r for r in fake.reqs if not r.get('dry_run')][0]
    assert real['op'] == 'rename' and real['roots'] == ['/home/u/models'] and real['expect_size'] == 90
    assert real['expect_mtime'] == 1733000000.5 and real['side'] == 'wsl'
    assert lib.file('wsl:/home/u/models/loras/v.safetensors')['rel'] == 'loras/v.safetensors'


def test_wsl_delete_passes_the_holding_override(libs, monkeypatch):
    fake = FakeAgent(monkeypatch)
    lib = libs([WROOT], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    lib.delete('wsl:' + fake.path)
    assert wait_action(lib)['last']['ok']
    hold = [r for r in fake.reqs if r['op'] == 'hold' and not r.get('dry_run')][0]
    assert hold['holding'] == os.environ['RULZ_ML_HOLDING_WSL'] and hold['reason'] == 'delete'
    assert lib.file('wsl:' + fake.path) is None


@NEEDS_WIN_HOST
def test_wsl_to_windows_move_copies_through_the_agent_and_holds_in_wsl(libs, monkeypatch, tree):
    fake = FakeAgent(monkeypatch)
    lib = libs([WROOT] + roots_for(tree), wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    key = 'wsl:' + fake.path
    plan = lib.plan_action('move', key=key, root_id='win-b', folder='in')
    assert plan['ok'] and plan['cross'] and plan['needs_hash']
    lib.move(key, 'win-b', 'in')
    st = wait_action(lib)
    assert st['last']['ok'], st
    copy = [r for r in fake.reqs if r['op'] == 'copy' and not r.get('dry_run')][0]
    assert copy['src'] == fake.path and copy['dest_dir'] == wsl.to_wsl_path(str(tree['b'] / 'in'))
    assert copy['sha256'] == hashlib.sha256(fake.data).hexdigest() and copy['roots'] == ['/home/u/models']
    assert wsl.to_wsl_path(str(tree['b'])) in copy['dest_roots']
    holds = [r for r in fake.reqs if r['op'] == 'hold' and not r.get('dry_run')]
    assert len(holds) == 1 and holds[0]['reason'] == 'move-source' and holds[0]['sha256'] == copy['sha256']
    dest = tree['b'] / 'in' / 'w.safetensors'
    rec = lib.file('win:' + str(dest))
    assert rec['hash_state'] == 'done' and rec['mtime'] == os.stat(dest).st_mtime  # read on the Windows side
    assert lib.file(key) is None


@NEEDS_WIN_HOST
def test_windows_to_wsl_move_holds_the_windows_original(libs, monkeypatch, tree):
    fake = FakeAgent(monkeypatch)
    lib = libs([WROOT] + roots_for(tree), wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    hash_and_wait(lib, [face_key(tree)])
    lib.move(face_key(tree), 'wsl-m', 'loras')
    st = wait_action(lib)
    assert st['last']['ok'], st
    copy = [r for r in fake.reqs if r['op'] == 'copy' and not r.get('dry_run')][0]
    assert copy['src'] == wsl.to_wsl_path(str(tree['face'])) and copy['dest_dir'] == '/home/u/models/loras'
    assert not tree['face'].exists()  # held on the Windows side, in this process
    assert len(lib.held()) == 1 and lib.held()[0]['reason'] == 'move-source'
    rec = lib.file('wsl:/home/u/models/loras/face.safetensors')
    assert rec['side'] == 'wsl' and rec['mtime'] == 1733000001.0 and rec['hash_state'] == 'done'


@NEEDS_WIN_HOST
def test_a_failed_wsl_copy_cleans_up_only_what_it_made(libs, monkeypatch, tree):
    """A killed helper may leave partials and folders behind: the Library removes exactly the ones the helper said
    it created and did not remove, never every planned partial (one may have been someone else's file)."""
    fake = FakeAgent(monkeypatch)
    fake.fail_copy = 'the copy does not match'
    dest = wsl.to_wsl_path(str(tree['b'] / 'new'))
    mine = dest + '/w.safetensors.rulz-partial-0123456789ab'
    unsure = dest + '/w.txt.rulz-partial-0123456789ab'
    fake.notices = [('dir-created', dest), ('partial-created', mine, 11, 22, 33), ('partial-created', unsure),
                    ('partial-created', dest + '/w.json.rulz-partial-0123456789ab'),
                    ('partial-removed', dest + '/w.json.rulz-partial-0123456789ab')]
    lib = libs([WROOT] + roots_for(tree), wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    lib.move('wsl:' + fake.path, 'win-b', 'new')
    st = wait_action(lib)
    assert st['error_code'] == 'mismatch' and lib.file('wsl:' + fake.path) is not None
    cleanups = [r for r in fake.reqs if r['op'] == 'cleanup-partial']
    assert [(r['path'], r['dev'], r['ino'], r.get('gen')) for r in cleanups] == [(mine, 11, 22, 33)]  # its identity
    assert 'not sure it is the copy' in st['error'] and unsure in st['error']  # no identity: left, reported
    assert [r['paths'] for r in fake.reqs if r['op'] == 'cleanup-dirs'] == [[dest]]
    assert not [r for r in fake.reqs if r['op'] == 'hold' and not r.get('dry_run')]
    assert ('copy', fileops.CANCEL_GRACE, True) in fake.graces  # a real copy can be cancelled cleanly


@NEEDS_WIN_HOST
def test_a_failed_wsl_copy_that_made_nothing_removes_nothing(libs, monkeypatch, tree):
    """An exclusive-create collision (a file already had the partial's name) reports no partial: nothing is removed."""
    fake = FakeAgent(monkeypatch)
    fake.fail_copy = 'A file named like this copy is already there'
    lib = libs([WROOT] + roots_for(tree), wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    lib.move('wsl:' + fake.path, 'win-b', '')
    wait_action(lib)
    assert not [r for r in fake.reqs if r['op'] in ('cleanup-partial', 'cleanup-dirs')]


def test_wsl_files_need_a_distro(libs):
    lib = libs([WROOT])
    lib._index.upsert_file({'key': 'wsl:/home/u/models/a.safetensors', 'side': 'wsl',
                            'path': '/home/u/models/a.safetensors', 'name': 'a.safetensors',
                            'folder': '/home/u/models', 'root_id': 'wsl-m', 'root_label': 'WSL', 'rel': 'a.safetensors',
                            'size': 1, 'mtime': 1.0, 'format': 'safetensors', 'kind': 'other'}, 1)
    lib._wait_startup()
    assert lib.file('wsl:/home/u/models/a.safetensors')['actions_allowed'] is False
    assert 'WSL' in lib.plan_action('delete', key='wsl:/home/u/models/a.safetensors')['refusal']


# ---- index, settings and the Origin check

def test_index_move_row_and_delete_key(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    ix.upsert_file({'key': 'win:a', 'side': 'win', 'path': 'a', 'name': 'a', 'folder': '', 'root_id': 'r',
                    'root_label': 'R', 'rel': 'a', 'size': 1, 'mtime': 1.0, 'format': 'gguf', 'kind': 'llm',
                    'meta': {'x': '1'}}, 1)
    ix.set_hash('win', 'a', 'f' * 64, 1, 1.0)
    ix.move_row('win:a', {'key': 'win:b', 'path': 'b', 'name': 'b', 'real_path': 'b'})
    assert ix.get('win:a') is None
    b = ix.get('win:b')
    assert b['sha256'] == 'f' * 64 and b['hash_state'] == 'done' and b['meta'] == {'x': '1'} and b['kind'] == 'llm'
    with pytest.raises(KeyError):
        ix.move_row('win:a', {'key': 'win:c'})
    with pytest.raises(ValueError):
        ix.move_row('win:b', {'key': 'win:c', 'meta': '{}'})
    assert ix.delete_key('win:b') == 1 and ix.count() == 0
    ix.close()


def test_holding_days_setting(tmp_path):
    assert Settings().holding_days == 30
    assert config.settings_from_dict({'holding_days': 0}).holding_days == 0
    # 0.2.1: a value the app does not accept means "never" (0), not the default of 30 days: a number of days that
    # could not be read must not turn the permanent removal on (was: == 30)
    assert config.settings_from_dict({'holding_days': -1}).holding_days == 0
    assert config.settings_from_dict({'holding_days': True}).holding_days == 0
    assert config.settings_from_dict({}).holding_days == 30  # an absent key is still the default
    config.save_settings(Settings(holding_days=7), tmp_path)
    assert config.load_settings(tmp_path).holding_days == 7


@pytest.mark.parametrize('origin,ok', [
    ('http://localhost:8785', True), ('http://127.0.0.1:8785', True), ('http://[::1]:8785', True),
    ('https://app.localhost', True), ('http://evil.example.com', False), ('null', False), ('', False),
    ('file://', False), ('http://localhost@evil.com', False), ('http://127.0.0.1.evil.com', False),
])
def test_origin_allowed(origin, ok):
    assert hostcheck.origin_allowed(origin) is ok


def _call(mw, kind, headers):
    sent = []

    async def receive():
        return {'type': 'websocket.connect'}

    async def send(msg):
        sent.append(msg)

    import asyncio
    asyncio.run(mw({'type': kind, 'headers': headers}, receive, send))
    return sent


@pytest.mark.parametrize('kind', ['http', 'websocket'])
def test_middleware_refuses_a_foreign_origin(kind):
    passed = []

    async def app(scope, receive, send):
        passed.append(scope)

    mw = hostcheck.LocalHostOnly(app)
    host = [(b'host', b'localhost:8785')]
    assert _call(mw, kind, host) == [] and len(passed) == 1  # no Origin: as before
    assert _call(mw, kind, host + [(b'origin', b'http://localhost:8785')]) == [] and len(passed) == 2
    sent = _call(mw, kind, host + [(b'origin', b'http://evil.example.com')])
    assert len(passed) == 2
    if kind == 'http':
        assert sent[0]['status'] == 403
    else:
        assert sent == [{'type': 'websocket.close', 'code': 1008}]
