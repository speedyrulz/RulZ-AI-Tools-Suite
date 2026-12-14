"""fsops on temp folders: names, side files, the no-overwrite rename, verified copies and the holding folder.

Everything runs under tmp_path; the holding folder is always a folder under tmp_path, never a drive root."""
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import pytest

from rulz_model_library import fsops, headers
from rulz_model_library.fsops import OpError


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def tree(tmp_path):
    """root/ with a model and side files, another root, and a holding folder outside both."""
    root = tmp_path / 'root'
    (root / 'loras').mkdir(parents=True)
    model = root / 'loras' / 'face.safetensors'
    model.write_bytes(b'model-bytes' * 1000)
    (root / 'loras' / 'face.preview.png').write_bytes(b'png')
    (root / 'loras' / 'face.json').write_bytes(b'{}')
    (root / 'loras' / 'face.civitai.info').write_bytes(b'info')
    (root / 'loras' / 'facex.json').write_bytes(b'not mine')
    (root / 'loras' / 'other.safetensors').write_bytes(b'other')
    other = tmp_path / 'other-root'
    other.mkdir()
    holding = tmp_path / 'holding'
    return {'root': root, 'model': model, 'other': other, 'holding': holding, 'tmp': tmp_path}


def req(op, **kw):
    kw.update(op=op, side='win')
    return kw


def expect(p):
    st = os.stat(p)
    return {'expect_size': st.st_size, 'expect_mtime': st.st_mtime}


def listing(folder):
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob('*'))


# ---- names

def test_model_exts_match_headers():
    assert set(fsops.MODEL_EXTS) == set(headers.FORMATS)


@pytest.mark.parametrize('name,ok', [
    ('new.safetensors', True), ('New Name (1).SAFETENSORS', True), ('ünïcode.safetensors', True),
    ('a/b.safetensors', False), ('a\\b.safetensors', False), ('a:b.safetensors', False), ('a*.safetensors', False),
    ('a?.safetensors', False), ('a<.safetensors', False), ('a|.safetensors', False), ('a".safetensors', False),
    ('a\x00.safetensors', False), ('a\x1f.safetensors', False), (' a.safetensors', False), ('a.safetensors ', False),
    ('a.safetensors.', False), ('.', False), ('..', False), ('', False), ('CON.safetensors', False),
    ('con.safetensors', False), ('LPT9.safetensors', False), ('COM1.x.safetensors', False), ('CONSOLE.safetensors', True),
    ('x' * 240 + '.safetensors', True), ('x' * 250 + '.safetensors', False), ('model.gguf', False),
    ('.safetensors', False), ('model', False),
])
def test_check_name_table(name, ok):
    if ok:
        assert fsops.check_name(name, '.safetensors') == name
    else:
        with pytest.raises(OpError) as e:
            fsops.check_name(name, '.safetensors')
        assert e.value.code == 'invalid'


@pytest.mark.parametrize('rel,ok', [
    ('', True), ('a/b', True), ('a\\b', True), ('sub/../x', False), ('..', False), ('/abs', False),
    ('\\abs', False), ('C:\\x', False), ('c:rel', False), ('a/CON', False), ('a/b:c', False), ('a/ b', False),
])
def test_check_folder_table(rel, ok):
    if ok:
        fsops.check_folder(rel)
    else:
        with pytest.raises(OpError):
            fsops.check_folder(rel)


def test_side_files_found_and_shared(tree):
    sides, shared = fsops.side_files(str(tree['model']))
    names = sorted(os.path.basename(p) for p, _ in sides)
    assert names == ['face.civitai.info', 'face.json', 'face.preview.png'] and shared == ''
    (tree['root'] / 'loras' / 'face.rulz-partial-0123456789ab').write_bytes(b'x')
    (tree['root'] / 'loras' / 'face.txt').mkdir()  # a folder is never a side file
    assert len(fsops.side_files(str(tree['model']))[0]) == 3
    (tree['root'] / 'loras' / 'face.gguf').write_bytes(b'g')
    sides, shared = fsops.side_files(str(tree['model']))
    assert sides == [] and shared == 'face.gguf'


# ---- rename_noreplace

def test_rename_noreplace_refuses_an_existing_target(tmp_path):
    a, b = tmp_path / 'a.bin', tmp_path / 'b.bin'
    a.write_bytes(b'a')
    b.write_bytes(b'b')
    with pytest.raises(FileExistsError):
        fsops.rename_noreplace(str(a), str(b))
    assert a.read_bytes() == b'a' and b.read_bytes() == b'b'
    fsops.rename_noreplace(str(a), str(tmp_path / 'c.bin'))
    assert not a.exists() and (tmp_path / 'c.bin').read_bytes() == b'a'


@pytest.mark.skipif(not sys.platform.startswith('win'), reason='case-insensitive filesystem')
def test_case_only_rename_on_windows(tmp_path):
    a = tmp_path / 'face.safetensors'
    a.write_bytes(b'a')
    fsops.rename_noreplace(str(a), str(tmp_path / 'Face.safetensors'))
    assert os.listdir(tmp_path) == ['Face.safetensors']


# ---- rename / move ops

def test_rename_moves_side_files(tree):
    r = fsops.run_op(req('rename', path=str(tree['model']), new_name='smile.safetensors', roots=[str(tree['root'])],
                         **expect(tree['model'])))
    loras = tree['root'] / 'loras'
    assert r['path'] == str(loras / 'smile.safetensors')
    assert sorted(os.listdir(loras)) == ['facex.json', 'other.safetensors', 'smile.civitai.info', 'smile.json',
                                         'smile.preview.png', 'smile.safetensors']


def test_rename_dry_run_changes_nothing(tree):
    before = listing(tree['root'])
    plan = fsops.run_op(req('rename', path=str(tree['model']), new_name='x.safetensors', roots=[str(tree['root'])],
                            dry_run=True, **expect(tree['model'])))
    assert len(plan['files']) == 4 and plan['files'][0]['model'] and listing(tree['root']) == before


def test_rename_refused_when_the_model_target_exists(tree):
    before = listing(tree['root'])
    with pytest.raises(OpError) as e:
        fsops.run_op(req('rename', path=str(tree['model']), new_name='other.safetensors',
                         roots=[str(tree['root'])], **expect(tree['model'])))
    assert e.value.code == 'exists' and listing(tree['root']) == before


def test_rename_refused_when_a_side_file_target_exists(tree):
    (tree['root'] / 'loras' / 'smile.json').write_bytes(b'taken')
    before = listing(tree['root'])
    with pytest.raises(OpError) as e:
        fsops.run_op(req('rename', path=str(tree['model']), new_name='smile.safetensors',
                         roots=[str(tree['root'])], **expect(tree['model'])))
    assert e.value.code == 'exists' and 'smile.json' in e.value.message and listing(tree['root']) == before
    assert (tree['root'] / 'loras' / 'smile.json').read_bytes() == b'taken'


def test_rename_refused_when_the_file_changed(tree):
    exp = expect(tree['model'])
    tree['model'].write_bytes(b'changed!')
    with pytest.raises(OpError) as e:
        fsops.run_op(req('rename', path=str(tree['model']), new_name='x.safetensors', roots=[str(tree['root'])],
                         **exp))
    assert e.value.code == 'changed' and tree['model'].exists()


def test_rename_refused_outside_the_roots(tree):
    with pytest.raises(OpError) as e:
        fsops.run_op(req('rename', path=str(tree['model']), new_name='x.safetensors', roots=[str(tree['other'])],
                         **expect(tree['model'])))
    assert e.value.code == 'outside' and tree['model'].exists()


def test_rename_rolls_back_when_a_later_file_fails(tree, monkeypatch):
    real = fsops.rename_noreplace
    calls = []

    def flaky(src, dst):
        calls.append(src)
        if len(calls) == 3:
            raise PermissionError(13, 'locked', src)
        return real(src, dst)

    monkeypatch.setattr(fsops, 'rename_noreplace', flaky)
    before = listing(tree['root'])
    with pytest.raises(OpError):
        fsops.run_op(req('rename', path=str(tree['model']), new_name='smile.safetensors',
                         roots=[str(tree['root'])], **expect(tree['model'])))
    assert listing(tree['root']) == before


def test_move_same_fs_with_side_files_and_new_folder(tree):
    dest = tree['root'] / 'sorted' / 'faces'
    r = fsops.run_op(req('move', path=str(tree['model']), dest_dir=str(dest), roots=[str(tree['root'])],
                         **expect(tree['model'])))
    assert r['path'] == str(dest / 'face.safetensors')
    assert sorted(os.listdir(dest)) == ['face.civitai.info', 'face.json', 'face.preview.png', 'face.safetensors']
    assert sorted(os.listdir(tree['root'] / 'loras')) == ['facex.json', 'other.safetensors']


def test_move_refuses_dotdot_and_same_folder_and_outside(tree):
    with pytest.raises(OpError):
        fsops.run_op(req('move', path=str(tree['model']), dest_dir=str(tree['model'].parent),
                         roots=[str(tree['root'])], **expect(tree['model'])))
    with pytest.raises(OpError) as e:
        fsops.run_op(req('move', path=str(tree['model']), dest_dir=str(tree['tmp'] / 'elsewhere'),
                         roots=[str(tree['root'])], **expect(tree['model'])))
    assert e.value.code == 'outside' and not (tree['tmp'] / 'elsewhere').exists()


def test_move_across_filesystems_is_refused_as_cross(tree, monkeypatch):
    monkeypatch.setattr(fsops, 'same_fs', lambda a, b: False)
    with pytest.raises(OpError) as e:
        fsops.run_op(req('move', path=str(tree['model']), dest_dir=str(tree['root'] / 'x'),
                         roots=[str(tree['root'])], **expect(tree['model'])))
    assert e.value.code == 'cross'


# ---- copy_verify

def copy_req(tree, **kw):
    data = tree['model'].read_bytes()
    base = dict(src=str(tree['model']), dest_dir=str(tree['other'] / 'loras'), op_id='0123456789ab',
                sha256=sha(data), roots=[str(tree['root']), str(tree['other'])], **expect(tree['model']))
    base.update(kw)
    return req('copy', **base)


def test_copy_verify_copies_model_and_side_files(tree):
    data = tree['model'].read_bytes()
    mtime = os.stat(tree['model']).st_mtime_ns
    seen = []
    r = fsops.run_op(copy_req(tree), progress=lambda n, phase: seen.append((n, phase)))
    dest = tree['other'] / 'loras'
    assert sorted(os.listdir(dest)) == ['face.civitai.info', 'face.json', 'face.preview.png', 'face.safetensors']
    assert (dest / 'face.safetensors').read_bytes() == data and os.stat(dest / 'face.safetensors').st_mtime_ns == mtime
    assert tree['model'].exists()  # the source stays (the Library holds it afterwards)
    model_bytes = sum(n for n, p in seen if p in ('copy', 'verify'))
    assert model_bytes >= 2 * len(data)
    assert any(c['model'] and c['sha256'] == sha(data) for c in r['copied'])


def test_copy_with_a_wrong_expected_hash_keeps_the_source_and_removes_the_partial(tree):
    before = listing(tree['root'])
    with pytest.raises(OpError) as e:
        fsops.run_op(copy_req(tree, sha256='0' * 64))
    assert e.value.code == 'mismatch' and 'original is kept' in e.value.message
    assert listing(tree['root']) == before
    assert os.listdir(tree['other']) == []  # partials and the folder made for the copy are gone


@pytest.mark.parametrize('bad_phase', ['copy', 'verify'])
def test_copy_with_a_corrupting_reader_is_a_mismatch(tree, monkeypatch, bad_phase):
    real = fsops._readinto

    def corrupt(f, buf, phase):
        n = real(f, buf, phase)
        if n and phase == bad_phase and len(buf) > 5000:
            buf[3] ^= 0xFF
        return n

    monkeypatch.setattr(fsops, '_readinto', corrupt)
    with pytest.raises(OpError) as e:
        fsops.copy_verify(str(tree['model']), str(tree['other']), 'face.safetensors',
                          str(tree['other'] / 'face.safetensors.rulz-partial-0123456789ab'),
                          sha(tree['model'].read_bytes()), **expect(tree['model']))
    assert e.value.code == 'mismatch'
    assert os.listdir(tree['other']) == [] and tree['model'].exists()


def test_copy_cancelled_mid_way(tree, monkeypatch):
    big = tree['root'] / 'big.safetensors'
    big.write_bytes(os.urandom(fsops.CHUNK * 3))
    cancel = threading.Event()
    real = fsops._readinto

    def slow(f, buf, phase):
        n = real(f, buf, phase)
        cancel.set()  # cancel after the first block
        return n

    monkeypatch.setattr(fsops, '_readinto', slow)
    with pytest.raises(OpError) as e:
        fsops.run_op(req('copy', src=str(big), dest_dir=str(tree['other']), op_id='0123456789ab',
                         sha256=sha(big.read_bytes()), roots=[str(tree['root']), str(tree['other'])], **expect(big)),
                     cancel=cancel)
    assert e.value.code == 'cancelled' and os.listdir(tree['other']) == [] and big.exists()


def test_copy_refused_when_the_source_changed(tree):
    r = copy_req(tree)
    tree['model'].write_bytes(b'different now')
    with pytest.raises(OpError) as e:
        fsops.run_op(r)
    assert e.value.code == 'changed'


def test_copy_refused_without_space_or_hash_or_with_a_clash(tree, monkeypatch):
    with pytest.raises(OpError) as e:
        fsops.run_op(copy_req(tree, sha256=None))
    assert e.value.code == 'invalid'
    (tree['other'] / 'loras').mkdir()
    (tree['other'] / 'loras' / 'face.json').write_bytes(b'taken')
    with pytest.raises(OpError) as e:
        fsops.run_op(copy_req(tree))
    assert e.value.code == 'exists' and os.listdir(tree['other'] / 'loras') == ['face.json']
    os.unlink(tree['other'] / 'loras' / 'face.json')
    monkeypatch.setattr(fsops, 'FREE_MARGIN', 1 << 62)
    with pytest.raises(OpError) as e:
        fsops.run_op(copy_req(tree))
    assert e.value.code == 'nospace'


def test_copy_verify_never_uses_an_existing_partial(tree):
    partial = tree['other'] / 'face.safetensors.rulz-partial-0123456789ab'
    partial.write_bytes(b'someone else')
    seen = []
    with pytest.raises(OpError) as e:
        fsops.copy_verify(str(tree['model']), str(tree['other']), 'face.safetensors', str(partial),
                          sha(tree['model'].read_bytes()), os.stat(tree['model']).st_size,
                          os.stat(tree['model']).st_mtime, notify=lambda k, p: seen.append(k))
    assert e.value.code == 'exists' and 'left alone' in e.value.message
    assert partial.read_bytes() == b'someone else' and seen == []  # not ours: left alone, never reported as made
    with pytest.raises(OpError) as e:  # the whole copy op refuses before it starts
        fsops.run_op(copy_req(tree, dest_dir=str(tree['other']), op_id='0123456789ab'))
    assert e.value.code == 'exists' and partial.read_bytes() == b'someone else'


def test_cleanup_partial_only_removes_partials(tree):
    p = tree['other'] / 'x.safetensors.rulz-partial-0123456789ab'
    p.write_bytes(b'x')
    st = os.stat(p)
    with pytest.raises(OpError) as e:  # without the identity it had when the copy made it: left alone
        fsops.run_op(req('cleanup-partial', path=str(p), roots=[str(tree['other'])]))
    assert e.value.code == 'changed' and p.exists()
    fd = os.open(str(p), os.O_RDONLY)
    try:
        gen = fsops._inode_generation(fd)  # None on Windows and where the file system keeps no generation
    finally:
        os.close(fd)
    if gen is not None:  # 0.2.2: device and inode alone do not prove it is ours there (ext4 reuses inode numbers)
        with pytest.raises(OpError) as e:
            fsops.run_op(req('cleanup-partial', path=str(p), roots=[str(tree['other'])], dev=st.st_dev,
                             ino=st.st_ino))
        assert e.value.code == 'changed' and p.exists()
    ident = dict(dev=st.st_dev, ino=st.st_ino, **({} if gen is None else {'gen': gen}))
    fsops.run_op(req('cleanup-partial', path=str(p), roots=[str(tree['other'])], **ident))
    assert not p.exists()
    m = tree['other'] / 'x.safetensors'
    m.write_bytes(b'x')
    with pytest.raises(OpError):
        fsops.run_op(req('cleanup-partial', path=str(m), roots=[str(tree['other'])]))
    assert m.exists()


# ---- holding folder

def hold_req(tree, **kw):
    path = kw.pop('path', str(tree['model']))
    base = dict(path=path, holding=str(tree['holding']), root_id='r1', reason='delete', sha256='ab' * 32,
                roots=[str(tree['root'])], **expect(path))
    base.update(kw)
    return req('hold', **base)


def test_default_holding_folder_is_on_the_files_drive(tree):
    """The default location is worked out without touching it; under the test suite even a dry run that would look
    at the real folder is refused by the guard (0.9.0 round 3: tests never reach real holding folders)."""
    if fsops.outside_test_root(fsops.default_holding(str(tree['model']))):  # C:\.rulz-model-trash
        with pytest.raises(OpError) as g:
            fsops.run_op(hold_req(tree, holding='', dry_run=True))
        assert g.value.code == 'unsafe'
    else:  # Linux: ~/.rulz-model-trash, and conftest's home is a temp folder
        assert fsops.run_op(hold_req(tree, holding='', dry_run=True))['holding'].endswith('.rulz-model-trash')
    if sys.platform.startswith('win'):
        drive = os.path.splitdrive(str(tree['model']))[0]
        assert fsops.default_holding(str(tree['model'])) == drive + '\\.rulz-model-trash'
        assert fsops._candidate_holdings([str(tree['root'])]) == [drive + '\\.rulz-model-trash']
    with pytest.raises(OpError) as e:
        fsops.default_holding('\\\\server\\share\\x.safetensors' if sys.platform.startswith('win') else '/proc/x')
    assert e.value.code == 'unsupported'


def test_hold_moves_files_and_writes_a_journal(tree):
    data = tree['model'].read_bytes()
    r = fsops.run_op(hold_req(tree))
    eid = r['id']
    assert fsops.ENTRY_ID.match(eid)
    entry = tree['holding'] / eid
    assert sorted(os.listdir(entry)) == ['face.civitai.info', 'face.json', 'face.preview.png', 'face.safetensors']
    assert (entry / 'face.safetensors').read_bytes() == data and not tree['model'].exists()
    j = json.loads((tree['holding'] / (eid + '.json')).read_text())
    assert j['state'] == 'held' and j['side'] == 'win' and j['reason'] == 'delete' and j['root_id'] == 'r1'
    assert [f['model'] for f in j['files']] == [True, False, False, False] and j['files'][0]['sha256'] == 'ab' * 32
    entries = fsops.run_op(req('held-list', holding=str(tree['holding'])))['entries']
    assert [e['id'] for e in entries] == [eid] and entries[0]['problem'] == ''
    assert all(f['present'] for f in entries[0]['files'])
    assert sorted(os.listdir(tree['root'] / 'loras')) == ['facex.json', 'other.safetensors']


def test_holding_inside_a_root_is_refused(tree):
    with pytest.raises(OpError):
        fsops.run_op(hold_req(tree, holding=str(tree['root'] / '.rulz-model-trash'), all_roots=[str(tree['root'])]))
    assert tree['model'].exists()


def test_holding_on_another_filesystem_is_refused(tree, monkeypatch):
    real = os.lstat
    dev = {}

    def fake_lstat(p, *a, **k):
        st = real(p, *a, **k)
        if os.path.abspath(p) == os.path.abspath(str(tree['holding'])):
            dev['hit'] = True
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev + 1) + tuple(st)[3:])
        return st

    monkeypatch.setattr(os, 'lstat', fake_lstat)
    with pytest.raises(OpError) as e:
        fsops.run_op(hold_req(tree))
    assert e.value.code == 'unsupported' and dev and tree['model'].exists()


def test_restore_puts_files_back_and_removes_the_entry(tree):
    eid = fsops.run_op(hold_req(tree))['id']
    fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])]))
    assert sorted(os.listdir(tree['root'] / 'loras')) == ['face.civitai.info', 'face.json', 'face.preview.png',
                                                          'face.safetensors', 'facex.json', 'other.safetensors']
    assert os.listdir(tree['holding']) == []


def test_restore_collision_is_refused_whole_then_works_with_a_new_name(tree):
    eid = fsops.run_op(hold_req(tree))['id']
    (tree['root'] / 'loras' / 'face.json').write_bytes(b'new one')
    with pytest.raises(OpError) as e:
        fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])]))
    assert e.value.code == 'exists'
    assert len(os.listdir(tree['holding'] / eid)) == 4 and not tree['model'].exists()
    fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, new_name='face-old.safetensors',
                     roots=[str(tree['root'])]))
    loras = sorted(os.listdir(tree['root'] / 'loras'))
    assert 'face-old.safetensors' in loras and 'face-old.json' in loras and 'face-old.preview.png' in loras
    assert (tree['root'] / 'loras' / 'face.json').read_bytes() == b'new one'


def test_restore_recreates_the_folder_only_inside_a_root(tree):
    eid = fsops.run_op(hold_req(tree))['id']
    for p in (tree['root'] / 'loras').iterdir():
        p.unlink()
    (tree['root'] / 'loras').rmdir()
    with pytest.raises(OpError) as e:
        fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['other'])]))
    assert e.value.code == 'outside'
    fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])]))
    assert tree['model'].exists()


def test_empty_removes_the_entry(tree):
    eid = fsops.run_op(hold_req(tree))['id']
    r = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert r['ok'] and r['freed'] > 0 and os.listdir(tree['holding']) == []


def test_empty_refuses_bad_ids_and_foreign_side(tree):
    eid = fsops.run_op(hold_req(tree))['id']
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=['../x', 'nope', eid + 'x']))['results']
    assert [r['ok'] for r in res] == [False, False, False]
    wsl_req = dict(req('empty', holding=str(tree['holding']), ids=[eid]), side='wsl')
    res = fsops.run_op(wsl_req)['results']
    assert res[0]['ok'] is False and 'other side' in res[0]['error']
    assert len(os.listdir(tree['holding'] / eid)) == 4
    assert fsops.run_op(dict(req('held-list', holding=str(tree['holding'])), side='wsl'))['entries'] == []


def test_empty_refuses_a_folder_in_the_entry(tree):
    eid = fsops.run_op(hold_req(tree))['id']
    entry = tree['holding'] / eid
    os.unlink(entry / 'face.json')
    (entry / 'face.json').mkdir()
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert res['ok'] is False and 'folder' in res['error']
    assert (entry / 'face.safetensors').exists()  # nothing removed: the whole entry is checked first


def test_empty_leaves_unknown_files_and_keeps_the_journal(tree):
    eid = fsops.run_op(hold_req(tree))['id']
    (tree['holding'] / eid / 'stranger.txt').write_bytes(b'x')
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert res['ok'] and res.get('warning')
    assert os.listdir(tree['holding'] / eid) == ['stranger.txt'] and (tree['holding'] / (eid + '.json')).exists()


def _can_symlink(tmp_path):
    probe = tmp_path / 'probe-link'
    try:
        os.symlink(str(tmp_path / 'nowhere'), str(probe))
    except (OSError, NotImplementedError):
        return False
    os.unlink(str(probe))
    return True


def test_empty_refuses_a_symlink_pointing_outside(tree):
    if not _can_symlink(tree['tmp']):
        pytest.skip('symlinks need developer mode or admin on Windows')
    eid = fsops.run_op(hold_req(tree))['id']
    outside = tree['tmp'] / 'precious.bin'
    outside.write_bytes(b'keep me')
    entry = tree['holding'] / eid
    os.unlink(entry / 'face.safetensors')
    os.symlink(str(outside), str(entry / 'face.safetensors'))
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid]))['results'][0]
    assert res['ok'] is False and outside.read_bytes() == b'keep me'
    # an entry folder that is a link to somewhere else is refused too
    eid2 = fsops.run_op(hold_req(tree, path=str(tree['root'] / 'loras' / 'other.safetensors')))['id']
    elsewhere = tree['tmp'] / 'elsewhere'
    elsewhere.mkdir()
    (elsewhere / 'other.safetensors').write_bytes(b'keep me too')
    os.unlink(tree['holding'] / eid2 / 'other.safetensors')
    os.rmdir(tree['holding'] / eid2)
    os.symlink(str(elsewhere), str(tree['holding'] / eid2), target_is_directory=True)
    res = fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid2]))['results'][0]
    assert res['ok'] is False and (elsewhere / 'other.safetensors').read_bytes() == b'keep me too'


def test_a_journal_stuck_in_moving_is_listed_with_a_problem(tree):
    eid = fsops.run_op(hold_req(tree))['id']
    jp = tree['holding'] / (eid + '.json')
    j = json.loads(jp.read_text())
    j['state'] = 'moving'
    jp.write_text(json.dumps(j))
    os.unlink(tree['holding'] / eid / 'face.json')
    e = fsops.run_op(req('held-list', holding=str(tree['holding'])))['entries'][0]
    assert e['state'] == 'moving' and 'did not finish' in e['problem']
    assert [f['present'] for f in e['files'] if f['name'] == 'face.json'] == [False]


def test_hold_puts_everything_back_when_a_move_fails(tree, monkeypatch):
    real = fsops.rename_noreplace
    n = {'calls': 0}

    def flaky(src, dst):
        n['calls'] += 1
        if n['calls'] == 3 and '.rulz-model-trash' not in src and str(tree['holding']) in dst:
            raise PermissionError(13, 'locked', src)
        return real(src, dst)

    monkeypatch.setattr(fsops, 'rename_noreplace', flaky)
    before = listing(tree['root'])
    with pytest.raises(OpError):
        fsops.run_op(hold_req(tree))
    assert listing(tree['root']) == before
    assert [p for p in os.listdir(tree['holding']) if not p.startswith('.')] == []
