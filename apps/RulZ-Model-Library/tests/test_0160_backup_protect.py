"""0.16.0: the app keeps out of backup folders. No way to reach one (another case, a renamed copy, a root inside it, a
junction, a link) makes a library row, so nothing that works on rows can touch a backup; rows an older version made are
refused until the next scan drops them; and a backup folder is never a source, the inbox, a workflow folder or the
target of a move."""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys

import pytest

from rulz_model_library import backups, headers, inbox, scan
from rulz_model_library.config import Root, WorkflowFolder
from rulz_model_library.service import Library
from test_0160_backup import LORA, World, sha_of, snapshot
from test_fileops_service import (hash_and_wait, libs, no_real_detection, scan_and_wait, wait_action,  # noqa: F401
                                  wait_until)
from test_headers_wsl_audit import _symlink, run_helper

IS_WIN = sys.platform.startswith('win')


@pytest.fixture
def world(tmp_path, make_st, libs, monkeypatch):  # noqa: F811
    """A library with one backup on the "drive", whose files must stay as they are to the end of every test."""
    monkeypatch.setattr(backups, 'same_drive', lambda *a: False)
    w = World(tmp_path, make_st, libs, monkeypatch)
    w.ready()
    assert w.backup(w.face, w.third)['ok']
    w.on_drive = snapshot(w.folder)
    yield w
    assert snapshot(w.folder) == w.on_drive
    assert snapshot(w.src) == w.keep


def walked(root, kind='custom') -> list:
    errors = []
    out = [i['path'] for i in headers.iter_model_files(str(root), kind, on_error=lambda p, m: errors.append(m))]
    assert errors == []
    return out


def by_helper(root, paths=()) -> list:
    """What the WSL helper lists: its walk, and its second pass over the given paths."""
    _rc, lines, _err = run_helper('scan-list', 'custom=' + str(root))
    data = ''.join(json.dumps({'root': str(root), 'path': str(p)}) + '\n' for p in paths).encode()
    _rc, more, _err = run_helper('scan-headers', stdin=data)
    return [x['path'] for x in lines + more if x['type'] == 'file']


# ---------------------------------------------------------------- the text and the marker

@pytest.mark.parametrize('path,yes', [
    ('E:\\RulZ-Model-Backup', True), ('E:\\rulz-model-BACKUP\\0123456789abcdef\\x.safetensors', True),
    ('/mnt/e/RulZ-Model-Backup/x', True), ('E:/RulZ-Model-Backup./x', True), ('E:\\RulZ-Model-Backup \\x', True),
    ('E:\\RulZ-Model-Backup-old\\x', False), ('E:\\my RulZ-Model-Backup\\x', False), ('', False), (None, False),
    ('E:\\models\\RulZ-Model-Backup.safetensors', False),
])
def test_in_backup(path, yes):
    assert headers.in_backup(path) is yes


# ---------------------------------------------------------------- every way in

def test_a_scan_of_the_drive_finds_only_what_is_outside(world, make_st):
    own = make_st(world.usb / 'models' / 'own.safetensors', LORA)
    inside = [world.home(world.face) / 'face.safetensors']
    assert walked(world.usb) == [str(own)] and by_helper(world.usb, inside) == [str(own)]


def test_another_case(world):
    there = world.usb / 'x' / 'rulz-MODEL-backup'
    there.parent.mkdir()
    shutil.copytree(world.folder, there)
    os.remove(there / headers.BACKUP_MARKER)
    inside = [next(there.rglob('face.safetensors'))]
    assert walked(world.usb) == [] and by_helper(world.usb, inside) == []
    assert walked(there) == walked(there.parent) == walked(inside[0].parent) == []


def test_a_renamed_copy_and_a_root_inside_one(world):
    there = world.tmp / 'old drive' / 'Backup of my models'
    shutil.copytree(world.folder, there)
    content = there / world.home(world.face).name
    for root in (there.parent, there, content):
        assert walked(root) == [] and by_helper(root) == [], root


def test_a_root_inside_the_backup(world):
    for root in (world.folder, world.home(world.face)):
        assert walked(root) == [] and by_helper(root, [world.home(world.face) / 'face.safetensors']) == []


def test_a_junction_into_a_backup(world, monkeypatch):
    """A junction is a plain folder to os.walk (up to Python 3.11): only its real path tells."""
    real = os.path.realpath
    inside = {}

    def realpath(p, *a, **k):
        q = real(p, *a, **k)
        for j, to in inside.items():
            if q == j or q.startswith(j + os.sep):
                return to + q[len(j):]
        return q

    renamed = world.tmp / 'renamed copy'
    shutil.copytree(world.folder, renamed)
    fake = world.src / 'loras' / 'linked'
    fake.mkdir()
    shutil.copyfile(world.face, fake / 'seen.safetensors')
    monkeypatch.setattr(os.path, 'realpath', realpath)
    assert len(walked(world.src)) == 4
    for to in (world.home(world.face), renamed / world.home(world.face).name, world.folder):
        inside[real(str(fake))] = real(str(to))
        assert len(walked(world.src)) == 3 and walked(fake) == []
    inside.clear()
    shutil.rmtree(fake)
    world.keep = snapshot(world.src)


def test_a_link_into_a_backup(world):
    renamed = world.tmp / 'renamed copy'
    shutil.copytree(world.folder, renamed)
    links = world.tmp / 'links'
    links.mkdir()
    _symlink(world.home(world.face) / 'face.safetensors', links / 'a.safetensors')
    _symlink(renamed / world.home(world.face).name / 'face.safetensors', links / 'b.safetensors')
    _symlink(world.folder / 'gone' / 'x.safetensors', links / 'c.safetensors')  # an unplugged drive
    _symlink(world.home(world.face), links / 'folder')
    _symlink(world.other, links / 'fine.safetensors')
    assert walked(links) == [str(links / 'fine.safetensors')]
    assert by_helper(links, [links / 'a.safetensors', links / 'b.safetensors']) == [str(links / 'fine.safetensors')]
    _symlink(world.home(world.face), world.tmp / 'root link')
    _symlink(renamed / world.home(world.face).name, world.tmp / 'root link 2')
    assert walked(world.tmp / 'root link') == walked(world.tmp / 'root link 2') == []


def test_the_marker_name_of_another_file_does_not_hide_a_folder(tmp_path, make_st):
    make_st(tmp_path / 'm' / 'x.safetensors', LORA)
    (tmp_path / 'm' / 'my-rulz-backup.json').write_bytes(b'{}')
    assert len(walked(tmp_path)) == 1


# ---------------------------------------------------------------- nothing that works on rows sees a backup

def test_the_whole_app_with_the_drive_as_a_source(world, monkeypatch):
    """The drive itself is a source: the backups in it are in no list, and no action comes near them."""
    monkeypatch.setattr(Library, 'AUTO_EMPTY', False)
    pickle = world.usb / 'own' / 'p.pt'
    pickle.parent.mkdir()
    pickle.write_bytes(b'\x80\x02}q\x00.' + bytes(2 << 20))
    roots = [Root('win-a', 'Models A', 'win', str(world.src), 'custom'),
             Root('win-u', 'The drive', 'win', str(world.usb), 'custom')]
    lib = world.open(roots=roots, holding_days=1)
    scan_and_wait(lib)
    hash_and_wait(lib)
    paths = [r['path'] for r in lib.files()]
    assert str(pickle) in paths and not any(headers.in_backup(p) for p in paths)
    assert lib.duplicates() == [] and lib.keep_one_plan('oldest') == [] and lib.keep_one_plan('folder', 'win-u') == []
    text = json.dumps(lib.space(), default=str)
    assert headers.BACKUP_DIR.lower() not in text.lower()
    assert not any(headers.in_backup(r['path']) for r in lib._pickle_candidates(set()))
    lib.start_verify()
    wait_until(lambda: not lib.verify_status()['running'])
    assert not any(headers.in_backup(p) for _s, p in lib._index.verify_map())
    lib._auto_empty()
    assert world.item(world.face)['copies'] == 1 and world.item(world.face)['status'] == 'backed_up'


def old_rows(world):
    """The drive as a source, scanned as 0.15.0 did: its backups are rows."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(headers, 'BACKUP_DIR', 'nothing has this name')
        mp.setattr(headers, 'BACKUP_MARKER', 'nor this')
        lib = world.open(roots=[Root('win-a', 'Models A', 'win', str(world.src), 'custom'),
                                Root('win-u', 'The drive', 'win', str(world.usb), 'comfyui')])
        scan_and_wait(lib)
        hash_and_wait(lib)
    keys = ['win:' + str(world.home(p) / p.name) for p in (world.face, world.third)]
    assert all(lib._index.get(k) for k in keys)
    return lib, keys


def test_rows_an_older_version_made_are_refused_and_then_go(world):
    lib, keys = old_rows(world)
    for args in (dict(op='delete'), dict(op='rename', new_name='y.safetensors'),
                 dict(op='move', root_id='win-a', folder='')):
        plan = lib.plan_action(key=keys[0], **args)
        assert not plan['ok'] and 'backup folder' in plan['refusal']
    assert [i['included'] for i in lib.plan_batch(keys)['items']] == [False, False]
    with pytest.raises(ValueError):
        lib.delete(keys[0])
    # the copy on the backup drive is neither kept nor removed
    for g in lib.keep_one_plan('folder', 'win-u'):
        assert not headers.in_backup(g['keeper_key']) and g['delete_keys'] == []
    own = 'win:' + str(world.face)
    plan = lib.plan_batch([own], {own: keys[0]})
    assert not plan['items'][0]['included'] and 'backup folder' in plan['items'][0]['refusal']
    scan_and_wait(lib)
    assert not any(lib._index.get(k) for k in keys) and len(lib.files()) == 3


# ---------------------------------------------------------------- never a source, workflow folder, inbox or target

def test_a_backup_folder_is_never_a_source(world, monkeypatch):
    lib = world.lib
    renamed = world.tmp / 'renamed copy'
    shutil.copytree(world.folder, renamed)
    count = len(lib.roots())
    for p in (world.folder, world.home(world.face), renamed, renamed / world.home(world.face).name):
        with pytest.raises(ValueError, match='backup folder'):
            lib.add_root('win', str(p))
        with pytest.raises(ValueError, match='backup folder'):
            lib.add_workflow_folder('win', str(p))
        r = Root('win-x', 'X', 'win', str(p), 'custom')
        assert lib.add_detected_roots([r]) == 0
        assert lib.add_detected_workflow_folders([WorkflowFolder('wf-9', 'X', 'win', str(p))]) == 0
        s = lib.settings()
        for new in (dataclasses.replace(s, roots=s.roots + [r]),
                    dataclasses.replace(s, workflow_folders=[WorkflowFolder('wf-9', 'X', 'win', str(p))])):
            with pytest.raises(ValueError, match='backup folder'):
                lib.save_settings(new)
    from rulz_model_library import sources
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [
        Root('win-x', 'X', 'win', str(world.folder), 'custom')])
    assert lib.detect_roots() == [] and len(lib.roots()) == count and lib.workflow_folders() == []
    assert 'backup folder' in backups.folder_refusal(lib, 'wsl', '/mnt/e/rulz-model-backup/x')


def test_a_link_to_a_backup_folder_is_never_a_source(world):
    _symlink(world.home(world.face), world.tmp / 'innocent')
    with pytest.raises(ValueError, match='leads into a backup folder'):
        world.lib.add_root('win', str(world.tmp / 'innocent'))


def test_a_move_never_goes_into_a_backup_folder(world):
    lib = world.open(roots=[Root('win-a', 'Models A', 'win', str(world.src), 'custom'),
                            Root('win-u', 'The drive', 'win', str(world.usb), 'comfyui')])
    scan_and_wait(lib)
    hash_and_wait(lib)
    key = 'win:' + str(world.other)
    for folder in ('RulZ-Model-Backup', 'rulz-model-backup/x', 'a/RULZ-MODEL-BACKUP'):
        plan = lib.plan_action('move', key=key, root_id='win-u', folder=folder)
        assert not plan['ok'] and 'backup folder' in plan['refusal'], folder
        with pytest.raises(ValueError, match='backup folder'):
            lib.move(key, 'win-u', folder)
    _symlink(world.home(world.face), world.usb / 'loras')
    plan = lib.plan_action('move', key=key, root_id='win-u', folder='loras')
    assert not plan['ok'] and 'backup folder' in plan['refusal']


def test_a_workflow_cannot_ask_for_a_folder_of_that_name():
    assert inbox.ref_folder('RULZ-model-Backup/x.safetensors', 'loras') is None
    assert inbox.ref_folder('sub/RulZ-Model-Backup./x.safetensors', 'loras') is None
    assert inbox.ref_folder('sub/x.safetensors', 'loras') == ['loras', 'sub']


@pytest.mark.skipif(not IS_WIN, reason='the inbox is a Windows folder')
def test_a_backup_folder_is_never_the_inbox(world):
    renamed = world.tmp / 'renamed copy'
    shutil.copytree(world.folder, renamed)
    for p in (world.folder, renamed / world.home(world.face).name):
        with pytest.raises(ValueError, match='backup folder'):
            world.lib.set_inbox(str(p))


def test_the_inbox_scan_leaves_a_backup_folder_alone(world):
    p = world.home(world.face) / 'face.safetensors'
    st, got = os.stat(p), []
    root = Root(inbox.ROOT_ID, 'Inbox', 'win', str(p.parent), 'downloads')
    assert scan._scan_ready(root, {str(p): (st.st_size, st.st_mtime_ns)}, got.append, lambda *a: None, None, None)
    assert got == []


def test_turning_the_backup_off_changes_nothing_on_the_drive(world):
    lib = world.lib
    lib.turn_off_backup()
    look = lib.backup_look()
    assert look['state'] == 'off' and look['path'] == ''
    with pytest.raises(ValueError, match='No backup folder'):
        lib.backup_plan([sha_of(world.other)])
    assert [i['status'] for i in lib.backup_list()['items']] == ['none'] * 3
    lib.set_backup_folder(str(world.usb))
    assert world.item(world.face)['status'] == 'backed_up'


def test_renaming_deleting_and_emptying_the_original_leaves_the_backup(world):
    lib, sha = world.lib, sha_of(world.third)
    lib.rename('win:' + str(world.third), 'renamed.safetensors')
    assert wait_action(lib)['last']['ok']
    lib.delete('win:' + str(world.src / 'vae' / 'renamed.safetensors'))
    assert wait_action(lib)['last']['ok']
    [entry] = lib.held()
    lib.empty([entry['entry']])
    assert wait_action(lib)['last']['ok']
    world.keep = snapshot(world.src)
    lib = world.open()
    scan_and_wait(lib)
    assert world.check()['ok']
    it = world.item(sha)
    assert it['status'] == 'backed_up' and not it['in_library']
