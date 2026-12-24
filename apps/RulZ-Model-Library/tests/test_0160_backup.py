"""0.16.0, verified backup: the folder and its marker, plan and run, what is recorded, check, copy back, and what a
drive that goes away, a crash, a damaged list or a hostile manifest can do. Temp folders stand in for the two drives
(the same-drive check is replaced); a crash is a real process that ends at the given point. After every test here the
originals must have the same bytes, time and inode."""
from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from rulz_model_library import backups, config, fileops, fsops, headers, service, wslhost
from rulz_model_library.config import Root, Settings, WorkflowFolder
from rulz_model_library.service import Library, PlanChanged
from test_fileops_service import (hash_and_wait, libs, log_lines, no_real_detection, scan_and_wait,  # noqa: F401
                                  wait_action, wait_until)

IS_WIN = sys.platform.startswith('win')
APP = Path(__file__).resolve().parents[1]
LORA = {'x.lora_A.weight': ('F32', [64])}


def sha_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(folder: Path) -> dict:
    out = {}
    for p in sorted(folder.rglob('*')):
        st = os.lstat(p)
        out[str(p)] = (st.st_ino, st.st_mtime_ns, st.st_size,
                       p.read_bytes() if p.is_file() and not p.is_symlink() else None)
    return out


class World:
    def __init__(self, tmp_path, make_st, libs, monkeypatch):  # noqa: F811
        self.tmp, self.make_st, self.libs, self.mp = tmp_path, make_st, libs, monkeypatch
        self.src, self.more = tmp_path / 'models', tmp_path / 'more'
        self.usb = tmp_path / 'usb'
        self.more.mkdir()
        self.usb.mkdir()
        self.face = make_st(self.src / 'loras' / 'face.safetensors', LORA, {'n': 'face'})
        (self.src / 'loras' / 'face.preview.png').write_bytes(b'png of face')
        (self.src / 'loras' / 'face.json').write_bytes(b'{"face": 1}')
        self.other = make_st(self.src / 'loras' / 'other.safetensors', LORA, {'n': 'othr'})
        self.third = make_st(self.src / 'vae' / 'third.safetensors', LORA, {'n': 'thrd'})
        for i, p in enumerate((self.face, self.other, self.third)):
            os.utime(p, ns=(1_600_000_000_000_000_000 + i, 1_600_000_000_123_456_700 + i * 10 ** 9))
        self.lib = None
        self.keep = None

    @property
    def folder(self) -> Path:
        return self.usb / headers.BACKUP_DIR

    def open(self, **kw):
        roots = kw.pop('roots', None) or [Root('win-a', 'Models A', 'win', str(self.src), 'custom'),
                                          Root('win-b', 'Models B', 'win', str(self.more), 'comfyui')]
        if self.lib is not None:
            s = self.lib.settings()
            kw = dict({'backup_path': s.backup_path, 'backup_id': s.backup_id}, **kw)
            self.lib.close()
        self.lib = self.libs(roots, **kw)
        return self.lib

    def ready(self, **kw):
        lib = self.open(**kw)
        scan_and_wait(lib)
        hash_and_wait(lib)
        lib.set_backup_folder(str(self.usb))
        self.keep = snapshot(self.src)
        return lib

    def start(self, *paths):
        shas = [sha_of(p) for p in paths]
        plan = self.lib.backup_plan(shas)
        self.lib.backup_run(shas, plan['fingerprint'])

    def backup(self, *paths) -> dict:
        self.start(*paths)
        return wait_action(self.lib)['last']

    def check(self, *paths) -> dict:
        self.lib.backup_check([sha_of(p) for p in paths] or None)
        return wait_action(self.lib)['last']

    def item(self, path) -> dict:
        sha = path if isinstance(path, str) and len(path) == 64 else sha_of(path)
        return next(i for i in self.lib.backup_list()['items'] if i['sha256'] == sha)

    def home(self, path, suffix='') -> Path:
        return self.folder / (sha_of(path)[:16] + suffix)

    def store(self) -> dict:
        return json.loads((self.tmp / 'data' / 'backups.json').read_text('utf-8'))

    def place(self) -> dict:
        return self.store()['places'][self.lib.settings().backup_id]

    def pull(self) -> None:
        """The drive is gone for the app: nothing on it can be reached."""
        self.mp.setattr(backups, 'is_there', lambda p: False)

    def plug(self) -> None:
        self.mp.setattr(backups, 'is_there', os.path.isdir)


@pytest.fixture
def world(tmp_path, make_st, libs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(backups, 'same_drive', lambda *a: False)
    w = World(tmp_path, make_st, libs, monkeypatch)
    yield w
    if w.keep is not None:
        assert snapshot(w.src) == w.keep


def on_read(monkeypatch, phase, act, nth=1):
    """act() before the nth read of that phase; what it returns, when anything, is the read's answer."""
    real, seen = fsops._readinto, [0]

    def readinto(f, buf, ph):
        if ph == phase:
            seen[0] += 1
            if seen[0] == nth:
                got = act()
                if got is not None:
                    return got
        return real(f, buf, ph)

    monkeypatch.setattr(fsops, '_readinto', readinto)
    return lambda: monkeypatch.setattr(fsops, '_readinto', real)


def fail(*a, **k):
    raise OSError(errno.EIO, 'Input/output error')


# ---------------------------------------------------------------- a backup that works

def test_a_backup_is_copied_confirmed_and_recorded(world):
    lib = world.ready()
    before = world.item(world.face)
    assert before['status'] == 'none' and before['in_library'] and before['why_not'] == ''
    plan = lib.backup_plan([sha_of(world.face)])
    [p] = plan['items']
    assert p['included'] and len(p['files']) == 3 and p['target'] == str(world.home(world.face) / 'face.safetensors')
    assert not world.home(world.face).exists()  # a plan changes nothing
    last = world.backup(world.face)
    assert last['ok'] and last['op'] == 'backup-batch' and len(last['done']) == 1 and last['not_done'] == []
    home = world.home(world.face)
    assert sorted(os.listdir(home)) == ['backup.rulz-manifest', 'face.json', 'face.preview.png', 'face.safetensors']
    for n in ('face.json', 'face.preview.png', 'face.safetensors'):
        assert (home / n).read_bytes() == (world.src / 'loras' / n).read_bytes()
    m = json.loads((home / 'backup.rulz-manifest').read_text('utf-8'))
    assert m['sha256'] == sha_of(world.face) and m['mtime_ns'] == os.stat(world.face).st_mtime_ns and m['version'] == 1
    assert m['origin'] == {'side': 'win', 'path': str(world.face)} and len(m['files']) == 2
    got = world.item(world.face)
    assert got['status'] == 'backed_up' and got['checked_at'] and got['folder'] == home.name and got['error'] == ''
    assert world.place()['partials'] == [] and world.place()['items'][sha_of(world.face)]['state'] == 'ok'
    ops = [(x['event'], x['op']) for x in log_lines(world.tmp)]
    assert ops == [('start', 'backup-batch'), ('start', 'backup'), ('end', 'backup'), ('end', 'backup-batch')]
    rows = lib.action_history()
    assert [r['label'] for r in rows] == ['Back up', 'Back up (batch)'] and rows[0]['batch'] == rows[1]['batch'] != ''
    again = lib.backup_plan([sha_of(world.face)])
    assert again['included'] == 0 and 'already' in again['items'][0]['refusal']
    with pytest.raises(ValueError, match='None of these'):
        lib.backup_run([sha_of(world.face)], again['fingerprint'])


def test_two_files_of_one_name_and_one_content_in_two_places(world):
    twin = world.make_st(world.src / 'vae' / 'face.safetensors', LORA, {'n': 'twin'})
    shutil.copy2(world.other, world.src / 'vae' / 'copy of other.safetensors')
    lib = world.ready()
    assert world.item(world.other)['copies'] == 2
    last = world.backup(world.face, twin, world.other)
    assert last['ok'] and len(last['done']) == 3
    assert len([n for n in os.listdir(world.folder) if n != headers.BACKUP_MARKER]) == 3
    assert sha_of(world.home(world.face) / 'face.safetensors') == sha_of(world.face)
    assert sha_of(world.home(twin) / 'face.safetensors') == sha_of(twin)
    assert (world.home(world.other) / 'other.safetensors').exists()  # the shorter path
    assert lib.backup_look()['leftovers'] == []


def test_the_list_says_why_and_ticks_trained_and_favourite_files(world):
    lib = world.ready()
    lib.set_notes('win:' + str(world.other), favourite=True)
    new = world.make_st(world.src / 'loras' / 'new.safetensors', LORA, {'n': 'new'})
    world.keep = snapshot(world.src)
    lib._index.put_civitai(sha_of(world.third), {'not_found': True})
    lib._bump_extra()
    scan_and_wait(lib)
    items = {i['name']: i for i in lib.backup_list()['items']}
    assert items['other.safetensors']['reason'] == 'favourite' and items['other.safetensors']['default']
    assert items['third.safetensors']['reason'] == 'not_on_civitai' and not items['third.safetensors']['default']
    assert items['face.safetensors']['reason'] == 'not_looked_up'
    assert items['new.safetensors']['why_not'].startswith('Hash it first') and items['new.safetensors']['sha256'] == ''
    assert world.backup(world.other)['ok'] and not world.item(world.other)['default']
    assert new.exists()


def test_a_lost_file_stays_in_the_list(world):
    lib = world.ready()
    world.backup(world.face)
    os.remove(world.face)
    world.keep = snapshot(world.src)
    scan_and_wait(lib)
    [it] = [i for i in lib.backup_list()['items'] if not i['in_library']]
    assert it['name'] == 'face.safetensors' and it['status'] == 'backed_up' and it['path'] == str(world.face)


# ---------------------------------------------------------------- the folder and its marker

def test_which_folder_may_hold_the_backups(world, monkeypatch):
    lib = world.open(workflow_folders=[WorkflowFolder('wf-1', 'Flows', 'win', str(world.tmp / 'flows'))])
    for p in ('flows/in', 'holding-win'):
        (world.tmp / p).mkdir(parents=True)

    def refused(path, why):
        with pytest.raises(ValueError, match=why):
            lib.set_backup_folder(str(path))
        assert lib.settings().backup_path == ''

    refused('', 'Choose')
    refused('\\\\server\\share', 'network')
    refused(world.tmp / 'nothing', 'does not exist')
    refused(world.src / 'loras', 'source Models A')
    refused(world.tmp / 'flows' / 'in', 'workflow folder')
    refused(world.tmp / 'data', 'data folder')
    refused(world.tmp / 'holding-win', 'holding folder')
    monkeypatch.setattr(backups, 'drive_type', lambda p: 4)
    refused(world.usb, 'network')
    monkeypatch.setattr(backups, 'drive_type', lambda p: 3)
    (world.usb / headers.BACKUP_DIR).mkdir()
    (world.usb / headers.BACKUP_DIR / 'mine.txt').write_bytes(b'x')
    refused(world.usb, 'left alone')
    assert os.listdir(world.folder) == ['mine.txt']
    os.remove(world.folder / 'mine.txt')
    assert lib.set_backup_folder(str(world.folder))['state'] == 'connected'  # the folder itself, empty
    (world.folder / 'x').mkdir()
    with pytest.raises(ValueError, match='inside a backup folder'):
        lib.set_backup_folder(str(world.folder / 'x'))
    lib.turn_off_backup()
    assert lib.backup_look()['state'] == 'off' and (world.folder / headers.BACKUP_MARKER).exists()


def test_a_source_around_the_backup_folder_is_refused(world):
    roots = [Root('win-a', 'Models A', 'win', str(world.src), 'custom'),
             Root('win-u', 'The drive', 'win', str(world.usb), 'custom')]
    lib = world.open(roots=roots)
    with pytest.raises(ValueError, match='source The drive'):
        lib.set_backup_folder(str(world.usb))
    assert os.listdir(world.usb) == []


@pytest.mark.skipif(IS_WIN, reason='needs a symbolic link')
def test_a_linked_folder_is_refused(world):
    os.symlink(world.usb, world.tmp / 'link')
    with pytest.raises(ValueError, match='link or junction'):
        world.open().set_backup_folder(str(world.tmp / 'link'))


def test_the_setting_changes_only_through_its_own_functions(world):
    lib = world.ready()
    s = lib.settings()
    assert s.backup_path == str(world.folder) and len(s.backup_id) == 32
    with pytest.raises(ValueError, match='set_backup_folder'):
        lib.update_settings(backup_path='')
    lib.save_settings(dataclasses.replace(s, backup_path='', backup_id='', port=9000))
    assert lib.settings().backup_path == str(world.folder) and lib.settings().port == 9000
    read, status = config.read_settings(world.tmp / 'data')
    assert (read.backup_path, read.backup_id, status.state) == (s.backup_path, s.backup_id, 'ok')


@pytest.mark.parametrize('path,bid,bad', [
    ('rel/RulZ-Model-Backup', 'a' * 32, 'backup_path'), ('//srv/x/RulZ-Model-Backup', 'a' * 32, 'backup_path'),
    (None, 'x', 'backup_id'), (None, 'A' * 32, 'backup_id'), (7, 'a' * 32, 'backup_path'),
    ('', 'a' * 32, 'backup_path'),
])
def test_bad_values_in_the_settings_mean_off(world, path, bid, bad):
    path = str(world.folder) if path is None else path
    s, names = config._check_settings({'backup_path': path, 'backup_id': bid})
    assert (s.backup_path, s.backup_id, names) == ('', '', [bad])
    s, names = config._check_settings({'backup_path': str(world.usb), 'backup_id': 'a' * 32})
    assert s.backup_path == '' and names == ['backup_path']


def test_nothing_changes_while_an_action_runs(world):
    lib = world.ready()
    assert lib._take_slot('rename', 'x')
    for call in (lambda: lib.set_backup_folder(str(world.usb)), lib.turn_off_backup,
                 lambda: lib.use_backup_folder(True)):
        with pytest.raises(ValueError, match='running'):
            call()
    lib._act['running'] = False


def test_a_damaged_marker_asks_and_then_works_again(world):
    lib = world.ready()
    world.backup(world.face)
    marker = world.folder / headers.BACKUP_MARKER
    marker.write_bytes(b'{"version": 1, "id": "no')
    assert lib.backup_look()['state'] == 'needs_marker'
    with pytest.raises(ValueError, match='identifies'):
        lib.backup_plan([sha_of(world.other)])
    with pytest.raises(ValueError, match='identifies'):
        lib.backup_check()
    assert lib.set_backup_folder(str(world.usb))['state'] == 'needs_marker'  # choosing it again does not write either
    assert marker.read_bytes() == b'{"version": 1, "id": "no'
    assert lib.use_backup_folder()['state'] == 'connected'
    kept = [n for n in os.listdir(world.folder) if '.broken-' in n]
    assert len(kept) == 1 and (world.folder / kept[0]).read_bytes() == b'{"version": 1, "id": "no'
    assert world.item(world.face)['status'] == 'backed_up'
    marker.unlink()
    assert lib.backup_look()['state'] == 'needs_marker' and lib.use_backup_folder()['state'] == 'connected'
    with pytest.raises(ValueError, match='Nothing to do'):
        lib.use_backup_folder()


def test_a_marker_of_a_newer_version_is_left_alone(world):
    lib = world.open()
    world.folder.mkdir()
    (world.folder / headers.BACKUP_MARKER).write_text(json.dumps({'version': 2, 'id': 'b' * 32}))
    with pytest.raises(ValueError, match='newer version'):
        lib.set_backup_folder(str(world.usb))


def test_the_drive_comes_back_under_another_path(world):
    lib = world.ready()
    world.backup(world.face)
    there = world.tmp / 'usb-f'
    os.rename(world.usb, there)
    assert lib.backup_look()['state'] == 'not_connected' and world.item(world.face)['status'] == 'backed_up'
    world.usb = there
    assert lib.set_backup_folder(str(there))['state'] == 'connected'
    assert world.item(world.face)['status'] == 'backed_up' and world.check()['ok']
    assert world.backup(world.other)['ok']


def test_a_copied_drive_is_told_from_the_first_one(world, monkeypatch):
    lib = world.ready()
    world.backup(world.face)
    first_id, first, second = lib.settings().backup_id, world.usb, world.tmp / 'usb-copy'
    shutil.copytree(first, second)
    monkeypatch.setattr(backups, 'volume_of', lambda p, real=backups.volume_of: 2 if 'usb-copy' in str(p) else real(p))
    assert lib.set_backup_folder(str(second))['state'] == 'copied_drive'
    with pytest.raises(ValueError, match='copy of the backup folder'):
        lib.backup_plan([sha_of(world.other)])
    with pytest.raises(ValueError, match='own identity'):
        lib.use_backup_folder()
    assert lib.use_backup_folder(new=True)['state'] == 'connected'
    world.usb = second
    assert lib.settings().backup_id != first_id and world.item(world.face)['status'] == 'unchecked'
    assert world.check()['ok'] and world.item(world.face)['status'] == 'backed_up'
    world.usb = first
    assert lib.set_backup_folder(str(first))['state'] == 'connected' and lib.settings().backup_id == first_id


# ---------------------------------------------------------------- drives that go away or are changed

def test_not_connected_refuses_and_keeps_the_results(world):
    lib = world.ready()
    world.backup(world.face)
    os.rename(world.usb, world.tmp / 'away')
    for call in (lambda: lib.backup_plan([sha_of(world.other)]), lib.backup_check,
                 lambda: lib.backup_run([sha_of(world.other)], 'x')):
        with pytest.raises(ValueError, match='Not connected'):
            call()
    got = lib.backup_list()
    assert got['connected'] is False and world.item(world.face)['status'] == 'backed_up'
    plan = lib.copy_back_plan(sha_of(world.face), 'win-b', '')
    assert not plan['ok'] and 'Not connected' in plan['refusal']
    assert not world.usb.exists()  # nothing is made where the drive was


def test_a_change_since_the_plan_needs_a_new_plan(world):
    lib = world.ready()
    shas = [sha_of(world.face)]
    plan = lib.backup_plan(shas)
    (world.src / 'loras' / 'face.txt').write_bytes(b'new side file')
    world.keep = snapshot(world.src)
    with pytest.raises(PlanChanged):
        lib.backup_run(shas, plan['fingerprint'])
    with pytest.raises(ValueError, match='Confirm the plan'):
        lib.backup_run(shas, None)
    plan = lib.backup_plan(shas)
    world.home(world.face).mkdir()  # the drive changed
    with pytest.raises(PlanChanged):
        lib.backup_run(shas, plan['fingerprint'])
    assert world.backup(world.face)['ok'] and world.home(world.face, '-2').exists()


def test_a_file_that_changes_while_the_batch_runs_stops_it(world, monkeypatch):
    world.ready()

    def change():
        (world.src / 'loras' / 'other.txt').write_bytes(b'x')

    on_read(monkeypatch, 'copy', change)
    last = world.backup(world.face, world.other, world.third)
    world.keep = snapshot(world.src)
    assert not last['ok'] and last['code'] == 'changed' and [d['name'] for d in last['done']] == ['face.safetensors']
    assert [n['why'][:11] for n in last['not_done']] == ['It changed ', 'Not started']
    assert world.item(world.face)['status'] == 'backed_up' and world.item(world.other)['status'] == 'none'


def swap(world, bid='c' * 32):
    """Another drive with a backup folder of its own is at the path now."""
    os.rename(world.usb, world.tmp / 'away')
    world.folder.mkdir(parents=True)
    (world.folder / headers.BACKUP_MARKER).write_text(json.dumps({'version': 1, 'id': bid}))


def swap_back(world):
    shutil.rmtree(world.usb)
    os.rename(world.tmp / 'away', world.usb)


def test_the_drive_is_swapped_between_the_look_and_the_copy(world, monkeypatch):
    lib = world.ready()
    real = Library._op

    def op(self, side, req, *a, **k):
        if req['op'] == 'copy' and not req.get('dry_run'):
            swap(world)
        return real(self, side, req, *a, **k)

    monkeypatch.setattr(Library, '_op', op)
    last = world.backup(world.face)
    monkeypatch.setattr(Library, '_op', real)
    assert last['code'] == 'not_connected' and world.item(world.face)['status'] == 'none'
    assert os.listdir(world.folder) == [headers.BACKUP_MARKER]  # nothing on the other drive
    assert lib.backup_look()['state'] == 'other_drive'
    swap_back(world)
    assert world.backup(world.face)['ok']


def test_the_drive_is_swapped_between_the_copy_and_the_record(world, monkeypatch):
    lib = world.ready()
    real = backups._flush

    def flush(*a):
        real(*a)
        swap(world)

    monkeypatch.setattr(backups, '_flush', flush)
    last = world.backup(world.face)
    monkeypatch.setattr(backups, '_flush', real)
    assert last['code'] == 'not_connected' and world.item(world.face)['status'] == 'unconfirmed'
    assert not world.place()['items'][sha_of(world.face)]['finished']
    swap_back(world)
    last = world.backup(world.face)
    assert last['ok'] and last['done'][0]['adopted'] and lib.backup_look()['leftovers'] == []
    assert world.item(world.face)['status'] == 'backed_up' and world.place()['partials'] == []


def test_pulled_out_during_the_copy(world, monkeypatch):
    lib = world.ready()
    world.backup(world.other)

    def pull():
        world.pull()
        fail()

    undo = on_read(monkeypatch, 'copy', pull)
    last = world.backup(world.face, world.third)
    undo()
    assert last['code'] == 'not_connected' and 'disconnected' in last['message'] and last['done'] == []
    assert world.item(world.other)['status'] == 'backed_up' and lib.backup_look()['state'] == 'not_connected'
    # op_copy said its partials were gone: not believed while the drive is not there
    assert len(world.place()['partials']) == 3
    world.plug()
    name = world.place()['partials'][0].split('/')
    world.folder.joinpath(name[0]).mkdir(exist_ok=True)
    world.folder.joinpath(*name).write_bytes(b'half')  # what a pulled drive really holds
    assert [x['size'] for x in lib.backup_look()['leftovers']] == [4]
    assert world.backup(world.face)['ok']
    assert world.folder.joinpath(*name).read_bytes() == b'half' and world.home(world.face, '-2').exists()
    assert world.place()['partials'] == ['/'.join(name)] and len(lib.backup_look()['leftovers']) == 1


@pytest.mark.skipif(IS_WIN, reason='Windows does not let a folder with an open file go')
def test_really_gone_during_the_copy(world, monkeypatch):
    lib = world.ready()
    undo = on_read(monkeypatch, 'copy', lambda: os.rename(world.usb, world.tmp / 'away'), nth=3)
    last = world.backup(world.face)
    undo()
    assert last['code'] == 'not_connected' and not world.usb.exists()
    os.rename(world.tmp / 'away', world.usb)
    look = lib.backup_look()
    assert look['state'] == 'connected' and len(look['leftovers']) >= 1
    left = {x['path'] for x in look['leftovers']}
    assert world.backup(world.face)['ok'] and all(os.path.exists(p) for p in left)


def test_unfinished_copies_are_not_forgotten_while_the_drive_is_away(world):
    lib = world.ready()
    place, rel = backups.current_place(lib), '%s/x.safetensors.rulz-partial-%s' % ('a' * 16, 'b' * 12)
    lib._backups.add_partials(place['id'], [rel])
    world.pull()
    assert backups._forget_gone_partials(lib, place) == [rel] and world.place()['partials'] == [rel]
    world.plug()
    assert backups._forget_gone_partials(lib, place) == [] and world.place()['partials'] == []


def test_the_drive_is_swapped_as_the_folder_is_made(world, monkeypatch):
    world.ready()
    real = os.mkdir

    def mkdir(p, *a, **k):
        if os.path.dirname(str(p)) == str(world.folder) and not (world.tmp / 'away').exists():
            monkeypatch.setattr(os, 'mkdir', real)
            swap(world)
        return real(p, *a, **k)

    monkeypatch.setattr(os, 'mkdir', mkdir)
    assert world.backup(world.face)['code'] == 'not_connected'
    assert [p.name for p in world.folder.rglob('*') if p.is_file()] == [headers.BACKUP_MARKER]
    swap_back(world)
    assert not world.home(world.face).exists() and world.backup(world.face)['ok']


def test_pulled_out_during_the_flush(world, monkeypatch):
    world.ready()
    real = backups._flush

    def flush(*a):
        world.pull()
        fail()

    monkeypatch.setattr(backups, '_flush', flush)
    last = world.backup(world.face, world.other)
    assert last['code'] == 'not_connected' and 'does not count' in last['message']
    assert world.item(world.face)['status'] == 'unconfirmed' and len(last['not_done']) == 2
    monkeypatch.setattr(backups, '_flush', real)
    world.plug()
    assert world.check()['ok'] and world.item(world.face)['status'] == 'unconfirmed'  # a check does not finish it
    assert world.backup(world.face)['done'][0]['adopted']


@pytest.mark.parametrize('step', ['_flush', '_write_new', '_seen_again'])
def test_copied_but_not_confirmed(world, monkeypatch, step):
    world.ready()
    real = getattr(backups, step)
    monkeypatch.setattr(backups, step, fail)
    last = world.backup(world.face, world.other)
    monkeypatch.setattr(backups, step, real)
    assert last['code'] == 'unconfirmed' and 'not confirmed' in last['message'] and last['done'] == []
    it = world.item(world.face)
    assert it['status'] == 'unconfirmed' and it['checked_at'] == 0.0 and 'not confirmed' in it['error']
    assert world.item(world.other)['status'] == 'none'
    last = world.backup(world.face)
    assert last['ok'] and last['done'][0]['adopted'] and world.item(world.face)['status'] == 'backed_up'
    assert backups.read_manifest(str(world.home(world.face)))['name'] == 'face.safetensors'
    assert world.place()['items'][sha_of(world.face)]['files'] != []


def test_the_list_cannot_be_written_after_the_copy(world, monkeypatch):
    world.ready()
    real = backups.BackupStore.put

    def put(*a, **k):
        raise ValueError('The backup list could not be saved (disk full).')

    monkeypatch.setattr(backups.BackupStore, 'put', put)
    last = world.backup(world.face)
    monkeypatch.setattr(backups.BackupStore, 'put', real)
    assert last['code'] == 'store' and world.item(world.face)['status'] == 'none'
    assert world.backup(world.face)['done'][0]['adopted']


def test_cancel_read_error_full_and_mismatch_leave_nothing_behind(world, monkeypatch):
    lib = world.ready()
    assert world.backup(world.third)['ok']

    def full():
        raise OSError(errno.ENOSPC, 'No space left on device')

    for act, code, words in ((lambda: lib.cancel_action(), 'cancelled', 'Cancelled'), (fail, 'os', 'Input/output'),
                             (full, 'nospace', 'drive is full')):
        undo = on_read(monkeypatch, 'copy', act, nth=3)
        last = world.backup(world.face, world.other)
        undo()
        assert (last['ok'], last['code']) == (False, code) and words in last['message'], last
        assert not world.home(world.face).exists() and world.place()['partials'] == []
        assert world.item(world.face)['status'] == 'none' and len(last['not_done']) == 2
    real = fsops._readinto

    def damaged(f, buf, phase):
        n = real(f, buf, phase)
        if phase == 'verify' and n > 100:
            buf[60] ^= 1
        return n

    monkeypatch.setattr(fsops, '_readinto', damaged)
    last = world.backup(world.face)
    monkeypatch.setattr(fsops, '_readinto', real)
    assert last['code'] == 'backup-mismatch' and 'Re-check' in last['message']
    assert not world.home(world.face).exists() and world.item(world.face)['status'] == 'none'
    assert world.item(world.third)['status'] == 'backed_up'


def test_closing_the_app_stops_a_backup(world, monkeypatch):
    lib = world.ready()
    reading, go = threading.Event(), threading.Event()

    def wait():
        reading.set()
        go.wait(20)

    undo = on_read(monkeypatch, 'copy', wait)
    world.start(world.face, world.other)
    assert reading.wait(20)
    t = threading.Thread(target=lib.close)
    t.start()
    wait_until(lambda: lib._act_cancel.is_set())
    go.set()
    t.join(30)
    undo()
    assert not t.is_alive() and not world.home(world.face).exists()
    assert log_lines(world.tmp)[-1]['code'] == 'cancelled'


def test_a_drive_that_cannot_be_written(world, monkeypatch):
    lib = world.ready()
    world.backup(world.other)
    real = os.mkdir

    def mkdir(p, *a, **k):
        if headers.BACKUP_DIR in str(p):
            raise OSError(errno.EROFS, 'Read-only file system')
        return real(p, *a, **k)

    monkeypatch.setattr(os, 'mkdir', mkdir)
    assert world.backup(world.face)['code'] == 'read_only' and lib.backup_look()['state'] == 'read_only'
    assert world.check()['ok']
    monkeypatch.setattr(os, 'mkdir', real)
    assert world.backup(world.face)['ok'] and lib.backup_look()['state'] == 'connected'


# ---------------------------------------------------------------- the app or the PC dies (a real process that ends)

CRASH = '''
import os, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from rulz_model_library import backups, fsops, sources
from rulz_model_library.config import Settings, Root
from rulz_model_library.service import Library
import json, time
where, data, src, bpath, bid, shas = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7:]
sources.detect_roots = lambda s, wsl=True, cancel=None: []
Library._list_distros = staticmethod(lambda: [])
Library._auto_distro = staticmethod(lambda settings, cancel=None: '')
Library.AUTO_EMPTY = False
backups.same_drive = lambda *a: False
def die(*a, **k):
    os._exit(9)
def before(obj, name, when=lambda *a: True):
    real = getattr(obj, name)
    setattr(obj, name, lambda *a, **k: die() if when(*a) else real(*a, **k))
if where == 'copy':
    seen = []
    before(fsops, '_readinto', lambda f, buf, ph: ph == 'verify' and (seen.append(1) or len(seen) > 5))
elif where == 'between':
    before(fsops, 'rename_noreplace', lambda a, b: str(b).endswith('.safetensors'))
elif where == 'model':
    before(backups, '_write_new')
elif where == 'manifest':
    before(backups, '_flush')
elif where == 'store':
    before(backups.BackupStore, 'put', lambda st, bid, sha, item, *a: item['finished'])
lib = Library(Settings(roots=[Root('win-a', 'Models A', 'win', src, 'custom')], hash_auto=False, backup_path=bpath,
                       backup_id=bid), data_dir=Path(data))
lib._ready.wait(20)
plan = lib.backup_plan(shas)
assert plan['included'] == len(shas), plan
lib.backup_run(shas, plan['fingerprint'])
time.sleep(60)
'''


def crash(world, where, *paths) -> None:
    s = world.lib.settings()
    world.lib.close()
    p = subprocess.run([sys.executable, '-c', CRASH, str(APP), where, str(world.tmp / 'data'), str(world.src),
                        s.backup_path, s.backup_id] + [sha_of(x) for x in paths], capture_output=True, text=True,
                       timeout=50, cwd=str(world.tmp))
    assert p.returncode == 9, p.stderr[-2000:]
    world.open()


def test_a_crash_during_the_copy_leaves_a_listed_partial(world):
    world.ready()
    crash(world, 'copy', world.face)
    left = world.lib.backup_look()['leftovers']
    assert len(left) == 3 and all(fsops.PARTIAL.search(x['path']) for x in left)
    assert world.item(world.face)['status'] == 'none'
    assert world.backup(world.face)['ok'] and world.home(world.face, '-2').exists()
    assert all(os.path.exists(x['path']) for x in left)  # never deleted by the app
    assert len(world.lib.backup_look()['leftovers']) == 3
    rows = [r for r in world.lib.action_history() if r['result'] == 'unfinished']
    assert {r['op'] for r in rows} == {'backup', 'backup-batch'}


def test_a_crash_between_the_side_files_and_the_model(world):
    world.ready()
    crash(world, 'between', world.face)
    home = world.home(world.face)
    old = {n: (home / n).read_bytes() for n in os.listdir(home)}
    assert 'face.json' in old and 'face.safetensors' not in old
    last = world.backup(world.face)
    assert last['ok'] and not last['done'][0]['adopted']
    assert world.item(world.face)['folder'] == home.name + '-2'
    assert {n: (home / n).read_bytes() for n in os.listdir(home)} == old


@pytest.mark.parametrize('where,manifest', [('model', False), ('manifest', True), ('store', True)])
def test_a_crash_after_the_copy_is_read_again_and_recorded(world, where, manifest):
    world.ready()
    crash(world, where, world.face)
    home = world.home(world.face)
    assert (home / 'face.safetensors').exists() and (home / backups.MANIFEST).exists() is manifest
    assert world.item(world.face)['status'] == 'unconfirmed'
    assert world.check()['ok'] and world.item(world.face)['status'] == 'unconfirmed'  # a check does not finish it
    ino = os.stat(home / 'face.safetensors').st_ino
    plan = world.lib.backup_plan([sha_of(world.face)])
    assert plan['items'][0]['already_there'] and 'read first' in plan['items'][0]['warnings'][0]
    last = world.backup(world.face)
    assert last['ok'] and last['done'][0]['adopted'], last
    assert os.stat(home / 'face.safetensors').st_ino == ino and not world.home(world.face, '-2').exists()
    assert world.item(world.face)['status'] == 'backed_up'
    assert len(world.place()['items'][sha_of(world.face)]['files']) == 2
    assert backups.read_manifest(str(home))['sha256'] == sha_of(world.face)
    assert world.place()['partials'] == [] and world.check()['ok']


# ---------------------------------------------------------------- what is on the drive already

def test_a_copy_under_another_name_is_adopted(world):
    world.ready()
    home = world.home(world.face)
    home.mkdir()
    shutil.copyfile(world.face, home / 'my renamed face.safetensors')
    last = world.backup(world.face)
    assert last['ok'] and last['done'][0]['adopted'] and 'not part of that backup' in last['done'][0]['note']
    it = world.item(world.face)
    assert it['backup_name'] == 'my renamed face.safetensors' and it['status'] == 'backed_up'
    assert backups.read_manifest(str(home))['name'] == 'my renamed face.safetensors'


def test_another_content_in_the_folder_is_never_touched(world):
    """What two contents with the same first 16 hex digits look like."""
    world.ready()
    home = world.home(world.face)
    home.mkdir()
    shutil.copyfile(world.other, home / 'face.safetensors')
    assert os.path.getsize(world.other) == os.path.getsize(world.face)
    last = world.backup(world.face)
    assert last['ok'] and not last['done'][0]['adopted'] and world.item(world.face)['folder'] == home.name + '-2'
    assert sha_of(home / 'face.safetensors') == sha_of(world.other) and os.listdir(home) == ['face.safetensors']
    assert sha_of(world.home(world.face, '-2') / 'face.safetensors') == sha_of(world.face)


def test_two_contents_of_one_plan_with_the_same_first_digits_get_their_own_folders(tmp_path):
    a, b = 'ab' * 32, 'ab' * 8 + 'cd' * 24
    first, _ = backups._slot(str(tmp_path), a, 5, set(), set())
    second, same = backups._slot(str(tmp_path), b, 5, {first}, set())
    assert (first, second, same) == ('ab' * 8, 'ab' * 8 + '-2', [])
    (tmp_path / first).mkdir()
    (tmp_path / first / 'x.safetensors').write_bytes(b'12345')
    assert backups._slot(str(tmp_path), b, 5, {first}, set()) == (second, [])  # the same answer while the batch runs
    assert backups._slot(str(tmp_path), b, 5, set(), {first}) == (second, [])
    for n in range(2, 10):
        (tmp_path / ('%s-%d' % (first, n))).mkdir()
    assert backups._slot(str(tmp_path), b, 5, set(), {first}) == ('', [])


def test_a_changed_backup_gets_a_new_copy_next_to_it(world):
    world.ready()
    world.backup(world.face)
    bad = world.home(world.face) / 'face.safetensors'
    raw = bytearray(bad.read_bytes())
    raw[-1] ^= 1
    bad.write_bytes(raw)
    assert world.check()['code'] == 'backup-bad' and world.item(world.face)['status'] == 'changed'
    last = world.backup(world.face)
    assert last['ok'] and world.item(world.face)['folder'].endswith('-2') and bad.read_bytes() == bytes(raw)
    assert world.item(world.face)['status'] == 'backed_up'


BASE = {'version': 1, 'name': 'x.safetensors', 'size': 3, 'files': [], 'kind': 'lora',
        'origin': {'side': 'win', 'path': 'C:\\x.safetensors'}, 'mtime_ns': 1, 'copied_at': 1.0, 'app': 'x'}


@pytest.mark.parametrize('change', [
    {'name': '../../x.safetensors'}, {'name': 'C:\\x.safetensors'}, {'name': 'x.exe'}, {'name': 7},
    {'name': 'a:b.gguf'}, {'name': 'NUL.safetensors'}, {'size': -1}, {'size': True}, {'size': '3'}, {'version': 2},
    {'version': None},
    {'files': 'x'}, {'files': [{'name': '..\\y.json', 'size': 1, 'sha256': 'a' * 64}]},
    {'files': [{'name': 'y.safetensors', 'size': 1, 'sha256': 'a' * 64}]},
    {'files': [{'name': 'y.json', 'size': 1, 'sha256': 'short'}]},
    {'files': [{'name': 'y.json', 'size': 1, 'sha256': 'a' * 64}, {'name': 'Y.json', 'size': 1, 'sha256': 'a' * 64}]},
    {'files': [{'name': 'y%d.json' % i, 'size': 1, 'sha256': 'a' * 64} for i in range(65)]},
    {'files': [{'name': backups.MANIFEST, 'size': 1, 'sha256': 'a' * 64}]},
    {'origin': {'side': 'mac', 'path': 'x'}}, {'origin': None}, {'kind': ['x']}, {'mtime_ns': 1.5},
    {'copied_at': float('nan')}, {'copied_at': 'now'}, {'sha256': 'c' * 64}, {'sha256': None}, {'sha256': 'AB' * 32},
])
def test_a_hostile_manifest_is_not_used(tmp_path, change):
    sha = 'ab' * 32
    folder = tmp_path / sha[:16]
    folder.mkdir()
    (folder / backups.MANIFEST).write_text(json.dumps(dict(BASE, sha256=sha)))
    assert backups.read_manifests(str(tmp_path))[sha]['state'] == 'unchecked'
    (folder / backups.MANIFEST).write_text(json.dumps(dict(BASE, sha256=sha, **change) if 'sha256' not in change
                                                      else dict(BASE, **change)))
    assert backups.read_manifest(str(folder)) is None and backups.read_manifests(str(tmp_path)) == {}


def test_other_hostile_manifests(tmp_path):
    sha = 'ab' * 32
    good = json.dumps(dict(BASE, sha256=sha))
    for name in ('ab' * 8 + '-1', 'ab' * 8 + '-10', 'AB' * 8, 'x', 'ab' * 9):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / backups.MANIFEST).write_text(good)
    if not (tmp_path / ('ab' * 8)).exists():  # (a case-insensitive disk has it now)
        assert backups.read_manifests(str(tmp_path)) == {}
        (tmp_path / ('ab' * 8)).mkdir()
    m = tmp_path / ('ab' * 8) / backups.MANIFEST
    for raw in (b'', b'[]', b'[' * 200000, b'\xff\xfe', b'{"a": 1' + b' ' * backups.MANIFEST_MAX + b'}'):
        m.write_bytes(raw)
        assert backups.read_manifest(str(m.parent)) is None
    m.write_text(json.dumps(dict(BASE, sha256=sha, kind='lo\nra', origin={'side': 'win', 'path': 'a\x1b[2Jb'})))
    got = backups.read_manifest(str(m.parent))
    assert got['kind'] == 'lo?ra' and got['origin']['path'] == 'a?[2Jb'
    m.unlink()
    m.mkdir()
    assert backups.read_manifest(str(m.parent)) is None


@pytest.mark.skipif(IS_WIN, reason='needs a symbolic link')
def test_links_on_the_drive_are_not_followed(world):
    lib = world.ready()
    world.backup(world.face)
    home = world.home(world.face)
    model = home / 'face.safetensors'
    shutil.copyfile(model, world.tmp / 'elsewhere.safetensors')
    model.unlink()
    model.symlink_to(world.tmp / 'elsewhere.safetensors')
    assert world.check()['code'] == 'backup-bad' and world.item(world.face)['status'] == 'changed'
    assert not lib.copy_back_plan(sha_of(world.face), 'win-b', '')['ok']
    m = home / backups.MANIFEST
    shutil.move(m, world.tmp / 'm')
    m.symlink_to(world.tmp / 'm')
    assert backups.read_manifest(str(home)) is None
    os.rename(home, world.tmp / 'moved')
    home.symlink_to(world.tmp / 'moved')
    assert backups.read_manifests(str(world.folder)) == {}


# ---------------------------------------------------------------- the refusals of a plan

def test_dates_and_sizes_that_fat_cannot_hold(world, monkeypatch):
    lib = world.open()
    os.utime(world.other, (3600, 3600))  # 1970
    scan_and_wait(lib)
    hash_and_wait(lib)
    lib.set_backup_folder(str(world.usb))
    world.keep = snapshot(world.src)
    for fs, words in (('EXFAT', 'cannot be stored'), ('FAT32', 'cannot be stored'), ('NTFS', '')):
        monkeypatch.setattr(backups, 'fs_name', lambda p, fs=fs: fs)
        plan = lib.backup_plan([sha_of(world.other), sha_of(world.face)])
        assert words in plan['items'][0]['refusal'] and bool(words) != plan['items'][0]['included']
        assert plan['items'][1]['included']
    big = [{'path': 'C:\\big.safetensors', 'size': 1 << 32, 'ident': {'mtime_ns': 10 ** 18}}]
    assert '4 GB' in backups._fat_problem('FAT32', big) and backups._fat_problem('EXFAT', big) == ''
    assert backups._fat_problem('FAT32', [dict(big[0], size=(1 << 32) - 1)]) == ''


def test_the_same_drive_and_no_room_are_refused(world, monkeypatch):
    lib = world.ready()
    monkeypatch.undo()
    monkeypatch.setenv('RULZ_ML_HOLDING_WIN', str(world.tmp / 'holding-win'))
    [it] = lib.backup_plan([sha_of(world.face)])['items']
    assert not it['included'] and 'same drive' in it['refusal']
    monkeypatch.setattr(backups, 'same_drive', lambda *a: False)
    usage = shutil.disk_usage(str(world.usb))
    size = sum(os.path.getsize(p) for p in (world.src / 'loras').glob('face.*'))
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: usage._replace(free=fsops.FREE_MARGIN + size))
    a, b = lib.backup_plan([sha_of(world.face), sha_of(world.other)])['items']
    assert a['included'] and not b['included'] and 'Not enough free space' in b['refusal']


def test_the_letter_of_the_drive_decides_too(monkeypatch, tmp_path):
    class Lib:
        _active = 'Ubuntu'
        host = {'vhdx': 'E:\\wsl\\ext4.vhdx'}

        def _wsl_host(self):
            return self.host

    f = tmp_path / 'x.safetensors'
    f.write_bytes(b'x')
    monkeypatch.setattr(backups, 'volume_of', str)
    monkeypatch.setattr(backups.batch.fsops, 'IS_WINDOWS', True)
    lib = Lib()
    for side, real, folder, same in (
            ('win', 'E:\\m\\x.safetensors', 'E:\\RulZ-Model-Backup', True), ('win', 'D:\\x.gguf', 'E:\\b', False),
            ('wsl', '/mnt/e/m/x.gguf', 'e:\\b', True), ('wsl', '/home/me/x.gguf', 'E:\\b', True),
            ('wsl', '/home/me/x.gguf', 'F:\\b', False)):
        row = {'side': side, 'path': real, 'real_path': real}
        assert backups.same_drive(lib, row, str(f), folder) is same, (side, real, folder)
    lib.host = None
    assert backups.same_drive(lib, {'side': 'wsl', 'path': '/h/x', 'real_path': '/h/x'}, str(f), 'E:\\b') is False


@pytest.mark.skipif(IS_WIN, reason='needs a symbolic link')
def test_a_link_is_backed_up_from_the_file_it_points_to(world):
    real = world.make_st(world.tmp / 'store' / 'real.safetensors', LORA, {'n': 'real'})
    os.symlink(real, world.src / 'loras' / 'link.safetensors')
    lib = world.ready()
    assert world.item(real)['name'] == 'link.safetensors'
    last = world.backup(real)
    assert last['ok'] and world.item(real)['backup_name'] == 'real.safetensors' and lib.backup_look()['leftovers'] == []


def test_look_only_and_unfinished_files_are_not_backed_up(world):
    hub = world.tmp / 'hub'
    blob = world.make_st(hub / 'models--o--r' / 'snapshots' / 'abc' / 'hub.safetensors', LORA, {'n': 'hub'})
    damaged = world.make_st(world.src / 'loras' / 'cut.safetensors', LORA, {'n': 'cut'}, cut=4)
    lib = world.ready(roots=[Root('win-a', 'Models A', 'win', str(world.src), 'custom'),
                             Root('win-h', 'Hub', 'win', str(hub), 'hf_cache')])
    assert 'Hugging Face' in world.item(blob)['why_not']
    a, b, c = lib.backup_plan([sha_of(blob), sha_of(damaged), 'f' * 64])['items']
    assert 'look-only' in a['refusal'] and 'damaged' in b['refusal'] and 'in the library any more' in c['refusal']
    with pytest.raises(ValueError, match='at least one'):
        lib.backup_plan([])


# ---------------------------------------------------------------- check

def test_a_check_finds_what_is_changed_or_gone(world):
    world.ready()
    world.backup(world.face, world.other, world.third)
    before = {p: world.item(p)['checked_at'] for p in (world.face, world.other, world.third)}
    assert world.check()['ok'] and all(world.item(p)['checked_at'] > t for p, t in before.items())
    os.utime(world.home(world.third) / 'third.safetensors', (1, 1))  # a time alone says nothing
    os.remove(world.home(world.other) / 'other.safetensors')
    side = world.home(world.face) / 'face.json'
    side.write_bytes(b'{"face": 2}')
    last = world.check()
    assert not last['ok'] and last['code'] == 'backup-bad'
    assert {b['state'] for b in last['bad']} == {'missing', 'changed'}
    assert world.item(world.other)['status'] == 'missing' and world.item(world.third)['status'] == 'backed_up'
    it = world.item(world.face)
    assert it['status'] == 'changed' and 'side file face.json' in it['error']
    assert side.read_bytes() == b'{"face": 2}'
    side.write_bytes(b'{"face": 1}')
    assert world.check(world.face)['ok'] and world.item(world.face)['status'] == 'backed_up'


def test_a_read_error_is_an_error_and_never_replaces_changed(world, monkeypatch):
    world.ready()
    world.backup(world.face, world.other)
    p = world.home(world.other) / 'other.safetensors'
    p.write_bytes(p.read_bytes()[:-1] + b'\x01')
    world.check(world.other)
    real = fsops._open_verify
    monkeypatch.setattr(fsops, '_open_verify', fail)
    seen = world.item(world.face)['checked_at']
    assert not world.check()['ok']
    monkeypatch.setattr(fsops, '_open_verify', real)
    assert world.item(world.face)['status'] == 'error' and world.item(world.face)['checked_at'] == seen
    assert world.item(world.other)['status'] == 'changed'
    assert world.check(world.face)['ok']


@pytest.mark.parametrize('how', ['error', 'short', 'missing'])
def test_pulled_out_during_a_check_changes_no_result(world, monkeypatch, how):
    world.ready()
    world.backup(world.face, world.other)
    stored = world.place()['items']

    def pull():
        world.pull()
        if how == 'error':
            fail()
        if how == 'missing':
            raise FileNotFoundError(errno.ENOENT, 'gone')
        return 0  # the read just ends

    undo = on_read(monkeypatch, 'verify', pull)
    last = world.check()
    undo()
    assert not last['ok'] and last['code'] == 'not_connected' and 'Not connected' in last['message']
    assert world.place()['items'] == stored
    world.plug()
    assert world.check()['ok']


def test_pulled_out_during_the_second_look_of_a_check(world, monkeypatch):
    world.ready()
    world.backup(world.face)
    stored, real, looks = world.place()['items'], backups._check_item, []

    def check(*a):
        looks.append(1)
        if len(looks) == 2:
            world.pull()
        return 'missing', 'gone', False

    monkeypatch.setattr(backups, '_check_item', check)
    last = world.check()
    monkeypatch.setattr(backups, '_check_item', real)
    assert len(looks) == 2 and last['code'] == 'not_connected' and world.place()['items'] == stored


def test_the_files_vanish_with_the_drive_during_a_check(world, monkeypatch):
    world.ready()
    world.backup(world.face, world.other)
    stored = world.place()['items']
    real = backups._check_item

    def check(*a):
        if world.usb.exists():
            os.rename(world.usb, world.tmp / 'away')
        return real(*a)

    monkeypatch.setattr(backups, '_check_item', check)
    assert world.check()['code'] == 'not_connected' and world.place()['items'] == stored


def test_a_check_can_be_cancelled(world, monkeypatch):
    lib = world.ready()
    world.backup(world.face, world.other)
    stored = world.place()['items']
    undo = on_read(monkeypatch, 'verify', lambda: lib.cancel_action())
    last = world.check()
    undo()
    assert last['code'] == 'cancelled' and world.place()['items'] == stored
    assert not lib.action_status()['running'] and world.check()['ok']


# ---------------------------------------------------------------- backups.json

def damage(world, how) -> bytes:
    p = world.tmp / 'data' / 'backups.json'
    world.lib.close()
    raw = b'{"version": 1, "places": {' if how == 'damaged' else \
        json.dumps(dict(world.store(), version=2)).encode()
    p.write_bytes(raw)
    world.open()
    return raw


@pytest.mark.parametrize('how', ['damaged', 'newer'])
@pytest.mark.parametrize('way', ['restore', 'rebuild'])
def test_a_list_that_cannot_be_used_and_the_two_ways_back(world, how, way):
    world.ready()
    world.backup(world.face)
    world.backup(world.other)  # now the .bak knows face
    raw = damage(world, how)
    lib, path = world.lib, world.tmp / 'data' / 'backups.json'
    got = lib.backup_list()
    assert got['store']['state'] == 'damaged' and got['store']['read_only'] and got['store']['backup_ok']
    assert ('newer' in got['store']['detail']) is (how == 'newer')
    assert world.item(world.face)['status'] == 'unchecked'  # from the drive itself
    with pytest.raises(ValueError, match='no new backup'):
        lib.backup_plan([sha_of(world.third)])
    assert world.check()['ok'] and world.item(world.face)['status'] == 'backed_up'  # in memory
    assert lib.copy_back_plan(sha_of(world.face), 'win-b', 'x')['ok']
    assert path.read_bytes() == raw  # never written over
    if way == 'restore':
        lib.restore_backup_store()
        assert world.item(world.face)['status'] == 'backed_up'
    else:
        lib.rebuild_backup_store()
        assert world.item(world.face)['status'] == world.item(world.other)['status'] == 'unchecked'
    kept = list((world.tmp / 'data').glob('backups.json.broken-*'))
    assert [k.read_bytes() for k in kept] == [raw] and lib.backup_look()['store']['state'] == 'ok'
    with pytest.raises(ValueError, match='not damaged'):
        lib.restore_backup_store() if way == 'restore' else lib.rebuild_backup_store()
    assert world.backup(world.third)['ok']


def test_rebuilding_needs_the_drive(world):
    world.ready()
    world.backup(world.face)
    raw = damage(world, 'damaged')
    os.rename(world.usb, world.tmp / 'away')
    with pytest.raises(ValueError, match='Connect the backup drive'):
        world.lib.rebuild_backup_store()
    assert (world.tmp / 'data' / 'backups.json').read_bytes() == raw


@pytest.mark.parametrize('spoil', [
    lambda i: i.update(folder='../../x'), lambda i: i.update(name='..\\x.safetensors'),
    lambda i: i.update(state='good'), lambda i: i.pop('uncached'), lambda i: i.update(extra=1),
    lambda i: i.update(size=1.5),
    lambda i: i.update(files=[{'name': 'x.json'}]), lambda i: i.update(checked_at=None),
])
def test_a_list_with_a_wrong_entry_is_damaged(world, spoil):
    world.ready()
    world.backup(world.face)
    data = world.store()
    spoil(data['places'][world.lib.settings().backup_id]['items'][sha_of(world.face)])
    with pytest.raises(ValueError):
        backups._parse_store(json.dumps(data).encode())


def test_a_lost_list_is_read_from_the_drive(world):
    world.ready()
    world.backup(world.face)
    world.lib.close()
    for n in ('backups.json', 'backups.json.bak'):
        (world.tmp / 'data' / n).unlink(missing_ok=True)
    world.open()
    assert world.item(world.face)['status'] == 'unchecked'
    assert world.backup(world.face)['done'][0]['adopted'] and world.item(world.face)['status'] == 'backed_up'


# ---------------------------------------------------------------- copy back

def copy_back(world, path_sha, root='win-b', folder='loras', new_name='') -> dict:
    plan = world.lib.copy_back_plan(path_sha, root, folder, new_name)
    assert plan['ok'], plan
    world.lib.copy_back(path_sha, root, folder, new_name, plan['fingerprint'])
    return wait_action(world.lib)['last']


def test_copy_back_beside_side_files_that_are_still_there(world):
    lib = world.ready()
    world.backup(world.face)
    sha, mtime = sha_of(world.face), os.stat(world.face).st_mtime_ns
    os.utime(world.home(world.face) / 'face.safetensors', (1.7e9, 1.7e9))  # as a drive with coarse times may do
    on_drive = snapshot(world.folder)
    (world.more / 'loras').mkdir()
    (world.more / 'loras' / 'face.json').write_bytes(b'mine')
    plan = lib.copy_back_plan(sha, 'win-b', 'loras')
    assert plan['ok'] and any('face.json' in w for w in plan['warnings'])
    assert any('Rescan' in w for w in plan['warnings'])
    last = copy_back(world, sha)
    assert last['ok'] and last['op'] == 'copy-back' and 'Rescan' in last['message'] and 'face.json' in last['message']
    back = world.more / 'loras'
    assert sorted(os.listdir(back)) == ['face.json', 'face.preview.png', 'face.safetensors']
    assert (back / 'face.json').read_bytes() == b'mine' and sha_of(back / 'face.safetensors') == sha
    assert abs(os.stat(back / 'face.safetensors').st_mtime_ns - mtime) <= 100
    assert snapshot(world.folder) == on_drive and lib.action_history()[0]['label'] == 'Copy back from backup'
    scan_and_wait(lib)
    assert lib.file('win:' + str(back / 'face.safetensors')) is not None


def test_copy_back_with_a_new_name_and_onto_a_file(world):
    lib = world.ready()
    world.backup(world.face)
    sha = sha_of(world.face)
    assert copy_back(world, sha)['ok']
    taken = world.more / 'loras' / 'face.safetensors'
    before = (taken.read_bytes(), os.stat(taken).st_ino)
    plan = lib.copy_back_plan(sha, 'win-b', 'loras')
    assert not plan['ok'] and 'Already there: face.safetensors' in plan['refusal']
    for name, why in (('x.gguf', 'must end with'), ('../x.safetensors', 'cannot contain')):
        assert why in lib.copy_back_plan(sha, 'win-b', 'loras', name)['refusal']
    assert copy_back(world, sha, new_name='face 2.safetensors')['ok']
    assert sorted(os.listdir(world.more / 'loras')) == [
        'face 2.json', 'face 2.preview.png', 'face 2.safetensors', 'face.json', 'face.preview.png', 'face.safetensors']
    assert (taken.read_bytes(), os.stat(taken).st_ino) == before
    for args, why in ((('f' * 64, 'win-b', ''), 'no backup'), ((sha, 'nope', ''), 'turned on'),
                      ((sha, 'win-b', '../x'), '\\.\\.'), ((sha, 'win-b', 'RULZ-model-backup'), 'backup folder')):
        got = lib.copy_back_plan(*args)
        assert not got['ok'] and re.search(why, got['refusal']), got
    plan = lib.copy_back_plan(sha, 'win-b', 'new')
    with pytest.raises(ValueError, match='Confirm the plan'):
        lib.copy_back(sha, 'win-b', 'new')
    with pytest.raises(PlanChanged):
        lib.copy_back(sha, 'win-b', 'newer', '', plan['fingerprint'])


def test_a_lost_file_comes_back_from_an_unchecked_backup(world):
    world.ready()
    world.backup(world.face)
    sha, raw = sha_of(world.face), world.face.read_bytes()
    damage(world, 'damaged')
    world.lib.rebuild_backup_store()
    os.remove(world.face)
    scan_and_wait(world.lib)
    it = world.item(sha)
    assert it['status'] == 'unchecked' and not it['in_library']
    assert copy_back(world, sha, 'win-a', 'loras')['ok'] and world.face.read_bytes() == raw
    world.keep = snapshot(world.src)
    scan_and_wait(world.lib)
    assert world.lib.file('win:' + str(world.face)) is not None


def test_a_damaged_backup_is_not_copied_back(world):
    world.ready()
    world.backup(world.face)
    p = world.home(world.face) / 'face.safetensors'
    p.write_bytes(p.read_bytes()[:-1] + b'\x01')
    last = copy_back(world, sha_of(world.face))
    st = world.lib.action_status()
    assert not last['ok'] and st['error_code'] == 'backup-mismatch' and 'run Check' in st['error']
    assert not (world.more / 'loras').exists()


def test_the_drive_goes_away_during_a_copy_back(world, monkeypatch):
    world.ready()
    world.backup(world.face)

    def pull():
        world.pull()
        fail()

    undo = on_read(monkeypatch, 'copy', pull, nth=3)
    last = copy_back(world, sha_of(world.face))
    undo()
    assert not last['ok'] and world.lib.action_status()['error_code'] == 'not_connected'
    assert not (world.more / 'loras').exists() and world.place()['items'][sha_of(world.face)]['state'] == 'ok'


def fake_wsl(world, monkeypatch, sees=True):
    """A WSL side whose helper works on this machine's folders; the drive letters are the paths themselves."""
    calls = []

    def run_wsl(distro, req, progress=None, cancel=None, notify=None):
        calls.append(dict(req))
        if not sees and req['op'] == 'stat':
            return {'exists': False}
        return fileops.run_win(req, None, cancel, notify)

    lin = str(world.more).replace('\\', '/')
    monkeypatch.setattr(service.fileops, 'run_wsl', run_wsl)
    monkeypatch.setattr(Library, '_to_mnt', staticmethod(lambda p: str(p)))
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda settings, cancel=None: 'Ubuntu'))
    monkeypatch.setattr(wslhost, 'distro_disk', lambda d: {'host_free': 1, 'host_label': 'C:', 'vhdx': 'C:\\x.vhdx'})
    monkeypatch.setattr(Library, '_action_roots', lambda self, side: [str(world.more)])
    return calls, lin


@pytest.mark.skipif(IS_WIN, reason='the fake helper needs one kind of path on both sides')
def test_copy_back_to_wsl_goes_through_the_helper(world, monkeypatch):
    calls, lin = fake_wsl(world, monkeypatch)
    lib = world.ready(roots=[Root('win-a', 'Models A', 'win', str(world.src), 'custom'),
                             Root('wsl-b', 'Models WSL', 'wsl', lin, 'comfyui', enabled=True)])
    wait_until(lib._ready.is_set)
    assert lib._active == 'Ubuntu'
    world.backup(world.face)
    sha = sha_of(world.face)
    del calls[:]
    plan = lib.copy_back_plan(sha, 'wsl-b', 'loras')
    assert plan['ok'] and any('WSL disk' in w for w in plan['warnings'])
    lib.copy_back(sha, 'wsl-b', 'loras', '', plan['fingerprint'])
    assert wait_action(lib)['last']['ok']
    assert {c['op'] for c in calls} == {'stat', 'copy'} and (Path(lin) / 'loras' / 'face.safetensors').exists()
    assert ('wsl', lin + '/loras/face.safetensors') in lib._restored


@pytest.mark.skipif(IS_WIN, reason='the fake helper needs one kind of path on both sides')
def test_a_drive_that_wsl_does_not_see(world, monkeypatch):
    _calls, lin = fake_wsl(world, monkeypatch, sees=False)
    lib = world.ready(roots=[Root('win-a', 'Models A', 'win', str(world.src), 'custom'),
                             Root('wsl-b', 'Models WSL', 'wsl', lin, 'comfyui')])
    wait_until(lib._ready.is_set)
    world.backup(world.face)
    assert 'wsl --shutdown' in lib.copy_back_plan(sha_of(world.face), 'wsl-b', '')['refusal']


# ---------------------------------------------------------------- the Missing view

def test_a_missing_model_with_a_backup(world):
    from test_070_workflows import node, ui_wf, write
    flows = world.tmp / 'flows'

    def ref(name, folder):
        return node('LoraLoader', [name], [{'name': name, 'directory': folder}])

    write(flows / 'a.json', ui_wf(ref('face.safetensors', 'loras'), ref('third.safetensors', 'loras'),
                                  ref('gone.safetensors', 'loras')))
    lib = world.ready(workflow_folders=[WorkflowFolder('wf-1', 'Flows', 'win', str(flows))])
    world.backup(world.face, world.third)
    for p in (world.face, world.third):
        os.remove(p)
    world.keep = snapshot(world.src)
    scan_and_wait(lib)
    items = {i['name']: i for i in lib.missing_models()['items']}
    assert items['face.safetensors']['reason'] == 'backup' and items['gone.safetensors']['reason'] == 'not_found'
    b = items['face.safetensors']['backup']
    assert b['connected'] and b['name'] == 'face.safetensors' and b['state'] == 'ok' and items['gone.safetensors'][
        'backup'] is None
    assert items['third.safetensors']['reason'] == 'not_found'  # the backup is a vae, the workflow asks for a lora
    before = lib.missing_version()
    assert lib.missing_version() == before
    world.pull()
    assert lib.missing_models()['items'][0]['backup']['connected'] is False and lib.missing_version() != before
    world.plug()
    assert copy_back(world, b['sha256'], 'win-b', 'loras')['ok']
    assert 'face.safetensors' not in {i['name'] for i in lib.missing_models()['items']}


# ---------------------------------------------------------------- op_copy's new fields

def copy_req(world, **kw):
    st = os.stat(world.face)
    return dict({'op': 'copy', 'side': 'win', 'src': str(world.face), 'dest_dir': str(world.more / 'd'),
                 'op_id': 'ab' * 6, 'roots': [str(world.face.parent)], 'dest_roots': [str(world.more)],
                 'expect_size': st.st_size, 'expect_mtime': st.st_mtime, 'sha256': sha_of(world.face)}, **kw)


def test_op_copy_without_the_new_fields_is_as_before(world):
    (world.more / 'd').mkdir()
    (world.more / 'd' / 'face.json').write_bytes(b'x')
    with pytest.raises(fsops.OpError, match='Already there: face.json'):
        fsops.run_op(copy_req(world))
    os.remove(world.more / 'd' / 'face.json')
    got = fsops.run_op(copy_req(world))
    assert 'skipped_sides' not in got and got['uncached'] in (True, False)
    assert got['target'] == str(world.more / 'd' / 'face.safetensors')


def test_op_copy_with_the_new_fields(world):
    with pytest.raises(fsops.OpError, match='not there any more'):
        fsops.run_op(copy_req(world, dest_must_exist=True))
    assert os.listdir(world.more) == []
    (world.more / 'd').mkdir()
    (world.more / 'd' / 'n.json').write_bytes(b'x')
    req = copy_req(world, dest_must_exist=True, new_name='n.safetensors', skip_existing_sides=True,
                   mtime_ns=1_500_000_000_000_000_000)
    assert fsops.run_op(dict(req, dry_run=True))['skipped_sides'] == ['n.json']
    got = fsops.run_op(req)
    assert got['skipped_sides'] == ['n.json'] and got['created_dirs'] == []
    assert sorted(os.listdir(world.more / 'd')) == ['n.json', 'n.preview.png', 'n.safetensors']
    assert os.stat(world.more / 'd' / 'n.safetensors').st_mtime_ns == 1_500_000_000_000_000_000
    with pytest.raises(fsops.OpError, match='Already there: n.safetensors'):
        fsops.run_op(req)
    with pytest.raises(fsops.OpError, match='must end with'):
        fsops.run_op(dict(req, new_name='n.gguf'))


def test_a_reader_that_fell_back_is_not_uncached(world, monkeypatch):
    real = fsops._open_verify

    class Cached:
        uncached = False

        def __init__(self, path):
            self.f = real(path)

        def readinto(self, buf):
            return self.f.readinto(buf)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

    monkeypatch.setattr(fsops, '_open_verify', Cached)
    world.ready()
    assert world.backup(world.face)['ok'] and world.item(world.face)['uncached'] is False
    monkeypatch.setattr(fsops, '_open_verify', real)


def test_nothing_runs_in_the_settings_problem_state(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'settings.json').write_text('{ broken')
    lib = Library(data_dir=data)
    try:
        for call in (lambda: lib.set_backup_folder(str(tmp_path)), lib.use_backup_folder, lib.turn_off_backup,
                     lib.restore_backup_store, lib.rebuild_backup_store, lambda: lib.backup_plan(['a' * 64]),
                     lambda: lib.backup_run(['a' * 64], 'x'), lib.backup_check,
                     lambda: lib.copy_back('a' * 64, 'x', '', '', 'x')):
            with pytest.raises(ValueError, match='settings file'):
                call()
        assert lib.backup_look()['state'] == 'off' and lib.backup_list()['items'] == []
    finally:
        lib.close()


def test_the_backup_is_off_by_default():
    s = Settings()
    assert (s.backup_path, s.backup_id) == ('', '')


# ---------------------------------------------------------------- found in review

def other_volume(world, monkeypatch) -> None:
    """From now on the drive at the backup's place is another volume than before."""
    real = backups.volume_of
    monkeypatch.setattr(backups, 'volume_of', lambda p: real(p) + 1 if str(p).startswith(str(world.usb)) else real(p))


@pytest.mark.parametrize('another', [False, True])
def test_an_empty_folder_never_takes_over_the_old_records(world, monkeypatch, another):
    lib = world.ready()
    world.backup(world.face)
    old = lib.settings().backup_id
    shutil.rmtree(world.folder)
    if another:
        other_volume(world, monkeypatch)
    assert lib.set_backup_folder(str(world.usb))['state'] == 'connected' and lib.settings().backup_id != old
    assert world.item(world.face)['status'] == 'none'
    assert world.backup(world.face)['ok'] and world.home(world.face).is_dir()


@pytest.mark.parametrize('failed_first', [False, True])
def test_records_are_not_given_to_another_drive(world, monkeypatch, failed_first):
    lib = world.ready()
    world.backup(world.face)
    second = world.tmp / 'second'
    shutil.copytree(world.usb, second)
    world.backup(world.other)  # only on the first drive
    old, first = lib.settings().backup_id, world.tmp / 'first'
    os.rename(world.usb, first)
    os.rename(second, world.usb)
    real = backups.volume_of
    with monkeypatch.context() as m:
        other_volume(world, m)
        if failed_first:
            assert lib.backup_look()['state'] == 'copied_drive'
            with m.context() as broken:
                broken.setattr(backups, '_write_new', fail)
                with pytest.raises(ValueError, match='could not be written'):
                    lib.use_backup_folder(new=True)
        else:
            (world.folder / headers.BACKUP_MARKER).unlink()
        assert lib.backup_look()['state'] == 'needs_marker'
        assert lib.use_backup_folder()['state'] == 'connected' and lib.settings().backup_id != old
        assert world.item(world.other)['status'] == 'none' and world.item(world.face)['status'] == 'unchecked'
    assert backups.volume_of is real
    os.rename(world.usb, second)
    os.rename(first, world.usb)
    assert lib.set_backup_folder(str(world.usb))['state'] == 'connected'
    assert lib.settings().backup_id == old and world.item(world.other)['status'] == 'backed_up'


def test_a_check_does_not_finish_an_unconfirmed_backup(world, monkeypatch):
    lib = world.ready()
    with monkeypatch.context() as m:
        real = backups._write_new
        m.setattr(backups, '_write_new', lambda p, d: fail() if p.endswith(backups.MANIFEST) else real(p, d))
        assert world.backup(world.face)['code'] == 'unconfirmed'
    last = world.check(world.face)
    assert last['ok'] and 'not confirmed' in last['message'] and world.item(world.face)['status'] == 'unconfirmed'
    assert world.backup(world.face)['ok'] and world.item(world.face)['status'] == 'backed_up'
    assert list(backups.read_manifests(str(world.folder))) == [sha_of(world.face)]


def test_a_manifest_is_whole_or_not_there(world, monkeypatch):
    world.ready()
    with monkeypatch.context() as m:
        m.setattr(backups.os, 'fsync', fail)
        with pytest.raises(OSError):
            backups._write_new(str(world.tmp / 'x'), {'a': 1})
    assert not [n for n in os.listdir(world.tmp) if n.startswith('x')]
    backups._write_new(str(world.tmp / 'x'), {'a': 1})
    with pytest.raises(FileExistsError):
        backups._write_new(str(world.tmp / 'x'), {'a': 2})
    assert json.loads((world.tmp / 'x').read_text()) == {'a': 1}


@pytest.mark.parametrize('text, replaced', [('{"version": 1, "sha', True), ('{"version": 99}', False)])
def test_backing_up_again_replaces_only_a_damaged_manifest(world, text, replaced):
    lib = world.ready()
    world.backup(world.face)
    manifest = world.home(world.face) / backups.MANIFEST
    manifest.write_text(text)
    (lib._dir / backups.STORE_NAME).unlink()
    lib._backups = backups.BackupStore(lib._dir)
    assert world.backup(world.face)['ok']
    kept = [n for n in os.listdir(manifest.parent) if '.broken-' in n]
    if replaced:
        assert backups.read_manifest(str(manifest.parent))
        assert [(manifest.parent / n).read_text() for n in kept] == [text]
    else:
        assert manifest.read_text() == text and not kept


def test_copy_back_names_a_side_file_the_backup_lost(world):
    lib = world.ready()
    world.backup(world.face)
    (world.home(world.face) / 'face.json').unlink()
    warnings = lib.copy_back_plan(sha_of(world.face), 'win-b', 'loras')['warnings']
    assert any('cannot be copied back' in w and 'face.json' in w and 'preview' not in w for w in warnings)


def test_a_plan_keeps_only_its_own_folder_names():
    sha = 'a' * 64
    taken = {'%016x' % n for n in range(5000)} | {sha[:16], sha[:16] + '-2'}
    assert backups._taken(sha, taken) == {sha[:16], sha[:16] + '-2'}


def test_the_missing_view_notices_another_backup_folder(world):
    lib = world.ready()
    before = lib.missing_version()
    (world.tmp / 'usb2').mkdir()
    lib.set_backup_folder(str(world.tmp / 'usb2'))
    assert lib.missing_version() != before


@pytest.mark.parametrize('bad', ['error', 'changed'])
def test_an_unfinished_backup_stays_so_after_a_bad_check(world, monkeypatch, bad):
    lib = world.ready()
    with monkeypatch.context() as m:
        m.setattr(backups, '_flush', fail)
        assert world.backup(world.face)['code'] == 'unconfirmed'
    with monkeypatch.context() as m:
        m.setattr(backups, '_check_item', lambda *a: (bad, 'x', False))
        world.check(world.face)
        assert world.item(world.face)['status'] == bad
    assert world.check(world.face)['ok'] and world.item(world.face)['status'] == 'unconfirmed'
    assert world.backup(world.face)['ok'] and world.item(world.face)['status'] == 'backed_up'


def test_a_name_the_list_cannot_hold_is_refused(world, monkeypatch):
    lib = world.ready()
    real = lib._op

    def long_names(runner, req, **kw):  # NTFS takes 255 characters, the list 255 bytes
        got = real(runner, req, **kw)
        if req.get('op') == 'copy':
            got['partials'] = [p.replace('face', '\u6a21' * 78) for p in got['partials']]
        return got

    monkeypatch.setattr(lib, '_op', long_names)
    plan = lib.backup_plan([sha_of(world.face), sha_of(world.other)])
    assert 'too long' in plan['items'][0]['refusal'] and plan['items'][1]['included']


def test_a_backup_that_could_not_be_read_at_first_is_found_later(world, monkeypatch):
    world.ready()
    assert world.backup(world.face, world.other)['ok']
    for name in (backups.STORE_NAME, backups.STORE_NAME + '.bak'):
        (world.tmp / 'data' / name).unlink()
    real, other = backups.read_manifest, sha_of(world.other)
    with monkeypatch.context() as m:
        m.setattr(backups, 'read_manifest', lambda f: fail() if f.endswith(other[:16]) else real(f))
        lib = world.open()
        scan_and_wait(lib)
        hash_and_wait(lib)
        assert world.item(world.face)['status'] == 'unchecked' and world.item(world.other)['status'] == 'none'
    lib.backup_check()  # the check of all of them reads what is on the drive again
    assert wait_action(lib)['last']['ok']
    assert {world.item(p)['status'] for p in (world.face, world.other)} == {'backed_up'}


def test_the_list_says_where_a_backup_came_from(world):
    lib = world.ready()
    world.backup(world.face)
    origin = world.item(world.face)['origin']
    assert origin == {'side': 'win', 'path': str(world.face)} and world.item(world.other)['origin'] is None
    assert lib.backup_list()['items']


def test_a_check_writes_the_list_once_and_keeps_what_it_did_before_a_stop(world, monkeypatch):
    lib = world.ready()
    world.backup(world.face, world.other)
    writes, real = [], lib._backups.put_many
    monkeypatch.setattr(lib._backups, 'put_many', lambda bid, items: (writes.append(len(items)), real(bid, items)))
    assert world.check()['ok'] and writes == [2]
    before = {p: world.item(p)['checked_at'] for p in (world.face, world.other)}
    check, seen = backups._check_item, []

    def second_stops(*a):
        seen.append(1)
        if len(seen) == 2:
            raise OSError(errno.EIO, 'gone')
        return check(*a)

    monkeypatch.setattr(backups, '_check_item', second_stops)
    assert not world.check()['ok']
    assert sum(world.item(p)['checked_at'] > t for p, t in before.items()) == 1


def test_reading_the_drive_never_replaces_a_record_made_meanwhile(world, monkeypatch):
    lib = world.ready()
    world.backup(world.other)
    real = backups.read_manifests

    def slow(path):
        found = real(path)
        with monkeypatch.context() as m:  # a backup that does not finish, between the look and the write
            m.setattr(backups, 'read_manifests', real)
            m.setattr(backups, '_flush', fail)
            assert world.backup(world.face)['code'] == 'unconfirmed'
        return real(path) or found

    with monkeypatch.context() as m:
        m.setattr(backups, 'read_manifests', slow)
        backups._learn(lib, backups.current_place(lib))
    assert world.item(world.face)['status'] == 'unconfirmed' and world.item(world.other)['status'] == 'backed_up'
