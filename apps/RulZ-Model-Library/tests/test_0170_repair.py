"""0.17.0: repair a file flagged "Changed on disk" from a healthy copy (docs/contract.md, "0.17.0").

F = the damaged file, D = the healthy copy, E = the SHA-256 F should have, X = the one the re-check found. Whatever
happens in a test, its Lab looks at the end: D is as it was, F's damaged bytes still exist, the side file is unchanged.
The WSL side runs the real helper as a process of this machine; kills are real processes that end (repair_crash.py)."""
import errno
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import backups, batch, fsops, inbox, repairs, service, wsl, wslhost
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library, PlanChanged

import repair_crash
from repair_crash import BAD, GOOD, MTIME_NS, sha
from test_fileops_service import hash_and_wait, log_lines, no_real_detection, scan_and_wait, wait_action, \
    wait_until  # noqa: F401

IS_WIN = sys.platform.startswith('win')
POSIX_ONLY = pytest.mark.skipif(IS_WIN, reason='the real helper, links and forced POSIX renames')
E, X = sha(GOOD), sha(BAD)
SCRIPT = Path(repair_crash.__file__)


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, ns=(MTIME_NS, MTIME_NS))
    return path


def damage(path: Path) -> None:
    """Other contents at the same size and time, in the same file."""
    with open(path, 'r+b') as f:
        f.write(BAD)
    os.utime(path, ns=(MTIME_NS, MTIME_NS))


class Lab:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.mp = tmp_path, monkeypatch
        self.f = put(tmp_path / 'models' / 'loras' / 'face.safetensors', GOOD)
        self.side_file = put(self.f.with_name('face.json'), b'{"note": 1}')
        self.d = put(tmp_path / 'more' / 'copy.safetensors', GOOD)
        self.hold = {'win': Path(os.environ['RULZ_ML_HOLDING_WIN']), 'wsl': Path(os.environ['RULZ_ML_HOLDING_WSL'])}
        self.side = 'win'
        self.roots = [Root('win-a', 'Models A', 'win', str(tmp_path / 'models'), 'custom'),
                      Root('win-b', 'Models B', 'win', str(tmp_path / 'more'), 'comfyui')]
        self.lib = None
        self.d_kept = True  # a test that spoils D itself turns this off

    @property
    def key(self) -> str:
        return '%s:%s' % (self.side, self.f)

    @property
    def donor(self) -> str:
        return 'lib:%s:%s' % (self.side, self.d)

    def open(self, **kw):
        lock = kw.pop('lock', True)
        if self.lib is not None:
            s = self.lib.settings()
            kw = dict({'backup_path': s.backup_path, 'backup_id': s.backup_id}, **kw)
            self.lib.close()
        self.lib = Library(Settings(roots=self.roots, hash_auto=kw.pop('hash_auto', False), **kw),
                           data_dir=self.tmp / 'data', allow_index_rebuild=lock)
        wait_until(self.lib._ready.is_set)
        wait_until(lambda: not self.lib.action_status()['running'])
        return self.lib

    def flagged(self, **kw):
        """A library in which a real re-check found F changed."""
        lib = self.open(**kw)
        scan_and_wait(lib)
        hash_and_wait(lib)
        damage(self.f)
        lib.verify_again(self.key)
        wait_until(lambda: (lib.file(self.key)['verify'] or {}).get('state') == 'changed'
                   and not lib.verify_status()['running'])
        assert lib.file(self.key)['sha256'] == E and lib._index.get_verify(self.side, str(self.f))['found'] == X
        return lib

    def start(self, donor=None):
        plan = self.lib.repair_plan(self.key, donor or self.donor)
        assert plan['ok'], plan
        self.lib.repair(self.key, donor or self.donor, plan['fingerprint'])

    def repair(self, donor=None) -> dict:
        self.start(donor)
        return wait_action(self.lib)['last']

    def row(self) -> dict:
        return self.lib.file(self.key)

    def held(self) -> list:
        return [e for e in self.lib.held() if e['reason'] == 'repair']

    def held_files(self) -> list:
        return [p for h in self.hold.values() if h.exists() for p in h.glob('*/*') if p.is_file()]

    def partials(self) -> list:
        return [p for p in self.f.parent.iterdir() if fsops.PARTIAL.search(p.name)]

    # what must be true

    def is_repaired(self) -> None:
        assert self.f.read_bytes() == GOOD and self.f.stat().st_mtime_ns == MTIME_NS and self.f.stat().st_nlink == 1
        assert self.partials() == [] and [p.read_bytes() for p in self.held_files()] == [BAD]
        r = self.row()
        assert r['sha256'] == E and r['verify']['state'] == 'ok' and 'changed on disk' not in r['flags']
        [h] = self.held()
        assert h['state'] == 'held' and h['check_pending'] and h['expires_at'] is None and not h['problem']
        assert not self.lib._repairs and self.lib.repair_open() == [] and not self.lib._hash._blocked

    def is_untouched(self) -> None:
        """F as it was, still flagged, nothing in Holding, no staged copy, no open repair."""
        assert self.f.read_bytes() == BAD and self.f.stat().st_mtime_ns == MTIME_NS
        assert self.partials() == [] and self.held_files() == []
        assert not self.lib._repairs and not self.lib._hash._blocked
        self.is_flagged()

    def is_flagged(self) -> None:
        r = self.row()
        assert r is not None and r['sha256'] == E and r['verify']['state'] == 'changed'
        assert 'changed on disk' in r['flags']

    def nothing_lost(self) -> None:
        places = [p for p in self.tmp.rglob('*') if p.is_file() and not p.is_symlink()]
        assert any(p.stat().st_size == len(BAD) and p.read_bytes() == BAD for p in places)
        assert self.side_file.read_bytes() == b'{"note": 1}'
        if self.d_kept:
            assert self.d.read_bytes() == GOOD and self.d.stat().st_mtime_ns == MTIME_NS


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(fsops, 'FREE_MARGIN', 0)
    monkeypatch.setattr(backups, 'same_drive', lambda *a: False)
    w = Lab(tmp_path, monkeypatch)
    yield w
    if w.lib is not None:
        w.lib.close()
        w.nothing_lost()


@pytest.fixture
def wsl_lab(lab, monkeypatch):
    """The same with every file on the WSL side, handled by the real helper process."""
    if IS_WIN:
        pytest.skip('the real helper runs on POSIX paths')
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-B', str(wsl.AGENT), *args])
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda settings, cancel=None: 'Ubuntu'))
    monkeypatch.setattr(wslhost, 'distro_disk', lambda d: None)
    lab.side = 'wsl'
    lab.roots = [Root('wsl-a', 'Models A', 'wsl', str(lab.tmp / 'models'), 'custom'),
                 Root('wsl-b', 'Models B', 'wsl', str(lab.tmp / 'more'), 'comfyui')]
    return lab


@pytest.fixture(params=['native', 'links'])
def renames(request, monkeypatch):
    """Both ways a file is renamed without overwriting: the system call, and link + unlink."""
    if request.param == 'links':
        if IS_WIN:
            pytest.skip('Windows has one way')

        def unsupported(src, dst):
            raise fsops._Unsupported()
        monkeypatch.setattr(fsops, '_renameat2_noreplace', unsupported)
    return request.param


def on_rename(monkeypatch, act):
    """act(n, src, dst) before every rename of the short part (n = 1: the hold, 2: the staged copy)."""
    real, seen = fsops._rename_patient, [0]

    def rename(src, dst):
        seen[0] += 1
        act(seen[0], src, dst)
        return real(src, dst)

    monkeypatch.setattr(fsops, '_rename_patient', rename)
    return lambda: monkeypatch.setattr(fsops, '_rename_patient', real)


def half_way(lab) -> dict:
    """An open repair: F is in Holding, the staged copy waits, and the app got no answer."""
    real = fsops._repair_place

    def lost(r, held):
        raise fsops.OpError('os', 'the answer was lost')
    lab.mp.setattr(fsops, '_repair_place', lost)
    last = lab.repair()
    lab.mp.setattr(fsops, '_repair_place', real)
    assert not last['ok'] and last['code'] == 'unclear' and not lab.f.exists()
    assert len(lab.partials()) == 1 and len(lab.held_files()) == 1
    [o] = lab.lib.repair_open()
    return o


# ---------------------------------------------------------------- a repair that works

def test_a_repair_puts_the_good_contents_in_place(lab, renames):
    lib = lab.flagged()
    assert [r['key'] for r in lib.problems() if r['repairable']] == [lab.key]
    got = lib.repair_donors(lab.key)
    assert got['ok'] and got['file'] == {'key': lab.key, 'name': 'face.safetensors', 'path': str(lab.f), 'side': 'win',
                                         'size': len(GOOD)}
    [d] = got['donors']
    assert set(d) == {'id', 'kind', 'path', 'source', 'side', 'status', 'warnings'}
    assert (d['id'], d['kind'], d['path'], d['source']) == (lab.donor, 'library', str(lab.d), 'Models B')
    plan = lib.repair_plan(lab.key, d['id'])
    assert plan['ok'] and plan['from'] == str(lab.d) and plan['target'] == str(lab.f)
    assert plan['holding'] == str(lab.hold['win']) and plan['size'] == len(GOOD) and len(plan['steps']) == 3
    lab.is_untouched()  # a plan changes nothing
    ino = lab.f.stat().st_ino
    lib.repair(lab.key, d['id'], plan['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'] and last['op'] == 'repair' and last['code'] == '' and 'If ComfyUI has this' in last['message']
    lab.is_repaired()
    [h] = lab.held()
    assert last['holding_id'] == h['id'] and lab.held_files()[0].stat().st_ino == ino
    journal = json.loads((lab.hold['win'] / (h['id'] + '.json')).read_text('utf-8'))
    assert journal['files'][0]['sha256'] == X and len(journal['files']) == 1
    scan_and_wait(lib)
    lab.is_repaired()
    [hist] = [x for x in lib.action_history() if x['op'] == 'repair']
    assert hist['result'] == 'done' and hist['from'] == str(lab.d) and hist['to'] == str(lab.f)
    assert not any(r['repairable'] for r in lib.problems())
    lib.start_verify()  # and a real re-check agrees
    wait_until(lambda: not lib.verify_status()['running'])
    lab.is_repaired()


@POSIX_ONLY
def test_the_same_on_the_wsl_side(wsl_lab):
    lab = wsl_lab
    lib = lab.flagged()
    os.chmod(lab.f, 0o640)
    assert lab.repair()['ok']
    lab.is_repaired()
    assert lab.f.stat().st_mode & 0o777 == 0o640
    scan_and_wait(lib)
    lab.is_repaired()


def test_the_phases_of_a_repair(lab):
    lab.flagged()
    seen = []
    real = lab.lib._run_one
    done = threading.Event()

    def watch():
        while not done.is_set():
            p = lab.lib.action_status()['phase']
            if p and (not seen or seen[-1] != p):
                seen.append(p)
    lab.mp.setattr(fsops, '_readinto', lambda f, b, p, r=fsops._readinto: (time.sleep(0.03), r(f, b, p))[1])
    on_rename(lab.mp, lambda *a: time.sleep(0.05))
    t = threading.Thread(target=watch)
    t.start()
    try:
        assert lab.repair()['ok'] and real
    finally:
        done.set()
        t.join()
    assert set(seen) <= {'check', 'copy', 'verify', 'place', 'record'}
    assert [p for p in ('check', 'copy', 'verify', 'place') if p in seen] == ['check', 'copy', 'verify', 'place']


def test_every_row_of_the_file_is_cleared(lab):
    """A link to F carries the flag too; it is not repaired itself, and is clean afterwards."""
    if IS_WIN:
        pytest.skip('making links needs rights on Windows')
    link = lab.f.with_name('link.safetensors')
    link.symlink_to(lab.f)
    lib = lab.flagged()
    lk = 'win:%s' % link
    assert 'changed on disk' in lib.file(lk)['flags']
    assert {r['key']: r['repairable'] for r in lib.problems()} == {lab.key: True, lk: False}
    got = lib.repair_donors(lk)
    assert not got['ok'] and got['refusal'] == repairs.LINK
    assert not lib.repair_plan(lk, lab.donor)['ok']
    with pytest.raises(ValueError, match='This is a link'):
        lib.repair(lk, lab.donor, 'x')
    lab.is_untouched()
    assert lab.repair()['ok']
    lab.is_repaired()
    assert lib.file(lk)['verify']['state'] == 'ok' and link.is_symlink()


@POSIX_ONLY
def test_f_became_a_link_after_the_plan(lab):
    lab.flagged()
    plan = lab.lib.repair_plan(lab.key, lab.donor)
    real = put(lab.tmp / 'elsewhere' / 'real.safetensors', BAD)
    os.unlink(lab.f)
    lab.f.symlink_to(real)
    with pytest.raises(ValueError):
        lab.lib.repair(lab.key, lab.donor, plan['fingerprint'])
    assert lab.f.is_symlink() and real.read_bytes() == BAD and not lab.lib.action_status()['running']


@POSIX_ONLY
def test_hard_links_are_named_and_keep_the_damaged_contents(lab):
    other = lab.f.with_name('second name.safetensors')
    os.link(lab.f, other)
    lib = lab.flagged()
    got = lib.repair_donors(lab.key)
    assert [d['path'] for d in got['donors']] == [str(lab.d)]  # the other name is the damaged file itself
    plan = lib.repair_plan(lab.key, lab.donor)
    assert any('2 names' in w and str(other) in w for w in plan['warnings'])
    assert lab.repair()['ok']
    assert lab.f.read_bytes() == GOOD and other.read_bytes() == BAD


# ---------------------------------------------------------------- the failure table

def test_f_or_d_changed_since_the_plan(lab):
    lib = lab.flagged()
    plan = lib.repair_plan(lab.key, lab.donor)
    d2 = lab.d.with_name('new')
    d2.write_bytes(GOOD)
    os.utime(d2, ns=(MTIME_NS, MTIME_NS))
    os.replace(d2, lab.d)  # the same contents, another file
    with pytest.raises(PlanChanged):
        lib.repair(lab.key, lab.donor, plan['fingerprint'])
    lab.is_untouched()
    assert not lib.action_status()['running']
    plan = lib.repair_plan(lab.key, lab.donor)
    os.utime(lab.f, ns=(MTIME_NS + 10 ** 10, MTIME_NS + 10 ** 10))
    with pytest.raises((PlanChanged, ValueError)):
        lib.repair(lab.key, lab.donor, plan['fingerprint'])
    assert lab.f.read_bytes() == BAD and not lab.partials() and not lab.held_files()
    os.utime(lab.f, ns=(MTIME_NS, MTIME_NS))
    lib.repair(lab.key, lab.donor, lib.repair_plan(lab.key, lab.donor)['fingerprint'])
    assert wait_action(lib)['last']['ok']
    lab.is_repaired()


def test_a_fingerprint_is_needed(lab):
    lib = lab.flagged()
    with pytest.raises(ValueError, match='Confirm the plan'):
        lib.repair(lab.key, lab.donor, None)
    with pytest.raises(PlanChanged):
        lib.repair(lab.key, lab.donor, 'something')
    lab.is_untouched()


@pytest.mark.parametrize('when', ['f', 'd'])
def test_f_or_d_changed_during_the_copy(lab, when):
    lab.flagged()
    real = fsops.copy_verify

    def copy(*a, **k):
        out = real(*a, **k)
        p = lab.f if when == 'f' else lab.d
        os.utime(p, ns=(MTIME_NS + 10 ** 10, MTIME_NS + 10 ** 10))
        return out

    lab.mp.setattr(fsops, 'copy_verify', copy)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'changed' and 'not touched' in last['message']
    os.utime(lab.f, ns=(MTIME_NS, MTIME_NS))
    os.utime(lab.d, ns=(MTIME_NS, MTIME_NS))
    lab.is_untouched()


def test_f_changed_after_the_copy(lab):
    lab.flagged()
    newer = b'n' * len(BAD)

    def swap(lib, rec, fresh=False, stop=False, real=repairs._swap):
        lab.f.rename(lab.f.with_name('kept.bin'))
        lab.f.write_bytes(newer)
        return real(lib, rec, fresh, stop)

    lab.mp.setattr(repairs, '_swap', swap)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'changed'
    assert lab.f.read_bytes() == newer and lab.partials() == [] and lab.held_files() == [] and not lab.lib._repairs


@pytest.mark.parametrize('side', ['win', 'wsl'])
def test_d_is_damaged_too(request, side):
    lab = request.getfixturevalue('lab' if side == 'win' else 'wsl_lab')
    lab.flagged()
    lab.d_kept = False
    damage(lab.d)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'repair-donor' and 'not touched' in last['message']
    assert 'Choose another healthy copy' in last['message'] and str(lab.d) in last['message']
    lab.is_untouched()


def test_no_room_is_refused_and_a_full_disk_leaves_nothing(lab):
    lab.flagged()
    with lab.mp.context() as m:
        m.setattr(fsops, 'free_bytes', lambda p: 10)
        assert 'free space' in lab.lib.repair_plan(lab.key, lab.donor)['refusal']
    real = fsops._readinto

    def full(f, buf, phase):
        if phase == 'copy':
            raise OSError(errno.ENOSPC, 'No space left on device')
        return real(f, buf, phase)

    lab.mp.setattr(fsops, '_readinto', full)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'os' and 'No space left' in last['message']
    lab.is_untouched()


@pytest.mark.parametrize('phase', ['check', 'copy', 'verify'])
def test_cancel_while_reading_or_copying(lab, phase):
    lab.flagged()
    real = fsops._readinto

    def readinto(f, buf, ph):
        if ph == phase:
            lab.lib.cancel_action()
        return real(f, buf, ph)

    lab.mp.setattr(fsops, '_readinto', readinto)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'cancelled'
    lab.is_untouched()


@pytest.mark.parametrize('side', ['win', 'wsl'])
def test_cancel_just_before_the_last_point_where_it_works(request, side):
    """The copy is complete and its answer is here; the record is not written yet."""
    lab = request.getfixturevalue('lab' if side == 'win' else 'wsl_lab')
    lab.flagged()
    real = Library._tracked_copy

    def tracked(self, *a, **k):
        out = real(self, *a, **k)
        assert out['result'] == 'staged' and len(lab.partials()) == 1
        self.cancel_action()
        return out

    lab.mp.setattr(Library, '_tracked_copy', tracked)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'cancelled' and repairs.NOT_TOUCHED in last['message']
    lab.is_untouched()


@pytest.mark.parametrize('side', ['win', 'wsl'])
def test_cancel_just_after_it_changes_nothing(request, side):
    lab = request.getfixturevalue('lab' if side == 'win' else 'wsl_lab')
    lab.flagged()
    real = repairs.RepairStore.put

    def store(self, rec):
        real(self, rec)
        lab.lib.cancel_action()

    lab.mp.setattr(repairs.RepairStore, 'put', store)
    assert lab.repair()['ok']
    lab.is_repaired()


def test_f_is_open_in_another_program(lab):
    lab.flagged()
    lab.mp.setattr(fsops, 'RETRY_PERMISSION', True)
    lab.mp.setattr(fsops, 'REPAIR_RETRY', 0.3)
    real, tries = fsops.rename_noreplace, []

    def rename(src, dst):
        if src == str(lab.f):
            tries.append(1)
            raise PermissionError(errno.EACCES, 'in use')
        return real(src, dst)

    lab.mp.setattr(fsops, 'rename_noreplace', rename)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'in-use' and 'Close the program that uses it' in last['message']
    assert repairs.IN_PLACE in last['message'] and len(tries) > 1
    lab.is_untouched()


def test_a_program_that_lets_go_in_time_is_waited_for(lab):
    lab.flagged()
    lab.mp.setattr(fsops, 'RETRY_PERMISSION', True)
    real, tries = fsops.rename_noreplace, []

    def rename(src, dst):
        if src == str(lab.f) and len(tries) < 3:
            tries.append(1)
            raise PermissionError(errno.EACCES, 'in use')
        return real(src, dst)

    lab.mp.setattr(fsops, 'rename_noreplace', rename)
    assert lab.repair()['ok']
    lab.is_repaired()


@pytest.mark.skipif(not IS_WIN, reason='only Windows refuses to rename an open file')
def test_f_really_open_on_windows(lab):
    lab.flagged()
    with open(lab.f, 'rb'):
        last = lab.repair()
    assert not last['ok'] and last['code'] == 'in-use'
    lab.is_untouched()


def test_another_file_takes_the_name(lab, renames):
    lab.flagged()

    def act(n, src, dst):
        if n == 2:
            lab.f.write_bytes(b'someone else')

    on_rename(lab.mp, act)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'name-taken' and last['holding_id']
    [kept] = lab.held_files()
    assert str(lab.f) in last['message'] and str(kept) in last['message']
    assert lab.f.read_bytes() == b'someone else' and kept.read_bytes() == BAD and lab.partials() == []
    assert not lab.lib._repairs and lab.held()[0]['expires_at'] is None
    scan_and_wait(lab.lib)
    assert lab.f.read_bytes() == b'someone else' and lab.row()['verify'] is None


def test_the_last_rename_fails_and_f_is_put_back(lab, renames):
    lab.flagged()

    def act(n, src, dst):
        if n == 2:
            raise OSError(errno.EIO, 'Input/output error')

    on_rename(lab.mp, act)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'os' and repairs.IN_PLACE in last['message']
    lab.is_untouched()
    scan_and_wait(lab.lib)
    lab.is_untouched()


def test_putting_it_back_fails_too(lab):
    lib = lab.flagged()

    def act(n, src, dst):
        if n >= 2:
            raise OSError(errno.EIO, 'Input/output error')

    undo = on_rename(lab.mp, act)
    last = lab.repair()
    undo()
    assert not last['ok'] and last['code'] == 'stuck'
    [part], [kept] = lab.partials(), lab.held_files()
    assert str(part) in last['message'] and str(kept) in last['message']
    assert part.read_bytes() == GOOD and kept.read_bytes() == BAD and not lab.f.exists()
    [o] = lib.repair_open()
    assert set(o) == {'id', 'name', 'path', 'held_path', 'state', 'text', 'can_try'}
    assert o['state'] == 'stuck' and o['held_path'] == str(kept) and str(part) in o['text'] and o['can_try']
    scan_and_wait(lib)
    lab.is_flagged()  # the scan did not find F, and still E and the flag are there
    lib.repair_try_again(o['id'])
    assert wait_action(lib)['last']['ok']
    lab.is_repaired()


@pytest.mark.parametrize('side', ['win', 'wsl'])
@pytest.mark.parametrize('done', [False, True])
def test_no_answer_from_the_last_step(request, side, done):
    """The helper stops answering: before the step, or after all of it."""
    lab = request.getfixturevalue('lab' if side == 'win' else 'wsl_lab')
    lib = lab.flagged()
    real = Library._op

    def op(self, s, req, *a, **k):
        if req['op'] == 'repair-swap':
            if done:
                real(self, s, req, *a, **k)
            raise service.OpFailed('timeout', 'The WSL helper stopped answering')
        return real(self, s, req, *a, **k)

    with lab.mp.context() as m:
        m.setattr(Library, '_op', op)
        last = lab.repair()
    assert not last['ok'] and last['code'] == 'unclear' and 'no clear answer' in last['message']
    assert 'epaired from' not in last['message'] and 'nothing was changed' not in last['message'].lower()
    [o] = lib.repair_open()
    assert o['state'] == 'unclear' and len(lab.partials()) == (0 if done else 1)
    scan_and_wait(lib)
    [o] = lib.repair_open()
    lab.is_flagged()
    lib.repair_try_again(o['id'])
    last = wait_action(lib)['last']
    assert last['ok'] and last['op'] == 'repair', last
    lab.is_repaired()


@POSIX_ONLY
@pytest.mark.parametrize('when', ['before', 'after'])
@pytest.mark.parametrize('k', [1, 3, 5, 7])
def test_the_wsl_helper_is_killed_in_the_last_step(wsl_lab, k, when):
    lab = wsl_lab
    lib = lab.flagged()
    with lab.mp.context() as m:
        m.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-B', str(SCRIPT), 'agent', str(k), when,
                                                              str(wsl.AGENT), *args])
        last = lab.repair()
    assert not last['ok'] and last['code'] == 'unclear', last
    lab.nothing_lost()
    [o] = lib.repair_open()
    scan_and_wait(lib)
    lab.is_flagged()
    lib.repair_try_again(o['id'])
    assert wait_action(lib)['last']['ok']
    lab.is_repaired()
    scan_and_wait(lib)
    lab.is_repaired()


# ---------------------------------------------------------------- what the first read of F says

def test_f_reads_correctly_now(lab):
    lib = lab.flagged()
    plan = lib.repair_plan(lab.key, lab.donor)
    keep = put(lab.tmp / 'kept' / 'x', BAD)
    with open(lab.f, 'r+b') as f:
        f.write(GOOD)
    os.utime(lab.f, ns=(MTIME_NS, MTIME_NS))
    lib.repair(lab.key, lab.donor, plan['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'] and last['code'] == 'healthy' and 'nothing was changed' in last['message']
    assert lab.partials() == [] and lab.held_files() == [] and lab.row()['verify']['state'] == 'ok' and keep.exists()


def test_a_read_from_memory_is_no_proof(lab):
    lib = lab.flagged()
    real = fsops._read_from_disk
    lab.mp.setattr(fsops, '_read_from_disk', lambda *a, **k: (E, False))
    last = lab.repair()
    lab.mp.setattr(fsops, '_read_from_disk', real)
    assert last['ok'] and last['code'] == 'healthy' and 'may have come from memory' in last['message']
    lab.is_untouched()  # the flag stays
    copy = fsops.copy_verify
    lab.mp.setattr(fsops, 'copy_verify', lambda *a, **k: dict(copy(*a, **k), uncached=False))
    last = lab.repair()
    assert last['ok'] and 'may have come from memory' in last['message'] and lib
    lab.is_repaired()


def test_f_reads_differently_each_time(lab):
    lab.flagged()
    with open(lab.f, 'r+b') as f:
        f.seek(30000)
        f.write(b'?')
    os.utime(lab.f, ns=(MTIME_NS, MTIME_NS))
    put(lab.tmp / 'kept' / 'x', BAD)
    last = lab.repair()
    assert not last['ok'] and last['code'] == 'unstable' and 'memory or the drive' in last['message']
    assert lab.partials() == [] and lab.held_files() == []
    lab.is_flagged()


# ---------------------------------------------------------------- the app is killed (real processes)

def child(base: Path, *args) -> subprocess.CompletedProcess:
    env = dict(os.environ, RULZ_ML_HOLDING_WIN=str(base / 'holding'), HOME=str(base), USERPROFILE=str(base))
    return subprocess.run([sys.executable, '-B', str(SCRIPT), args[0], str(base), *map(str, args[1:])], env=env,
                          capture_output=True, text=True, timeout=120, cwd=str(base))


def check_after(base: Path, started: bool) -> None:
    """Start again, look, scan everything: repaired when the record was written, else as it was."""
    p = child(base, 'recover')
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.splitlines()[-1])
    f = base / 'models' / 'loras' / 'face.safetensors'
    assert (base / 'more' / 'copy.safetensors').read_bytes() == GOOD and f.with_name('face.json').read_bytes() == b'{}'
    kept = [x for x in (base / 'holding').glob('*/*')]
    assert out['sha'] == E and out['open'] == [] and not out['record'] and out['blocked'] == 0, out
    if f.read_bytes() == GOOD:
        assert started and [k.read_bytes() for k in kept] == [BAD] and out['verify'] == 'ok', out
        assert 'changed on disk' not in out['flags'] and f.stat().st_mtime_ns == MTIME_NS and f.stat().st_nlink == 1
        assert sorted(os.listdir(f.parent)) == ['face.json', 'face.safetensors']
        [h] = out['held']
        assert h['state'] == 'held' and h['check_pending'] and h['expires_at'] is None and not h['problem']
    else:  # ended before the record was written: F was not touched, the flag is there
        assert not started and f.read_bytes() == BAD and kept == [] and out['verify'] == 'changed', out


@pytest.mark.parametrize('when', ['before', 'after'])
@pytest.mark.parametrize('how', ['native', pytest.param('links', marks=POSIX_ONLY)])
def test_the_app_is_killed_at_every_step(tmp_path, how, when):
    """One real process per step: every rename, link, unlink, folder, replaced file (record and journals) and index
    write of the whole action, ended before and after it; then the app starts again."""
    ends, k = [], 0
    while True:
        k += 1
        base = tmp_path / str(k)
        base.mkdir()
        p = child(base, 'run', k, when, how)
        assert p.returncode in (0, 9), p.stderr[-3000:]
        store = base / 'data' / 'repairs.json'
        started = p.returncode == 0 or (store.exists() and bool(json.loads(store.read_text('utf-8'))['repairs'])) \
            or (base / 'models' / 'loras' / 'face.safetensors').read_bytes() == GOOD
        ends.append(started)
        check_after(base, started)
        if p.returncode == 0:
            break
    assert k > (10 if IS_WIN else 15) and not ends[0] and ends[-1]


@POSIX_ONLY
@pytest.mark.parametrize('how', ['native', 'links'])
def test_the_last_step_is_killed_twice_at_every_call(tmp_path, how):
    """fsops repair-swap alone, with every flush too: ended, run again and ended again, then run to its end."""
    p = child(tmp_path, 'swap', how)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert int(p.stdout.splitlines()[-1]) > 100


# ---------------------------------------------------------------- the next start

def test_a_start_finishes_the_repair_before_the_first_scan(lab):
    lab.flagged()
    half_way(lab)
    order = []
    real_look, real_scan = repairs._look, Library._scan_worker
    lab.mp.setattr(repairs, '_look', lambda *a, **k: (order.append('look'), real_look(*a, **k))[1])
    lab.mp.setattr(Library, '_scan_worker', lambda self, *a, **k: (order.append('scan'), real_scan(self, *a, **k))[1])
    lib = lab.open(hash_auto=True)
    scan_and_wait(lib)
    assert order[0] == 'look' and 'scan' in order
    lab.is_repaired()
    assert [h['result'] for h in lib.action_history() if h['op'] == 'repair'][0] == 'done'


def test_a_start_with_f_put_back_by_hand(lab):
    """The user put the damaged file back: it stays, with E and the flag, also when a scan came in between with X."""
    lab.flagged()
    half_way(lab)
    [kept] = lab.held_files()
    lab.lib.close()
    os.rename(kept, lab.f)
    from rulz_model_library.index import Index
    ix = Index(lab.tmp / 'data' / 'index.sqlite')
    r = ix.get(lab.key)
    ix.set_hash('win', r['real_path'], X, r['size'], r['mtime'])  # what an older version of the app would do
    ix.close()
    lab.open()
    lab.is_untouched()
    scan_and_wait(lab.lib)
    lab.is_untouched()


def test_a_start_that_cannot_reach_the_folder_keeps_everything(lab):
    lab.flagged()
    half_way(lab)
    lab.lib.close()
    away = lab.tmp / 'unplugged'
    os.rename(lab.f.parent, away)
    lib = lab.open()
    [o] = lib.repair_open()
    assert o['state'] == 'unreachable' and 'cannot be reached' in o['text']
    scan_and_wait(lib)
    lab.is_flagged()
    os.rename(away, lab.f.parent)
    lib.repair_try_again(o['id'])
    assert wait_action(lib)['last']['ok']
    lab.is_repaired()


@POSIX_ONLY
def test_a_start_without_wsl_keeps_the_rows_and_the_record(wsl_lab):
    lab = wsl_lab
    lab.flagged()
    with lab.mp.context() as m:
        m.setattr(repairs, '_swap', lambda *a, **k: (_ for _ in ()).throw(service.OpFailed('timeout', 'gone')))
        assert lab.repair()['code'] == 'unclear'
    for distro in ('', 'Debian'):
        lab.mp.setattr(Library, '_auto_distro', staticmethod(lambda settings, cancel=None, d=distro: d))
        lib = lab.open()
        [o] = lib.repair_open()
        assert o['state'] == 'unreachable' and ('WSL' in o['text'])
        assert lib._index.get(lab.key)['sha256'] == E
    lab.mp.setattr(Library, '_auto_distro', staticmethod(lambda settings, cancel=None: 'Ubuntu'))
    lab.open()
    lab.is_repaired()


def test_another_drive_at_the_same_letter_is_not_touched(lab):
    lab.mp.setattr(repairs, 'volume', lambda folder: 7)
    lab.flagged()
    half_way(lab)
    lab.mp.setattr(repairs, 'volume', lambda folder: 8)
    lib = lab.open()
    [o] = lib.repair_open()
    assert o['state'] == 'unreachable' and 'another drive' in o['text'] and not lab.f.exists()
    lab.mp.setattr(repairs, 'volume', lambda folder: 7)
    lab.open()
    lab.is_repaired()


def test_the_index_is_built_new_before_the_next_start(lab):
    """No row shows the file: the repair waits for the scan, then the new row gets E and a good result."""
    lab.flagged()
    half_way(lab)
    lab.lib.close()
    for p in (lab.tmp / 'data').glob('index.sqlite*'):
        p.unlink()
    lib = lab.open()
    [o] = lib.repair_open()
    assert o['state'] == 'repaired' and 'rescan its folder' in o['text'] and lab.f.read_bytes() == GOOD
    scan_and_wait(lib)
    lab.is_repaired()


def test_the_source_is_gone_from_the_settings(lab):
    """A settings file from elsewhere without the source: the files are finished, and there is no row to correct."""
    lab.flagged()
    half_way(lab)
    lab.lib.close()
    lab.roots = lab.roots[1:]
    from rulz_model_library.index import Index
    ix = Index(lab.tmp / 'data' / 'index.sqlite')
    ix.delete_side('win')
    ix.close()
    lib = lab.open()
    assert lab.f.read_bytes() == GOOD and lib.repair_open() == [] and not lib._repairs


def test_the_staged_copy_went_bad_before_the_next_start(lab):
    lab.flagged()
    half_way(lab)
    [part] = lab.partials()
    lab.lib.close()
    damage(part)
    lab.open()
    lab.is_untouched()
    last = [h for h in lab.lib.action_history() if h['op'] == 'repair'][0]
    assert last['result'] == 'failed' and 'does not read correctly' in last['reason']


def test_another_file_has_the_name_at_the_next_start(lab):
    lab.flagged()
    half_way(lab)
    lab.lib.close()
    lab.f.write_bytes(b'someone else')
    lib = lab.open()
    assert lab.f.read_bytes() == b'someone else' and [p.read_bytes() for p in lab.held_files()] == [BAD]
    assert not lib._repairs and lab.partials() == []


def test_no_lock_no_repair_and_no_recovery(lab):
    lab.flagged()
    half_way(lab)
    lib = lab.open(lock=False)
    [o] = lib.repair_open()
    assert not o['can_try'] and not lab.f.exists() and len(lab.partials()) == 1
    with pytest.raises(ValueError, match='Another copy of the app'):
        lib.repair_try_again(o['id'])
    with pytest.raises(ValueError, match='Another copy of the app'):
        lib.repair_stop(o['id'])
    lab.open()
    lab.is_repaired()
    lab.open(lock=False)
    assert 'Another copy' in lab.lib.repair_donors(lab.key)['refusal']


# ---------------------------------------------------------------- the record

@pytest.mark.parametrize('raw', [b'{"version": 1, "repairs": [', b'{"version": 2, "repairs": []}',
                                 b'{"version": 1, "repairs": [{"id": "x"}]}', b'[]'])
def test_a_damaged_or_newer_record_file_is_kept(lab, raw):
    lab.flagged()
    lab.lib.close()
    path = lab.tmp / 'data' / 'repairs.json'
    path.write_bytes(raw)
    lib = lab.open()
    [n] = [n for n in lib.notices() if n['id'] == 'repairs-problem']
    assert n['kind'] == 'warn' and n['state'] == 'damaged' and n['detail']
    got = lib.repair_donors(lab.key)
    assert not got['ok'] and 'no repair can start' in got['refusal'] and got['donors'] == []
    with pytest.raises(ValueError, match='no repair can start'):
        lib.repair(lab.key, lab.donor, 'x')
    assert path.read_bytes() == raw
    lab.is_untouched()


def test_a_record_that_cannot_be_written_stops_the_repair(lab):
    lab.flagged()

    def full(path, raw):
        raise OSError(errno.ENOSPC, 'No space left on device')
    lab.mp.setattr(repairs.config, '_write_atomic', full)
    last = lab.repair()
    assert not last['ok'] and 'could not be saved' in last['message'] and repairs.NOT_TOUCHED in last['message']
    lab.is_untouched()


def test_an_error_before_the_record_removes_the_staged_copy(lab):
    lab.flagged()
    lab.mp.setattr(repairs, 'volume', lambda folder: 1 / 0)
    last = lab.repair()
    assert not last['ok'] and repairs.NOT_TOUCHED in last['message']
    lab.is_untouched()


def test_the_record_is_on_the_disk_before_f_is_touched(lab):
    lab.flagged()
    seen = []

    def act(n, src, dst):
        [r] = json.loads((lab.tmp / 'data' / 'repairs.json').read_text('utf-8'))['repairs']
        seen.append((n, r['expected'], r['found'], r['path'], Path(r['partial']).exists()))

    on_rename(lab.mp, act)
    assert lab.repair()['ok']
    assert seen == [(1, E, X, str(lab.f), True), (2, E, X, str(lab.f), True)]


@pytest.mark.parametrize('name', ['put_verify', 'forget_pickle'])
def test_the_library_list_cannot_be_written(lab, name):
    from rulz_model_library.index import Index
    lib = lab.flagged()
    with lab.mp.context() as m:
        def broken(self, *a, **k):
            raise OSError(errno.EIO, 'Input/output error')
        m.setattr(Index, name, broken)
        last = lab.repair()
    assert not last['ok'] and last['code'] == 'index' and 'is repaired' in last['message']
    [o] = lib.repair_open()
    assert o['state'] == 'index' and lab.f.read_bytes() == GOOD
    lib.repair_try_again(o['id'])
    assert wait_action(lib)['last']['ok']
    lab.is_repaired()


# ---------------------------------------------------------------- while a repair is open

def test_nothing_else_acts_on_the_file(lab):
    lib = lab.flagged()
    o = half_way(lab)
    with pytest.raises(ValueError, match='not finished'):
        lib.accept_new_contents(lab.key)
    with pytest.raises(ValueError, match='not finished'):
        lib.verify_again(lab.key)
    with pytest.raises(ValueError, match='not finished'):
        lib.start_hashing([lab.key])
    for op, kw in (('rename', {'new_name': 'x.safetensors'}), ('delete', {}),
                   ('move', {'root_id': 'win-b', 'folder': ''})):
        plan = lib.plan_action(op, key=lab.key, **kw)
        assert not plan['ok'] and 'not finished' in plan['refusal'], op
    assert not lib.repair_donors(lab.key)['ok'] and 'not finished' in lib.repair_donors(lab.key)['refusal']
    assert [r['repairable'] for r in lib.problems() if r['key'] == lab.key] == [False]
    for call in (lib.request_index_rebuild, lambda: lib.remove_root('win-a'),
                 lambda: lib.set_root_enabled('win-a', False),
                 lambda: lib.update_settings(roots=[r for r in lab.roots if r.id != 'win-a'])):
        with pytest.raises(ValueError, match='not finished'):
            call()
    [entry] = lab.held()
    for op in ('restore', 'empty'):
        plan = lib.plan_action(op, entry=entry['entry'])
        assert not plan['ok'] and 'belongs to a repair' in plan['refusal'], op
    lib.start_verify()
    wait_until(lambda: not lib.verify_status()['running'])
    hash_and_wait(lib)
    scan_and_wait(lib)
    lab.is_flagged()
    assert len(lab.held_files()) == 1 and [x['id'] for x in lib.repair_open()] == [o['id']]
    lib.repair_try_again(o['id'])
    assert wait_action(lib)['last']['ok']
    lab.is_repaired()
    with pytest.raises(ValueError, match='not open any more'):
        lib.repair_try_again(o['id'])


def test_accept_is_refused_while_a_repair_runs(lab):
    lib = lab.flagged()
    got = []

    def act(n, src, dst):
        try:
            lib.accept_new_contents(lab.key)
        except ValueError as e:
            got.append(str(e))

    on_rename(lab.mp, act)
    assert lab.repair()['ok']
    assert len(got) == 2 and all('running' in g for g in got)
    lab.is_repaired()
    with pytest.raises(ValueError, match='no changed'):
        lib.accept_new_contents(lab.key)


def test_accept_after_a_crash_is_refused_until_it_is_finished(lab):
    lab.flagged()
    half_way(lab)
    lab.mp.setattr(repairs, 'volume', lambda folder: 1)
    lab.lib.close()
    with lab.mp.context() as m:
        m.setattr(repairs, '_unreachable', lambda lib, rec: 'the drive is away')
        lib = lab.open()
        with pytest.raises(ValueError, match='not finished'):
            lib.accept_new_contents(lab.key)
        scan_and_wait(lib)
        lab.is_flagged()
    lab.open()
    lab.is_repaired()


def test_accept_still_works_on_its_own_and_leaves_the_status_alone(lab):
    lib = lab.flagged()
    before = lib.action_status()
    assert lib.accept_new_contents(lab.key)['ok']
    assert lab.row()['sha256'] == X and lib.action_status() == before


def test_a_hash_click_never_replaces_the_expected_one(lab):
    lib = lab.flagged()
    hash_and_wait(lib, [lab.key])
    hash_and_wait(lib)
    lab.is_untouched()


# ---------------------------------------------------------------- giving it up

def test_stop_names_everything_and_keeps_the_damaged_file(lab):
    lib = lab.flagged()
    o = half_way(lab)
    [kept] = lab.held_files()
    lib.repair_stop(o['id'])
    last = wait_action(lib)['last']
    assert last['ok'] and str(kept) in last['message'] and E in last['message'] and 'not there' in last['message']
    [part] = lab.partials()  # nothing has the name of the file: the good copy stays, and the user is told how to use it
    assert part.read_bytes() == GOOD and 'copy is at %s. To use it, rename it to face.safet' % part in last['message']
    assert kept.read_bytes() == BAD and not lib._repairs and not lib._hash._blocked
    scan_and_wait(lib)
    assert lab.row() is None
    [entry] = lab.held()
    plan = lib.plan_action('restore', entry=entry['entry'])
    assert plan['ok'], plan
    lib.restore(entry['entry'])
    assert wait_action(lib)['last']['ok'] and lab.f.read_bytes() == BAD


def test_stop_keeps_the_copy_when_it_is_all_there_is(lab):
    lib = lab.flagged()
    o = half_way(lab)
    [kept], [part] = lab.held_files(), lab.partials()
    away = lab.tmp / 'taken away'
    os.rename(kept, away)
    lib.repair_stop(o['id'])
    last = wait_action(lib)['last']
    assert last['ok'] and str(part) in last['message'] and part.read_bytes() == GOOD


def test_stop_without_a_look_names_the_places(lab):
    lib = lab.flagged()
    o = half_way(lab)
    [part] = lab.partials()
    lab.mp.setattr(repairs, '_unreachable', lambda lib, rec: 'the drive is away')
    lib.repair_stop(o['id'])
    last = wait_action(lib)['last']
    assert last['ok'] and all(str(p) in last['message'] for p in (part, lab.f, lab.hold['win']))
    assert part.exists() and len(lab.held_files()) == 1


# ---------------------------------------------------------------- Holding

def test_the_damaged_file_is_never_emptied_automatically(lab):
    lab.flagged(holding_days=1)
    assert lab.repair()['ok']
    [h] = lab.held()
    journal = lab.hold['win'] / (h['id'] + '.json')
    for pending in (True, False):  # also when something says the check is done
        j = json.loads(journal.read_text('utf-8'))
        j.update(held_at=time.time() - 90 * 86400, check_pending=pending)
        journal.write_text(json.dumps(j), 'utf-8')
        lab.mp.setattr(Library, 'AUTO_EMPTY', True)
        lib = lab.open(holding_days=1)
        for t in threading.enumerate():
            if 'auto-empty' in t.name:
                t.join(20)
        lib._auto_empty()
        assert [p.read_bytes() for p in lab.held_files()] == [BAD] and lab.held()[0]['expires_at'] is None
        [plan] = lib.plan_empty_entries([h['entry']], empty_all=True)
        assert not plan['ok'] and plan['refusal'] == repairs.EMPTY_ALL
    plan = lib.plan_action('empty', entry=h['entry'])
    assert plan['ok'] and repairs.EMPTY_WARNING in plan['warnings']
    put(lab.tmp / 'kept' / 'x', BAD)
    lib.empty([h['entry']])
    assert wait_action(lib)['last']['ok'] and lab.held_files() == [] and lab.f.read_bytes() == GOOD


# ---------------------------------------------------------------- where a healthy copy can come from

def test_donors_in_order_and_the_ones_that_do_not_count(lab):
    put(lab.f.with_name('again.safetensors'), GOOD)
    put(lab.tmp / 'hf' / 'c.safetensors', GOOD)
    put(lab.tmp / 'off' / 'e.safetensors', GOOD)
    other = put(lab.f.with_name('damaged too.safetensors'), GOOD)
    lab.roots += [Root('win-hf', 'Cache', 'win', str(lab.tmp / 'hf'), 'hf_cache'),
                  Root('win-off', 'Off', 'win', str(lab.tmp / 'off'), 'custom')]
    lib = lab.flagged()
    damage(other)
    lib.verify_again('win:%s' % other)
    wait_until(lambda: (lib.file('win:%s' % other)['verify'] or {}).get('state') == 'changed')
    lib.verify_again('win:%s' % lab.d)
    wait_until(lambda: (lib.file('win:%s' % lab.d)['verify'] or {}).get('state') == 'ok')
    lib.set_root_enabled('win-off', False)
    names = [Path(d['path']).name for d in lib.repair_donors(lab.key)['donors']]
    # checked first, then the others, the Hugging Face cache last; never a flagged file or a source that is off
    assert names[0] == 'copy.safetensors' and names[1] == 'again.safetensors'
    assert set(names[2:]) <= {'c.safetensors'} and 'damaged too.safetensors' not in names


def test_no_healthy_copy_at_all(lab):
    lib = lab.flagged()
    lab.d_kept = False
    lab.d.unlink()
    scan_and_wait(lib)
    got = lib.repair_donors(lab.key)
    assert got['ok'] and got['donors'] == [] and 'No healthy copy was found' in got['none_text']
    assert 'No backup folder is chosen' in got['none_text']
    assert not lib.repair_plan(lab.key, lab.donor)['ok']


def test_a_dangerous_pickle_is_used_with_a_warning(lab):
    lib = lab.flagged()
    real = batch.problem_flags
    lab.mp.setattr(batch, 'problem_flags', lambda l, r, *a: real(l, r, *a) + ['unsafe pickle'])
    [d] = lib.repair_donors(lab.key)['donors']
    assert d['warnings'] and lib.repair_plan(lab.key, d['id'])['warnings'] == d['warnings']
    lab.mp.setattr(batch, 'problem_flags', lambda l, r, *a: real(l, r, *a) + ['damaged?'])
    assert lib.repair_donors(lab.key)['donors'] == []


def with_backup(lab):
    """F's contents are backed up; then the other copy goes and F is damaged."""
    lib = lab.open()
    scan_and_wait(lib)
    hash_and_wait(lib)
    usb = lab.tmp / 'usb'
    usb.mkdir()
    lib.set_backup_folder(str(usb))
    lib.backup_run([E], lib.backup_plan([E])['fingerprint'])
    assert wait_action(lib)['last']['ok']
    lab.d_kept = False
    lab.d.unlink()
    lab.d = next(p for p in (usb / 'RulZ-Model-Backup').glob('*/*.safetensors'))
    scan_and_wait(lib)
    damage(lab.f)
    lib.verify_again(lab.key)
    wait_until(lambda: (lib.file(lab.key)['verify'] or {}).get('state') == 'changed')
    return lib


def test_a_repair_from_the_backup(lab):
    lib = with_backup(lab)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in lab.d.parent.iterdir()}
    [d] = lib.repair_donors(lab.key)['donors']
    assert d['id'] == 'backup:' + E and d['kind'] == 'backup' and d['path'] == str(lab.d) and d['source'] == 'Backup'
    assert lab.repair(d['id'])['ok']
    lab.is_repaired()
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in lab.d.parent.iterdir()} == before


def test_a_backup_that_is_away_or_damaged(lab):
    lib = with_backup(lab)
    with lab.mp.context() as m:
        m.setattr(backups, 'is_there', lambda p: False)
        got = lib.repair_donors(lab.key)
        assert got['donors'] == [] and backups.LOOK['not_connected'] in got['none_text']
    damage(lab.d)
    last = lab.repair('backup:' + E)
    assert not last['ok'] and last['code'] == 'repair-donor' and 'Run Check on that copy' in last['message']
    lab.is_untouched()
    lib.backup_check([E])
    wait_action(lib)
    [d] = lib.repair_donors(lab.key)['donors']  # still offered: it is compared while it is copied
    assert d['warnings'] and 'did not match' in d['status']


@POSIX_ONLY
def test_the_only_copy_is_on_the_wsl_disk(lab, monkeypatch):
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-B', str(wsl.AGENT), *args])
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda settings, cancel=None: 'Ubuntu'))
    monkeypatch.setattr(wslhost, 'distro_disk', lambda d: None)
    lab.roots[1] = Root('wsl-b', 'Models B', 'wsl', str(lab.tmp / 'more'), 'comfyui')
    lib = lab.flagged()
    got = lib.repair_donors(lab.key)
    assert got['ok'] and got['donors'] == [] and 'back up that copy first' in got['none_text']


@POSIX_ONLY
def test_a_wsl_file_from_a_windows_copy(wsl_lab):
    """The helper reads the Windows copy through /mnt/<x> (here: the same path)."""
    lab = wsl_lab
    lab.mp.setattr(Library, '_to_mnt', staticmethod(lambda p: str(p)))
    lab.roots[1] = Root('win-b', 'Models B', 'win', str(lab.tmp / 'more'), 'comfyui')
    lab.flagged()
    donor = 'lib:win:%s' % lab.d
    assert [d['id'] for d in lab.lib.repair_donors(lab.key)['donors']] == [donor]
    assert lab.repair(donor)['ok']
    lab.is_repaired()


@POSIX_ONLY
def test_a_windows_file_seen_through_mnt_is_repaired_on_the_windows_side(lab, monkeypatch):
    """The same folder as a Windows source and as /mnt/<x> (here: the same path): the flag is on the WSL row, the
    repair works on the Windows one, and both rows are right afterwards."""
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-B', str(wsl.AGENT), *args])
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda settings, cancel=None: 'Ubuntu'))
    monkeypatch.setattr(wslhost, 'distro_disk', lambda d: None)
    monkeypatch.setattr(Library, '_mnt_to_win', staticmethod(lambda p: str(p)))
    real = batch.physical
    monkeypatch.setattr(batch, 'physical', lambda side, path, *a, **k: real('win', path, *a, **k))
    lab.roots.append(Root('wsl-a', 'Models A in WSL', 'wsl', str(lab.tmp / 'models'), 'custom'))
    lab.side = 'wsl'
    lib = lab.flagged()
    got = lib.repair_donors(lab.key)
    assert got['ok'] and got['file']['key'] == 'win:%s' % lab.f and [d['path'] for d in got['donors']] == [str(lab.d)]
    assert lab.repair('lib:win:%s' % lab.d)['ok']
    assert len(list(lab.hold['win'].glob('*/*'))) == 1 and not lab.hold['wsl'].exists()
    for side in ('wsl', 'win'):
        lab.side = side
        lab.is_repaired()


# ---------------------------------------------------------------- what can not be repaired, and closing

def test_a_file_without_a_changed_result(lab):
    lib = lab.open()
    scan_and_wait(lib)
    hash_and_wait(lib)
    damage(lab.f)
    got = lib.repair_donors(lab.key)
    assert not got['ok'] and got['refusal'] == repairs.NO_FLAG and got['donors'] == []
    assert not lib.repair_donors('win:/nothing')['ok']
    assert not any(r['repairable'] for r in lib.problems())


def test_closing_during_the_copy_leaves_f_alone(lab):
    lab.flagged()
    real, reached = fsops._readinto, threading.Event()

    def slow(f, buf, phase):
        if phase == 'copy':
            reached.set()
            lab.lib._act_cancel.wait(10)
        return real(f, buf, phase)

    lab.mp.setattr(fsops, '_readinto', slow)
    lab.start()
    assert reached.wait(10)
    lab.lib.close()
    lab.mp.setattr(fsops, '_readinto', real)
    lab.open()
    lab.is_untouched()


def test_only_one_action_at_a_time(lab):
    lib = lab.flagged()
    got = []

    def act(n, src, dst):
        for call in (lib.rescan, lambda: lib.repair(lab.key, lab.donor, 'x')):
            with pytest.raises(ValueError):
                call()
            got.append(1)

    on_rename(lab.mp, act)
    assert lab.repair()['ok'] and len(got) == 4


@POSIX_ONLY
def test_a_second_run_of_the_last_step_waits_its_turn(lab, tmp_path):
    (tmp_path / 'swapped').mkdir()
    req = repair_crash.staged(tmp_path / 'swapped')
    with fsops._RepairLock():
        with pytest.raises(fsops.OpError) as e:
            fsops.run_op(dict(req, fresh=True))
        assert e.value.code == 'busy' and Path(req['path']).read_bytes() == BAD
    assert fsops.run_op(dict(req, fresh=True))['result'] == 'repaired'
    lab.flagged()


def test_hold_keeps_its_old_rules(tmp_path):
    f = put(tmp_path / 'm' / 'a.safetensors', BAD)
    with pytest.raises(fsops.OpError):
        fsops.hold(str(f), str(tmp_path / 'h'), 'win', 'r', 'repair', X, [str(tmp_path / 'm')], [str(tmp_path / 'm')],
                   len(BAD), f.stat().st_mtime)
    assert f.read_bytes() == BAD


# ---------------------------------------------------------------- what an earlier look found is not acted on later

def cut_hold(req) -> None:
    """The state a kill leaves between link and unlink of the hold: the damaged file has both names."""
    real = os.unlink

    def stop(p, *a, **k):
        if str(p) == req['path']:
            raise SystemExit
        return real(p, *a, **k)
    with pytest.MonkeyPatch.context() as m:
        def unsupported(src, dst):
            raise fsops._Unsupported()
        m.setattr(fsops, '_renameat2_noreplace', unsupported)
        m.setattr(os, 'unlink', stop)
        with pytest.raises(SystemExit):
            fsops.run_op(dict(req, fresh=True))
    assert os.stat(req['path']).st_nlink == 2


def during_read(monkeypatch, path, act, answer=None):
    """act() once, right after the first complete read of path. answer: what that read says instead."""
    real, done = fsops._read_from_disk, []

    def read(p, *a, **k):
        out = real(p, *a, **k)
        if str(p) == str(path) and not done:
            done.append(1)
            act()
            return answer or out
        return out
    monkeypatch.setattr(fsops, '_read_from_disk', read)
    return done


def holding_of(req) -> list:
    return [p.read_bytes() for p in Path(req['holding']).glob('*/*')]


@pytest.fixture
def swap(tmp_path, monkeypatch):
    """The request of the short part, with the damaged file and its staged copy on the disk."""
    monkeypatch.setattr(fsops, 'FREE_MARGIN', 0)
    return repair_crash.staged(tmp_path / 's')


@POSIX_ONLY
def test_a_file_that_took_the_name_during_a_long_read_is_not_removed(swap, monkeypatch):
    cut_hold(swap)
    f = Path(swap['path'])
    done = during_read(monkeypatch, swap['partial'], lambda: (f.unlink(), f.write_bytes(b'a new download')))
    out = fsops.run_op(dict(swap, fresh=False))
    assert done and out['result'] == 'name-taken' and f.read_bytes() == b'a new download'
    assert holding_of(swap) == [BAD]


@POSIX_ONLY
def test_the_last_name_of_the_damaged_file_is_not_removed_after_a_long_read(swap, monkeypatch):
    cut_hold(swap)
    f, part = Path(swap['path']), Path(swap['partial'])

    def act():
        f.unlink()
        part.write_bytes(b'z' * len(BAD))
    during_read(monkeypatch, part, act, ('0' * 64, True))
    out = fsops.run_op(dict(swap, fresh=False))
    assert out['result'] == 'undone' and f.read_bytes() == BAD and out['partial'] == ''


def test_another_file_of_the_same_size_and_time_is_not_held(swap, monkeypatch):
    """Put at the name while the staged copy was read. It may even have the inode number of the one before."""
    f, other = Path(swap['path']), b'N' * len(BAD)
    during_read(monkeypatch, swap['partial'], lambda: (f.unlink(), put(f, other)))
    out = fsops.run_op(dict(swap, fresh=False))
    assert out['result'] == 'other-file' and f.read_bytes() == other and holding_of(swap) == []
    assert Path(swap['partial']).read_bytes() == GOOD


def held_not_placed(swap, monkeypatch) -> Path:
    with monkeypatch.context() as m:
        def cut(r, held):
            raise SystemExit
        m.setattr(fsops, '_repair_place', cut)
        with pytest.raises(SystemExit):
            fsops.run_op(dict(swap, fresh=True))
    [kept] = Path(swap['holding']).glob('*/*')
    assert not os.path.exists(swap['path'])
    return kept


def test_the_staged_copy_stays_when_the_held_file_goes_during_a_long_read(swap, monkeypatch, tmp_path):
    kept, f = held_not_placed(swap, monkeypatch), Path(swap['path'])
    put(f, b'N' * len(BAD))
    during_read(monkeypatch, f, lambda: os.rename(kept, tmp_path / 'taken out'))
    out = fsops.run_op(dict(swap, fresh=False))
    assert out['result'] == 'other-file' and out['held'] == '' and Path(swap['partial']).read_bytes() == GOOD


def test_the_user_puts_the_damaged_file_back_during_a_long_read(swap, monkeypatch):
    kept, f = held_not_placed(swap, monkeypatch), Path(swap['path'])
    during_read(monkeypatch, swap['partial'], lambda: os.rename(kept, f))
    out = fsops.run_op(dict(swap, fresh=False))
    assert out['result'] == 'put-back' and f.read_bytes() == BAD and out['held'] == '' and out['partial'] == ''


def test_files_that_never_rest_leave_the_repair_open(swap, monkeypatch):
    f, n = Path(swap['path']), []

    def read(p, *a, _real=fsops._read_from_disk, **k):
        out = _real(p, *a, **k)
        n.append(1)
        put(f.with_name('next'), BAD)
        os.replace(f.with_name('next'), f)
        return out
    monkeypatch.setattr(fsops, '_read_from_disk', read)
    with pytest.raises(fsops.OpError, match='again and again'):
        fsops.run_op(dict(swap, fresh=False))
    assert f.read_bytes() == BAD and Path(swap['partial']).exists() and len(n) < 30


@pytest.mark.parametrize('how', ['gone', 'bad'])
def test_a_later_run_undoes_only_when_the_staged_copy_is_there_and_bad(swap, monkeypatch, how):
    kept, f, part = held_not_placed(swap, monkeypatch), Path(swap['path']), Path(swap['partial'])
    if how == 'gone':
        part.unlink()
    else:
        damage(part)
    out = fsops.run_op(dict(swap, fresh=False))
    if how == 'gone':
        assert out['result'] == 'moved-away' and out['held'] == str(kept) and kept.read_bytes() == BAD
        assert not f.exists()
    else:
        assert out['result'] == 'undone' and f.read_bytes() == BAD and not part.exists() and not kept.exists()


@pytest.mark.parametrize('fresh_copy', ['there', 'gone'])
def test_the_first_run_still_undoes_when_its_rename_fails(swap, monkeypatch, fresh_copy):
    def act(n, src, dst):
        if n == 2:
            if fresh_copy == 'gone':
                os.unlink(src)
            raise OSError(errno.EIO, 'Input/output error')
    on_rename(monkeypatch, act)
    out = fsops.run_op(dict(swap, fresh=True))
    assert out['result'] == 'undone' and Path(swap['path']).read_bytes() == BAD and holding_of(swap) == []


@pytest.mark.parametrize('case', ['repaired', 'undone', 'put-back', 'name-taken', 'other-file', 'moved-away'])
def test_every_result_that_ends_a_repair_is_flushed(swap, monkeypatch, case):
    f, part = Path(swap['path']), Path(swap['partial'])
    if case == 'undone':
        part.unlink()
    elif case == 'other-file':
        f.write_bytes(b'other')
    elif case != 'repaired':
        kept = held_not_placed(swap, monkeypatch)
        if case == 'put-back':
            os.rename(kept, f)
        elif case == 'name-taken':
            f.write_bytes(b'other')
        else:
            part.unlink()
    flushed = []
    monkeypatch.setattr(fsops, '_flush_file', lambda p, _real=fsops._flush_file: (_real(p), flushed.append(p)))
    out = fsops.run_op(dict(swap, fresh=case in ('repaired', 'undone', 'other-file')))
    assert out['result'] == case and flushed[-1] == (out['held'] if case == 'moved-away' else str(f))


# ---------------------------------------------------------------- a repair that is known to be finished

def cannot_remove(lab):
    """repairs.json takes records but not their removal (a full disk)."""
    real = repairs.RepairStore._save

    def save(self, records):
        if len(records) < len(self._records):
            raise ValueError('The list of open repairs could not be saved (No space left on device).')
        real(self, records)
    lab.mp.setattr(repairs.RepairStore, '_save', save)
    return lambda: lab.mp.setattr(repairs.RepairStore, '_save', real)


def test_the_file_stays_protected_while_its_record_cannot_be_removed(lab):
    lib = lab.flagged()
    undo = cannot_remove(lab)
    last = lab.repair()
    assert last['ok'] and 'Repaired from' in last['message'] and 'could not be saved' in last['message']
    [o] = lib.repair_open()
    assert o['state'] == 'unsaved' and 'is repaired' in o['text'] and 'could not be saved' in o['text']
    assert 'rescan its folder' not in o['text']
    plan = lib.plan_action('rename', key=lab.key, new_name='face_v2.safetensors')
    assert not plan['ok'] and 'not finished' in plan['refusal']
    lib.repair_try_again(o['id'])
    last = wait_action(lib)['last']
    assert not last['ok'] and 'could not be saved' in last['message'] and lib.repair_open()
    scan_and_wait(lib)
    assert lib.repair_open() and lab.f.read_bytes() == GOOD
    undo()
    lib.repair_try_again(o['id'])
    last = wait_action(lib)['last']
    assert last['ok'] and 'is repaired' in last['message']
    lab.is_repaired()


def test_a_scan_takes_the_ended_repair_off_the_list(lab):
    lab.flagged()
    undo = cannot_remove(lab)
    assert lab.repair()['ok'] and lab.lib.repair_open()
    undo()
    scan_and_wait(lab.lib)
    lab.is_repaired()


@pytest.mark.parametrize('how', ['again', 'start'])
@pytest.mark.parametrize('state', ['repaired', 'index'])
def test_a_finished_repair_never_moves_a_file_again(lab, state, how):
    """The user renames the repaired file by hand while the record is still there."""
    from rulz_model_library.index import Index
    lib = lab.flagged()
    moved = lab.f.with_name('renamed.safetensors')
    if state == 'index':
        with lab.mp.context() as m:
            m.setattr(Index, 'put_verify', lambda self, *a, **k: False)
            assert lab.repair()['code'] == 'index'
        undo = None
    else:
        undo = cannot_remove(lab)
        assert lab.repair()['ok']
    disk = json.loads((lab.tmp / 'data' / 'repairs.json').read_text('utf-8'))['repairs']
    assert [r['result']['state'] for r in disk] == [state]
    os.rename(lab.f, moved)
    if undo:
        undo()
    swaps = []
    lab.mp.setattr(repairs, '_swap', lambda *a, _real=repairs._swap, **k: (swaps.append(1), _real(*a, **k))[1])
    if how == 'again':
        lib.repair_try_again(lib.repair_open()[0]['id'])
        assert wait_action(lib)['last']['ok']
    else:
        lib = lab.open()
        assert lib.action_status()['last']['ok']
    assert not swaps and not lab.f.exists() and moved.read_bytes() == GOOD
    assert [p.read_bytes() for p in lab.held_files()] == [BAD] and not lib._repairs and not lib._hash._blocked
    scan_and_wait(lib)
    assert lab.row() is None and not lab.f.exists()


def test_a_finished_repair_that_cannot_be_reached_stays_known_as_finished(lab):
    from rulz_model_library.index import Index
    lib = lab.flagged()
    with lab.mp.context() as m:
        m.setattr(Index, 'put_verify', lambda self, *a, **k: False)
        lab.repair()
        m.setattr(repairs, '_unreachable', lambda lib, rec: 'the drive is away')
        lib.repair_try_again(lib.repair_open()[0]['id'])
        last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] == 'index' and 'the drive is away' in last['message']
    assert lib.repair_open()[0]['state'] == 'index'
    lab.open()
    lab.is_repaired()


def test_the_new_list_does_not_show_a_file_that_was_moved_since(lab):
    """The index was built new, and the repaired file was moved before the scan: the scan ends the repair."""
    lab.flagged()
    half_way(lab)
    lab.lib.close()
    for p in (lab.tmp / 'data').glob('index.sqlite*'):
        p.unlink()
    lib = lab.open()
    assert [o['state'] for o in lib.repair_open()] == ['repaired']
    os.rename(lab.f, lab.f.with_name('renamed.safetensors'))
    scan_and_wait(lib)
    assert lib.repair_open() == [] and not lib._repairs and [p.read_bytes() for p in lab.held_files()] == [BAD]


@pytest.mark.parametrize('how', ['again', 'start'])
@pytest.mark.parametrize('side', ['win', 'wsl'])
def test_the_file_was_moved_after_an_answer_that_was_lost(request, side, how):
    """It is not known whether the last step finished, and the user moved the repaired file: nothing is moved back."""
    lab = request.getfixturevalue('lab' if side == 'win' else 'wsl_lab')
    lib = lab.flagged()
    real = Library._op

    def op(self, s, req, *a, **k):
        out = real(self, s, req, *a, **k)
        if req['op'] == 'repair-swap':
            raise service.OpFailed('timeout', 'The WSL helper stopped answering')
        return out
    with lab.mp.context() as m:
        m.setattr(Library, '_op', op)
        assert lab.repair()['code'] == 'unclear'
    moved = lab.f.with_name('renamed.safetensors')
    os.rename(lab.f, moved)
    [kept] = lab.held_files()
    if how == 'again':
        lib.repair_try_again(lib.repair_open()[0]['id'])
        last = wait_action(lib)['last']
    else:
        lib = lab.open()
        last = lib.action_status()['last']
    assert not last['ok'] and last['code'] == 'moved-away' and last['held_path'] == str(kept) and last['holding_id']
    assert 'no file at %s any more' % lab.f in last['message'] and str(kept) in last['message']
    assert not lab.f.exists() and moved.read_bytes() == GOOD and kept.read_bytes() == BAD
    assert not lib._repairs and lib.repair_open() == [] and not lib._hash._blocked


# ---------------------------------------------------------------- the record: names and flushing

@POSIX_ONLY
@pytest.mark.parametrize('spelled', ['//', '/./'])
def test_a_source_whose_folder_is_not_written_the_usual_way(lab, spelled):
    lab.roots[0] = Root('win-a', 'Models A', 'win', '%s%smodels' % (lab.tmp, spelled), 'custom')
    lib = lab.open()
    scan_and_wait(lib)
    hash_and_wait(lib)
    [row] = [r for r in lib._index.light_rows() if r['name'] == lab.f.name]
    assert spelled in row['path']
    damage(lab.f)
    lib.verify_again(row['key'])
    wait_until(lambda: (lib.file(row['key'])['verify'] or {}).get('state') == 'changed')
    lib.repair(row['key'], lab.donor, lib.repair_plan(row['key'], lab.donor)['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'], last
    assert lab.f.read_bytes() == GOOD and lib.file(row['key'])['verify']['state'] == 'ok' and not lib._repairs


def a_record(lab) -> dict:
    lab.flagged()
    half_way(lab)
    return lab.lib._repairs.all()[0]


def test_only_the_partial_of_the_file_itself_is_accepted_in_a_record(lab):
    rec = a_record(lab)
    assert repairs._good_record(rec)
    for bad in (str(lab.f.with_name('other.safetensors')), str(lab.f.parent / 'x' / lab.f.name)):
        assert not repairs._good_record(dict(rec, path=bad))
    if IS_WIN:
        assert repairs._good_record(dict(rec, path=rec['path'].replace('\\', '/')))


def test_a_windows_path_with_slashes_is_the_same_file(lab, monkeypatch):
    rec = a_record(lab)
    monkeypatch.setattr(fsops, 'IS_WINDOWS', True)
    path = 'C:/LLM/models\\a.safetensors'
    partial = 'C:\\LLM\\models\\a.safetensors.rulz-repair.rulz-partial-' + 'a' * 12
    assert repairs._good_record(dict(rec, side='win', path=path, partial=partial))
    assert not repairs._good_record(dict(rec, side='win', path='C:/LLM/other\\a.safetensors', partial=partial))
    monkeypatch.undo()


def test_the_record_file_is_flushed_after_its_replace_on_windows(lab, tmp_path, monkeypatch):
    rec = a_record(lab)
    (tmp_path / 'other').mkdir()
    store, flushed = repairs.RepairStore(tmp_path / 'other'), []
    path = tmp_path / 'other' / 'repairs.json'
    with monkeypatch.context() as m:
        m.setattr(fsops, 'IS_WINDOWS', True)
        m.setattr(fsops, '_flush_file', lambda p, _real=fsops._flush_file:
                  (_real(p), flushed.append((p, json.loads(path.read_text('utf-8'))['repairs']))))
        store.put(rec)
        store.remove(rec['id'])
        assert [p for p, _r in flushed] == [str(path)] * 2
        assert [len(r) for _p, r in flushed] == [1, 0]  # each time the new content

        def broken(p):
            raise OSError(errno.EIO, 'Input/output error')
        m.setattr(fsops, '_flush_file', broken)
        store.put(rec)  # written, and that is what counts
        assert store.get(rec['id'])


# ---------------------------------------------------------------- what the user is told

def test_a_start_says_what_it_found(lab):
    lab.flagged()
    half_way(lab)
    [kept] = lab.held_files()
    lab.lib.close()
    lab.f.write_bytes(b'someone else')
    lib = lab.open()
    st = lib.action_status()
    last = st['last']
    assert not last['ok'] and last['code'] == st['error_code'] == 'name-taken' and last['at_start']
    assert str(kept) in last['message'] and last['held_path'] == str(kept) and last['holding_id']
    lib.dismiss_notice(repairs.AT_START)
    assert 'at_start' not in lib.action_status()['last'] and lib.action_status()['last']['message'] == last['message']
    lab.open()
    assert lab.lib.action_status()['last'] is None  # nothing was open: nothing to say


def test_a_start_says_when_it_finished_a_repair(lab):
    lab.flagged()
    half_way(lab)
    last = lab.open().action_status()['last']
    assert last['ok'] and last['code'] == '' and 'Repaired from' in last['message'] and last['at_start']
    lab.is_repaired()


def test_a_start_with_two_open_repairs_says_both_in_one_message(lab):
    lab.flagged()
    half_way(lab)
    lab.lib.close()
    path = lab.tmp / 'data' / 'repairs.json'
    data = json.loads(path.read_text('utf-8'))
    [rec] = data['repairs']
    text = json.dumps(rec).replace(json.dumps(str(lab.f.parent))[1:-1], json.dumps(str(lab.tmp / 'away'))[1:-1])
    data['repairs'].append(dict(json.loads(text), id='b' * 12, nonce='cd' * 16, root_path=str(lab.tmp / 'away')))
    path.write_text(json.dumps(data), 'utf-8')
    lib = lab.open()
    last = lib.action_status()['last']
    assert not last['ok'] and last['code'] == repairs.SEVERAL and last['holding_id']
    assert 'Repaired from %s' % lab.d in last['message'] and str(lab.tmp / 'away') in last['message']
    assert [o['id'] for o in lib.repair_open()] == ['b' * 12]


def stuck(lab) -> tuple:
    """An open repair whose record names the held file."""
    lib = lab.flagged()
    o = half_way(lab)
    with lab.mp.context() as m:
        m.setattr(fsops, '_repair_place', lambda r, held: fsops._repair_end(r, 'stuck', held, 'stuck', 'x'))
        lib.repair_try_again(o['id'])
        assert wait_action(lib)['last']['code'] == 'stuck'
    [kept] = lab.held_files()
    assert lib.repair_open()[0]['held_path'] == str(kept)
    return lib, o['id'], kept


def test_stop_does_not_name_a_held_file_that_is_not_there(lab):
    lib, rid, kept = stuck(lab)
    os.rename(kept, lab.tmp / 'taken-out.bin')
    lib.repair_stop(rid)
    last = wait_action(lib)['last']
    assert last['ok'] and last['code'] == 'stopped' and last['held_path'] == ''
    assert 'not in Holding any more' in last['message'] and 'is in Holding:' not in last['message']


@pytest.mark.parametrize('case', ['unreachable', 'unclear', 'busy'])
def test_a_look_that_sees_nothing_keeps_what_is_known(lab, case):
    lib, rid, kept = stuck(lab)

    def swap(*a, **k):
        raise service.OpFailed('busy' if case == 'busy' else 'timeout', 'no answer')
    with lab.mp.context() as m:
        if case == 'unreachable':
            m.setattr(repairs, '_unreachable', lambda lib, rec: 'the drive is away')
        else:
            m.setattr(repairs, '_swap', swap)
        lib.repair_try_again(rid)
        wait_action(lib)
        [o] = lib.repair_open()
        assert o['state'] == case and o['held_path'] == str(kept) and str(kept) in o['text']
        assert str(lab.partials()[0]) in o['text']
        lib.repair_stop(rid)
        last = wait_action(lib)['last']
        assert last['ok'] == (case != 'busy')
        assert case == 'busy' or (str(kept) in last['message'] and last['held_path'] == str(kept))


@pytest.mark.parametrize('case', ['unreachable', 'unclear', 'busy', 'waiting'])
def test_the_holding_folder_is_named_when_nothing_is_known_yet(lab, case):
    rec = a_record(lab)
    rec['result'] = {'state': case, 'why': 'x', 'held': '', 'partial': rec['partial']}
    assert str(lab.hold['win']) in repairs._text(rec) and rec['partial'] in repairs._text(rec)


# ---------------------------------------------------------------- a repair in the Downloads inbox

@pytest.fixture
def box(lab):
    """F is in the Downloads inbox (its root and its poller set here: the real ones are for Windows)."""
    folder = lab.tmp / 'dl'
    lab.f.unlink()
    lab.f = put(folder / 'face.safetensors', GOOD)
    lab.side_file = put(folder / 'face.json', b'{"note": 1}')
    lib = lab.open()
    root = Root(inbox.ROOT_ID, inbox.ROOT_LABEL, 'win', str(folder), inbox.INBOX_KIND, True, False)
    lib._inbox_root_obj = root
    lib._inbox_poller = poller = inbox.Poller(str(folder), 0.0)
    clock = [1000.0]

    def poll():
        for _ in range(3):
            clock[0] += 200
            poller.poll(clock[0])
        assert inbox.apply(lib, root, dict(poller.ready))
        wait_until(lambda: not lib.hash_status()['running'])
    lab.poll = poll
    scan_and_wait(lib)
    hash_and_wait(lib)
    poll()
    assert lib._index.get(lab.key)['sha256'] == E
    damage(lab.f)
    lib.verify_again(lab.key)
    wait_until(lambda: (lib.file(lab.key)['verify'] or {}).get('state') == 'changed'
               and not lib.verify_status()['running'])
    return lab


def test_an_open_repair_in_the_inbox_does_not_block_the_settings(box):
    lib = box.lib
    half_way(box)
    lib.update_settings(holding_days=5)
    lib.save_settings(lib.settings())
    lib.set_root_enabled('win-b', False)
    assert lib.settings().holding_days == 5
    lib.set_root_enabled('win-b', True)
    for path in ('', str(box.tmp / 'elsewhere')):
        with box.mp.context() as m:
            m.setattr(inbox, 'check_path', lambda lib, path, **k: path)
            with pytest.raises(ValueError, match='Downloads inbox is not finished'):
                lib.set_inbox(path)


def test_the_inbox_keeps_the_row_of_an_open_repair(box):
    lib = box.lib
    o = half_way(box)
    box.poll()  # F is not in the folder now
    assert lib._index.get(box.key)['sha256'] == E and lib._index.get_verify('win', str(box.f))['found'] == X
    lib.repair_try_again(o['id'])
    assert wait_action(lib)['last']['ok']
    box.is_repaired()
    box.poll()
    box.is_repaired()


def test_an_inbox_that_is_off_at_the_next_start_keeps_the_row_until_the_repair_ends(box):
    """settings.json was changed outside the app: the row stays while the repair is open, and goes with it."""
    lib = box.lib
    o = half_way(box)
    inbox.configure(lib)
    assert lib._inbox_root_obj is None and lib._index.get(box.key)['sha256'] == E
    lib.repair_try_again(o['id'])
    assert wait_action(lib)['last']['ok'] and box.f.read_bytes() == GOOD
    assert not lib._repairs and lib._index.get(box.key) is None


# ---------------------------------------------------------------- a last step that is known to have failed

def fails_twice(lab):
    """The last rename fails, and putting the file back too: a real 'stuck'."""
    lib = lab.flagged()

    def act(n, src, dst):
        if n >= 2:
            raise OSError(errno.EIO, 'Input/output error')
    undo = on_rename(lab.mp, act)
    assert lab.repair()['code'] == 'stuck'
    return lib, lib.repair_open()[0]['id'], undo


@pytest.mark.parametrize('how', ['again', 'start', 'after a look that saw nothing', 'after a busy one'])
def test_a_repair_that_stopped_half_way_is_never_called_finished(lab, how):
    """The staged copy disappears: the held file gets its name back."""
    lib, rid, undo = fails_twice(lab)
    undo()
    lab.partials()[0].unlink()
    if how.startswith('after'):
        with lab.mp.context() as m:
            if how == 'after a busy one':
                def busy(*a, **k):
                    raise service.OpFailed('busy', 'Another run of this step is still working')
                m.setattr(repairs, '_swap', busy)
            else:
                m.setattr(repairs, '_unreachable', lambda lib, rec: 'the drive is away')
            lib.repair_try_again(rid)
            assert wait_action(lib)['last']['code'] == 'unclear'
    if how == 'start':
        last = lab.open().action_status()['last']
    else:
        lib.repair_try_again(rid)
        last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] != 'moved-away' and 'probably finished' not in last['message']
    assert repairs.IN_PLACE in last['message']
    lab.is_untouched()


def test_a_repair_that_stopped_half_way_stays_so_when_it_cannot_be_undone(lab):
    lib, rid, undo = fails_twice(lab)
    lab.partials()[0].unlink()
    for _ in range(2):
        lib.repair_try_again(rid)
        last = wait_action(lib)['last']
        assert last['code'] == 'stuck' and 'not there any more' in last['message']
    [kept] = lab.held_files()
    assert lib.repair_open()[0]['held_path'] == str(kept) and kept.read_bytes() == BAD
    undo()
    lib.repair_try_again(rid)
    wait_action(lib)
    lab.is_untouched()


@pytest.mark.parametrize('how', ['lost answer', 'killed'])
def test_what_is_known_ends_with_the_next_run_of_the_last_step(lab, how):
    """That run may have finished it. Then the user moved the repaired file: nothing is put back in its place."""
    lib, rid, undo = fails_twice(lab)
    undo()
    real, disk = Library._op, lab.tmp / 'data' / 'repairs.json'

    def op(self, s, req, *a, **k):
        out = real(self, s, req, *a, **k)
        if req['op'] == 'repair-swap':
            on_disk.append(disk.read_bytes())
            raise service.OpFailed('timeout', 'The WSL helper stopped answering')
        return out
    on_disk: list = []
    with lab.mp.context() as m:
        m.setattr(Library, '_op', op)
        lib.repair_try_again(rid)
        assert wait_action(lib)['last']['code'] == 'unclear' and lab.f.read_bytes() == GOOD
    moved = lab.f.with_name('renamed.safetensors')
    if how == 'killed':
        lib.close()
        disk.write_bytes(on_disk[0])  # what a kill right then leaves
    os.rename(lab.f, moved)
    lib = lab.open()
    assert lib.action_status()['last']['code'] == 'moved-away'
    assert not lab.f.exists() and moved.read_bytes() == GOOD


# ---------------------------------------------------------------- Stop tracking reads the file

def cannot_accept(lab) -> None:
    """The old finding cannot be stored as the hash of whatever is there now."""
    lib = lab.lib
    assert not lib._repairs and lib.repair_open() == [] and not lib._hash._blocked
    r = lab.row()
    if r is not None:
        with pytest.raises(ValueError):
            lib.accept_new_contents(lab.key)
        assert lab.row()['sha256'] != X and 'changed on disk' not in lab.row()['flags']


def stop(lab) -> dict:
    lab.lib.repair_stop(lab.lib.repair_open()[0]['id'])
    return wait_action(lab.lib)['last']


def lost_answer(lab) -> None:
    """The last step finished and its answer was lost."""
    real = Library._op

    def op(self, s, req, *a, **k):
        out = real(self, s, req, *a, **k)
        if req['op'] == 'repair-swap':
            raise service.OpFailed('timeout', 'The WSL helper stopped answering')
        return out
    with lab.mp.context() as m:
        m.setattr(Library, '_op', op)
        assert lab.repair()['code'] == 'unclear'
    assert lab.f.read_bytes() == GOOD


@pytest.mark.parametrize('side', ['win', 'wsl'])
def test_stop_after_a_lost_answer_finds_the_file_repaired(request, side):
    lab = request.getfixturevalue('lab' if side == 'win' else 'wsl_lab')
    lab.flagged()
    lost_answer(lab)
    [kept] = lab.held_files()
    last = stop(lab)
    assert last['ok'] and last['code'] == 'stopped' and '%s is repaired' % lab.f in last['message']
    assert 'flag is cleared' in last['message'] and str(kept) in last['message'] and E in last['message']
    lab.is_repaired()
    cannot_accept(lab)
    assert lab.row()['sha256'] == E


def test_stop_of_a_repair_whose_list_was_not_updated(lab):
    """State 'index': the list is updated first, without reading the file again."""
    from rulz_model_library.index import Index
    lab.flagged()
    with lab.mp.context() as m:
        m.setattr(Index, 'put_verify', lambda self, *a, **k: False)
        assert lab.repair()['code'] == 'index'
    with lab.mp.context() as m:
        m.setattr(repairs, '_swap', lambda *a, **k: pytest.fail('looked at the files'))
        last = stop(lab)
    assert last['ok'] and 'is repaired' in last['message']
    lab.is_repaired()
    cannot_accept(lab)


def test_stop_drops_the_result_when_only_that_can_be_written(lab):
    from rulz_model_library.index import Index
    lab.flagged()
    lost_answer(lab)
    with lab.mp.context() as m:
        m.setattr(Index, 'put_verify', lambda self, *a, **k: False)
        last = stop(lab)
    assert last['ok'] and 'is repaired' in last['message'] and 'hash the file again' in last['message']
    cannot_accept(lab)
    hash_and_wait(lab.lib)
    assert lab.row()['sha256'] == E


@pytest.mark.parametrize('case', ['good', 'damaged', 'other'])
def test_stop_keeps_the_repair_open_when_nothing_can_be_written(lab, case):
    from rulz_model_library.index import Index
    lab.flagged()
    if case == 'good':
        lost_answer(lab)
    else:
        half_way(lab)
        put(lab.f, BAD if case == 'damaged' else b'n' * len(BAD))

    def broken(self, *a, **k):
        raise OSError(errno.ENOSPC, 'No space left on device')
    with lab.mp.context() as m:
        m.setattr(Index, 'put_verify', broken)
        m.setattr(Index, 'forget_contents', broken)
        last = stop(lab)
    assert not last['ok'] and last['message'].endswith('The repair stays open.') and lab.lib.repair_open()
    assert ('is repaired' in last['message']) == (case == 'good')
    with pytest.raises(ValueError, match='not finished'):
        lab.lib.accept_new_contents(lab.key)
    last = stop(lab)
    assert last['ok']
    if case == 'damaged':
        lab.is_flagged()
    else:
        cannot_accept(lab)


@pytest.mark.parametrize('how', ['in place', 'put back', 'copied back'])
def test_stop_with_the_damaged_file_in_its_place_keeps_the_flag(lab, how):
    lib = lab.flagged()
    if how == 'in place':
        real = Library._op

        def op(self, s, req, *a, **k):
            if req['op'] == 'repair-swap':
                raise service.OpFailed('timeout', 'The WSL helper stopped answering')
            return real(self, s, req, *a, **k)
        with lab.mp.context() as m:
            m.setattr(Library, '_op', op)
            assert lab.repair()['code'] == 'unclear'
    else:
        half_way(lab)
        [kept] = lab.held_files()
        if how == 'put back':
            os.rename(kept, lab.f)
        else:
            put(lab.f, BAD)
    [part] = lab.partials()
    last = stop(lab)
    assert last['ok'] and 'with its damaged contents' in last['message'] and 'stays flagged' in last['message']
    assert '%s) was removed' % part in last['message'] and lab.partials() == []
    lab.is_flagged()
    assert not lib._repairs and not lib._hash._blocked and lib.repair_donors(lab.key)['donors']
    assert lib.accept_new_contents(lab.key)['ok'] and lab.row()['sha256'] == X  # right: these are its contents


@pytest.mark.parametrize('case', ['other', 'unread', 'gone', 'away'])
def test_stop_without_knowing_makes_accept_impossible(lab, case):
    """Neither the damaged file nor the good one was seen at the name: the old finding says nothing about it."""
    lab.flagged()
    if case == 'gone':
        half_way(lab)
        [part] = lab.partials()
    else:
        lost_answer(lab)
    other = b'n' * len(BAD)
    if case == 'other':
        put(lab.f, other)
    with lab.mp.context() as m:
        if case == 'unread':
            def read(p, *a, _real=fsops._read_from_disk, **k):
                if str(p) == str(lab.f):
                    raise OSError(errno.EIO, 'Input/output error')
                return _real(p, *a, **k)
            m.setattr(fsops, '_read_from_disk', read)
        elif case == 'away':
            m.setattr(repairs, '_unreachable', lambda lib, rec: 'the drive is away')
        last = stop(lab)
    words = {'other': 'neither the damaged file nor the good one', 'unread': 'not known whether it is the damaged one',
             'gone': 'is not there', 'away': 'could not be looked at (the drive is away)'}
    assert last['ok'] and words[case] in last['message'] and E in last['message']
    assert 'is repaired' not in last['message'] and 'flag' not in last['message']
    if case == 'gone':
        assert 'complete copy is at %s' % part in last['message'] and 'removed' not in last['message']
        os.rename(part, lab.f)  # as the message says
    cannot_accept(lab)
    assert lab.row()['hash_state'] == 'none' and not lab.row()['sha256']
    hash_and_wait(lab.lib)
    assert lab.row()['sha256'] == sha(lab.f.read_bytes()) != X


def test_a_file_given_up_without_knowing_is_hashed_by_itself(lab):
    lab.flagged(hash_auto=True)
    lost_answer(lab)
    put(lab.f, b'n' * len(BAD))
    assert stop(lab)['ok']
    wait_until(lambda: (lab.row() or {}).get('sha256') == sha(b'n' * len(BAD)))


@pytest.mark.parametrize('case', ['name-taken', 'moved-away'])
def test_a_repair_that_ends_without_its_file_leaves_no_finding_to_accept(lab, case):
    lab.flagged()
    if case == 'name-taken':
        half_way(lab)
        put(lab.f, b'n' * len(BAD))
    else:
        lost_answer(lab)
        os.rename(lab.f, lab.tmp / 'away.safetensors')
    lab.lib.repair_try_again(lab.lib.repair_open()[0]['id'])
    assert wait_action(lab.lib)['last']['code'] == case
    if case == 'moved-away':
        os.rename(lab.tmp / 'away.safetensors', lab.f)  # back again, before any scan
    cannot_accept(lab)


@pytest.mark.parametrize('held', ['gone', 'there'])
def test_stop_removes_the_copy_only_when_the_damaged_file_was_found(lab, held):
    """Another file has the name. The copy may be the last good one."""
    lab.flagged()
    half_way(lab)
    [part], [kept] = lab.partials(), lab.held_files()
    if held == 'gone':
        os.rename(kept, lab.tmp / 'taken.bin')
    put(lab.f, b'someone else')
    last = stop(lab)
    assert last['ok'] and lab.f.read_bytes() == b'someone else'
    if held == 'gone':
        assert part.read_bytes() == GOOD and 'complete copy is at %s' % part in last['message']
        assert 'not found in Holding' in last['message'] and 'removed' not in last['message']
    else:
        assert not part.exists() and '%s) was removed' % part in last['message'] and str(kept) in last['message']


def test_the_file_at_the_name_counts_for_the_copy_only_after_it_was_read(swap, monkeypatch, tmp_path):
    """fsops repair-stop itself, with the damaged file nowhere: good and damaged free the copy, the rest does not."""
    kept, f, part = held_not_placed(swap, monkeypatch), Path(swap['path']), Path(swap['partial'])
    os.rename(kept, tmp_path / 'taken.bin')
    req = dict(swap, op='repair-stop')
    out = fsops.run_op(req)
    assert (out['found'], out['removed'], out['partial']) == ('gone', False, str(part))
    put(f, b'n' * len(BAD))
    out = fsops.run_op(req)
    assert (out['found'], out['removed'], out['partial']) == ('other', False, str(part)) and part.read_bytes() == GOOD
    put(f, BAD)
    out = fsops.run_op(req)
    assert (out['found'], out['removed'], out['partial']) == ('damaged', True, '') and f.read_bytes() == BAD
    out = fsops.run_op(req)
    assert (out['found'], out['removed']) == ('damaged', False)
    put(f, GOOD)
    assert fsops.run_op(req)['found'] == 'good'


@pytest.mark.parametrize('side', ['win', 'wsl'])
def test_the_long_read_of_stop_has_progress_and_is_no_step_to_cancel(request, side):
    lab = request.getfixturevalue('lab' if side == 'win' else 'wsl_lab')
    lab.flagged()
    lost_answer(lab)
    seen, real = [], Library._progress_add if side == 'win' else Library._progress_set
    name = '_progress_add' if side == 'win' else '_progress_set'

    def watch(self, *a):
        real(self, *a)
        seen.append(self.action_status())
    lab.mp.setattr(Library, name, watch)
    assert stop(lab)['ok']
    if side == 'win':  # the helper's last beat may come before the end of this small file
        assert seen and seen[-1]['done'] == seen[-1]['total'] == len(GOOD)
    assert {s['phase'] for s in seen} <= {'look'} and all(s['total'] == len(GOOD) for s in seen)


# ---------------------------------------------------------------- a Holding folder that cannot be read completely

@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(fsops, 'JOURNAL_WAIT', 0)


def journal_of(lab) -> Path:
    [j] = lab.hold[lab.side].glob('*.json')
    return j


@pytest.mark.parametrize('how', ['unreadable', 'empty', 'gone', 'invalid', 'another file'])
@pytest.mark.parametrize('known', [False, True])
def test_a_journal_that_cannot_be_read_is_not_an_empty_holding(lab, quick, how, known):
    lib = lab.flagged()
    half_way(lab)
    [kept], [part] = lab.held_files(), lab.partials()
    if known:  # an earlier look found it
        with lab.mp.context() as m:
            m.setattr(fsops, '_repair_place', lambda r, held: fsops._repair_end(r, 'stuck', held, 'stuck', 'x'))
            lib.repair_try_again(lib.repair_open()[0]['id'])
            wait_action(lib)
    j = journal_of(lab)
    raw = j.read_bytes()
    if how == 'unreadable':
        lab.mp.setattr(fsops, 'load_journal', lambda *a: (_ for _ in ()).throw(fsops.OpError('invalid', 'no access')))
    elif how == 'empty':
        j.write_bytes(b'')
    elif how == 'gone':
        j.rename(lab.tmp / 'journal')
    elif how == 'invalid':
        j.write_text(json.dumps(dict(json.loads(raw), files=[])))
    else:
        kept.rename(lab.tmp / 'taken.bin')
        put(kept, b'n' * len(BAD))
    lib.repair_try_again(lib.repair_open()[0]['id'])
    last = wait_action(lib)['last']
    [o] = lib.repair_open()
    assert last['code'] == 'unclear' and o['state'] == 'unclear' and 'not in Holding' not in o['text'] + last['message']
    assert str(lab.hold['win']) in o['text'] and o['held_path'] == (str(kept) if known else '')
    assert not lab.f.exists() and part.read_bytes() == GOOD and kept.exists()
    last = stop(lab)  # the damaged file is not said to be gone, and the copy stays
    assert last['ok'] and 'not known whether the damaged file is in Holding' in last['message']
    assert 'not in Holding' not in last['message'] and str(lab.hold['win']) in last['message']
    assert part.read_bytes() == GOOD and str(part) in last['message'] and (not known or str(kept) in last['message'])


def test_it_goes_on_when_the_journal_can_be_read_again(lab, quick):
    lib = lab.flagged()
    half_way(lab)
    raw = journal_of(lab).read_bytes()
    journal_of(lab).write_bytes(b'{')
    rid = lib.repair_open()[0]['id']
    lib.repair_try_again(rid)
    assert wait_action(lib)['last']['code'] == 'unclear'
    journal_of(lab).write_bytes(raw)
    lib.repair_try_again(rid)
    assert wait_action(lib)['last']['ok']
    lab.is_repaired()


@pytest.mark.parametrize('how', ['refused', 'half written'])
def test_a_journal_that_is_busy_for_a_moment_is_waited_for(swap, monkeypatch, quick, how):
    held_not_placed(swap, monkeypatch)
    [j] = Path(swap['holding']).glob('*.json')
    n, real, raw = [], fsops.load_journal, j.read_bytes()
    if how == 'half written':
        j.write_bytes(raw[:20])

    def load(*a):
        n.append(1)
        if len(n) == 3 and how == 'half written':
            j.write_bytes(raw)
        if len(n) < 3:
            raise fsops.OpError('invalid', 'The holding entry journal cannot be read')
        return real(*a)
    monkeypatch.setattr(fsops, 'load_journal', load)
    assert fsops.run_op(dict(swap, fresh=False))['result'] == 'repaired' and len(n) >= 3


@POSIX_ONLY
def test_no_second_hold_while_the_first_cannot_be_told(swap, monkeypatch, quick):
    """The hold was cut with the damaged file under both names, and its journal cannot be read."""
    cut_hold(swap)
    [j] = Path(swap['holding']).glob('*.json')
    raw = j.read_bytes()
    j.write_bytes(b'{')
    out = fsops.run_op(dict(swap, fresh=False))
    assert out['result'] == 'unclear' and str(swap['holding']) in out['why'] and out['partial']
    assert len(list(Path(swap['holding']).glob('*.json'))) == 1 and os.stat(swap['path']).st_nlink == 2
    j.write_bytes(raw)
    assert fsops.run_op(dict(swap, fresh=False))['result'] == 'repaired' and holding_of(swap) == [BAD]


@pytest.mark.parametrize('known', [False, True])
def test_a_good_file_is_repaired_whatever_holding_says(lab, quick, known):
    if known:  # an earlier look found the damaged file in Holding
        fails_twice(lab)[2]()
        os.rename(lab.partials()[0], lab.f)  # by hand
    else:
        lab.flagged()
        lost_answer(lab)
    [kept] = lab.held_files()
    journal_of(lab).write_bytes(b'{')
    lab.lib.repair_try_again(lab.lib.repair_open()[0]['id'])
    last = wait_action(lab.lib)['last']
    assert ('last seen: %s' % kept in last['message']) is known and last['held_path'] == (str(kept) if known else '')
    assert last['ok'] and 'not known whether the damaged file is in Holding' in last['message']
    assert str(lab.hold['win']) in last['message'] and lab.row()['verify']['state'] == 'ok' and not lab.lib._repairs


def test_a_broken_journal_of_someone_else_stops_nothing(lab, quick):
    """It was there before the repair (and the record says so), or it says itself whose it is."""
    lib = lab.flagged()
    lab.hold['win'].mkdir(parents=True, exist_ok=True)
    os.chmod(lab.hold['win'], 0o700)
    other = lab.hold['win'] / '20200101T000000Z-0123abcd.json'
    other.write_bytes(b'{')
    half_way(lab)
    assert lib._repairs.all()[0]['others'] == [other.stem]
    newer = lab.hold['win'] / '20200101T000000Z-0123abce.json'
    newer.write_text(json.dumps({'version': 99, 'nonce': 'ef' * 16}))
    lib.repair_try_again(lib.repair_open()[0]['id'])
    assert wait_action(lib)['last']['ok'] and lab.f.read_bytes() == GOOD
    assert other.read_bytes() == b'{' and newer.exists()


# ---------------------------------------------------------------- the choice of a healthy copy

def test_the_backup_is_named_only_when_it_was_looked_at(lab):
    lib = lab.flagged()
    lab.d.unlink()
    lab.d_kept = False
    text = lib.repair_donors(lab.key)['none_text']
    assert 'No backup folder is chosen' in text and 'and the backup folder' not in text
    put(lab.d, GOOD)
    lab.d_kept = True


def test_the_backup_is_named_when_it_was_looked_at(lab):
    lib = with_backup(lab)
    with lab.mp.context() as m:
        m.setattr(backups, 'items', lambda lib: {})
        text = lib.repair_donors(lab.key)['none_text']
    assert 'and the backup folder.' in text and 'There is no backup of this content.' in text


def second_copy(lab) -> str:
    other = put(lab.d.with_name('second.safetensors'), GOOD)
    return 'lib:win:%s' % other


def test_a_copy_that_went_away_asks_for_another_one(lab):
    other = second_copy(lab)
    lib = lab.flagged()
    plan = lib.repair_plan(lab.key, other)
    os.unlink(other[len('lib:win:'):])
    with pytest.raises(repairs.DonorGone) as e:
        lib.repair(lab.key, other, plan['fingerprint'])
    assert e.value.code == 'donor-gone' and 'choose another one' in str(e.value) and 'backup' not in str(e.value)
    got = lib.repair_plan(lab.key, other)
    assert not got['ok'] and got['code'] == 'donor-gone' and 'backup' not in got['refusal']
    assert [d['id'] for d in lib.repair_donors(lab.key)['donors']] == [lab.donor]


def test_a_copy_that_gave_wrong_contents_is_remembered(lab):
    other = second_copy(lab)
    lib = lab.flagged()
    assert [d['id'] for d in lib.repair_donors(lab.key)['donors']] == [lab.donor, other]
    lab.d_kept = False
    ino = lab.d.stat().st_ino
    damage(lab.d)
    assert lab.repair()['code'] == 'repair-donor'
    got = lib.repair_donors(lab.key)['donors']
    assert [(d['id'], d.get('failed')) for d in got] == [(other, None), (lab.donor, True)]
    assert repairs.GAVE_WRONG in got[1]['status'] and repairs.GAVE_WRONG not in got[0]['status']
    assert lib.repair_plan(lab.key, lab.donor)['ok']  # it can still be chosen
    os.replace(put(lab.d.with_name('fresh'), GOOD), lab.d)  # another file: nothing is known of it
    assert lab.d.stat().st_ino != ino and not any(d.get('failed') for d in lib.repair_donors(lab.key)['donors'])
    lab.d_kept = True


# ---------------------------------------------------------------- what the lists say

def test_history_says_when_nothing_was_changed(lab):
    lib = lab.flagged()
    put(lab.f, GOOD)
    assert lab.repair()['code'] == 'healthy'
    assert lib.action_history()[0]['unchanged'] is True
    damage(lab.f)
    lib.verify_again(lab.key)
    wait_until(lambda: (lab.row()['verify'] or {}).get('state') == 'changed' and not lib.verify_status()['running'])
    assert lab.repair()['ok'] and lib.action_history()[0]['unchanged'] is False


def test_repairable_only_when_nothing_refuses_it(lab):
    lib = lab.flagged()
    assert [r['repairable'] for r in lib.problems() if r['key'] == lab.key] == [True]
    lib._settings.roots[0] = Root('win-a', 'Cache', 'win', str(lab.tmp / 'models'), 'hf_cache')
    lib._index._bump()
    [p] = [r for r in lib.problems() if r['key'] == lab.key]
    assert p['repairable'] is False and 'look-only' in p['repair_refusal'] and p['repair_blocker'] == ''
    assert 'look-only' in lib.repair_donors(lab.key)['refusal']


def test_the_page_can_tell_what_an_open_repair_stops(lab):
    lib = lab.flagged()
    [p] = [r for r in lib.problems() if r['key'] == lab.key]
    assert p['repairable'] and p['repair_blocker'] == p['repair_refusal'] == '' and lib.rebuild_blocker() == ''
    half_way(lab)
    [p] = [r for r in lib.problems() if r['key'] == lab.key]
    assert not p['repairable'] and p['repair_blocker'] == p['repair_refusal'] == repairs.OPEN
    assert lib.repair_blocker(lib.file('win:%s' % lab.d)) == '' and lib.rebuild_blocker() == repairs.OPEN_REBUILD
    lib._rebuild_marker().write_text('{}')  # asked for before: it can be taken back
    assert lib.rebuild_blocker() == ''
    lib.cancel_index_rebuild()
    lib.repair_try_again(lib.repair_open()[0]['id'])
    wait_action(lib)
    assert lib.rebuild_blocker() == '' and lib.space()['holding']['repairs'] == 1
    assert lib.space()['holding']['not_checked'] == 0


@pytest.mark.parametrize('broken', ['index', 'record', 'killed'])
def test_a_stop_that_did_not_end_leaves_a_repair_that_can_still_finish(lab, broken):
    """The library list or the record cannot be written, or the app ends right after the look of Stop tracking."""
    lab.flagged()
    half_way(lab)
    [part] = lab.partials()

    def full(*_a, **_k):
        raise ValueError('No space left on device')

    where = {'index': (type(lab.lib._index), 'forget_contents'), 'record': (repairs.RepairStore, 'remove'),
             'killed': (repairs, '_held_text')}[broken]
    with lab.mp.context() as m:
        m.setattr(*where, full)
        last = stop(lab)
    assert not last['ok'] and part.read_bytes() == GOOD and lab.lib._repairs
    if broken == 'killed':
        lab.open()
        last = wait_action(lab.lib)['last']
    else:
        assert 'complete copy is at %s' % part in last['message'] and 'stays open' in last['message']
        assert str(part) in lab.lib.repair_open()[0]['text']
        lab.lib.repair_try_again(lab.lib.repair_open()[0]['id'])
        last = wait_action(lab.lib)['last']
    assert last['ok'] and lab.f.read_bytes() == GOOD and not lab.lib._repairs, last
    [kept] = lab.held_files()
    assert kept.read_bytes() == BAD


def test_an_open_repair_says_that_stop_removed_the_copy(lab):
    lab.flagged()
    half_way(lab)
    [part] = lab.partials()
    put(lab.f, b'someone else')
    with lab.mp.context() as m:
        m.setattr(type(lab.lib._index), 'forget_contents', lambda *_a, **_k: 1 / 0)
        last = stop(lab)
    assert not last['ok'] and '%s) was removed' % part in last['message'] and not part.exists()
    assert lab.lib.repair_open()[0]['state'] == 'unclear'
    lab.lib.repair_try_again(lab.lib.repair_open()[0]['id'])
    assert wait_action(lab.lib)['last']['code'] == 'name-taken' and lab.f.read_bytes() == b'someone else'
