"""0.2.2, B9: when the folder of a model file cannot be listed, its side files cannot be checked.

side_files used to answer "no side files" then, so a rename, move, copy or delete went ahead with the model alone and
left its previews, notes and .json behind. Now every one of them is refused before anything changes (the plan and
the real run alike, on both sides: a WSL-side op runs the same fsops code inside the distro)."""
import errno
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rulz_model_library import fileops, fsops, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.fileops import OpFailed
from rulz_model_library.fsops import OpError
from rulz_model_library.service import Library

LINUX_ONLY = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux folder permissions')


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / 'root'
    (root / 'loras').mkdir(parents=True)
    model = root / 'loras' / 'face.safetensors'
    model.write_bytes(b'model-bytes' * 1000)
    (root / 'loras' / 'face.preview.png').write_bytes(b'png')
    (root / 'loras' / 'face.json').write_bytes(b'{}')
    other = tmp_path / 'other'
    other.mkdir()
    return {'root': root, 'loras': root / 'loras', 'model': model, 'other': other, 'holding': tmp_path / 'holding',
            'tmp': tmp_path}


def unlistable(monkeypatch, folder):
    """os.scandir of exactly this folder fails as a folder without read permission does (everything else lists)."""
    real = os.scandir
    target = os.path.normcase(os.path.abspath(str(folder)))

    def scandir(path='.'):
        if not isinstance(path, int) and os.path.normcase(os.path.abspath(os.fspath(path))) == target:
            raise PermissionError(errno.EACCES, 'Permission denied', os.fspath(path))
        return real(path)

    monkeypatch.setattr(fsops.os, 'scandir', scandir)


def expect(p):
    st = os.stat(p)
    return {'expect_size': st.st_size, 'expect_mtime': st.st_mtime}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def requests(tree):
    """Each action that moves a model with its side files, as run_op takes it."""
    m = str(tree['model'])
    base = dict(roots=[str(tree['root'])], **expect(tree['model']))
    return {
        'rename': dict(base, op='rename', path=m, new_name='smile.safetensors'),
        'move': dict(base, op='move', path=m, dest_dir=str(tree['root'] / 'sorted')),
        'copy': dict(base, op='copy', src=m, dest_dir=str(tree['other'] / 'in'), op_id='0123456789ab',
                     sha256=sha(m), roots=[str(tree['root']), str(tree['other'])]),
        'hold': dict(base, op='hold', path=m, holding=str(tree['holding']), root_id='r', reason='delete'),
    }


def unchanged(tree):
    assert sorted(os.listdir(tree['loras'])) == ['face.json', 'face.preview.png', 'face.safetensors']
    assert os.listdir(tree['other']) == [] and not tree['holding'].exists()
    assert sorted(os.listdir(tree['root'])) == ['loras']


def refused(e):
    assert e.code == 'os', e.message
    assert 'cannot be read' in e.message and 'side files cannot be checked' in e.message
    assert 'Nothing was changed' in e.message


def test_side_files_of_a_folder_that_cannot_be_listed_is_an_error(tree, monkeypatch):
    unlistable(monkeypatch, tree['loras'])
    with pytest.raises(OpError) as e:
        fsops.side_files(str(tree['model']))
    refused(e.value)
    assert str(tree['loras']) in e.value.message


def test_guard_a_folder_that_lists_fine_without_side_files_is_unchanged(tree):
    """Guard (passes on the old code too): only a failing listing refuses."""
    for p in ('face.json', 'face.preview.png'):
        os.unlink(tree['loras'] / p)
    assert fsops.side_files(str(tree['model'])) == ([], '')
    plan = fsops.run_op(dict(requests(tree)['rename'], side='win', dry_run=True))
    assert [os.path.basename(f['path']) for f in plan['files']] == ['face.safetensors']


@pytest.mark.parametrize('side', ['win', 'wsl'])
@pytest.mark.parametrize('dry', [True, False])
@pytest.mark.parametrize('op', ['rename', 'move', 'copy', 'hold'])
def test_every_action_is_refused_and_nothing_changes(tree, monkeypatch, op, dry, side):
    req = dict(requests(tree)[op], side=side, dry_run=dry)
    unlistable(monkeypatch, tree['loras'])
    with pytest.raises(OpError) as e:
        fsops.run_op(req)
    refused(e.value)
    unchanged(tree)  # no file moved, no folder made, no holding folder made


def test_the_windows_runner_reports_the_refusal(tree, monkeypatch):
    unlistable(monkeypatch, tree['loras'])
    with pytest.raises(OpFailed) as e:
        fileops.run_win(requests(tree)['hold'])
    refused(e.value)
    unchanged(tree)


def test_the_wsl_agent_reports_the_refusal_as_an_error_line(tree, monkeypatch):
    """The agent's fileop (in this process: it runs the very same fsops code it runs inside the distro)."""
    if str(Path(wsl.AGENT).parent) not in sys.path:
        sys.path.insert(0, str(Path(wsl.AGENT).parent))
    import wsl_agent
    lines = []
    monkeypatch.setattr(wsl_agent, 'emit', lines.append)
    unlistable(monkeypatch, tree['loras'])
    for op in ('rename', 'hold'):
        lines.clear()
        assert wsl_agent.cmd_fileop([json.dumps(requests(tree)[op])]) == 0
        last = lines[-1]
        assert last['type'] == 'error' and last['code'] == 'os' and 'side files cannot be checked' in last['message']
    unchanged(tree)


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def test_the_library_plans_refuse_and_the_actions_do_not_start(tree, tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_ML_HOLDING_WIN', str(tree['holding']))
    lib = Library(Settings(roots=[Root('r', 'R', 'win', str(tree['root']), 'custom'),
                                  Root('o', 'O', 'win', str(tree['other']), 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    try:
        lib.rescan()
        wait_until(lambda: not lib.scan_status()['running'])
        key = 'win:' + str(tree['model'])
        assert lib.file(key) is not None
        unlistable(monkeypatch, tree['loras'])  # after the scan: the scan lists that folder too
        for op, kw in (('delete', {}), ('rename', {'new_name': 'smile.safetensors'}),
                       ('move', {'root_id': 'r', 'folder': 'sorted'}), ('move', {'root_id': 'o', 'folder': 'in'})):
            plan = lib.plan_action(op, key=key, **kw)
            assert plan['ok'] is False and 'side files cannot be checked' in plan['refusal'], (op, kw, plan)
        for start in (lambda: lib.delete(key), lambda: lib.rename(key, 'smile.safetensors'),
                      lambda: lib.move(key, 'r', 'sorted')):
            with pytest.raises(ValueError) as e:
                start()
            assert 'side files cannot be checked' in str(e.value)
        assert not lib.action_status()['running']
        unchanged(tree)
    finally:
        lib.close()


@LINUX_ONLY
@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root lists any folder')
def test_linux_a_folder_without_read_permission_through_the_agent(tree):
    """The real thing on Linux: a folder the user may enter (x) but not list (no r). The file itself can still be
    stat'ed and renamed, which is exactly when its side files would have been left behind."""
    mode = os.stat(tree['loras']).st_mode & 0o7777
    os.chmod(tree['loras'], 0o300)
    try:
        for op in ('rename', 'hold'):
            proc = subprocess.run([sys.executable, '-B', wsl.AGENT, 'fileop',
                                   json.dumps(dict(requests(tree)[op], side='wsl'))],
                                  capture_output=True, text=True, timeout=120)
            last = json.loads([x for x in proc.stdout.splitlines() if x.strip()][-1])
            assert last['type'] == 'error' and last['code'] == 'os', last
            assert 'side files cannot be checked' in last['message']
    finally:
        os.chmod(tree['loras'], mode)
    unchanged(tree)
