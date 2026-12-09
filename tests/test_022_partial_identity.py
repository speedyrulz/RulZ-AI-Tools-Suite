"""0.2.2, B19: a partial copy is removed only while it is the very file this action made.

Its identity is (st_dev, st_ino, gen): gen is the inode generation number (Linux FS_IOC_GETVERSION), None where the
file system has none (Windows, tmpfs, drvfs). ext4 gives a file made right after an unlink the inode number of the
file just removed, but a new generation, so dev+ino alone cannot tell the two apart there.

The decision table is tested on every platform through fsops._generation_of (the generation of the file at a path,
as the file system reports it now); the real ioctl, on Linux only."""
import errno
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import pytest

from rulz_model_library import fileops, fsops, service, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.fileops import OpFailed
from rulz_model_library.fsops import OpError
from rulz_model_library.service import Library

IS_WIN = sys.platform.startswith('win')
LINUX_ONLY = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='the generation is read on Linux only')
WIN_ONLY = pytest.mark.skipif(not IS_WIN, reason='Windows only')
PART = 'x.safetensors.rulz-partial-0123456789ab'
GEN_FS = ('ext2', 'ext3', 'ext4', 'btrfs', 'xfs', 'f2fs')  # file systems that answer FS_IOC_GETVERSION


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def partial(tmp_path):
    p = tmp_path / PART
    p.write_bytes(b'ours')
    return p


def ident(p, gen=None):
    st = os.lstat(p)
    return (st.st_dev, st.st_ino, gen)


def fs_gen(monkeypatch, value):
    """The file system reports this generation for the file now (an exception: it cannot be read)."""
    def fake(path, lst):
        if isinstance(value, BaseException):
            raise value
        return value
    monkeypatch.setattr(fsops, '_generation_of', fake)


def gen_expected(folder):
    """What a real partial's gen must be on this folder: None on Windows, an int on ext4/btrfs/xfs/f2fs, else
    either (tmpfs and drvfs have none)."""
    if IS_WIN:
        return 'none'
    return 'int' if fsops._mount_fstype(str(folder)) in GEN_FS else 'any'


def check_gen(gen, kind):
    if kind == 'none':
        assert gen is None
    elif kind == 'int':
        assert isinstance(gen, int) and not isinstance(gen, bool)
    else:
        assert gen is None or (isinstance(gen, int) and not isinstance(gen, bool))


# ---- the decision table (every platform)

def test_no_generation_on_either_side_dev_and_ino_decide(partial, monkeypatch):
    fs_gen(monkeypatch, None)
    other = partial.parent / ('y' + PART)
    other.write_bytes(b'not ours')
    with pytest.raises(OpError) as e:  # another inode: left alone
        fsops.remove_partial(str(other), ident(partial, None))
    assert e.value.code == 'changed' and other.read_bytes() == b'not ours'
    assert fsops.remove_partial(str(partial), ident(partial, None)) is True and not partial.exists()


def test_the_file_system_has_a_generation_and_the_request_none_left_alone(partial, monkeypatch):
    fs_gen(monkeypatch, 7)
    for i in (ident(partial, None), ident(partial)[:2]):  # (dev, ino) of an old caller reads as gen None
        with pytest.raises(OpError) as e:
            fsops.remove_partial(str(partial), i)
        assert e.value.code == 'changed' and partial.read_bytes() == b'ours'


def test_the_request_has_a_generation_and_the_file_system_none_left_alone(partial, monkeypatch):
    fs_gen(monkeypatch, None)
    with pytest.raises(OpError) as e:
        fsops.remove_partial(str(partial), ident(partial, 7))
    assert e.value.code == 'changed' and partial.read_bytes() == b'ours'


def test_another_generation_is_left_alone_the_same_one_is_removed(partial, monkeypatch):
    fs_gen(monkeypatch, 7)
    with pytest.raises(OpError) as e:
        fsops.remove_partial(str(partial), ident(partial, 8))
    assert e.value.code == 'changed' and partial.read_bytes() == b'ours'
    assert fsops.remove_partial(str(partial), ident(partial, 7)) is True and not partial.exists()


@pytest.mark.parametrize('err', [OSError(errno.EIO, 'I/O error'), PermissionError(errno.EACCES, 'denied'),
                                 OSError(errno.ESTALE, 'swapped')])
def test_a_generation_that_cannot_be_read_leaves_the_file_alone(partial, monkeypatch, err):
    fs_gen(monkeypatch, err)
    for gen in (None, 7):
        with pytest.raises(OpError) as e:
            fsops.remove_partial(str(partial), ident(partial, gen))
        assert e.value.code == 'changed' and partial.read_bytes() == b'ours'


def test_cleanup_partial_request_carries_gen(partial, monkeypatch):
    """run_op's cleanup-partial builds (dev, ino, gen); gen must be an int or absent, anything else means the request
    has no identity at all (the file stays)."""
    dev, ino, _ = ident(partial)
    base = dict(op='cleanup-partial', side='wsl', path=str(partial), roots=[str(partial.parent)], dev=dev, ino=ino)
    fs_gen(monkeypatch, 7)
    for bad in ('7', 7.0, True, None, [7]):
        with pytest.raises(OpError) as e:
            fsops.run_op(dict(base, gen=bad))
        assert e.value.code == 'changed' and partial.exists(), bad
    with pytest.raises(OpError):  # gen absent, the file system has one: not sure it is ours
        fsops.run_op(dict(base))
    assert partial.exists()
    assert fsops.run_op(dict(base, gen=7)) == {'removed': True} and not partial.exists()
    partial.write_bytes(b'ours again')
    dev, ino, _ = ident(partial)
    base = dict(base, dev=dev, ino=ino)
    fs_gen(monkeypatch, None)  # a file system without generations: a malformed gen is still no identity at all
    for bad in ('7', 7.0, True, False, None, [7]):
        with pytest.raises(OpError) as e:
            fsops.run_op(dict(base, gen=bad))
        assert e.value.code == 'changed' and partial.exists(), bad
    fs_gen(monkeypatch, 1)  # True == 1 in Python: a bool must not pass for generation 1
    with pytest.raises(OpError):
        fsops.run_op(dict(base, gen=True))
    assert partial.exists()
    fs_gen(monkeypatch, None)  # absent gen there: dev+ino decide
    assert fsops.run_op(dict(base)) == {'removed': True} and not partial.exists()


# ---- the real thing: copy_verify reports the triple and removes its own partial by it (every platform)

def _src(tmp_path, data=b'model-bytes' * 1000):
    src = tmp_path / 'src' / 'x.safetensors'
    src.parent.mkdir()
    src.write_bytes(data)
    dest = tmp_path / 'dest'
    dest.mkdir()
    return src, dest, dest / PART


def test_a_failed_copy_reports_the_triple_and_removes_its_own_partial(tmp_path):
    src, dest, partial = _src(tmp_path)
    st = os.stat(src)
    seen = []
    with pytest.raises(OpError) as e:
        fsops.copy_verify(str(src), str(dest), 'x.safetensors', str(partial), '0' * 64, st.st_size, st.st_mtime,
                          notify=lambda kind, path, i=None: seen.append((kind, path, i)))
    assert e.value.code == 'mismatch' and 'could not be removed' not in e.value.message
    assert [k for k, _, _ in seen] == ['partial-created', 'partial-removed'] and os.listdir(dest) == []
    made = seen[0][2]
    assert isinstance(made, tuple) and len(made) == 3 and isinstance(made[0], int) and made[1]
    check_gen(made[2], gen_expected(dest))


def test_a_cancelled_copy_removes_its_own_partial(tmp_path):
    src, dest, partial = _src(tmp_path)
    st = os.stat(src)
    cancel = threading.Event()
    cancel.set()
    seen = []
    with pytest.raises(OpError) as e:
        fsops.copy_verify(str(src), str(dest), 'x.safetensors', str(partial), sha(src.read_bytes()), st.st_size,
                          st.st_mtime, cancel=cancel, notify=lambda kind, path, i=None: seen.append((kind, i)))
    assert e.value.code == 'cancelled' and 'could not be removed' not in e.value.message
    assert os.listdir(dest) == [] and [k for k, _ in seen] == ['partial-created', 'partial-removed']
    assert len(seen[0][1]) == 3


def test_a_staged_partial_is_removed_by_the_identity_the_copy_returned(tmp_path):
    src, dest, partial = _src(tmp_path)
    st = os.stat(src)
    r = fsops.copy_verify(str(src), str(dest), 'x.safetensors', str(partial), sha(src.read_bytes()), st.st_size,
                          st.st_mtime, commit=False)
    assert len(r['ident']) == 3 and r['ident'][:2] == ident(partial)[:2]
    check_gen(r['ident'][2], gen_expected(dest))
    assert fsops.remove_partial(str(partial), r['ident']) is True and not partial.exists()


def test_a_rolled_back_commit_keeps_the_identity_through_the_rename(tmp_path, monkeypatch):
    """Brief item 6: a side file already renamed to its final name goes back to its partial name (a rename keeps the
    inode and its generation) and is then removed by the identity the copy recorded."""
    root = tmp_path / 'root'
    (root / 'loras').mkdir(parents=True)
    model = root / 'loras' / 'face.safetensors'
    model.write_bytes(b'model-bytes' * 1000)
    (root / 'loras' / 'face.json').write_bytes(b'{}')
    other = tmp_path / 'other'
    other.mkdir()
    real = fsops.rename_noreplace

    def flaky(src, dst):
        if os.path.basename(dst) == 'face.safetensors' and '.rulz-partial-' in os.path.basename(src):
            raise PermissionError(errno.EACCES, 'locked', src)  # the model's commit (it comes last) fails
        return real(src, dst)

    monkeypatch.setattr(fsops, 'rename_noreplace', flaky)
    seen = []
    st = os.stat(model)
    with pytest.raises(OpError) as e:
        fsops.run_op({'op': 'copy', 'side': 'win', 'src': str(model), 'dest_dir': str(other / 'in'),
                      'op_id': '0123456789ab', 'sha256': sha(model.read_bytes()), 'roots': [str(root), str(other)],
                      'expect_size': st.st_size, 'expect_mtime': st.st_mtime},
                     notify=lambda kind, path, i=None: seen.append((kind, os.path.basename(path), i)))
    assert 'could not be removed' not in e.value.message and 'stays at' not in e.value.message
    assert os.listdir(other) == [] and sorted(os.listdir(root / 'loras')) == ['face.json', 'face.safetensors']
    side = [i for k, n, i in seen if k == 'partial-created' and n.startswith('face.json')]
    assert len(side) == 2 and side[0] == side[1] and len(side[0]) == 3  # reported again after the rename back
    check_gen(side[0][2], gen_expected(other))


# ---- Linux: the real generation

@LINUX_ONLY
def test_linux_a_file_made_at_the_partials_name_after_an_unlink_is_left_alone(tmp_path):
    """The B19 bug on ext4: the new file gets the inode number of the removed partial, not its generation."""
    src, dest, partial = _src(tmp_path)
    st = os.stat(src)
    r = fsops.copy_verify(str(src), str(dest), 'x.safetensors', str(partial), sha(src.read_bytes()), st.st_size,
                          st.st_mtime, commit=False)
    mine = r['ident']
    os.unlink(partial)
    partial.write_bytes(b'someone elses, same name')
    with pytest.raises(OpError) as e:
        fsops.remove_partial(str(partial), mine)
    assert e.value.code == 'changed' and partial.read_bytes() == b'someone elses, same name'
    req = {'op': 'cleanup-partial', 'side': 'wsl', 'path': str(partial), 'roots': [str(dest)], 'dev': mine[0],
           'ino': mine[1]}
    if mine[2] is not None:
        req['gen'] = mine[2]
    with pytest.raises(OpError) as e:  # the request the Library sends after a killed helper
        fsops.run_op(req)
    assert e.value.code == 'changed' and partial.read_bytes() == b'someone elses, same name'


@LINUX_ONLY
def test_linux_the_generation_reader_and_its_errors(tmp_path, monkeypatch):
    import fcntl
    p = tmp_path / PART
    p.write_bytes(b'x')
    fd = os.open(str(p), os.O_RDONLY)
    try:
        check_gen(fsops._inode_generation(fd), gen_expected(tmp_path))
        for no in (errno.ENOTTY, errno.EOPNOTSUPP, getattr(errno, 'ENOTSUP', errno.EOPNOTSUPP), errno.ENOSYS):
            def none_here(*a, _no=no):
                raise OSError(_no, os.strerror(_no))
            monkeypatch.setattr(fcntl, 'ioctl', none_here)
            assert fsops._inode_generation(fd) is None  # this file system has no generation
        for no in (errno.EIO, errno.EBADF, errno.EINVAL, errno.EACCES):
            def broken(*a, _no=no):
                raise OSError(_no, os.strerror(_no))
            monkeypatch.setattr(fcntl, 'ioctl', broken)
            with pytest.raises(OSError):
                fsops._inode_generation(fd)
    finally:
        os.close(fd)


@LINUX_ONLY
def test_the_generation_request_is_sent_on_linux_only(tmp_path, monkeypatch):
    """FS_IOC_GETVERSION's number is Linux's: another POSIX system (macOS, BSD) may give the same number another
    meaning, so it is never sent there; no generation is read (None) and device + inode decide, as on Windows."""
    import fcntl
    p = tmp_path / PART
    p.write_bytes(b'x')
    sent = []

    def record(*a):
        sent.append(a)
        raise AssertionError('the ioctl was sent')

    monkeypatch.setattr(fcntl, 'ioctl', record)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        monkeypatch.setattr(fsops, 'IS_LINUX', False, raising=False)  # this process as if on macOS or a BSD
        assert fsops._inode_generation(fd) is None
        assert sent == []
    finally:
        os.close(fd)


@LINUX_ONLY
def test_linux_remove_partial_reads_the_generation_through_the_file_itself(partial, monkeypatch):
    other = partial.parent / 'other-file'
    other.write_bytes(b'other')
    with pytest.raises(OSError):  # the descriptor must be the file lstat saw
        fsops._generation_of(str(partial), os.lstat(other))

    def broken(fd):
        raise OSError(errno.EIO, 'I/O error')

    monkeypatch.setattr(fsops, '_inode_generation', broken)
    with pytest.raises(OpError) as e:
        fsops.remove_partial(str(partial), ident(partial, None))
    assert e.value.code == 'changed' and partial.exists()
    monkeypatch.setattr(fsops, '_inode_generation', lambda fd: None)
    assert fsops.remove_partial(str(partial), ident(partial, None)) and not partial.exists()


@WIN_ONLY
def test_windows_never_opens_the_partial_for_a_generation(partial, monkeypatch):
    opened = []

    def no_open(*a, **k):
        opened.append(a)
        raise OSError('the partial was opened')

    with monkeypatch.context() as m:
        m.setattr(fsops.os, 'open', no_open)  # in force for the removals too
        assert fsops._generation_of(str(partial), os.lstat(partial)) is None
        with pytest.raises(OpError):  # the request carries a generation, NTFS has none: left alone
            fsops.remove_partial(str(partial), ident(partial, 7))
        assert fsops.remove_partial(str(partial), ident(partial, None)) and not partial.exists()
    assert opened == []


# ---- the path across processes: agent line -> run_wsl -> Library -> cleanup-partial

def test_the_agent_puts_gen_on_the_partial_created_line(monkeypatch):
    if str(Path(wsl.AGENT).parent) not in sys.path:
        sys.path.insert(0, str(Path(wsl.AGENT).parent))
    import wsl_agent
    lines = []

    def fake_run_op(req, progress=None, cancel=None, notify=None):
        notify('partial-created', '/d/a.rulz-partial-0123456789ab', (11, 22, 33))
        notify('partial-created', '/d/b.rulz-partial-0123456789ab', (11, 23, None))
        notify('partial-created', '/d/c.rulz-partial-0123456789ab', (11, 24, True))
        notify('partial-removed', '/d/b.rulz-partial-0123456789ab')
        return {'left': []}

    monkeypatch.setattr(wsl_agent.fsops, 'run_op', fake_run_op)
    monkeypatch.setattr(wsl_agent, 'emit', lines.append)
    assert wsl_agent.cmd_fileop([json.dumps({'op': 'cleanup-dirs', 'paths': []})]) == 0
    notices = [x for x in lines if x['type'] in ('partial-created', 'partial-removed')]
    assert notices == [
        {'type': 'partial-created', 'path': '/d/a.rulz-partial-0123456789ab', 'dev': 11, 'ino': 22, 'gen': 33},
        {'type': 'partial-created', 'path': '/d/b.rulz-partial-0123456789ab', 'dev': 11, 'ino': 23},
        {'type': 'partial-created', 'path': '/d/c.rulz-partial-0123456789ab'},  # a gen not an int: no identity
        {'type': 'partial-removed', 'path': '/d/b.rulz-partial-0123456789ab'}]


def test_run_wsl_turns_the_notice_into_the_triple(monkeypatch):
    sent = [{'type': 'partial-created', 'path': '/d/a', 'dev': 11, 'ino': 22, 'gen': 33},
            {'type': 'partial-created', 'path': '/d/b', 'dev': 11, 'ino': 23},
            {'type': 'partial-created', 'path': '/d/c', 'dev': 11, 'ino': 24, 'gen': '33'},
            {'type': 'partial-created', 'path': '/d/d', 'dev': 11, 'ino': 25, 'gen': True},
            {'type': 'partial-created', 'path': '/d/e', 'ino': 26, 'gen': 5},
            {'type': 'partial-removed', 'path': '/d/b'},
            {'type': 'result', 'left': []}]

    def fake_agent(distro, args, on_line, cancel=None, **kw):
        for line in sent:
            on_line(dict(line))
        return 0

    monkeypatch.setattr(wsl, 'run_agent', fake_agent)
    got = []
    assert fileops.run_wsl('Ubuntu-24.04', {'op': 'copy'},
                           notify=lambda kind, path, i=None: got.append((kind, path, i))) == {'left': []}
    # a gen that is there but not an int is a line that cannot be trusted: no identity at all (the partial stays and
    # is reported), never "no generation" (which lets device and inode decide)
    assert got == [('partial-created', '/d/a', (11, 22, 33)), ('partial-created', '/d/b', (11, 23, None)),
                   ('partial-created', '/d/c', None), ('partial-created', '/d/d', None),
                   ('partial-created', '/d/e', None), ('partial-removed', '/d/b', None)]


def test_the_library_sends_gen_when_it_cleans_up_after_a_failed_wsl_copy(tmp_path, monkeypatch):
    """A killed helper: the Library removes the partials it was told about, each with its full identity."""
    dest = '/home/u/other'
    mine, nogen, removed = (dest + '/w.safetensors.rulz-partial-0123456789ab',
                            dest + '/w.json.rulz-partial-0123456789ab', dest + '/w.txt.rulz-partial-0123456789ab')
    reqs = []

    def fake_agent(distro, args, on_line, cancel=None, **kw):
        if args[0] != 'fileop':
            on_line({'type': 'done', 'count': 0})
            return 0
        req = json.loads(args[1])
        reqs.append(req)
        if req['op'] == 'copy':
            on_line({'type': 'partial-created', 'path': mine, 'dev': 11, 'ino': 22, 'gen': 33})
            on_line({'type': 'partial-created', 'path': nogen, 'dev': 11, 'ino': 23})
            on_line({'type': 'partial-created', 'path': removed, 'dev': 11, 'ino': 24, 'gen': 35})
            on_line({'type': 'partial-removed', 'path': removed})
            on_line({'type': 'error', 'message': 'the copy does not match', 'code': 'mismatch'})
            return 0
        on_line({'type': 'result', 'removed': True, 'left': []})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', fake_agent)
    monkeypatch.setattr(service, 'CLEANUP_DELAY', 0.0)
    lib = Library(Settings(roots=[Root('wsl-m', 'WSL models', 'wsl', '/home/u/models', 'comfyui')], hash_auto=False,
                           wsl_distro='Ubuntu-24.04'), data_dir=tmp_path / 'data')
    try:
        monkeypatch.setattr(lib, '_wsl_distro', lambda cancel=None: 'Ubuntu-24.04')
        info = {'row': {'sha256': 'a' * 64, 'size': 90}, 'side': 'wsl', 'runner': 'wsl', 'needs_hash': False,
                'files': [], 'req': {'op': 'copy', 'src': '/home/u/models/w.safetensors', 'dest_dir': dest,
                                     'op_id': '0123456789ab', 'roots': ['/home/u/models'], 'dest_roots': [],
                                     'expect_size': 90, 'expect_mtime': 1733000000.5}}
        with pytest.raises(OpFailed) as e:
            lib._do_copy(info)
        assert e.value.code == 'mismatch'
        cleanups = [{k: v for k, v in r.items() if k in ('path', 'dev', 'ino', 'gen')}
                    for r in reqs if r['op'] == 'cleanup-partial']
        assert cleanups == [{'path': mine, 'dev': 11, 'ino': 22, 'gen': 33}, {'path': nogen, 'dev': 11, 'ino': 23}]
    finally:
        lib.close()
