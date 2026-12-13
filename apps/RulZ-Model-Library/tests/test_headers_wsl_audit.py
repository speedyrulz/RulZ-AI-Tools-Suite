"""Audit fixes B7-B13 and B31 (headers.py, wsl.py, wsl_agent.py). POSIX-only cases (symlinked folders, FIFOs, names
that are not valid UTF-8) skip on Windows and run in WSL."""
import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import headers, wsl

POSIX = not sys.platform.startswith('win')
AGENT = Path(wsl.AGENT)


def agent_module():
    if str(AGENT.parent) not in sys.path:
        sys.path.insert(0, str(AGENT.parent))
    import wsl_agent
    return wsl_agent


def run_helper(*args, stdin=b'', timeout=30):
    proc = subprocess.run([sys.executable, str(AGENT), *map(str, args)], input=stdin, capture_output=True,
                          timeout=timeout)
    lines = [json.loads(x) for x in proc.stdout.decode('utf-8').splitlines() if x.strip()]
    return proc.returncode, lines, proc.stderr.decode('utf-8', errors='replace')


def _symlink(target, link):
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks not allowed here')


# ------------------------------------------------------------------ B7: one bad header never aborts a scan

def _nested_header(path, depth=100000):  # 3000 is enough on Windows Python, not on the WSL one
    raw = b'[' * depth + b']' * depth
    path.write_bytes(struct.pack('<Q', len(raw)) + raw)
    return path


def test_b7_deeply_nested_header_is_an_error_text_not_an_exception(tmp_path):
    """Old code: RecursionError escaped inspect_file (it caught only HeaderError and OSError)."""
    p = _nested_header(tmp_path / 'deep.safetensors')
    header, error = headers.inspect_file(str(p), 'safetensors', p.stat().st_size)
    assert header is None and error


def test_b7_any_unexpected_error_from_a_reader_is_an_error_text(tmp_path, monkeypatch):
    """Old code: MemoryError / anything else escaped inspect_file."""
    p = tmp_path / 'x.safetensors'
    p.write_bytes(b'x' * 100)
    for exc in (MemoryError(), RecursionError(), RuntimeError('odd')):
        def boom(path, exc=exc):
            raise exc
        monkeypatch.setattr(headers, 'read_safetensors', boom)
        header, error = headers.inspect_file(str(p), 'safetensors', 100)
        assert header is None and error.startswith('cannot read the header')


def test_b7_the_helper_walk_goes_on_after_a_nested_header(tmp_path, make_st):
    """Old code: the helper's scan died on the file (a RecursionError traceback, exit code 1)."""
    _nested_header(tmp_path / 'a_deep.safetensors')
    make_st(tmp_path / 'b_good.safetensors', {'x.lora_A.weight': ('F32', [2])})
    rc, lines, err = run_helper('scan', tmp_path)
    assert rc == 0, err
    files = {Path(x['path']).name: x for x in lines if x['type'] == 'file'}
    assert files['a_deep.safetensors']['error'] and files['a_deep.safetensors']['header'] is None
    assert files['b_good.safetensors']['error'] == ''
    assert lines[-1] == {'type': 'done', 'count': 2}


def test_b7_scan_root_keeps_going_and_stays_complete(tmp_path, make_st):
    from rulz_model_library import scan
    from rulz_model_library.config import Root
    _nested_header(tmp_path / 'a_deep.safetensors')
    make_st(tmp_path / 'b_good.safetensors', {'x.lora_A.weight': ('F32', [2])})
    root = Root(id='r1', label='t', side='win', path=str(tmp_path), kind='custom')
    got, errors = [], []
    complete = scan.scan_root(root, '', got.append, errors)
    assert complete is True  # a per-file header error does not make the root incomplete (as before)
    assert sorted(Path(r['path']).name for r in got) == ['a_deep.safetensors', 'b_good.safetensors']
    assert [r['header_ok'] for r in sorted(got, key=lambda r: r['path'])] == [False, True]


# ------------------------------------------------------------------ B8: real_path of a non-link is fully resolved

def test_b8_non_link_and_link_under_a_symlinked_root_share_one_real_path(tmp_path):
    """Old code: a (not a link) got real_path = path under the symlinked root, the link b got the resolved path."""
    disk = tmp_path / 'disk'
    disk.mkdir()
    (disk / 'a.safetensors').write_bytes(b'x' * 100)
    _symlink(disk, tmp_path / 'root')
    _symlink(tmp_path / 'root' / 'a.safetensors', tmp_path / 'root' / 'b.safetensors')
    got = {Path(i['path']).name: i for i in headers.iter_model_files(str(tmp_path / 'root'))}
    assert got['a.safetensors']['real_path'] == got['b.safetensors']['real_path'] == os.path.realpath(
        disk / 'a.safetensors')
    assert not got['a.safetensors']['is_link'] and got['b.safetensors']['is_link']


def test_b8_model_file_item_alone_resolves_its_folder(tmp_path):
    disk = tmp_path / 'disk'
    disk.mkdir()
    (disk / 'a.safetensors').write_bytes(b'x' * 100)
    _symlink(disk, tmp_path / 'root')
    item = headers.model_file_item(str(tmp_path / 'root' / 'a.safetensors'))
    assert item['real_path'] == os.path.realpath(disk / 'a.safetensors')
    again = headers.model_file_item(str(tmp_path / 'root' / 'a.safetensors'), real_dir=os.path.realpath(disk))
    assert again['real_path'] == item['real_path']


def test_b8_folder_is_resolved_once_per_directory_not_per_file(tmp_path, monkeypatch):
    """Old code: no realpath for a non-link at all (the bug); a per-file realpath would be the slow spot."""
    for d in ('one', 'two'):
        (tmp_path / d).mkdir()
        for n in range(5):
            (tmp_path / d / ('f%d.safetensors' % n)).write_bytes(b'x' * 10)
    calls = []
    real = os.path.realpath

    def spy(p, *a, **k):
        calls.append(str(p))
        return real(p, *a, **k)

    monkeypatch.setattr(os.path, 'realpath', spy)
    items = list(headers.iter_model_files(str(tmp_path)))
    assert len(items) == 10
    assert sorted(calls) == sorted([str(tmp_path / 'one'), str(tmp_path / 'two')])
    assert all(i['real_path'] == real(i['path']) for i in items)


def test_b8_scan_headers_pass_gives_the_same_real_path_as_the_walk(tmp_path, make_st):
    disk = tmp_path / 'disk'
    make_st(disk / 'a.safetensors', {'x.lora_A.weight': ('F32', [2])})
    _symlink(disk, tmp_path / 'root')
    root = str(tmp_path / 'root')
    _, walk, _ = run_helper('scan', root)
    stdin = (json.dumps({'root': root, 'path': os.path.join(root, 'a.safetensors')}) + '\n').encode()
    _, heads, _ = run_helper('scan-headers', stdin=stdin)
    a = [x for x in walk if x['type'] == 'file'][0]
    b = [x for x in heads if x['type'] == 'file'][0]
    assert a['real_path'] == b['real_path'] == os.path.realpath(disk / 'a.safetensors')


# ------------------------------------------------------------------ B9: a name that is not valid UTF-8

def _bad_name_file(folder, stem=b'bad\xff'):
    folder = os.fsencode(str(folder))
    path = folder + b'/' + stem + b'.safetensors'
    try:
        with open(path, 'wb') as f:
            f.write(b'x' * 100)
    except (OSError, UnicodeError):
        pytest.skip('this file system does not take a name that is not valid UTF-8')
    return os.fsdecode(path)


@pytest.mark.skipif(not POSIX, reason='needs a POSIX file system')
def test_b9_walk_skips_a_file_name_that_is_not_utf8_and_reports_it(tmp_path):
    """Old code: the file was listed with a lone-surrogate path (the index write then fails)."""
    bad = _bad_name_file(tmp_path)
    (tmp_path / 'good.safetensors').write_bytes(b'x' * 100)
    errors = []
    items = list(headers.iter_model_files(str(tmp_path), on_error=lambda p, m: errors.append((p, m))))
    assert [Path(i['path']).name for i in items] == ['good.safetensors']
    assert len(errors) == 1 and 'not valid UTF-8' in errors[0][1] and 'rename' in errors[0][1]
    errors[0][0].encode('utf-8')  # the reported path itself can be encoded (no lone surrogate)
    assert errors[0][0] != bad and 'bad\\xff.safetensors' in errors[0][0]


@pytest.mark.skipif(not POSIX, reason='needs a POSIX file system')
def test_b9_walk_does_not_descend_into_a_folder_with_a_bad_name(tmp_path):
    folder = os.fsencode(str(tmp_path)) + b'/dir\xfe'
    try:
        os.mkdir(folder)
    except (OSError, UnicodeError):
        pytest.skip('this file system does not take a name that is not valid UTF-8')
    with open(folder + b'/inside.safetensors', 'wb') as f:
        f.write(b'x' * 100)
    errors = []
    assert list(headers.iter_model_files(str(tmp_path), on_error=lambda p, m: errors.append((p, m)))) == []
    assert len(errors) == 1 and 'folder name is not valid UTF-8' in errors[0][1]
    errors[0][0].encode('utf-8')


@pytest.mark.skipif(not POSIX, reason='needs a POSIX file system')
def test_b9_helper_output_is_clean_and_the_batch_goes_on(tmp_path, make_st):
    """Old code: a file line with the surrogate path (\\udcff in the JSON) and no error line."""
    _bad_name_file(tmp_path)
    make_st(tmp_path / 'good.safetensors', {'x.lora_A.weight': ('F32', [2])})
    for cmd in ('scan', 'scan-list'):
        rc, lines, _ = run_helper(cmd, tmp_path)
        assert rc == 0
        files = [x for x in lines if x['type'] == 'file']
        assert [Path(x['path']).name for x in files] == ['good.safetensors']
        errs = [x for x in lines if x['type'] == 'error']
        assert len(errs) == 1 and 'not valid UTF-8' in errs[0]['message']
        for line in lines:  # every line survives a strict UTF-8 round trip, as the app's sqlite write needs
            json.dumps(line, ensure_ascii=False).encode('utf-8')
        assert lines[-1] == {'type': 'done', 'count': 1}


# ------------------------------------------------------------------ B10: only regular files

@pytest.mark.skipif(not POSIX or not hasattr(os, 'mkfifo'), reason='needs a FIFO')
def test_b10_a_fifo_with_a_model_name_is_not_listed(tmp_path):
    """Old code: the FIFO was listed (and hashing it blocked in open())."""
    os.mkfifo(tmp_path / 'x.safetensors')
    (tmp_path / 'ok.safetensors').write_bytes(b'x' * 100)
    assert headers.model_file_item(str(tmp_path / 'x.safetensors')) is None
    assert [Path(i['path']).name for i in headers.iter_model_files(str(tmp_path))] == ['ok.safetensors']
    _symlink(tmp_path / 'x.safetensors', tmp_path / 'link.safetensors')  # a link to a FIFO is no regular file either
    assert headers.model_file_item(str(tmp_path / 'link.safetensors')) is None


@pytest.mark.skipif(not POSIX or not hasattr(os, 'mkfifo'), reason='needs a FIFO')
def test_b10_hash_of_a_fifo_answers_at_once(tmp_path):
    """Old code: open() of a FIFO with no writer blocked forever (the subprocess timeout fires)."""
    os.mkfifo(tmp_path / 'x.safetensors')
    rc, lines, _ = run_helper('hash', tmp_path / 'x.safetensors', timeout=15)
    assert rc == 0 and lines[-1]['type'] == 'error' and 'regular file' in lines[-1]['message']


def test_b10_a_link_is_broken_only_for_enoent_enotdir_eloop(tmp_path, monkeypatch):
    """Old code: any stat error on a link (a permission error too) listed it as BROKEN_LINK."""
    real = tmp_path / 'real.safetensors'
    real.write_bytes(b'x' * 100)
    link = tmp_path / 'link.safetensors'
    _symlink(real, link)
    assert headers.model_file_item(str(link))['error'] == ''
    gone = tmp_path / 'gone.safetensors'
    _symlink(tmp_path / 'nowhere', gone)
    assert headers.model_file_item(str(gone))['error'] == headers.BROKEN_LINK
    if POSIX:
        _symlink(tmp_path / 'loop2.safetensors', tmp_path / 'loop1.safetensors')
        _symlink(tmp_path / 'loop1.safetensors', tmp_path / 'loop2.safetensors')
        assert headers.model_file_item(str(tmp_path / 'loop1.safetensors'))['error'] == headers.BROKEN_LINK
    real_stat = os.stat

    def denied(p, *a, **k):
        if str(p) == str(link):
            raise PermissionError(13, 'Permission denied')
        return real_stat(p, *a, **k)

    monkeypatch.setattr(os, 'stat', denied)
    errors = []
    assert headers.model_file_item(str(link), lambda p, m: errors.append((p, m))) is None
    assert errors and 'Permission denied' in errors[0][1]


@pytest.mark.skipif(not POSIX, reason='needs a POSIX file system')
def test_b10_hash_still_hashes_a_regular_file(tmp_path):
    import hashlib
    p = tmp_path / 'a.safetensors'
    p.write_bytes(b'abc' * 1000)
    rc, lines, _ = run_helper('hash', p)
    assert rc == 0 and lines[-1]['sha256'] == hashlib.sha256(b'abc' * 1000).hexdigest()


# ------------------------------------------------------------------ B11, B12: wsl.py process handling

def _fake_agent(monkeypatch, code):
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-c', code])


def test_b11_stderr_tail_is_decoded_like_wsl_exe_output(monkeypatch):
    """Old code: the tail was decoded as UTF-8, so UTF-16-LE text came back with NULs between the letters."""
    _fake_agent(monkeypatch, "import sys; sys.stderr.buffer.write('boom text'.encode('utf-16-le')); sys.exit(3)")
    got = []
    assert wsl.run_agent('d', ['x'], got.append) == 3
    assert got[-1]['type'] == 'stderr' and got[-1]['message'] == 'boom text'


def test_b11_stderr_pipe_is_closed_and_the_watcher_has_ended(monkeypatch):
    """Old code: proc.stderr was never closed (a ResourceWarning and a leaked handle per run)."""
    _fake_agent(monkeypatch, "import sys; sys.stderr.write('x'); print('{\"type\": \"done\"}')")
    procs = []
    real_popen = subprocess.Popen

    def spy(*a, **k):
        p = real_popen(*a, **k)
        procs.append(p)
        return p

    monkeypatch.setattr(subprocess, 'Popen', spy)
    assert wsl.run_agent('d', ['x'], lambda o: None) == 0
    assert procs[0].stderr.closed and procs[0].stdout.closed
    assert not any(t.name == 'wsl-agent-watch' and t.is_alive() for t in threading.enumerate())


def test_b11_a_stalled_agent_is_still_reported(monkeypatch):
    _fake_agent(monkeypatch, "import time; print('{\"type\": \"progress\", \"done\": 1}', flush=True); time.sleep(30)")
    got = []
    t0 = time.monotonic()
    assert wsl.run_agent('d', ['x'], got.append, stall_timeout=1.0) == -1
    assert time.monotonic() - t0 < 20
    assert got[-1]['type'] == 'error' and 'no progress' in got[-1]['message']


@pytest.mark.parametrize('dies', [True, False])
def test_b12_list_cancellable_bounds_its_waits_and_closes_stdout(monkeypatch, dies):
    """Old code: proc.wait() with no timeout, and stdout never closed. Review fix: stdout is closed only once the
    process has ended (on Windows a reader thread holds the pipe while wsl.exe runs, so close() would wait for it)."""
    class Pipe:
        closed = False

        def close(self):
            self.closed = True

    class FakeProc:
        returncode = None

        def __init__(self, *a, **k):
            self.stdout = Pipe()
            self.waits = []

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired('wsl.exe', timeout)

        def poll(self):
            return self.returncode

        def kill(self):
            pass

        def wait(self, timeout=None):
            self.waits.append(timeout)
            if timeout is None:
                raise AssertionError('an unbounded wait')
            if dies:
                self.returncode = 1
                return 1
            raise subprocess.TimeoutExpired('wsl.exe', timeout)

    made = []

    def make(*a, **k):
        made.append(FakeProc())
        return made[0]

    monkeypatch.setattr(subprocess, 'Popen', make)
    cancel = threading.Event()
    cancel.set()
    assert wsl._list_cancellable(cancel, 5.0) == (-1, b'')
    assert made[0].waits and None not in made[0].waits
    assert made[0].stdout.closed == dies


# ------------------------------------------------------------------ B13: first bytes, GGUF string length

def test_b13_a_protocol_0_pickle_is_not_called_a_bad_pytorch_file(tmp_path):
    """Old code: 'not a PyTorch file (unexpected first bytes)' for a protocol 0/1 pickle (first byte neither PK nor
    0x80)."""
    for name, blob in (('p0.pt', b'(dp0\n.' + b'\x00' * 2000000), ('p1.ckpt', b'}q\x00.' + b'\x00' * 10)):
        p = tmp_path / name
        p.write_bytes(blob)
        assert headers.inspect_file(str(p), headers.FORMATS[p.suffix], len(blob)) == (None, '')


def test_b13_an_unreadable_pytorch_file_is_still_reported(tmp_path):
    header, error = headers.inspect_file(str(tmp_path / 'missing.pt'), 'pt', 5)
    assert header is None and 'cannot read' in error


def test_b13_gguf_string_array_with_an_absurd_length_is_not_sane(tmp_path):
    """Old code: _gguf_skip_strings had no length check, so this said 'cut off' instead of 'not sane'."""
    def gstr(s):
        b = s.encode()
        return struct.pack('<Q', len(b)) + b

    blob = b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 0, 1)
    blob += gstr('tokenizer.tokens') + struct.pack('<I', 9) + struct.pack('<I', 8) + struct.pack('<Q', 100)
    blob += struct.pack('<Q', headers.MAX_GGUF_STRING + 1) + b'\x00' * 64
    p = tmp_path / 'm.gguf'
    p.write_bytes(blob)
    with pytest.raises(headers.HeaderError, match='not sane'):
        headers.read_gguf(p)


# ------------------------------------------------------------------ B31: heartbeat before the dry-run

def test_b31_fileop_heartbeat_runs_during_the_dry_run(monkeypatch):
    """Old code: the dry-run ran before the heartbeat thread started, so no progress line came during it."""
    agent = agent_module()
    monkeypatch.setattr(agent, 'PROGRESS_EVERY', 0.05)
    lines = []
    monkeypatch.setattr(agent, 'emit', lines.append)
    seen = {}

    def fake_run_op(req, progress=None, cancel=None, notify=None):
        if req.get('dry_run'):
            time.sleep(0.5)
            seen['progress_during_dry_run'] = [x for x in lines if x.get('type') == 'progress']
            return {'files': []}
        return {'ok': True}

    monkeypatch.setattr(agent.fsops, 'run_op', fake_run_op)
    assert agent.cmd_fileop([json.dumps({'op': 'copy', 'src': 'a', 'dst': 'b'})]) == 0
    assert seen['progress_during_dry_run']
    assert lines[-1]['type'] == 'result'


# ------------------------------------------------------------------ review fixes

def test_a_resolved_path_that_is_not_utf8_is_not_stored(tmp_path):
    """Review finding: a non-link's real_path is its folder's realpath + name; a folder outside the root whose real
    path is not valid UTF-8 (POSIX) gave a lone surrogate that SQLite refuses, failing the whole batch."""
    f = tmp_path / 'm.safetensors'
    f.write_bytes(b'x' * 2048)
    item = headers.model_file_item(str(f), real_dir='/some/folder\udcff')
    assert item is not None and item['real_path'] == str(f)
    item['real_path'].encode('utf-8')


@pytest.mark.skipif(not POSIX or not hasattr(os, 'mkfifo'), reason='needs a FIFO')
def test_hash_of_a_fifo_closes_its_descriptor_once_when_the_pipe_breaks(tmp_path, monkeypatch):
    """Review finding: the descriptor was closed, then emit() raised (the parent hung up) and the handler closed it
    a second time (EBADF, or a reused descriptor)."""
    agent = agent_module()
    fifo = tmp_path / 'f.safetensors'
    os.mkfifo(fifo)
    closed = []
    real_close = os.close

    def close(fd):
        closed.append(fd)
        real_close(fd)

    def emit(_line):
        raise BrokenPipeError()
    monkeypatch.setattr(agent.os, 'close', close)
    monkeypatch.setattr(agent, 'emit', emit)
    try:
        agent.cmd_hash([str(fifo)])
    except BrokenPipeError:
        pass
    assert len(closed) == 1
