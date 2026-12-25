"""P3: a rescan of a WSL folder reads only the headers of the files whose size or mtime changed.

Pass 1 (scan-list) lists the files without reading a header; the app keeps the rows whose size and mtime did not
change; pass 2 (scan-headers, the paths on the helper's standard input) reads the headers of the others. The index
must be what a full rescan leaves.

- the helper really run (Linux hosts only: its paths are POSIX paths), against a full rescan of the same tree;
- the app side with a fake helper (every host): the compare, the records, the failure and cancel paths;
- wsl.run_agent with input data: a long input does not deadlock.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from rulz_model_library import headers, scan, wsl
from rulz_model_library.config import Root
from rulz_model_library.index import Index

POSIX = not sys.platform.startswith('win')
AGENT = Path(wsl.AGENT)


def agent_module():
    if str(AGENT.parent) not in sys.path:
        sys.path.insert(0, str(AGENT.parent))
    import wsl_agent
    return wsl_agent


# ---------------------------------------------------------------- the helper itself

def run_helper(*args, stdin=b''):
    proc = subprocess.run([sys.executable, str(AGENT), *map(str, args)], input=stdin, capture_output=True)
    lines = [json.loads(x) for x in proc.stdout.decode('utf-8').splitlines() if x.strip()]
    return proc.returncode, lines, proc.stderr.decode('utf-8', errors='replace')


def test_scan_list_lists_the_files_without_reading_a_header(tmp_path, make_st, make_gguf):
    make_st(tmp_path / 'loras' / 'a.safetensors', {'x.lora_A.weight': ('F32', [2])}, {'ss_seed': '7'})
    make_gguf(tmp_path / 'llm' / 'm.gguf')
    make_st(tmp_path / 'bad.safetensors', cut=4)  # a broken header: scan-list does not know, and does not look
    rc_full, full, _ = run_helper('scan', tmp_path)
    rc, listed, _ = run_helper('scan-list', tmp_path)
    assert rc == 0 and rc_full == 0
    files = [x for x in listed if x['type'] == 'file']
    assert [x['path'] for x in files] == [x['path'] for x in full if x['type'] == 'file']  # same walk, same order
    assert all('header' not in x and x['error'] == '' for x in files)
    assert listed[-1] == {'type': 'done', 'count': 3}
    for a, b in zip(files, [x for x in full if x['type'] == 'file']):
        assert {k: v for k, v in b.items() if k not in ('header', 'error')} == {k: v for k, v in a.items() if k != 'error'}


def test_scan_list_never_calls_the_header_reader(tmp_path, make_st, monkeypatch, capsys):
    make_st(tmp_path / 'a.safetensors')
    agent = agent_module()

    def boom(*a, **k):
        raise AssertionError('a header was read')

    monkeypatch.setattr(agent.headers, 'inspect_file', boom)
    assert agent.cmd_scan_list([str(tmp_path)]) == 0
    assert '"type": "done"' in capsys.readouterr().out
    assert run_helper('scan-list')[0] == 2  # a folder is needed, as for scan


def test_scan_list_has_the_error_lines_of_scan(tmp_path):
    rc, lines, _ = run_helper('scan-list', tmp_path / 'nope')
    assert rc == 0 and lines[0]['type'] == 'error' and 'not found' in lines[0]['message'] and lines[-1]['type'] == 'done'


def test_scan_headers_reads_the_paths_from_stdin_and_looks_at_each_file_fresh(tmp_path, make_st):
    a = make_st(tmp_path / 'a.safetensors', {'w': ('F32', [2])}, {'ss_seed': '1'})
    b = make_st(tmp_path / 'b.safetensors')
    c = tmp_path / 'ü ß.safetensors'  # a non-ASCII name
    make_st(c)
    gone = tmp_path / 'gone.safetensors'
    stdin = ''.join(json.dumps(x) + '\n' for x in (
        {'root': str(tmp_path), 'path': str(a)}, str(b), {'root': str(tmp_path), 'path': str(c)},
        {'root': str(tmp_path), 'path': str(gone)}, {'root': str(tmp_path), 'path': str(tmp_path / 'x.txt')})).encode()
    rc, lines, _ = run_helper('scan-headers', stdin=stdin)
    assert rc == 0
    files = {Path(x['path']).name: x for x in lines if x['type'] == 'file'}
    assert set(files) == {'a.safetensors', 'b.safetensors', 'ü ß.safetensors'}  # gone and not-a-model: no line
    assert lines[-1] == {'type': 'done', 'count': 3}
    st = os.stat(a)
    assert files['a.safetensors']['size'] == st.st_size and files['a.safetensors']['mtime'] == st.st_mtime
    assert files['a.safetensors']['header']['metadata']['ss_seed'] == '1' and files['a.safetensors']['root'] == str(tmp_path)
    assert files['b.safetensors']['root'] == ''  # a bare string has no root
    assert run_helper('scan-headers', 'x')[0] == 2  # paths are never arguments


@pytest.mark.skipif(not POSIX, reason='folder links need admin rights on Windows')
def test_scan_headers_skips_a_file_reached_through_a_folder_link(tmp_path, make_st):
    """A folder of the root replaced by a link to another folder between the passes: the walk (os.walk,
    followlinks=False) would not go there, so pass 2 does not list the file reached through it either."""
    root = tmp_path / 'root'
    a = make_st(root / 'sub' / 'a.safetensors')  # pass 1 listed it here
    other = tmp_path / 'elsewhere'
    make_st(other / 'a.safetensors')
    (root / 'sub' / 'a.safetensors').unlink()
    (root / 'sub').rmdir()
    os.symlink(str(other), str(root / 'sub'))  # now sub is a link to another folder
    plain = make_st(root / 'b.safetensors')
    stdin = ''.join(json.dumps({'root': str(root), 'path': str(p)}) + '\n' for p in (a, plain)).encode()
    rc, lines, _ = run_helper('scan-headers', stdin=stdin)
    assert rc == 0
    assert [Path(x['path']).name for x in lines if x['type'] == 'file'] == ['b.safetensors']
    assert lines[-1] == {'type': 'done', 'count': 1}
    rc, full, _ = run_helper('scan', root)  # what one walk lists now
    assert [Path(x['path']).name for x in full if x['type'] == 'file'] == ['b.safetensors']


def test_scan_headers_tells_a_bad_line_and_goes_on(tmp_path, make_st):
    a = make_st(tmp_path / 'a.safetensors')
    rc, lines, _ = run_helper('scan-headers', stdin=('not json\n' + json.dumps(5) + '\n' + json.dumps(str(a)) + '\n').encode())
    assert rc == 0
    assert [x['type'] for x in lines if x['type'] != 'progress'] == ['error', 'error', 'file', 'done']


# ---------------------------------------------------------------- run_agent with input

def test_run_agent_sends_a_long_input_without_a_deadlock(monkeypatch):
    """The helper answers every input line at once (so its output pipe fills while the app is still writing): the old
    way of writing all input first, in the reading thread, would hang here."""
    script = ("import sys, json\n"
              "n = 0\n"
              "for raw in sys.stdin.buffer:\n"
              "    n += 1\n"
              "    sys.stdout.write(json.dumps({'type': 'echo', 'path': json.loads(raw.decode())['path'], 'pad': 'x' * 200}) + '\\n')\n"
              "    sys.stdout.flush()\n"
              "sys.stdout.write(json.dumps({'type': 'done', 'count': n}) + '\\n')\n")
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-c', script])
    paths = ['/m/%d/%s.safetensors' % (i, 'ü' if i % 3 == 0 else 'n\nl' if i % 7 == 0 else 'p') for i in range(20000)]
    data = ''.join(json.dumps({'root': '/m', 'path': p}) + '\n' for p in paths).encode('ascii')
    got = []
    box = {}

    def go():
        box['rc'] = wsl.run_agent('x', ['scan-headers'], got.append, input_data=data, idle_timeout=60)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(60)
    assert not t.is_alive(), 'run_agent hung on a long input'
    assert box['rc'] == 0
    assert [x['path'] for x in got if x['type'] == 'echo'] == paths
    assert got[-1] == {'type': 'done', 'count': 20000}


def test_run_agent_refuses_input_together_with_cancel_grace():
    with pytest.raises(ValueError):
        wsl.run_agent('x', ['scan-headers'], lambda x: None, input_data=b'', cancel_grace=1.0)


def test_run_agent_without_input_still_gives_the_agent_no_stdin(monkeypatch):
    script = "import sys\nprint('{\"type\": \"eof\", \"data\": %d}' % len(sys.stdin.buffer.read()))\n"
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-c', script])
    got = []
    assert wsl.run_agent('x', ['ping'], got.append) == 0
    assert got == [{'type': 'eof', 'data': 0}]


# ---------------------------------------------------------------- the app side with a fake helper

ROOT = Root('wsl-comfyui', 'ComfyUI', 'wsl', '/home/u/ComfyUI/models', 'comfyui')


def file_entry(rel, size=1000, mtime=1733000000.5, error='', seed='1', is_link=False):
    path = ROOT.path + '/' + rel
    return {'path': path, 'size': size, 'mtime': mtime, 'fmt': 'safetensors', 'is_link': is_link, 'real_path': path,
            'error': error,
            'header': None if error else {'metadata': {'ss_base_model_version': 'sdxl', 'seed': seed,
                                                                   'rz_v': headers.FAMILY_RULES},
                                          'tensor_count': 2, 'tensor_hints': {'lora': 'lora' in rel},
                                          'sig': 'sig-' + seed}}


class FakeHelper:
    """wsl.run_agent standing in for the helper: `world` is the folder (path -> entry)."""

    def __init__(self, monkeypatch, world):
        self.world = world
        self.calls = []
        self.after_list = None
        self.pass1_done = True
        self.pass2_done = True
        monkeypatch.setattr(wsl, 'run_agent', self.run_agent)

    def line(self, e, with_header):
        d = {'type': 'file', 'root': ROOT.path, 'path': e['path'], 'size': e['size'], 'mtime': e['mtime'],
             'is_link': e['is_link'], 'real_path': e['real_path'], 'format': e['fmt'], 'error': e['error']}
        if with_header:
            d['header'] = e['header']
        return d

    def run_agent(self, distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None, cancel_grace=0.0,
                  input_data=None):
        self.calls.append((list(args), input_data))
        if args[0] in ('scan', 'scan-list'):
            for e in sorted(self.world.values(), key=lambda x: x['path']):
                on_line(self.line(e, args[0] == 'scan'))
            if self.pass1_done:
                on_line({'type': 'done', 'count': len(self.world)})
            if args[0] == 'scan-list' and self.after_list:
                self.after_list()
            return 0
        if args[0] == 'scan-headers':
            n = 0
            for raw in (input_data or b'').decode('ascii').splitlines():
                obj = json.loads(raw)
                e = self.world.get(obj['path'])
                if e is not None:
                    on_line(self.line(e, True))
                    n += 1
            if self.pass2_done:
                on_line({'type': 'done', 'count': n})
            return 0
        return 2

    def names(self):
        return [c[0][0] for c in self.calls]

    def sent(self):
        return [json.loads(x)['path'] for c in self.calls if c[0][0] == 'scan-headers'
                for x in c[1].decode('ascii').splitlines()]


def rescan(known_records, has_known=True, cancel=None):
    out, errors = {}, []

    def emit(rec):
        out[rec['key']] = rec

    ok = scan.scan_root(ROOT, 'Ubuntu-24.04', emit, errors, cancel, known=known_records.get if known_records is not None else None,
                        has_known=(lambda: has_known))
    return ok, out, errors


@pytest.fixture
def world():
    return {e['path']: e for e in (file_entry('loras/a.safetensors', seed='a'), file_entry('loras/b.safetensors', 2000, seed='b'),
                                   file_entry('checkpoints/c.safetensors', 3000, seed='c'),
                                   file_entry('checkpoints/dead.safetensors', error=headers.BROKEN_LINK, is_link=True))}


def first_scan(monkeypatch, world):
    fake = FakeHelper(monkeypatch, world)
    ok, recs, errors = rescan({}, has_known=False)
    assert ok and not errors and fake.names() == ['scan']  # no rows yet: the one-pass scan, as before
    assert len(recs) == 4
    return fake, recs


def test_a_first_scan_is_the_old_one_pass_scan(monkeypatch, world):
    fake, recs = first_scan(monkeypatch, world)
    r = recs['wsl:' + ROOT.path + '/loras/a.safetensors']
    assert r['kind'] == 'lora' and r['base_model'] == 'sdxl' and r['meta']['seed'] == 'a' and r['sig'] == 'sig-a'


def test_a_rescan_with_nothing_changed_reads_no_header_and_gives_the_same_records(monkeypatch, world):
    fake, first = first_scan(monkeypatch, world)
    fake.calls.clear()
    ok, again, errors = rescan(first)
    assert ok and not errors
    assert fake.names() == ['scan-list']  # no second pass: nothing needed a header
    assert again == first  # the very records a full scan gives (a broken link included)
    ok, full, _ = rescan(None, has_known=False)
    assert full == again


def test_only_the_changed_new_and_unread_files_are_sent_for_their_headers(monkeypatch, world):
    fake, first = first_scan(monkeypatch, world)
    a, b, c = (ROOT.path + '/loras/a.safetensors', ROOT.path + '/loras/b.safetensors',
               ROOT.path + '/checkpoints/c.safetensors')
    world[a] = dict(world[a], mtime=world[a]['mtime'] + 60)  # mtime only
    world[b] = dict(world[b], size=2500, header=dict(world[b]['header'], sig='sig-b2'))  # size
    new = ROOT.path + '/loras/new ü\n.safetensors'
    world[new] = dict(file_entry('loras/new ü\n.safetensors', seed='n'), path=new, real_path=new)
    del world[c]  # removed
    fake.calls.clear()
    ok, again, errors = rescan(first)
    assert ok and not errors and fake.names() == ['scan-list', 'scan-headers']
    assert sorted(fake.sent()) == sorted([a, b, new])  # not c (gone), not the broken link
    full_ok, full, _ = rescan(None, has_known=False)
    assert again == full and set(again) == {'wsl:' + p for p in world}
    assert again['wsl:' + b]['size'] == 2500 and again['wsl:' + b]['sig'] == 'sig-b2'


def test_a_row_without_a_good_header_is_read_again(monkeypatch, world):
    fake, first = first_scan(monkeypatch, world)
    key = 'wsl:' + ROOT.path + '/loras/a.safetensors'
    first[key]['header_ok'] = False
    first[key]['error'] = 'bad header'
    fake.calls.clear()
    ok, again, _ = rescan(first)
    assert ok and fake.sent() == [ROOT.path + '/loras/a.safetensors']


def test_a_file_that_changed_or_vanished_between_the_passes_is_taken_as_it_is_then(monkeypatch, world):
    fake, first = first_scan(monkeypatch, world)
    a, b, c = (ROOT.path + '/loras/a.safetensors', ROOT.path + '/loras/b.safetensors',
               ROOT.path + '/checkpoints/c.safetensors')
    world[a] = dict(world[a], mtime=world[a]['mtime'] + 60)
    world[b] = dict(world[b], mtime=world[b]['mtime'] + 60)

    def between():
        del world[a]  # gone before its header was read
        world[b] = dict(world[b], size=777, header=dict(world[b]['header'], sig='sig-late'))  # changed again

    fake.after_list = between
    ok, again, errors = rescan(first)
    assert ok and not errors
    assert 'wsl:' + a not in again  # a full scan at that moment would not list it either
    assert again['wsl:' + b]['size'] == 777 and again['wsl:' + b]['sig'] == 'sig-late'  # the helper's fresh look
    assert again['wsl:' + c] == first['wsl:' + c]


def test_a_failed_first_pass_is_incomplete_and_reads_no_headers(monkeypatch, world):
    fake, first = first_scan(monkeypatch, world)
    world[ROOT.path + '/loras/a.safetensors'] = dict(world[ROOT.path + '/loras/a.safetensors'], size=1)
    fake.pass1_done = False
    fake.calls.clear()
    ok, again, errors = rescan(first)
    assert not ok and errors and fake.names() == ['scan-list']


def test_a_failed_second_pass_is_incomplete(monkeypatch, world):
    fake, first = first_scan(monkeypatch, world)
    world[ROOT.path + '/loras/a.safetensors'] = dict(world[ROOT.path + '/loras/a.safetensors'], size=1)
    fake.pass2_done = False
    ok, again, errors = rescan(first)
    assert not ok and errors and fake.names()[-2:] == ['scan-list', 'scan-headers']


def test_error_lines_of_both_passes_make_the_root_incomplete(monkeypatch, world):
    fake, first = first_scan(monkeypatch, world)
    real = fake.run_agent

    def with_error(distro, args, on_line, *a, **k):
        if args[0] == 'scan-list':
            on_line({'type': 'error', 'path': ROOT.path + '/locked', 'message': 'permission denied'})
        return real(distro, args, on_line, *a, **k)

    monkeypatch.setattr(wsl, 'run_agent', with_error)
    ok, again, errors = rescan(first)
    assert not ok and any('permission denied' in e for e in errors)
    assert again == first  # the rows of the files that were seen are all still given


def test_a_cancel_in_either_pass_gives_an_incomplete_root(monkeypatch, world):
    fake, first = first_scan(monkeypatch, world)
    world[ROOT.path + '/loras/a.safetensors'] = dict(world[ROOT.path + '/loras/a.safetensors'], size=1)
    cancel = threading.Event()
    fake.after_list = cancel.set  # cancelled while the second pass is about to start
    fake.calls.clear()
    ok, again, errors = rescan(first, cancel=cancel)
    assert not ok and fake.names() == ['scan-list']  # no second pass after a cancel
    cancel2 = threading.Event()
    fake.after_list = None
    real = fake.run_agent

    def cancel_in_second(distro, args, on_line, *a, **k):
        if args[0] == 'scan-headers':
            cancel2.set()
            return -1
        return real(distro, args, on_line, *a, **k)

    monkeypatch.setattr(wsl, 'run_agent', cancel_in_second)
    ok, again, errors = rescan(first, cancel=cancel2)
    assert not ok


def test_the_index_row_rule_with_a_real_index(tmp_path, monkeypatch, world):
    """known = Index.get with no has_known: rows of the root decide between the one-pass and the two-pass scan."""
    fake = FakeHelper(monkeypatch, world)
    ix = Index(tmp_path / 'i.sqlite')
    try:
        recs, errors = [], []
        assert scan.scan_root(ROOT, 'd', recs.append, errors, known=ix.get) and fake.names() == ['scan']
        sid = ix.begin_scan()
        ix.upsert_files(recs, sid)
        fake.calls.clear()
        again, errors = [], []
        assert scan.scan_root(ROOT, 'd', again.append, errors, known=ix.get) and fake.names() == ['scan-list']
        assert {r['key']: r for r in again}.keys() == {r['key'] for r in recs}
    finally:
        ix.close()


# ---------------------------------------------------------------- the helper really run (Linux)

linux_only = pytest.mark.skipif(not POSIX, reason='the real helper runs on POSIX paths')


@pytest.fixture
def real_agent(monkeypatch):
    """wsl.run_agent against the real helper as a local process, with a log of what each run was asked."""
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-B', str(AGENT), *args])
    log = []
    real = wsl.run_agent

    def logged(distro, args, on_line, cancel=None, *a, **k):
        log.append((list(args), k.get('input_data')))
        out = real(distro, args, on_line, cancel, *a, **k)
        hook = hooks.get(args[0])
        if hook:
            hook()
        return out

    hooks = {}
    monkeypatch.setattr(wsl, 'run_agent', logged)
    logged.log, logged.hooks = log, hooks
    return logged


def tree(tmp_path, make_st, make_gguf):
    root = tmp_path / 'models'
    make_st(root / 'loras' / 'a.safetensors', {'x.lora_A.weight': ('F32', [2])}, {'ss_seed': '7'})
    make_st(root / 'loras' / 'b.safetensors', {'w': ('F32', [4])}, {'ss_seed': '8'})
    make_gguf(root / 'llm' / 'm.gguf')
    make_st(root / 'checkpoints' / 'c.safetensors', {'w': ('F32', [8])}, {'ss_base_model_version': 'sdxl'})
    os.symlink(str(tmp_path / 'missing.safetensors'), str(root / 'checkpoints' / 'dead.safetensors'))
    os.symlink(str(root / 'loras' / 'a.safetensors'), str(root / 'loras' / 'link.safetensors'))
    return Root('wsl-comfyui', 'ComfyUI', 'wsl', str(root), 'comfyui')


def real_scan(root, known=None, has_known=True, cancel=None):
    out, errors = {}, []
    ok = scan.scan_root(root, 'x', lambda r: out.__setitem__(r['key'], r), errors, cancel,
                        known=known.get if known is not None else None, has_known=(lambda: has_known))
    return ok, out, errors


def bump(path, **kw):
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))


@linux_only
def test_the_real_helper_rescan_equals_a_full_rescan(tmp_path, make_st, make_gguf, real_agent):
    root = tree(tmp_path, make_st, make_gguf)
    ok, first, errors = real_scan(root, None, has_known=False)
    assert ok and not errors and [c[0][0] for c in real_agent.log] == ['scan'] and len(first) == 6
    real_agent.log.clear()

    # nothing changed: no header read, the same records
    ok, again, errors = real_scan(root, first)
    assert ok and not errors and [c[0][0] for c in real_agent.log] == ['scan-list']
    assert again == first
    real_agent.log.clear()

    # changes: mtime only, size, content with the same size and mtime (not seen, as on Windows), new, removed
    p = Path(root.path)
    bump(p / 'loras' / 'a.safetensors')
    make_st(p / 'loras' / 'b.safetensors', {'w': ('F32', [4]), 'v': ('F32', [4])}, {'ss_seed': '9'})
    c_before = os.stat(p / 'checkpoints' / 'c.safetensors')
    raw = (p / 'checkpoints' / 'c.safetensors').read_bytes()
    (p / 'checkpoints' / 'c.safetensors').write_bytes(raw.replace(b'sdxl', b'sd15'))
    os.utime(p / 'checkpoints' / 'c.safetensors', ns=(c_before.st_atime_ns, c_before.st_mtime_ns))
    make_st(p / 'loras' / 'new ü.safetensors', {'w': ('F32', [2])}, {'ss_seed': 'n'})
    (p / 'llm' / 'm.gguf').unlink()
    ok, again, errors = rescan_vs_full(root, first, real_agent)
    assert not errors
    sent = sorted(Path(x).name for x in sent_paths(real_agent))
    # a (mtime), b (size), the new file, and the link to a (its own mtime is a's): never c (unchanged to the eye)
    assert sent == ['a.safetensors', 'b.safetensors', 'link.safetensors', 'new ü.safetensors']
    assert 'wsl:' + str(p / 'llm' / 'm.gguf') not in again
    assert again['wsl:' + str(p / 'checkpoints' / 'c.safetensors')] == first['wsl:' + str(p / 'checkpoints' / 'c.safetensors')]


def sent_paths(real_agent):
    return [json.loads(x)['path'] for c in real_agent.log if c[0][0] == 'scan-headers' and c[1]
            for x in c[1].decode('ascii').splitlines()]


def rescan_vs_full(root, first, real_agent):
    """Two-pass rescan of the changed tree, checked against a full scan; the one file changed behind the back of its
    size and mtime is the only difference."""
    real_agent.log.clear()
    ok, again, errors = real_scan(root, first)
    assert ok
    assert [c[0][0] for c in real_agent.log] == ['scan-list', 'scan-headers']
    ok, full, _ = real_scan(root, None, has_known=False)
    c_key = 'wsl:' + str(Path(root.path) / 'checkpoints' / 'c.safetensors')
    assert {k: v for k, v in again.items() if k != c_key} == {k: v for k, v in full.items() if k != c_key}
    assert again[c_key]['meta'] != full[c_key]['meta']  # (same size and mtime: not seen, as on the Windows side)
    return ok, again, errors


@linux_only
def test_the_real_helper_a_file_changed_and_one_vanished_between_the_passes(tmp_path, make_st, make_gguf, real_agent):
    root = tree(tmp_path, make_st, make_gguf)
    ok, first, _ = real_scan(root, None, has_known=False)
    p = Path(root.path)
    bump(p / 'loras' / 'a.safetensors')
    bump(p / 'loras' / 'b.safetensors')

    def between():
        (p / 'loras' / 'a.safetensors').unlink()
        make_st(p / 'loras' / 'b.safetensors', {'w': ('F32', [4]), 'late': ('F32', [4])}, {'ss_seed': 'late'})

    real_agent.hooks['scan-list'] = between
    ok, again, errors = real_scan(root, first)
    assert ok and not errors
    real_agent.hooks.clear()
    ok, full, _ = real_scan(root, None, has_known=False)
    assert again == {k: v for k, v in full.items()}  # the index of a full scan made after the changes
    assert 'wsl:' + str(p / 'loras' / 'a.safetensors') not in again
    assert again['wsl:' + str(p / 'loras' / 'b.safetensors')]['meta']['ss_seed'] == 'late'


@linux_only
def test_the_real_helper_unreadable_folder_makes_the_root_incomplete_in_both_ways(tmp_path, make_st, make_gguf,
                                                                                  real_agent):
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root can read a folder with mode 000')
    root = tree(tmp_path, make_st, make_gguf)
    locked = Path(root.path) / 'locked'
    make_st(locked / 'hidden.safetensors')
    ok, first, _ = real_scan(root, None, has_known=False)
    assert ok and 'wsl:' + str(locked / 'hidden.safetensors') in first
    locked.chmod(0)
    try:
        ok_full, full, errors_full = real_scan(root, None, has_known=False)
        ok_two, two, errors_two = real_scan(root, first)
        assert not ok_full and not ok_two
        assert errors_full and errors_two
        assert two == full  # the same rows are given: the caller keeps the rest, as with the one-pass scan
        assert 'wsl:' + str(locked / 'hidden.safetensors') not in two
    finally:
        locked.chmod(0o755)


@linux_only
def test_the_real_helper_a_cancel_between_the_passes(tmp_path, make_st, make_gguf, real_agent):
    root = tree(tmp_path, make_st, make_gguf)
    ok, first, _ = real_scan(root, None, has_known=False)
    bump(Path(root.path) / 'loras' / 'a.safetensors')
    cancel = threading.Event()
    real_agent.hooks['scan-list'] = cancel.set
    real_agent.log.clear()
    ok, again, _ = real_scan(root, first, cancel=cancel)
    assert not ok and [c[0][0] for c in real_agent.log] == ['scan-list']
