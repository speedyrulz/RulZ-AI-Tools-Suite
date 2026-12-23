"""The WSL agent run for real as a local python process (no WSL needed), and the wsl.py helpers around it."""
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import wsl

AGENT = Path(wsl.AGENT)


def run(*args, env=None):
    proc = subprocess.run([sys.executable, str(AGENT), *map(str, args)], capture_output=True, text=True, env=env)
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    return proc.returncode, lines, proc.stderr


@pytest.fixture
def local_agent(monkeypatch):
    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, str(AGENT), *args])


def test_ping():
    rc, lines, _ = run('ping')
    assert rc == 0 and lines[0]['ok'] is True and lines[0]['python'].count('.') == 2 and lines[0]['home']


def test_malformed_command_exit_code():
    assert run()[0] == 2
    assert run('nope')[0] == 2
    assert run('hash')[0] == 2
    assert run('scan')[0] == 2


def test_scan_emits_files_and_done(tmp_path, make_st, make_gguf):
    make_st(tmp_path / 'loras' / 'a.safetensors', {'x.lora_A.weight': ('F32', [2])}, {'ss_seed': '7'})
    make_gguf(tmp_path / 'llm' / 'm.gguf')
    make_st(tmp_path / 'bad.safetensors', cut=4)
    (tmp_path / '.git').mkdir()
    make_st(tmp_path / '.git' / 'skip.safetensors')
    rc, lines, _ = run('scan', tmp_path)
    assert rc == 0
    files = {Path(x['path']).name: x for x in lines if x['type'] == 'file'}
    assert set(files) == {'a.safetensors', 'm.gguf', 'bad.safetensors'}
    assert lines[-1] == {'type': 'done', 'count': 3}
    a = files['a.safetensors']
    assert a['format'] == 'safetensors' and a['error'] == '' and a['size'] > 0 and a['mtime'] > 0
    assert a['header']['metadata']['ss_seed'] == '7' and a['header']['tensor_hints']['lora'] is True
    assert a['is_link'] is False and a['real_path']
    assert files['m.gguf']['header']['metadata']['general.name'] == 'Tiny Llama'
    assert files['bad.safetensors']['header'] is None and files['bad.safetensors']['error']
    assert all(x['root'] == str(tmp_path) for x in files.values())


def test_scan_missing_folder_is_an_error_line_not_a_crash(tmp_path):
    rc, lines, _ = run('scan', tmp_path / 'nope')
    assert rc == 0
    assert lines[0]['type'] == 'error' and lines[-1]['type'] == 'done'


def test_scan_kind_prefix(tmp_path, make_st):
    make_st(tmp_path / '_crops' / 'x.safetensors')
    make_st(tmp_path / 'y.safetensors')
    rc, lines, _ = run('scan', 'trainer=%s' % tmp_path)
    assert [Path(x['path']).name for x in lines if x['type'] == 'file'] == ['y.safetensors']


def test_hash_matches_hashlib_and_reports_progress(tmp_path):
    p = tmp_path / 'blob.safetensors'
    data = bytes(range(256)) * 40000  # about 10 MB: two reads
    p.write_bytes(data)
    rc, lines, _ = run('hash', p)
    assert rc == 0
    result = lines[-1]
    assert result['type'] == 'hash' and result['sha256'] == hashlib.sha256(data).hexdigest()
    assert result['size'] == len(data) and result['mtime'] == p.stat().st_mtime
    assert all(x['type'] in ('progress', 'hash') for x in lines)


def test_hash_missing_file(tmp_path):
    rc, lines, _ = run('hash', tmp_path / 'nope.bin')
    assert rc == 0 and lines[-1]['type'] == 'error'


def test_find_comfyui_and_hf_cache(tmp_path, monkeypatch):
    (tmp_path / 'ComfyUI' / 'models').mkdir(parents=True)
    (tmp_path / '.cache' / 'huggingface' / 'hub').mkdir(parents=True)
    env = {'HOME': str(tmp_path), 'USERPROFILE': str(tmp_path), 'PATH': ''}
    import os
    env['SYSTEMROOT'] = os.environ.get('SYSTEMROOT', '')
    rc, lines, _ = run('find-comfyui', env=env)
    assert rc == 0 and [x['path'] for x in lines if x['type'] == 'comfyui'][0].replace('\\', '/').endswith('/ComfyUI')
    rc, lines, _ = run('find-hf-cache', env=env)
    assert [x['type'] for x in lines] == ['hf_cache']


# ---- wsl.py

def test_run_agent_streams_lines_and_returns_exit_code(local_agent, tmp_path, make_st):
    make_st(tmp_path / 'a.safetensors')
    got = []
    rc = wsl.run_agent('whatever', ['scan', str(tmp_path)], got.append)
    assert rc == 0 and got[-1]['type'] == 'done' and got[0]['type'] == 'file'


def test_run_agent_cancel_kills_the_process(monkeypatch, tmp_path):
    script = tmp_path / 'slow.py'
    script.write_text('import time, sys\nprint("{\\"type\\": \\"progress\\"}", flush=True)\ntime.sleep(60)\n')
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [sys.executable, str(script)])
    cancel = threading.Event()
    got = []

    def on_line(obj):
        got.append(obj)
        cancel.set()

    t0 = time.time()
    rc = wsl.run_agent('x', [], on_line, cancel)
    assert rc == -1 and got and time.time() - t0 < 20


def test_run_agent_ignores_noise_and_reports_start_failure(monkeypatch, tmp_path):
    script = tmp_path / 'noisy.py'
    script.write_text('print("wsl: some message")\nprint("{bad json")\nprint("{\\"type\\": \\"x\\"}")\n')
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [sys.executable, str(script)])
    got = []
    assert wsl.run_agent('x', [], got.append) == 0
    assert got == [{'type': 'x'}]
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [str(tmp_path / 'no-such-program')])
    got = []
    assert wsl.run_agent('x', [], got.append) == -1
    assert got[0]['type'] == 'error'


def test_agent_command_on_windows(monkeypatch):
    monkeypatch.setattr(wsl, 'IS_WINDOWS', True)
    cmd = wsl.agent_command('Ubuntu-24.04', ['hash', '/home/u/a b.safetensors'])
    # --exec, never "--": "--" sends the line through the distro's shell, where a file name can run commands
    # -B: no __pycache__ written from WSL into the Windows install folder
    assert cmd[:7] == ['wsl.exe', '-d', 'Ubuntu-24.04', '--exec', 'python3', '-B', wsl.to_wsl_path(str(AGENT))]
    assert '--' not in cmd
    assert cmd[-2:] == ['hash', '/home/u/a b.safetensors']


def test_path_conversion():
    assert wsl.to_wsl_path('C:\\a b\\c') == '/mnt/c/a b/c'
    assert wsl.to_wsl_path('d:/x/y.safetensors') == '/mnt/d/x/y.safetensors'
    assert wsl.to_wsl_path('C:\\') == '/mnt/c'
    assert wsl.to_wsl_path('/home/u/x') == '/home/u/x'
    assert wsl.to_wsl_path('\\\\wsl.localhost\\Ubuntu-24.04\\home\\u\\x') == '/home/u/x'
    assert wsl.unc_path('Ubuntu-24.04', '/home/u/x') == '\\\\wsl.localhost\\Ubuntu-24.04\\home\\u\\x'
    assert wsl.unc_path('U', '/') == '\\\\wsl.localhost\\U'


def test_distros_decodes_utf16_with_nuls(monkeypatch):
    class P:
        returncode = 0
        stdout = '\ufeffUbuntu-24.04\r\nDebian\r\n\r\n'.encode('utf-16-le')

    monkeypatch.setattr(wsl.subprocess, 'run', lambda *a, **k: P())
    assert wsl.distros() == ['Ubuntu-24.04', 'Debian']

    def boom(*a, **k):
        raise FileNotFoundError()

    monkeypatch.setattr(wsl.subprocess, 'run', boom)
    assert wsl.distros() == []
    P.returncode = 1
    monkeypatch.setattr(wsl.subprocess, 'run', lambda *a, **k: P())
    assert wsl.distros() == []


def test_run_agent_kills_a_helper_that_goes_quiet(monkeypatch, tmp_path):
    script = tmp_path / 'stalled.py'
    script.write_text('import time\nprint("{\\"type\\": \\"progress\\"}", flush=True)\ntime.sleep(60)\n')
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [sys.executable, str(script)])
    got = []
    t0 = time.time()
    rc = wsl.run_agent('x', ['hash', 'f'], got.append, idle_timeout=1.0)
    assert rc == -1 and time.time() - t0 < 20
    assert got[0] == {'type': 'progress'}
    assert got[-1] == {'type': 'error', 'path': '', 'message': 'the WSL helper stopped responding'}


def test_run_agent_idle_timeout_is_per_silence_not_per_run(monkeypatch, tmp_path):
    script = tmp_path / 'chatty.py'
    script.write_text('import time\nfor i in range(8):\n    print("{\\"type\\": \\"progress\\"}", flush=True)\n'
                      '    time.sleep(0.4)\n')
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [sys.executable, str(script)])
    got = []
    assert wsl.run_agent('x', [], got.append, idle_timeout=1.5) == 0  # runs 3 s, never silent for 1.5 s
    assert len(got) == 8


def test_hash_and_scan_use_their_idle_timeouts(monkeypatch, tmp_path, make_st):
    from rulz_model_library import hashing, scan
    from rulz_model_library.config import Root
    seen = {}

    def fake(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        seen[args[0]] = (idle_timeout, stall_timeout)
        if args[0] == 'scan':
            on_line({'type': 'done', 'count': 0})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', fake)
    scan.scan_root(Root('r', 'R', 'wsl', '/x', 'custom'), 'U', lambda rec: None, [])
    q = hashing.HashQueue(None, lambda: 'U')
    q._hash_wsl('/x/a.safetensors', 'U')
    assert seen == {'scan': (120.0, 600.0), 'hash': (120.0, 300.0)}


def test_agent_heartbeat_exits_when_the_pipe_is_closed(monkeypatch):
    """The app kills wsl.exe when the helper stalls; the Linux side must notice the closed pipe and stop."""
    import os
    sys.path.insert(0, str(AGENT.parent))
    import wsl_agent

    class Closed:
        def write(self, s):
            raise BrokenPipeError()

        def flush(self):
            pass

    exited = []
    monkeypatch.setattr(wsl_agent, 'PROGRESS_EVERY', 0.05)
    monkeypatch.setattr(wsl_agent.os, '_exit', lambda code: exited.append(code))
    monkeypatch.setattr(wsl_agent.sys, 'stdout', Closed())
    with wsl_agent.Heartbeat(lambda: {'type': 'progress'}):
        end = time.time() + 5
        while not exited and time.time() < end:
            time.sleep(0.02)
    assert exited == [0]


def test_agent_keeps_printing_progress_during_a_slow_read(tmp_path):
    """A hash prints progress on a timer, not only when a block has been read."""
    import os
    sys.path.insert(0, str(AGENT.parent))
    import wsl_agent
    p = tmp_path / 'f.bin'
    p.write_bytes(b'x' * 1000)
    lines = []

    class Slow:
        def __init__(self, f):
            self.f = f

        def readinto(self, buf):
            time.sleep(0.4)
            return self.f.readinto(buf)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

    import builtins
    real_open = builtins.open
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(wsl_agent, 'PROGRESS_EVERY', 0.1)
        mp.setattr(wsl_agent, 'emit', lambda obj: lines.append(obj))
        mp.setattr(wsl_agent, 'open', lambda path, mode: Slow(real_open(path, mode)), raising=False)
        assert wsl_agent.cmd_hash([str(p)]) == 0
    finally:
        mp.undo()
    assert sum(1 for x in lines if x['type'] == 'progress') >= 2 and lines[-1]['type'] == 'hash'


def test_agent_writes_no_bytecode(tmp_path):
    """Run from a copy of the code: nothing may appear next to it (the real one sits in the Windows install)."""
    import shutil
    code = tmp_path / 'code'
    code.mkdir()
    for name in ('wsl_agent.py', 'headers.py', 'fsops.py', 'blocks.py'):  # the agent imports them from its own folder
        shutil.copy(AGENT.parent / name, code / name)
    proc = subprocess.run([sys.executable, str(code / 'wsl_agent.py'), 'ping'], capture_output=True, text=True)
    assert proc.returncode == 0 and '"ok": true' in proc.stdout
    assert not (code / '__pycache__').exists()


# ---- stall rule: a stuck read keeps the heartbeat going, so the bytes read must keep growing

def _script(tmp_path, body):
    path = tmp_path / 'agent.py'
    path.write_text(body)
    return path


def test_run_agent_kills_a_helper_whose_progress_does_not_grow(monkeypatch, tmp_path):
    """The heartbeat goes on (so the idle rule never fires) but 'done' stays at 0: a stuck read()."""
    script = _script(tmp_path, 'import time\nwhile True:\n    print(\'{"type": "progress", "done": 0, "total": 9}\', '
                               'flush=True)\n    time.sleep(0.1)\n')
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [sys.executable, str(script)])
    got = []
    t0 = time.time()
    rc = wsl.run_agent('x', ['hash', 'f'], got.append, idle_timeout=30.0, stall_timeout=1.0)
    assert rc == -1 and time.time() - t0 < 20
    assert got[-1] == {'type': 'error', 'path': '',
                       'message': 'the WSL helper stopped reading (no progress for 1 seconds)'}


def test_run_agent_stall_message_says_minutes():
    assert wsl._span(300.0) == '5 minutes' and wsl._span(600.0) == '10 minutes' and wsl._span(60.0) == '1 minute'


def test_run_agent_growing_progress_is_not_a_stall(monkeypatch, tmp_path):
    script = _script(tmp_path, 'import time\nfor i in range(10):\n    print(\'{"type": "progress", "done": %d}\' % i, '
                               'flush=True)\n    time.sleep(0.3)\n')
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [sys.executable, str(script)])
    got = []
    assert wsl.run_agent('x', ['hash', 'f'], got.append, stall_timeout=1.0) == 0  # 3 s long, never 1 s without growth
    assert len(got) == 10


def test_run_agent_scan_files_count_as_progress(monkeypatch, tmp_path):
    """A scan: the heartbeat carries 'files'; a file or error line is progress too."""
    script = _script(tmp_path, 'import time\nfor i in range(8):\n    print(\'{"type": "progress", "files": 3}\', '
                               'flush=True)\n    time.sleep(0.2)\n    if i == 3:\n        print(\'{"type": "file"}\', '
                               'flush=True)\n')
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [sys.executable, str(script)])
    got = []
    assert wsl.run_agent('x', ['scan', 'r'], got.append, stall_timeout=1.2) == 0
    assert any(x.get('type') == 'file' for x in got)
    # the same heartbeat without the file line and with no growth is a stall
    script2 = _script(tmp_path, 'import time\nwhile True:\n    print(\'{"type": "progress", "files": 3}\', '
                                'flush=True)\n    time.sleep(0.1)\n')
    monkeypatch.setattr(wsl, 'agent_command', lambda d, a: [sys.executable, str(script2)])
    got = []
    assert wsl.run_agent('x', ['scan', 'r'], got.append, stall_timeout=1.0) == -1
    assert 'no progress' in got[-1]['message']


def test_a_stalled_wsl_hash_is_an_error_and_is_not_retried(monkeypatch):
    from rulz_model_library import hashing
    calls = []

    def fake(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        calls.append(stall_timeout)
        on_line({'type': 'error', 'path': '', 'message': 'the WSL helper stopped reading (no progress for 5 minutes)'})
        return -1

    monkeypatch.setattr(wsl, 'run_agent', fake)
    q = hashing.HashQueue(None, lambda: 'U')
    assert q._hash_wsl('/x/a.safetensors', 'U') == {
        'error': 'the WSL helper stopped reading (no progress for 5 minutes)'}
    assert calls == [300.0]
