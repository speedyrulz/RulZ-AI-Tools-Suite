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
    assert cmd[:6] == ['wsl.exe', '-d', 'Ubuntu-24.04', '--exec', 'python3', wsl.to_wsl_path(str(AGENT))]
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
