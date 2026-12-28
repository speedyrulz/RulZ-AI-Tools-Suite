"""Optimization audit of 28 December 2026: the helper goes to an instance compressed. No network: ssh is a script here
that runs its command with sh, as an instance does."""

from __future__ import annotations

import ast
import shutil
import stat
import subprocess
import sys

import pytest

from rulz_hf_manager import vast

needs_sh = pytest.mark.skipif(sys.platform == 'win32' or not shutil.which('sh'),
                              reason='the stand-in for ssh is a sh script')


def test_a_call_carries_the_helper_compressed():
    size = vast.AGENT.stat().st_size
    program = vast.agent_program({'cmd': 'jobs'})
    assert len(program) < 0.45 * size
    ast.parse(program.decode('ascii'), feature_version=(3, 8))  # a text for ``python -`` of any age and locale


def test_the_helper_is_compressed_once_and_again_when_its_file_changes(tmp_path, monkeypatch):
    path = tmp_path / 'remote_agent.py'
    path.write_text("import json\nPAYLOAD = ''\nprint('one', len(PAYLOAD) > 9, __name__)\n", encoding='utf-8')
    monkeypatch.setattr(vast, 'AGENT', path)
    packed, real = [], vast.zlib.compress
    monkeypatch.setattr(vast.zlib, 'compress',
                        lambda data, level: (packed.append(1) if level == 9 else None) or real(data, level))

    def run() -> list[str]:
        return subprocess.run([sys.executable, '-'], input=vast.agent_program({'cmd': 'jobs'}), capture_output=True,
                              check=True, timeout=60).stdout.decode().split()
    assert run() == run() == ['one', 'True', '__main__'] and len(packed) == 1
    path.write_text("PAYLOAD = ''\nprint('another')\n", encoding='utf-8')
    assert run() == ['another'] and len(packed) == 2
    path.write_text('print(1)\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='no payload slot'):
        vast.agent_program({})


@needs_sh
def test_the_compressed_helper_answers_through_ssh(tmp_path, monkeypatch):
    calls, ssh, home = tmp_path / 'calls', tmp_path / 'ssh', tmp_path / 'home'
    home.mkdir()
    (home / 'fil\u00e9 1.bin').write_bytes(b'12345')
    ssh.write_text(f'''#!/bin/sh
for last; do :; done
printf '%s\\n' "$last" >> '{calls}'
exec env HOME='{home}' sh -c "$last"
''', encoding='utf-8')
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(vast, 'ssh_exe', lambda: str(ssh))
    remote = vast.Remote(vast.Conn(host='203.0.113.1', port=40000), reconnect=False)
    assert remote.call('ls', path=str(home))['files'][0]['name'] == 'fil\u00e9 1.bin'
    assert remote.call('jobs')['jobs'] == []
    with pytest.raises(vast.VastError, match="unknown command 'nonsense'"):
        remote.call('nonsense')
    rows = list(remote.stream('df', path=str(home)))
    assert len(rows) == 1 and rows[0]['free'] > 0
    assert calls.read_text(encoding='utf-8').splitlines() == [vast.REMOTE_PYTHON] * 4  # the command line is what it was
