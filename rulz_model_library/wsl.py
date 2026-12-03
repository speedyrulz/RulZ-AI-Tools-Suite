"""Reaching WSL from Windows: distro list, path conversion, and running wsl_agent.py inside a distro."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

AGENT = Path(__file__).with_name('wsl_agent.py')
IS_WINDOWS = sys.platform.startswith('win')
CREATE_NO_WINDOW = 0x08000000


def _decode(raw: bytes) -> str:
    """wsl.exe writes its own messages as UTF-16-LE with NULs; other output is plain."""
    if b'\x00' in raw or raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = raw.decode('utf-16-le', errors='ignore')
    else:
        text = raw.decode('utf-8', errors='ignore')
    return text.replace('\x00', '').lstrip('\ufeff')


def distros() -> list[str]:
    """Installed WSL distros, the default one first; [] when WSL is not there."""
    try:
        proc = subprocess.run(['wsl.exe', '-l', '-q'], capture_output=True, timeout=15, check=False,
                              creationflags=CREATE_NO_WINDOW if IS_WINDOWS else 0)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    if proc.returncode != 0:
        return []
    out = []
    for line in _decode(proc.stdout or b'').splitlines():
        name = line.strip().lstrip('\ufeff').strip()
        if name and name not in out:
            out.append(name)
    return out


_DRIVE = re.compile(r'^([A-Za-z]):[\\/]*(.*)$')
_UNC = re.compile(r'^\\\\(?:wsl\.localhost|wsl\$)\\[^\\]+(\\.*)?$', re.IGNORECASE)


def to_wsl_path(win_path: str) -> str:
    """C:\\a b\\c -> /mnt/c/a b/c. A \\\\wsl.localhost\\distro\\home\\u path gives /home/u; a POSIX path is kept."""
    p = str(win_path)
    m = _UNC.match(p)
    if m:
        return (m.group(1) or '\\').replace('\\', '/')
    m = _DRIVE.match(p)
    if m:
        rest = m.group(2).replace('\\', '/')
        return '/mnt/%s/%s' % (m.group(1).lower(), rest) if rest else '/mnt/%s' % m.group(1).lower()
    return p.replace('\\', '/') if p.startswith('\\') else p


def unc_path(distro: str, posix: str) -> str:
    """\\\\wsl.localhost\\<distro>\\home\\u\\x for a path inside the distro."""
    rest = posix.replace('/', '\\')
    if not rest.startswith('\\'):
        rest = '\\' + rest
    rest = rest.rstrip('\\') if len(rest) > 1 else ''
    return '\\\\wsl.localhost\\%s%s' % (distro, rest)


def agent_command(distro: str, args: list[str]) -> list[str]:
    """The command line that runs the agent (Windows: through wsl.exe; elsewhere: this machine's python3)."""
    if IS_WINDOWS:
        return ['wsl.exe', '-d', distro, '--', 'python3', to_wsl_path(str(AGENT)), *args]
    return ['python3', str(AGENT), *args]


def run_agent(distro: str, args: list[str], on_line: Callable[[dict], None],
              cancel: threading.Event | None = None) -> int:
    """Run the agent, calling on_line for each JSON line it prints. Returns its exit code (-1: could not start, or
    killed because cancel was set). No shell, no console window."""
    cmd = agent_command(distro, args)
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                creationflags=CREATE_NO_WINDOW if IS_WINDOWS else 0)
    except (OSError, ValueError) as e:
        log.warning('could not start the WSL agent: %s', e)
        on_line({'type': 'error', 'path': '', 'message': 'could not start WSL: %s' % e})
        return -1
    stop = threading.Event()
    killed = threading.Event()

    def watch() -> None:
        while not stop.is_set():
            if cancel is not None and cancel.is_set():
                killed.set()
                _kill(proc)
                return
            stop.wait(0.2)

    watcher = threading.Thread(target=watch, name='wsl-agent-watch', daemon=True)
    watcher.start()
    try:
        assert proc.stdout is not None
        for raw in iter(proc.stdout.readline, b''):
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('{'):
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                on_line(obj)
        proc.wait()
    finally:
        stop.set()
        if proc.poll() is None:
            _kill(proc)
            proc.wait()
        if proc.stdout:
            proc.stdout.close()
    return -1 if killed.is_set() else proc.returncode


def _kill(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        pass
