"""Reaching WSL from Windows: distro list, path conversion, and running wsl_agent.py inside a distro."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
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


class WslTimeout(Exception):
    """wsl.exe did not answer in time."""


TEST_ROOT_ENV = 'RULZ_ML_TEST_ROOT'  # set by tests/conftest.py at import (fsops.TEST_ROOT_ENV), never in a normal run
TEST_ALLOW_WSL_ENV = 'RULZ_ML_TEST_ALLOW_WSL'  # '1': a test that really means to start wsl.exe


def blocked_in_tests(cmd: list) -> bool:
    """0.9.0 round 4: under the test suite a command line that starts the real wsl.exe is refused, unless the test
    allows it explicitly. Fakes (an agent_command patched to a local python, a patched run_agent) are not affected."""
    if not os.environ.get(TEST_ROOT_ENV) or os.environ.get(TEST_ALLOW_WSL_ENV) == '1':
        return False
    exe = str(cmd[0]) if cmd else ''
    return re.split(r'[\\/]', exe)[-1].lower() in ('wsl.exe', 'wsl')


DISTROS_TIMEOUT = 15.0


def _list_cancellable(cancel: threading.Event, timeout: float) -> tuple[int, bytes]:
    """wsl.exe -l -q that a set `cancel` stops at once (returns (-1, b''))."""
    proc = subprocess.Popen(['wsl.exe', '-l', '-q'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW if IS_WINDOWS else 0)
    end = time.monotonic() + timeout
    try:
        while True:
            try:
                out, _ = proc.communicate(timeout=0.2)
                return proc.returncode, out or b''
            except subprocess.TimeoutExpired:
                if cancel.is_set():
                    return -1, b''
                if time.monotonic() > end:
                    raise
    finally:
        if proc.poll() is None:
            _kill(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                log.warning('wsl.exe -l did not end after it was killed')
        # Windows: communicate() reads in a thread that keeps the pipe locked while wsl.exe runs, so close only once
        # the process has ended (a wsl.exe that outlived the kill would make close() wait for it).
        if proc.stdout is not None and proc.poll() is not None:
            try:
                proc.stdout.close()
            except (OSError, ValueError):
                pass


def distros(cancel: threading.Event | None = None, raise_timeout: bool = False) -> list[str]:
    """Installed WSL distros, the default one first; [] when WSL is not there (or `cancel` was set). With
    raise_timeout a wsl.exe that does not answer within DISTROS_TIMEOUT raises WslTimeout instead of giving []."""
    if cancel is not None and cancel.is_set():
        return []
    try:
        if cancel is None:
            proc = subprocess.run(['wsl.exe', '-l', '-q'], capture_output=True, timeout=DISTROS_TIMEOUT,
                                  check=False, creationflags=CREATE_NO_WINDOW if IS_WINDOWS else 0)
            code, raw = proc.returncode, proc.stdout
        else:
            code, raw = _list_cancellable(cancel, DISTROS_TIMEOUT)
    except subprocess.TimeoutExpired:
        if raise_timeout:
            raise WslTimeout('wsl.exe -l did not answer')
        return []
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    if code != 0:
        return []
    out = []
    for line in _decode(raw or b'').splitlines():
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


def mnt_to_win(path: str) -> str:
    """/mnt/c/x/y -> C:\\x\\y ('' when the path is not under /mnt/<x>)."""
    m = re.match(r'/mnt/([A-Za-z])(/.*)?\Z', path or '')
    if not m:
        return ''
    return m.group(1).upper() + ':' + (m.group(2) or '/').replace('/', '\\')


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
        # --exec runs python3 directly. With "--" wsl.exe hands the line to the distro's shell, and a model file
        # named "x $(cmd).safetensors" would run cmd.
        # -B: no __pycache__ written from WSL into the Windows install folder.
        return ['wsl.exe', '-d', distro, '--exec', 'python3', '-B', to_wsl_path(str(AGENT)), *args]
    return ['python3', '-B', str(AGENT), *args]


def run_agent(distro: str, args: list[str], on_line: Callable[[dict], None],
              cancel: threading.Event | None = None, idle_timeout: float | None = None,
              stall_timeout: float | None = None, cancel_grace: float = 0.0,
              input_data: bytes | None = None) -> int:
    """Run the agent, calling on_line for each JSON line it prints. Returns its exit code (-1: could not start,
    killed because cancel was set, or killed with an error line sent to on_line first because
    - it printed nothing for idle_timeout seconds (the helper or its pipe is gone), or
    - its progress did not grow for stall_timeout seconds (stuck in a read, while its heartbeat goes on).
    Progress is the 'done' (hash: bytes read) or 'files' (scan: files listed) of a progress line; any line that is
    not a progress line (a file, an error) counts as progress. No shell, no console window.

    cancel_grace > 0: the agent's stdin is kept open, and a cancel first closes it (the agent's fileop then stops
    by itself and cleans up after itself); only when it has not ended within cancel_grace seconds is it killed. Its
    lines are still read meanwhile.

    input_data: these bytes are written to the agent's stdin from a thread of their own (so a long input cannot
    block against a full output pipe), then stdin is closed. Not together with cancel_grace (both use stdin)."""
    if input_data is not None and cancel_grace > 0:
        raise ValueError('input_data and cancel_grace both need the standard input of the agent')
    cmd = agent_command(distro, args)
    if blocked_in_tests(cmd):
        log.warning('test run: the real WSL agent is not started (%s)', ' '.join(args[:1]))
        on_line({'type': 'error', 'path': '', 'code': 'unsafe',
                 'message': 'Test run: the real WSL is never started (set %s=1 to allow it).' % TEST_ALLOW_WSL_ENV})
        return -1
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                stdin=subprocess.PIPE if (cancel_grace > 0 or input_data is not None)
                                else subprocess.DEVNULL,
                                creationflags=CREATE_NO_WINDOW if IS_WINDOWS else 0)
    except (OSError, ValueError) as e:
        log.warning('could not start the WSL agent: %s', e)
        on_line({'type': 'error', 'path': '', 'message': 'could not start WSL: %s' % e})
        return -1
    stop = threading.Event()
    killed = threading.Event()
    timed_out = threading.Event()
    stalled = threading.Event()
    last_output = [time.monotonic()]
    progress = [-1.0, time.monotonic()]  # the largest value seen, and when it last grew
    err_tail: list[bytes] = []

    def drain_stderr() -> None:  # keep the last few KB, so a failure can say why
        try:
            assert proc.stderr is not None
            for chunk in iter(lambda: proc.stderr.read(4096), b''):
                err_tail.append(chunk)
                while sum(len(c) for c in err_tail) > 4096 and len(err_tail) > 1:
                    err_tail.pop(0)
        except (OSError, ValueError):
            pass

    drainer = threading.Thread(target=drain_stderr, name='wsl-agent-stderr', daemon=True)
    drainer.start()

    def watch() -> None:
        while not stop.is_set():
            if cancel is not None and cancel.is_set():
                killed.set()
                if cancel_grace > 0 and proc.stdin is not None:
                    try:
                        proc.stdin.close()  # the agent sees EOF and stops cleanly
                    except OSError:
                        pass
                    end = time.monotonic() + cancel_grace
                    while proc.poll() is None and time.monotonic() < end and not stop.is_set():
                        stop.wait(0.1)
                _kill(proc)
                return
            if stall_timeout and time.monotonic() - progress[1] > stall_timeout:
                stalled.set()
                _kill(proc)
                return
            if idle_timeout and time.monotonic() - last_output[0] > idle_timeout:
                timed_out.set()
                _kill(proc)
                return
            stop.wait(0.2)

    def feed_stdin() -> None:
        try:
            assert proc.stdin is not None
            proc.stdin.write(input_data)
            proc.stdin.close()
        except (OSError, ValueError):  # the agent is gone (killed, or it ended): nothing more to send
            pass

    feeder = None
    if input_data is not None:
        feeder = threading.Thread(target=feed_stdin, name='wsl-agent-stdin', daemon=True)
        feeder.start()
    watcher = threading.Thread(target=watch, name='wsl-agent-watch', daemon=True)
    watcher.start()
    try:
        assert proc.stdout is not None
        for raw in iter(proc.stdout.readline, b''):
            last_output[0] = time.monotonic()
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('{'):
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                if obj.get('type') != 'progress':
                    progress[1] = last_output[0]
                else:
                    value = obj.get('done', obj.get('files'))
                    if isinstance(value, (int, float)) and value > progress[0]:
                        progress[0], progress[1] = value, last_output[0]
                on_line(obj)
        proc.wait()
    finally:
        stop.set()
        if proc.poll() is None:
            _kill(proc)
            proc.wait()
        if proc.stdout:
            proc.stdout.close()
        if feeder is not None:
            feeder.join(2)  # the process has ended: a write that was blocked has failed by now
        if proc.stdin:
            try:
                proc.stdin.close()
            except (OSError, ValueError):
                pass
        drainer.join(2)
        if not drainer.is_alive() and proc.stderr is not None:  # (a read still blocked in it would block the close)
            try:
                proc.stderr.close()
            except (OSError, ValueError):
                pass
        watcher.join(2)  # it may be setting a flag right now: read stalled / timed_out / killed after it is done
    if stalled.is_set() and not killed.is_set():
        log.warning('WSL agent %s made no progress for %s s: killed', args[:1], stall_timeout)
        on_line({'type': 'error', 'path': '',
                 'message': 'the WSL helper stopped reading (no progress for %s)' % _span(stall_timeout or 0)})
        return -1
    if timed_out.is_set() and not killed.is_set():
        log.warning('WSL agent %s printed nothing for %s s: killed', args[:1], idle_timeout)
        on_line({'type': 'error', 'path': '', 'message': 'the WSL helper stopped responding'})
        return -1
    if not killed.is_set() and proc.returncode not in (0, None):
        tail = _decode(b''.join(err_tail)).strip().splitlines()[-3:]
        log.warning('WSL agent %s exited with %s: %s', args[:1], proc.returncode, ' | '.join(tail))
        on_line({'type': 'stderr', 'code': proc.returncode, 'message': ' '.join(tail)[-300:]})
    return -1 if killed.is_set() else proc.returncode


def _span(seconds: float) -> str:
    if seconds >= 60 and seconds % 60 == 0:
        n = int(seconds // 60)
        return '%d minute%s' % (n, '' if n == 1 else 's')
    return '%g seconds' % seconds


def _kill(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        pass
