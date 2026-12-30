"""vast.ai side of the app: find your instances, attach to one over ssh, send Hugging Face files to it and save files
from it to Hugging Face.

The files never pass through this computer. The app plans the transfer here (which files, how big, where each one
goes), then hands the plan to ``remote_agent.py`` on the instance, which downloads straight from Hugging Face (or
uploads straight to it) in a background process that keeps going when the app closes.

Everything in here is blocking I/O: call it from ``nicegui.run.io_bound`` or a background job.
"""

from __future__ import annotations

import base64
import codecs
import copy
import fnmatch
import functools
import json
import os
import posixpath
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from huggingface_hub import errors as hf_errors

from . import __version__, config, hub, places, remote_agent, repo_guard
from .platform_utils import IS_WINDOWS, config_dir, is_wsl, windows_home_in_wsl

if TYPE_CHECKING:
    from .jobs import Job

INSTANCE_PAGE = 25  # instances per page of /api/v1/instances/
INSTANCE_PAGES = 40  # more pages than this: something is wrong, and a partial list would hide an instance


def vast_root() -> str:
    """vast.ai's server root (VAST_URL overrides it, e.g. for tests)."""
    return os.environ.get('VAST_URL', 'https://console.vast.ai').rstrip('/')


AGENT = Path(__file__).with_name('remote_agent.py')
PAYLOAD_SLOT = "PAYLOAD = ''"  # remote_agent.py without a call; agent_program says the call's before the program
# The instance's Python: vast's own venv when there is one (it has pip), else the system python3.
REMOTE_PYTHON = ('P=/venv/main/bin/python; test -x "$P" || P="$(command -v python3 || command -v python)"; '
                 'exec "$P" -')
SSH_FAILED = 255
LAYOUTS = {
    'keep': 'Keep the repo\'s folders',
    'flat': 'Files only, no folders (e.g. into a ComfyUI models folder)',
    'repo': 'In a new folder named after the repo',
    'cache': 'Into the Hugging Face cache (HF_HOME), for from_pretrained()',
}


class VastError(Exception):
    """Something the user can act on: no key, no instance, ssh refused..."""


class KeyRefused(VastError):
    """The instance refused the ssh key. Its address is right (the host key matched), so asking vast.ai for a new
    address and trying again would not help: nothing reconnects on this."""


class HostKeyChanged(VastError):
    """The address answered with another host key than the one saved for it: vast.ai gave it to a new rental, or the
    instance was rebuilt. ssh stopped before anything was sent. ``conn`` is the connection whose saved key differs
    (``forget_host_key(conn)``); ``why`` is the message without the hint where to press, for a page that asks itself."""

    def __init__(self, message: str, conn: Conn | None = None, why: str = '') -> None:
        super().__init__(message)
        self.conn = conn
        self.why = why or message


class InstanceMoved(VastError):
    """The attached address answered with a changed host key, vast.ai lists the instance at a new address, and that
    one does not answer yet. Not a ``HostKeyChanged``: the old address is probably another rental's now, so no page
    may offer to forget its key; nothing is saved, and the next call looks the instance up again."""


class UploadNeedsOk(VastError):
    """A save was not started: the user has to agree to something first. The message says to what. ``public``: the
    target is public (or that could not be found out), start again with ``public_ok=True``; ``normal_token``: the
    limited upload token is gone, so the normal one would go to the instance, start again with
    ``normal_token_ok=True``."""

    def __init__(self, message: str, public: bool = False, normal_token: bool = False) -> None:
        super().__init__(message)
        self.public, self.normal_token = public, normal_token


class TransferCancelled(VastError):
    """The transfer was cancelled on the instance: the user's own doing, so no alert reports it as a failure."""


# --------------------------------------------------------------------------------------------------
# API key
# --------------------------------------------------------------------------------------------------

def _key_files() -> list[Path]:
    homes = [Path.home()]
    if is_wsl() and (win := windows_home_in_wsl()):
        homes.append(win)
    files = []
    for h in homes:
        files += [h / '.config' / 'vastai' / 'vast_api_key', h / '.vast_api_key']
    if xdg := os.environ.get('XDG_CONFIG_HOME'):
        files.insert(0, Path(xdg) / 'vastai' / 'vast_api_key')
    return files


def _read_key(path: Path) -> str:
    """The key in a file ('' when it cannot be read). PowerShell's ``echo KEY > file`` writes UTF-16."""
    try:
        raw = path.read_bytes()
        encoding = 'utf-16' if raw[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else 'utf-8-sig'
        return raw.decode(encoding).strip()
    except (OSError, UnicodeError):
        return ''


def api_key() -> str | None:
    """The key from Settings, else VAST_API_KEY, else the one ``vastai set api-key`` saved."""
    if k := config.get().vast_api_key.strip():
        return k
    if k := os.environ.get('VAST_API_KEY', '').strip():
        return k
    for f in _key_files():
        if k := _read_key(f):
            return k
    return None


def key_source() -> str:
    if config.get().vast_api_key.strip():
        return 'saved in this app'
    if os.environ.get('VAST_API_KEY', '').strip():
        return 'VAST_API_KEY environment variable'
    for f in _key_files():
        if _read_key(f):
            return f'vastai CLI ({f})'
    return ''


# --------------------------------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------------------------------

@dataclass
class Instance:
    id: int
    label: str = ''
    status: str = ''
    gpu: str = ''
    num_gpus: int = 1
    dollars_per_hour: float | None = None
    disk_gb: float | None = None
    image: str = ''
    routes: list[dict] = field(default_factory=list)

    @property
    def running(self) -> bool:
        return self.status == 'running'

    @property
    def title(self) -> str:
        gpu = f'{self.num_gpus}x {self.gpu}' if self.num_gpus and self.num_gpus > 1 else self.gpu
        return f'{self.label or "Instance"} {self.id} - {gpu}'.strip()


def routes(raw: dict) -> list[dict]:
    """Ways in, best first: the instance's direct port, then vast's ssh proxy (which is not always up)."""
    found = []
    ports = (raw.get('ports') or {}).get('22/tcp') or []
    if raw.get('public_ipaddr') and ports:
        found.append({'route': 'direct', 'host': str(raw['public_ipaddr']).strip(), 'port': int(ports[0]['HostPort'])})
    if raw.get('ssh_host') and raw.get('ssh_port'):
        found.append({'route': 'proxy', 'host': raw['ssh_host'], 'port': int(raw['ssh_port'])})
    return found


def to_instance(raw: dict) -> Instance:
    def num(v: Any) -> float | None:
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    return Instance(id=int(raw['id']), label=raw.get('label') or '', status=raw.get('actual_status') or '',
                    gpu=raw.get('gpu_name') or '', num_gpus=int(raw.get('num_gpus') or 1),
                    dollars_per_hour=num(raw.get('dph_total')), disk_gb=num(raw.get('disk_space')),
                    image=raw.get('image_uuid') or '', routes=routes(raw))


def _api_get(path: str, key: str) -> Any:
    """GET ``path`` (from the server root, e.g. /api/v1/instances/) with the API key; the JSON answer."""
    if not (key.isascii() and key.isprintable()):  # the library's own error would show the whole key, or only a codec
        raise VastError(f'The vast.ai API key ({key_source() or "not saved"}) has a line break or a character that '
                        'cannot be in a key. Paste the key again on the vast.ai page.')
    req = urllib.request.Request(f'{vast_root()}{path}', headers={'Authorization': f'Bearer {key}',
                                                                  'Accept': 'application/json',
                                                                  'User-Agent': 'rulz-hf-manager'})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise VastError('vast.ai refused the API key. Check it on the vast.ai page ("vast.ai API key and ssh key") '
                            'or at https://cloud.vast.ai/manage-keys/') from e
        raise VastError(f'vast.ai answered {e.code} {e.reason}.') from e
    except urllib.error.URLError as e:
        raise VastError(f'Could not reach vast.ai: {e.reason}') from e
    try:
        return json.loads(body.decode('utf-8'))
    except ValueError as e:  # not JSON, or not UTF-8 (UnicodeDecodeError is a ValueError)
        raise VastError('vast.ai sent an answer the app could not read. Try again.') from e


def _instance_id(row: Any) -> int | None:
    """A row's instance id, or None when it has none the app can use."""
    if not isinstance(row, dict):
        return None
    iid = row.get('id')
    if isinstance(iid, bool):
        return None
    if isinstance(iid, int):
        return iid if iid > 0 else None
    if isinstance(iid, str) and iid.strip().isascii() and iid.strip().isdigit():  # not "²", which int() refuses
        return int(iid.strip()) or None
    return None


def list_instances() -> list[Instance]:
    """Every instance of the account: /api/v1/instances/ page by page, following ``next_token`` (the v0 list answers
    410 Gone). Raises unless every page was read: a partial list would hide an instance."""
    key = api_key()
    if not key:
        raise VastError('No vast.ai API key. Add one on the vast.ai page (or run "vastai set api-key <key>").')
    found: dict[int, dict] = {}
    seen: set[str] = set()
    token = ''
    total: int | None = None
    for _ in range(INSTANCE_PAGES):
        path = f'/api/v1/instances/?limit={INSTANCE_PAGE}'
        if token:
            path += '&after_token=' + urllib.parse.quote(token, safe='')
        data = _api_get(path, key)
        rows = data.get('instances') if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise VastError('vast.ai sent an instance list the app could not read.')
        for row in rows:
            iid = _instance_id(row)
            if iid is None:  # a row the app cannot read might be an instance that bills: do not drop it silently
                raise VastError('vast.ai sent an instance without a usable id, so the list is not trusted. Try again.')
            found[iid] = row
        if isinstance(data, dict):
            t = data.get('total_instances')
            if isinstance(t, int) and not isinstance(t, bool):
                if total is not None and t != total:  # instances came or went between pages: rows may be missing
                    raise VastError('The instance list changed while it was read, so it may be incomplete. Try again.')
                total = t
        nxt = str(data.get('next_token') or '') if isinstance(data, dict) else ''
        if not nxt:
            if total is not None and total != len(found):
                raise VastError(f'vast.ai listed {len(found)} instances but says there are {total}. Try again.')
            return sorted((to_instance(r) for r in found.values()), key=lambda i: (not i.running, -i.id))
        if nxt in seen:  # any earlier page again (a, b, a), not only the one just read
            raise VastError('vast.ai sent the same page of instances twice, so the list may be incomplete. Try again.')
        seen.add(nxt)
        token = nxt
    raise VastError('vast.ai kept sending more pages of instances, so the list may be incomplete. Try again.')


# --------------------------------------------------------------------------------------------------
# ssh
# --------------------------------------------------------------------------------------------------

@dataclass
class Conn:
    host: str
    port: int = 22
    user: str = 'root'
    route: str = 'manual'
    instance_id: int | None = None
    label: str = ''

    @property
    def key(self) -> str:
        """Names this connection's known-hosts file and its follow jobs. Not an identity: a manual attach has only the
        host, and two rentals behind ssh4.vast.ai share it. "Is it the same instance?" is ``same_instance``."""
        return f'{self.instance_id or self.host.replace(":", "_")}'

    @property
    def title(self) -> str:
        return self.label or f'{self.user}@{self.host}:{self.port}'

    @property
    def where(self) -> str:
        """The title with the address, for messages: an instance has two routes (direct, proxy), and its title alone
        does not say which one. A manual connection's title is the address already: not twice."""
        if self.title == f'{self.user}@{self.host}:{self.port}':
            return self.title
        return f'{self.title} ({self.host}:{self.port})'


def same_instance(a: Conn | None, b: Conn | None) -> bool:
    """Whether two connections reach the same instance: by vast.ai's instance id when both have one (a restart moves
    an instance to a new port, the id stays), else by host, port and user."""
    if a is None or b is None:
        return False
    if a.instance_id and b.instance_id:
        return str(a.instance_id) == str(b.instance_id)
    return same_address(a, b)


def same_address(a: Conn | None, b: Conn | None) -> bool:
    """Whether two connections go to the same address (host, port, user). An error from an address the instance has
    left since is stale: that address may belong to another rental now."""
    if a is None or b is None:
        return False
    return (a.host.lower(), int(a.port), a.user) == (b.host.lower(), int(b.port), b.user)


_SSH_PORT_RE = re.compile(r'(?:^|\s)-p\s*(\d+)')
_SSH_DEST_RE = re.compile(r'(?:^|\s)(?:ssh://)?(?:([\w.\-]+)@)?([\w.\-]+\.[\w.\-]+|\d+\.\d+\.\d+\.\d+)(?::(\d+))?(?=\s|$)')


def parse_ssh_command(text: str) -> Conn:
    """Read what vast.ai's "Connect" box shows (``ssh -p 12345 root@ssh4.vast.ai -L 8080:localhost:8080``), or just
    ``root@1.2.3.4:41022`` / ``1.2.3.4 41022``."""
    text = (text or '').strip()
    if not text:
        raise ValueError('Paste the ssh command from the instance\'s Connect button on vast.ai.')
    body = re.sub(r'\s-[LRDWJ]\s*\S+', ' ', ' ' + text)  # drop port forwards and jumps
    body = re.sub(r'\s-[io]\s*\S+', ' ', body)
    port = None
    if m := _SSH_PORT_RE.search(body):
        port = int(m.group(1))
        body = body[:m.start()] + ' ' + body[m.end():]
    body = re.sub(r'(^|\s)ssh(\s|$)', ' ', body)
    m = _SSH_DEST_RE.search(body)
    if not m:
        raise ValueError('Could not find a host in that. Expected something like "ssh -p 12345 root@ssh4.vast.ai".')
    user, host, colon_port = m.group(1) or 'root', m.group(2), m.group(3)
    if colon_port:
        port = int(colon_port)
    if port is None:
        rest = body[m.end():].split()
        port = int(rest[0]) if rest and rest[0].isdigit() else 22
    return Conn(host=host, port=port, user=user, route='manual')


def ssh_exe() -> str:
    exe = shutil.which('ssh')
    if exe:
        return exe
    if IS_WINDOWS:
        candidate = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'OpenSSH' / 'ssh.exe'
        if candidate.exists():
            return str(candidate)
    raise VastError('No ssh program found. On Windows: Settings > System > Optional features > OpenSSH Client.')


def ssh_command(conn: Conn, batch: bool = True) -> list[str]:
    """ssh with this app's options. Each rental gets its own known-hosts file: vast hands the same host and port to new
    rentals with new host keys, and that must not read as an attack on the next one."""
    known = known_hosts_file(conn)
    known.parent.mkdir(parents=True, exist_ok=True)
    known_text = known.as_posix()
    if any(c.isspace() for c in known_text):  # the option is a list of files: ssh splits it at spaces
        known_text = f'"{known_text}"'
    cmd = [ssh_exe(), '-p', str(conn.port), '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=20',
           '-o', 'ServerAliveCountMax=4', '-o', 'LogLevel=ERROR', '-o', 'StrictHostKeyChecking=accept-new',
           '-o', f'UserKnownHostsFile={known_text}', '-T']
    if batch:
        cmd += ['-o', 'BatchMode=yes']
    key = config.get().ssh_key.strip()
    if key:
        cmd += ['-i', os.path.expanduser(key), '-o', 'IdentitiesOnly=yes']
    return cmd + [f'{conn.user}@{conn.host}']


def known_hosts_file(conn: Conn) -> Path:
    return config_dir() / 'ssh' / f'known_hosts_{conn.key}'


def forget_host_key(conn: Conn) -> bool:
    """Delete the host keys saved for this connection (its own known-hosts file, nothing else), so the next ssh call
    accepts the key the address shows now. True when there was a file to delete."""
    path = known_hosts_file(conn)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError as e:  # Windows: another program has it open, or it is read-only
        raise VastError(f'Could not delete the saved host key ({path}): {e.strerror or e}. Close any program that has '
                        'it open, then try again.') from e
    return True


_NO_WINDOW = 0x08000000 if IS_WINDOWS else 0  # CREATE_NO_WINDOW: no console flashing up on every call


def ssh_failure(stderr: bytes | str, conn: Conn) -> VastError:
    """The error to raise for a failed ssh call: ``HostKeyChanged``, ``KeyRefused`` or a plain ``VastError``."""
    text = stderr.decode('utf-8', 'replace') if isinstance(stderr, bytes) else stderr
    text = text.strip()
    low = text.lower()
    # Before "permission denied": the host key is checked first, and a refusal after it means the key matched.
    if 'host key verification failed' in low or 'remote host identification has changed' in low:
        why = (f'{conn.where} answered with a different host key than last time, so ssh stopped (nothing was sent). '
               'That happens when vast.ai gives the address to a new rental, or the instance was rebuilt.')
        # Test first: the card shows "Forget this host's key" only once it was drawn with this error, and a background
        # call (Follow, the folder picker, the Send dialog) can meet the changed key while the card still looks healthy.
        return HostKeyChanged(why + ' If this is your instance, press Test on the attached instance on the vast.ai '
                              'page, then "Forget this host\'s key", and try again.', conn, why)
    if 'permission denied' in low:
        return KeyRefused(
            f'{conn.title} refused your ssh key. Add your public key (e.g. ~/.ssh/id_ed25519.pub) under '
            'Keys on cloud.vast.ai; an instance rented before the key was added needs it added to the instance '
            '(its key button on vast.ai).')
    if 'connection refused' in low or 'timed out' in low or 'no route' in low or 'closed by remote' in low \
            or 'connection reset' in low:
        return VastError(f'Could not connect to {conn.title} ({text.splitlines()[-1] if text else "no answer"}).')
    return VastError(text.splitlines()[-1] if text else f'ssh to {conn.title} failed.')


def _ssh_error(stderr: bytes | str, conn: Conn) -> str:
    return str(ssh_failure(stderr, conn))


@functools.lru_cache(maxsize=1)
def _packed_agent(path: Path, stamp: tuple[int, int]) -> str:
    """remote_agent.py without its PAYLOAD_SLOT, compressed and as base64: kept while the file is the same (stamp)."""
    source = path.read_text(encoding='utf-8')
    if PAYLOAD_SLOT not in source:
        raise RuntimeError('remote_agent.py has no payload slot')
    return base64.b64encode(zlib.compress(source.replace(PAYLOAD_SLOT, '', 1).encode('utf-8'), 9)).decode('ascii')


def agent_program(payload: dict) -> bytes:
    """remote_agent.py as it goes down the pipe into ``python -``, with the call's arguments: a short program that
    unpacks both and runs the helper in its own place. Compressed, because it goes along with every call: 41 KB
    instead of 107 every 5 seconds while a transfer is watched, and the list of a 2,000 file transfer is 0.8 MB."""
    encoded = base64.b64encode(zlib.compress(json.dumps(payload).encode('utf-8'), 6)).decode('ascii')
    st = AGENT.stat()
    packed = _packed_agent(AGENT, (st.st_mtime_ns, st.st_size))
    return (f"import base64,zlib\nPAYLOAD = '{encoded}'\n"
            f"exec(zlib.decompress(base64.b64decode('{packed}')))\n").encode('ascii')


def runner_source() -> str:
    return base64.b64encode(AGENT.read_bytes()).decode('ascii')


def _last_json(text: str) -> dict:
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith('{'):
            try:
                return json.loads(line)
            except ValueError:
                continue
    raise VastError('The instance gave no answer the app understands: ' + (text.strip()[-300:] or 'nothing'))


NOTHING_STARTED = 'nothing was started.'  # how remote_agent.py ends what it says when it did not begin a save


class Remote:
    """One attached instance over ssh. ``reconnect=False``: a failed call does not look the instance up on vast.ai for
    another address (``attach_instance`` tries every route itself)."""

    def __init__(self, conn: Conn, reconnect: bool = True) -> None:
        self.conn = conn
        self.may_reconnect = reconnect

    def _run(self, payload: dict, timeout: float = 90) -> subprocess.CompletedProcess:
        return subprocess.run(ssh_command(self.conn) + [REMOTE_PYTHON], input=agent_program(payload),
                              capture_output=True, timeout=timeout, creationflags=_NO_WINDOW)

    def _run_in_time(self, payload: dict, timeout: float) -> subprocess.CompletedProcess:
        """``_run``, with a time-out turned into a plain error that names the connection (after a reconnect: the new
        one)."""
        try:
            return self._run(payload, timeout)
        except subprocess.TimeoutExpired as e:
            raise VastError(f'{self.conn.where} did not answer within {int(timeout)} s.') from e

    def call(self, cmd: str, timeout: float = 90, **args: Any) -> dict:
        payload = {'cmd': cmd, **args}
        done = self._run_in_time(payload, timeout)
        if done.returncode == SSH_FAILED:
            failure = ssh_failure(done.stderr, self.conn)
            # The instance may have moved (new port after a restart): ask vast for its current address once.
            # Not when it refused the key: the address was right, and a new one would only be refused again. On a
            # changed host key only when the instance has left this address (reconnect checks): an address it still
            # uses stops here, and the page offers "Forget this host's key" instead of going round it.
            fresh = None
            if self.may_reconnect and self.conn.instance_id and not isinstance(failure, KeyRefused):
                fresh = reconnect(self.conn, key_changed=isinstance(failure, HostKeyChanged))
            if not fresh:
                failure.clear_no = isinstance(failure, (KeyRefused, HostKeyChanged))  # ssh ended before it ran anything
                raise failure
            self.conn = fresh
            done = self._run_in_time(payload, timeout)
        if done.returncode == SSH_FAILED:
            raise ssh_failure(done.stderr, self.conn)
        stdout = done.stdout.decode('utf-8', 'replace')
        if done.returncode != 0 and not stdout.strip():
            err = done.stderr.decode('utf-8', 'replace').strip()
            raise VastError(f'The instance could not run the helper: {err[-400:] or f"exit {done.returncode}"}')
        result = _last_json(stdout)
        if isinstance(result, dict) and result.get('error') and cmd not in {'ls', 'df'}:
            error = VastError(result['error'])
            error.clear_no = result['error'].endswith(NOTHING_STARTED)  # (see repo_guard)
            raise error
        return result

    def stream(self, cmd: str, **args: Any) -> Iterator[dict]:
        """Run a call that prints a JSON line now and then (``watch``) and yield each line as it arrives."""
        # stderr goes to a temp file, not a pipe nobody reads while the call runs (a full pipe would stall ssh).
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(ssh_command(self.conn) + [REMOTE_PYTHON], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=err, creationflags=_NO_WINDOW)
            got = sent = False
            try:
                assert proc.stdin and proc.stdout
                try:
                    proc.stdin.write(agent_program({'cmd': cmd, **args}))
                    proc.stdin.close()
                    sent = True
                except OSError:
                    # ssh reads its stdin only after the host key check and the login, and the program is larger
                    # than a Windows pipe: when ssh ended first (refused key, changed host key, dead address) the
                    # write fails. Why it ended is in its exit code and stderr, read below.
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                for line in proc.stdout:
                    line = line.strip()
                    if line.startswith(b'{'):
                        try:
                            data = json.loads(line)
                        except ValueError:
                            continue
                        got = True
                        yield data
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired as e:
                    raise VastError(f'{self.conn.title} stopped answering.') from e
                if proc.returncode == SSH_FAILED or ((proc.returncode or not sent) and not got):
                    # Nothing understandable came back (ssh failed, or the instance could not run the helper):
                    # a failure, so the caller backs off instead of reconnecting at once, forever.
                    err.seek(0)
                    text = err.read()
                    if proc.returncode == SSH_FAILED:
                        raise ssh_failure(text, self.conn)
                    raise VastError('The instance could not run the helper: '
                                    + (text.decode('utf-8', 'replace').strip()[-400:] or f'exit {proc.returncode}'))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def test(self) -> dict:
        return self.call('info', timeout=60)


# The transfer list, shared by the page tabs of one instance: each tab's timer asks for it every 5 s, and with N tabs
# open that would be N ssh calls every 5 s to the same machine. Keyed by address (host, port, user), so an instance
# that moved never gets the result of its old address. Only successes are kept.
JOBS_SHARE_SECONDS = 4.5
_jobs_lock = threading.Lock()
# key -> {'at': done and 'start': started (monotonic), 'result': dict | None, 'call': the running Future | None}
_jobs_shared: dict[tuple, dict] = {}


def shared_jobs(conn: Conn, fresh: bool = False, timeout: float = 45) -> dict:
    """The instance's transfer list (``Remote.call('jobs')``), blocking: run it in a worker thread. ``fresh=False``
    (a timer refresh) reuses a result fetched less than JOBS_SHARE_SECONDS ago, or waits for a call that is already
    running, instead of starting an ssh call. ``fresh=True`` (the user or an action asked) always makes a new call
    that starts now, never joins an earlier one, and its result refreshes the shared entry. ``asked`` in the result:
    when its call began (perf_counter, see ``Job.clock``)."""
    key = (conn.host.lower(), int(conn.port), conn.user)
    mine: Future = Future()
    with _jobs_lock:
        started = time.monotonic()
        for k in [k for k, e in _jobs_shared.items() if e['call'] is None and started - e['at'] > 60]:
            del _jobs_shared[k]
        entry = _jobs_shared.setdefault(key, {'at': 0.0, 'start': 0.0, 'result': None, 'call': None})
        if not fresh:
            if entry['call'] is not None:
                joined = entry['call']
            elif entry['result'] is not None and started - entry['at'] < JOBS_SHARE_SECONDS:
                return copy.deepcopy(entry['result'])
            else:
                joined = None
        else:
            joined = None
        if joined is None:
            entry['call'] = mine
    if joined is not None:
        return copy.deepcopy(joined.result())
    try:
        asked = time.perf_counter()
        result = {**Remote(conn).call('jobs', timeout=timeout), 'asked': asked}
    except BaseException as e:
        with _jobs_lock:
            if entry['call'] is mine:
                entry['call'] = None
            # What was kept may be from before an action (a Cancel whose fresh look failed): no tab reuses it now,
            # and an older call still running cannot put it back.
            if started >= entry['start']:
                entry['start'], entry['result'] = started, None
        mine.set_exception(e)
        raise
    with _jobs_lock:
        newest = entry['call'] is mine
        if newest:
            entry['call'] = None
        # A slower, older call finishing after a newer one does not overwrite it. The clock alone cannot tell: on
        # Windows both can have started in the same 16 ms tick.
        if newest or started > entry['start']:
            entry['start'], entry['at'], entry['result'] = started, time.monotonic(), result
    mine.set_result(result)
    return copy.deepcopy(result)


def keep_jobs(conn: Conn, started: float, jobs: list) -> None:
    """Share a transfer list that came with another answer, asked for at ``started`` (monotonic), as ``shared_jobs``
    shares its own: else the next timer could reuse an older one and the list would go backwards."""
    with _jobs_lock:
        entry = _jobs_shared.setdefault((conn.host.lower(), int(conn.port), conn.user),
                                        {'at': 0.0, 'start': 0.0, 'result': None, 'call': None})
        if started >= entry['start']:
            entry['start'], entry['at'], entry['result'] = started, time.monotonic(), {'jobs': copy.deepcopy(jobs)}
            entry['call'] = None  # one still running asked earlier: no timer waits for its older list


def reconnect(conn: Conn, key_changed: bool = False) -> Conn | None:
    """Look the instance up on vast.ai again and return the first route that answers. The new address is saved as the
    attached one only when this instance is the attached one: following a transfer on another instance (attached
    earlier, or in another tab) must not attach that instance.

    ``key_changed``: ``conn``'s address answered with a changed host key. Unless the instance has moved, None at once
    (nothing probed): the user decides (Forget this host's key), the app does not go round it through the other route.
    Moved needs positive evidence from a lookup that worked: vast.ai lists a route of the same kind as ``conn``
    ('direct' or 'proxy') and none of its routes is ``conn``'s address. A row that merely leaves a route out (no public
    IP or port in it), a failed lookup, a missing or a stopped instance are not a move. Moved, but no route answers:
    ``InstanceMoved`` (a plain error, nothing saved), not the changed key of the old address.

    A route that answers with a changed host key raises ``HostKeyChanged`` for it (from ``reachable``): it is never
    passed over for a later route. When the instance has left ``conn``'s address, that route is its address now: it is
    saved as the attached one first (attached instance only), so Forget and the next call go there, never back to the
    old address, which may belong to another rental by now."""
    if not conn.instance_id:
        return None
    try:
        inst = next((i for i in list_instances() if i.id == conn.instance_id), None)
    except Exception:  # noqa: BLE001  (any failed lookup, e.g. a read time-out _api_get does not wrap: nothing moved)
        return None
    if not inst or not inst.running:
        return None
    left = (conn.host.lower(), int(conn.port)) not in {(str(r['host']).lower(), int(r['port'])) for r in inst.routes}
    if key_changed and not (left and conn.route in ('direct', 'proxy')
                            and any(r['route'] == conn.route for r in inst.routes)):
        return None
    def save(cand: Conn) -> None:
        # Only while the attached record is still the address this reconnect started from (one compare-and-save step):
        # another tab may have reconnected the same instance or detached meanwhile, and that must not be overwritten by
        # this late answer.
        save_attached_if(conn, cand)

    for r in inst.routes:
        cand = Conn(host=r['host'], port=r['port'], route=r['route'], instance_id=inst.id, label=inst.title)
        try:
            ok = reachable(cand)
        except HostKeyChanged:
            # Moved: cand is the instance's address now, and the user decides about its key there.
            if left:
                save(cand)
            raise
        if ok:
            save(cand)
            return cand
    if key_changed:
        # Moved (checked above), and no new route answers yet. The changed key at conn's address is not this
        # instance's: never offer to forget it, never save the silent new address.
        new = next(r for r in inst.routes if r['route'] == conn.route)
        raise InstanceMoved(
            f'{inst.title} moved to {new["host"]}:{new["port"]} ({new["route"]} route), which does not answer yet. '
            f'Its old address {conn.host}:{conn.port} now shows another host key (probably another rental). '
            'Try Test again in a minute.')
    return None


def reachable(conn: Conn) -> bool:
    """Whether ``conn`` answers ssh and runs a command. False when it does not answer in time, refuses the connection
    or the ssh key; raises ``HostKeyChanged`` when it answers with a changed host key."""
    try:
        done = subprocess.run(ssh_command(conn) + ['echo rulz-ok'], capture_output=True, timeout=30,
                              stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    except (subprocess.TimeoutExpired, VastError):
        return False
    if done.returncode == SSH_FAILED and isinstance(failure := ssh_failure(done.stderr, conn), HostKeyChanged):
        raise failure  # outside the try above: HostKeyChanged is a VastError, and must not read as "not reachable"
    return done.returncode == 0 and b'rulz-ok' in done.stdout


def attach_instance(inst: Instance) -> tuple[Conn, dict]:
    """Try the instance's routes, remember the first that works, and return it with the instance's info.

    ``inst`` comes from the page's list, which may be old: the instance may have moved since (restart), and its old
    address gone to another rental. So it is looked up on vast.ai once more first, and its state and routes from that
    answer are used. When the lookup fails or does not find it, ``inst`` as given."""
    try:
        fresh = next((i for i in list_instances() if i.id == inst.id), None)
    except Exception:  # noqa: BLE001  (offline, no key, a read time-out: try the routes the page had)
        fresh = None
    inst = fresh or inst
    if not inst.running:
        raise VastError(f'Instance {inst.id} is {inst.status or "not running"}: start it on vast.ai first.')
    if not inst.routes:
        raise VastError(f'Instance {inst.id} has no ssh address yet: it may still be starting. Try again in a minute.')
    errors = []
    for r in inst.routes:
        conn = Conn(host=r['host'], port=r['port'], route=r['route'], instance_id=inst.id, label=inst.title)
        try:
            # Each route on its own: this loop tries every route, so a failed one must not reconnect to another.
            info = Remote(conn, reconnect=False).test()
        except HostKeyChanged as e:
            # The instance answers here with a changed host key: stop and ask, do not go round it through a later
            # route. Kept as a changed host key, so the page can offer to forget it (no card with that button exists
            # yet, hence ``why``: the text without "press ...").
            errors.append(f'{r["route"]}: {e.why}')
            text = 'Could not reach the instance.\n' + '\n'.join(errors)
            raise HostKeyChanged(text, e.conn or conn, text) from e
        except VastError as e:
            errors.append(f'{r["route"]}: {e}')
            continue
        save_attached(conn)
        return conn, info
    raise VastError('Could not reach the instance.\n' + '\n'.join(errors))


def attach_manual(conn: Conn) -> tuple[Conn, dict]:
    info = Remote(conn).test()
    save_attached(conn)
    return conn, info


def attached() -> Conn | None:
    data = config.get().vast_conn
    if not data or not data.get('host'):
        return None
    known = {k: data[k] for k in ('host', 'port', 'user', 'route', 'instance_id', 'label') if k in data}
    return Conn(**known)


def save_attached(conn: Conn | None) -> None:
    with config.lock():  # waits for a save_attached_if in progress: a Detach is never lost between its check and write
        config.get().vast_conn = asdict(conn) if conn else {}
        config.save()


def save_attached_if(expected: Conn, new: Conn) -> bool:
    """Save ``new`` as the attached instance only while the attached record is still ``expected``'s address and the
    same instance as ``new``; True when saved. The check and the write are one step under the settings lock, so another
    tab's newer address or a Detach in between always wins over a late answer. The lock is this process's only: two
    app processes on one settings file are not coordinated."""
    with config.lock():
        now = attached()
        if not (same_instance(now, new) and same_address(now, expected)):
            return False
        save_attached(new)
        return True


def remote() -> Remote:
    conn = attached()
    if not conn:
        raise VastError('No vast.ai instance attached. Attach one on the vast.ai page first.')
    return Remote(conn)


# --------------------------------------------------------------------------------------------------
# Command prompt: one shell command at a time on the attached instance
# --------------------------------------------------------------------------------------------------

SHELL_MARK = '__RULZ_SHELL_DONE__'
# CSI (with private parameters like "\x1b[>4;1m"), OSC titles, charset picks, and the two-character escapes
# (ESC 7 / ESC 8 save and restore the cursor around apt's progress line, ESC M, ESC =, ...).
_ANSI_RE = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[()][A-Za-z0-9]'
                      r'|\x1b[78=>DEHMNOZc]')
# What can still grow into one of those when more output arrives (held back until it does).
_ANSI_START_RE = re.compile(r'\x1b(?:\[[0-?]*[ -/]*|\][^\x07\x1b]*\x1b?|[()])?')
_MARK_RE = re.compile(rf'^{SHELL_MARK} (\d+) (.*)$')


def shell_script(command: str, cwd: str) -> str:
    """The bash script one prompt line runs as: in ``cwd``, with vast's venv on PATH (a non-interactive shell does not
    get it from .bashrc), then a last line that reports the exit code and the folder the command ended in."""
    q = "'" + cwd.replace("'", "'\\''") + "'"
    return (f'cd {q} 2>/dev/null || cd ~\n'
            'if [ -x /venv/main/bin/python ]; then export VIRTUAL_ENV=/venv/main PATH="/venv/main/bin:$PATH"; fi\n'
            'export TERM=dumb PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat PYTHONUNBUFFERED=1 NO_COLOR=1\n'
            f'{command}\n'
            f'__rulz_rc=$?; printf "\\n{SHELL_MARK} %s %s\\n" "$__rulz_rc" "$PWD"\n')


def shell_ssh_command(conn: Conn, command: str, cwd: str) -> list[str]:
    """ssh with a forced tty, so stopping (closing the connection) hangs the command up instead of leaving it running,
    and programs flush their output line by line. Not an interactive shell: vast's .bashrc would start tmux."""
    encoded = base64.b64encode(shell_script(command, cwd).encode('utf-8')).decode('ascii')
    return ssh_command(conn) + ['-tt', f'bash -lc "$(echo {encoded} | base64 -d)"']


def clean_terminal_text(text: str) -> str:
    return _ANSI_RE.sub('', text).replace('\x07', '').replace('\x08', '')


def split_unfinished_escape(text: str) -> tuple[str, str]:
    """Cut off an escape sequence that a read split in two (``\\x1b[3`` now, ``2m`` with the next read), so it is
    cleaned as a whole next time instead of leaking ``2m`` into the output."""
    start = text.rfind('\x1b')
    if start < 0 or len(text) - start > 64 or not _ANSI_START_RE.fullmatch(text, start):
        return text, ''  # no escape at the end, or a finished one (or junk): nothing to wait for
    return text[:start], text[start:]


class TerminalDecoder:
    """Bytes from the terminal to clean text, chunk by chunk: a UTF-8 character or an escape sequence cut in two by
    a read is held back until the rest arrives."""

    def __init__(self) -> None:
        self._utf8 = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self._held = ''

    def feed(self, chunk: bytes) -> str:
        text, self._held = split_unfinished_escape(self._held + self._utf8.decode(chunk))
        return clean_terminal_text(text)

    def flush(self) -> str:
        text, self._held = self._held + self._utf8.decode(b'', final=True), ''
        return clean_terminal_text(text)


def split_output(buffer: str) -> tuple[list[tuple[str, str]], str]:
    """Cut terminal output into ('line', text) for finished lines and ('cr', text) for a line that a carriage return
    redraws (progress bars); returns the pieces and the unfinished rest."""
    out: list[tuple[str, str]] = []
    # \r+: a command that prints \r\n itself arrives as \r\r\n, because the terminal adds a \r to every \n
    buffer = re.sub(r'\r+\n', '\n', buffer)
    while True:
        nl, cr = buffer.find('\n'), buffer.find('\r')
        if nl < 0 and cr < 0:
            return out, buffer
        if cr >= 0 and (nl < 0 or cr < nl):
            if not buffer[cr:].strip('\r'):  # might be the start of \r\n: wait for more
                return out, buffer
            piece, buffer = buffer[:cr], buffer[cr + 1:]
            if piece:
                out.append(('cr', piece))
        else:
            out.append(('line', buffer[:nl]))
            buffer = buffer[nl + 1:]


LONG_LINE = 64 * 1024  # an unfinished line of output longer than this is shown in parts


class ShellRun:
    """A command running on the instance. ``events()`` yields ('line'|'cr', text) while it runs and finally
    ('done', ''); afterwards ``code`` and ``cwd`` hold its exit code and the folder it ended in."""

    def __init__(self, conn: Conn, command: str, cwd: str) -> None:
        self.conn = conn
        self.command = command
        self.cwd = cwd
        self.code: int | None = None
        self.stopped = False
        self.error = ''
        self.proc = subprocess.Popen(shell_ssh_command(conn, command, cwd), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)

    def events(self) -> Iterator[tuple[str, str]]:
        assert self.proc.stdout
        rest = ''
        blank = 0  # empty lines held back: the last one comes from the end marker's own newline
        decoder = TerminalDecoder()
        while True:
            chunk = self.proc.stdout.read1(65536) if hasattr(self.proc.stdout, 'read1') else self.proc.stdout.read(1)
            pieces, rest = split_output(rest + (decoder.feed(chunk) if chunk else decoder.flush()))
            for kind, text in pieces:
                if kind == 'line' and (m := _MARK_RE.match(text.strip())):
                    self.code, self.cwd = int(m.group(1)), m.group(2) or self.cwd
                    blank = max(0, blank - 1)
                    continue
                if kind == 'line' and not text.strip():
                    blank += 1
                    continue
                for _ in range(blank):
                    yield 'line', ''
                blank = 0
                yield kind, text
            if not chunk:
                break
            if len(rest) > LONG_LINE:
                # One endless line (a one-line .json, base64 -w0): show what is there. Going through all of it again
                # with every read took 16 s of CPU for 16 MB. A last \r may be half of \r\n: it waits.
                part = rest.rstrip('\r')
                rest = rest[len(part):]
                for _ in range(blank):
                    yield 'line', ''
                blank = 0
                yield 'line', part
        for _ in range(blank):
            yield 'line', ''
        if rest.strip() and not _MARK_RE.match(rest.strip()):
            yield 'line', rest.rstrip('\r')
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        if self.code is None and not self.stopped:
            if self.proc.returncode == SSH_FAILED:
                err = self.proc.stderr.read() if self.proc.stderr else b''
                self.error = _ssh_error(err, self.conn)
            else:
                self.code = self.proc.returncode
        yield 'done', ''

    def send(self, text: str) -> None:
        """Type a line into the running command (an answer to a y/n question, say)."""
        if self.proc.poll() is None and self.proc.stdin:
            try:
                self.proc.stdin.write(text.encode('utf-8') + b'\n')
                self.proc.stdin.flush()
            except OSError:
                pass

    def stop(self) -> None:
        """Close the connection: the command's terminal goes away and the command gets a hangup."""
        self.stopped = True
        if self.proc.poll() is None:
            if self.proc.stdin:
                try:
                    self.proc.stdin.write(b'\x03')  # Ctrl+C through the tty first
                    self.proc.stdin.flush()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def ssh_login_command(conn: Conn) -> list[str]:
    """ssh for a person at a keyboard: a terminal, and ssh may ask questions (key passphrase)."""
    cmd = ssh_command(conn, batch=False)
    cmd.remove('-T')
    return cmd


def ssh_login_text(conn: Conn) -> str:
    key = config.get().ssh_key.strip()
    return f'ssh -p {conn.port}' + (f' -i "{key}"' if key else '') + f' {conn.user}@{conn.host}'


def open_terminal(conn: Conn | None = None) -> str:
    """Open a terminal window on this computer with an ssh session to the instance. Returns what was started."""
    conn = conn or attached()
    if not conn:
        raise VastError('No vast.ai instance attached. Attach one on the vast.ai page first.')
    cmd = ssh_login_command(conn)
    if IS_WINDOWS:
        subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)  # type: ignore[attr-defined]
        return 'a console window'
    if is_wsl() and shutil.which('cmd.exe') and shutil.which('wsl.exe'):
        # A Windows terminal running this same ssh inside WSL (the WSL side has the keys and known hosts).
        # The title needs its space: only then is it passed in quotes, and without them `start` takes it for a program.
        subprocess.Popen(['cmd.exe', '/c', 'start', 'vast.ai ssh', 'wsl.exe', '-d',
                          os.environ.get('WSL_DISTRO_NAME', ''), '--', *cmd], cwd='/mnt/c')
        return 'a Windows console running WSL'
    for term, args in (('x-terminal-emulator', ['-e']), ('gnome-terminal', ['--']), ('konsole', ['-e']),
                       ('xfce4-terminal', ['-x']), ('kitty', []), ('alacritty', ['-e']), ('xterm', ['-e'])):
        if shutil.which(term):
            subprocess.Popen([term, *args, *cmd], start_new_session=True)
            return term
    if sys.platform == 'darwin':
        script = ' '.join("'" + c.replace("'", "'\\''") + "'" for c in cmd)
        script = script.replace('\\', '\\\\').replace('"', '\\"')  # it goes into an AppleScript string
        subprocess.Popen(['osascript', '-e', f'tell app "Terminal" to do script "{script}"'])
        return 'Terminal'
    raise VastError('No terminal program found here. Copy the ssh command and run it in a terminal.')


# --------------------------------------------------------------------------------------------------
# Planning a transfer (here, with the user's own Hugging Face access)
# --------------------------------------------------------------------------------------------------

@dataclass
class Source:
    """Something to send: a whole repo / bucket, or some files and folders of it."""
    kind: str
    repo_id: str
    revision: str | None = None
    paths: list[str] = field(default_factory=list)  # empty = everything
    dirs: list[str] = field(default_factory=list)  # which of ``paths`` are folders
    # The folder whose subfolders are kept: '' keeps every file's whole path. None: each of ``paths`` goes without the
    # folders above it.
    base: str | None = None

    @property
    def whole(self) -> bool:
        return not self.paths

    @property
    def label(self) -> str:
        if self.whole:
            return f'{self.repo_id} (whole {hub.KIND_LABEL[self.kind].lower()})'
        if len(self.paths) == 1:
            return f'{self.repo_id}/{self.paths[0]}{"/" if self.paths[0] in self.dirs else ""}'
        return f'{self.repo_id} ({len(self.paths)} items)'

    def to_dict(self) -> dict:
        out = asdict(self)
        if self.base is None:  # as it was before there was a base (see kits.py)
            del out['base']
        return out

    @classmethod
    def from_entries(cls, kind: str, repo_id: str, revision: str | None, entries: list[hub.Entry],
                     base: str | None = None) -> Source:
        return cls(kind, repo_id, revision, [e.path for e in entries], [e.path for e in entries if e.is_dir], base)


def source_from_text(text: str) -> Source:
    """A Source from a pasted id / huggingface.co link / hf:// path (a link to a file or folder sends just that)."""
    kind, repo_id, path = hub.parse_location(text)
    if kind is None:
        kind = hub.detect_kind(repo_id)
    revision = hub.parse_revision(text, kind)
    if not path:
        return Source(kind, repo_id, revision)
    tree = hub.link_route(text) == 'tree'
    is_dir = text.rstrip().endswith('/') or (tree and kind != 'bucket')
    if kind == 'bucket' and not is_dir:  # /tree/ links name bucket files too
        found = hub.bucket_path_is_folder(repo_id, path.strip('/'))
        # The Hub could not be asked: a /tree/ link is most likely a folder, else guess from the name (a dot means a
        # file), as before 1.8.3.
        is_dir = found if found is not None else tree or not posixpath.splitext(path)[1]
    return Source(kind, repo_id, revision, [path.strip('/')], [path.strip('/')] if is_dir else [])


@dataclass(slots=True)
class PlanItem:
    kind: str
    repo: str
    rev: str | None
    path: str
    size: int
    dest: str
    # How the instance tells a file already there from a different one of the same size: the content's sha256 (LFS /
    # Xet files) or the git blob id (plain git files). None when unknown (buckets, plans from before 1.8.3).
    sha256: str | None = None
    blob_id: str | None = None
    # The commit the file was listed at (repo sources, layouts other than the cache one): the instance fetches this
    # commit, not whatever the branch holds by then. ``rev`` stays the branch, so the same file planned at two
    # commits is still one file.
    commit: str | None = None


def _identity(i: PlanItem) -> tuple:
    # The same file only if kind, repo, revision (None is main) and path all match.
    return i.kind, i.repo, i.rev or 'main', i.path


@dataclass
class Plan:
    items: list[PlanItem]
    skipped_by_filter: int = 0
    layout: str = 'keep'
    # Files with a place chosen by hand (see places.py) that are not in the plan: not there any more, or left out by
    # the filter.
    places_gone: set[places.Key] = field(default_factory=set)
    places_filtered: set[places.Key] = field(default_factory=set)

    @property
    def total(self) -> int:
        return sum(i.size for i in self.items)

    def collisions(self) -> list[str]:
        if self.layout == 'cache':  # the cache keeps a folder per repo and ignores ``dest``: nothing can clash
            return []
        seen: dict[str, PlanItem] = {}
        clashes = []
        for i in self.items:
            if i.dest in seen and _identity(seen[i.dest]) != _identity(i):
                clashes.append(i.dest)
            seen[i.dest] = i
        return sorted(set(clashes))

    def in_the_way(self) -> list[str]:
        """Files whose place is a folder of another file's: there can be only one of the two."""
        if self.layout == 'cache':
            return []
        return sorted({i.dest for i in self.items} & _folders_of([(i.dest,) for i in self.items]))


def _relative_to(source: Source) -> Callable[[str], str]:
    """A function that gives a file's path relative to the folder holding the selected item it belongs to (selecting
    ``transformer/`` keeps ``transformer/...``; selecting ``a/b/model.safetensors`` gives ``model.safetensors``): the
    first item of ``source.paths`` that is the file or a folder above it. Looked up by path, not compared with every
    item (0.4 s for 5,000 ticked files, four times as long for twice as many). With a ``base``: relative to that."""
    if source.base is not None:
        above = source.base + '/' if source.base else ''
        return lambda path: path.removeprefix(above)
    exact: dict[str, int] = {}
    folders: dict[str, int] = {}
    dirs = set(source.dirs)
    for i, p in enumerate(source.paths):
        exact.setdefault(p, i)
        if p in dirs:
            folders.setdefault(p.rstrip('/'), i)

    def relative(path: str) -> str:
        hits = [exact[path]] if path in exact else []
        if folders:
            cut = path.rfind('/')
            while cut >= 0:
                if path[:cut] in folders:
                    hits.append(folders[path[:cut]])
                cut = path.rfind('/', 0, cut)
        if not hits:
            return posixpath.basename(path)
        parent = posixpath.dirname(source.paths[min(hits)].rstrip('/'))
        return path[len(parent) + 1:] if parent else path
    return relative


def matches(path: str, patterns: list[str]) -> bool:
    """Whether a pattern matches the file's path or name, in any letter case on every system (fnmatch alone ignores
    case on Windows only, so the same filter picked different files in WSL)."""
    path = path.lower()
    name = posixpath.basename(path)
    return any(fnmatch.fnmatchcase(path, p.lower()) or fnmatch.fnmatchcase(name, p.lower()) for p in patterns)


def split_patterns(text: str | None) -> list[str]:
    return [p.strip() for p in re.split(r'[,;\s]+', text or '') if p.strip()]


Checksum = dict[str, str | None]  # {'sha256': ..., 'blob_id': ...} (either or both None), plus 'commit' when pinned


def _checksum(sha256: str | None = None, blob_id: str | None = None, commit: str | None = None) -> Checksum:
    out: Checksum = {'sha256': sha256, 'blob_id': blob_id}
    if commit:
        out['commit'] = commit
    return out


def _listing_commit(source: Source) -> str | None:
    """The commit a repo source's branch points at now (None for a bucket, or when the Hub does not say). A plan lists
    its files at this commit and the instance fetches it, so a commit made in between cannot mix two versions."""
    if source.kind == 'bucket':
        return None
    try:
        sha = hub.open_fs(source.kind, source.repo_id, source.revision).revision_sha()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001  (the listing that follows raises the real problem)
        return None
    return sha if isinstance(sha, str) and sha else None


def list_source_files(source: Source) -> list[tuple[str, int, str, Checksum]]:
    """(path in repo, size, path relative to the selection, checksum) for every file the source covers."""
    commit = _listing_commit(source)
    fs = hub.open_fs(source.kind, source.repo_id, commit or source.revision)
    if source.whole:
        files = fs.list_files('')
        return [(f.path, int(f.size or 0), f.path, _checksum(f.sha256, f.blob_id, commit)) for f in files]
    # Files picked in the browser come with sizes; a pasted link does not, and may even name a folder.
    unknown = [p for p in source.paths if p not in source.dirs]
    info = _paths_info(fs, unknown) if unknown else {}
    missing = [p for p in unknown if p not in info]
    if missing:
        raise VastError(f'Not found in {source.repo_id}: {", ".join(missing[:5])}')
    dirs = set(source.dirs) | {p for p, (size, _) in info.items() if size is None}
    if dirs != set(source.dirs):
        source = replace(source, dirs=sorted(dirs))
    out: list[tuple[str, int, str, Checksum]] = []
    relative = _relative_to(source)
    folders = [p for p in source.paths if p in dirs]
    listed = iter(hub.each(fs.list_files, folders))  # several folders at a time, in the order of source.paths
    for p in source.paths:
        if p in dirs:
            out += [(f.path, int(f.size or 0), relative(f.path), _checksum(f.sha256, f.blob_id, commit))
                    for f in next(listed)]
        else:
            size, checksum = info[p]
            out.append((p, int(size or 0), relative(p), {**checksum, 'commit': commit} if commit else checksum))
    return out


def list_kit_files(source: Source) -> tuple[list[tuple[str, int, str, Checksum]], list[str]]:
    """``list_source_files`` for a setup kit, saved some time ago: a picked file or folder that is gone does not fail
    the whole source. (The rows of what is there, the picked paths that are not.) Raises when the repo or bucket cannot
    be listed at all."""
    gone: set[str] = set()
    try:
        rows = list_source_files(source)
    except (VastError, hf_errors.EntryNotFoundError) as e:
        if source.whole or isinstance(e, hf_errors.LocalEntryNotFoundError):
            raise
        gone = _gone_paths(source)  # asked only now: a source that is all there costs no extra request
        if not gone:
            raise
        left = without_paths(source, gone)
        rows = [] if left is None else list_source_files(left)
    if source.dirs and not source.whole:  # a bucket folder that is gone lists as nothing, without an error
        with_files = _folders_of(rows)
        gone |= {d for d in source.dirs if d.rstrip('/') not in with_files}
    return rows, [p for p in source.paths if p in gone]


def _gone_paths(source: Source) -> set[str]:
    """The picked paths that are not there any more, or that were a folder and are a file now: one request per 500.
    A bucket answers for files only; its folders show it when they are listed."""
    commit = _listing_commit(source)
    fs = hub.open_fs(source.kind, source.repo_id, commit or source.revision)
    dirs = set(source.dirs)
    ask = [p for p in source.paths if not (fs.is_bucket and p in dirs)]
    info = _paths_info(fs, ask) if ask else {}
    return {p for p in ask if (found := info.get(p.rstrip('/'))) is None or (p in dirs and found[0] is not None)}


def _folders_of(rows: list[tuple]) -> set[str]:
    """Every folder above a listed file, collected once: asking each picked folder of each row takes seconds with
    thousands of both."""
    seen: set[str] = set()
    for row in rows:
        path = row[0]
        cut = path.rfind('/')
        while cut >= 0 and path[:cut] not in seen:
            seen.add(path[:cut])
            cut = path.rfind('/', 0, cut)
    return seen


def without_paths(source: Source, gone: set[str] | list[str]) -> Source | None:
    """The source without these picked paths; None when nothing is left, since an empty list means everything."""
    out = set(gone)
    if not out:
        return source
    paths = [p for p in source.paths if p not in out]
    if not paths:
        return None
    return replace(source, paths=paths, dirs=[d for d in source.dirs if d not in out])


def _paths_info(fs: hub.RemoteFS, paths: list[str]) -> dict[str, tuple[int | None, Checksum]]:
    """Size (None for a folder) and checksum of each path that exists."""
    found: dict[str, tuple[int | None, Checksum]] = {}
    a = fs.api

    def ask(chunk: list[str]) -> list:
        if fs.is_bucket:
            return list(a.get_bucket_paths_info(fs.repo_id, chunk))
        return list(a.get_paths_info(fs.repo_id, chunk, repo_type=fs.kind, revision=fs.revision))
    for infos in hub.each(ask, hub.chunks(paths, 500), workers=4):
        for x in infos:
            is_dir = getattr(x, 'type', None) in {'directory', 'folder'} or type(x).__name__ in {'RepoFolder',
                                                                                              'BucketFolder'}
            if is_dir:
                found[x.path.rstrip('/')] = (None, _checksum())
            else:
                # Buckets have only a Xet hash, which the instance cannot check a file against: size only.
                checksum = _checksum() if fs.is_bucket else _checksum(*hub.repo_file_checksums(x))
                found[x.path.rstrip('/')] = (int(getattr(x, 'size', 0) or 0), checksum)
    return found


def layout_dest(source: Source, rel: str, layout: str) -> str:
    if layout == 'flat':
        return posixpath.basename(rel)
    if layout == 'repo':
        return f'{source.repo_id.split("/")[-1]}/{rel}'
    return rel


def build_plan(sources: list[Source], layout: str, include: list[str] | None = None,
               exclude: list[str] | None = None, listed: dict[int, list[tuple]] | None = None,
               overrides: dict[places.Key, str] | None = None) -> Plan:
    """Turn sources into a list of files with their destination paths. ``listed`` reuses file lists already fetched
    (keyed by the source's position) so changing the layout or filter does not ask the Hub again: rows of
    ``list_source_files`` (path, size, rel, checksum), or (path, size, rel) without a checksum. ``overrides``: places
    chosen for single files (``places.as_table``), instead of the layout's. The cache layout has its own places and uses
    none."""
    if layout not in LAYOUTS:
        raise ValueError(f'Unknown layout {layout!r}')
    chosen = {} if layout == 'cache' else overrides or {}
    for (*_repo, path), dest in chosen.items():
        if why := places.problem(dest, path):
            raise ValueError(f'{dest}: {why}')
    used: set[places.Key] = set()
    left_out: set[places.Key] = set()
    items: list[PlanItem] = []
    filtered = 0
    for n, src in enumerate(sources):
        if layout == 'cache' and src.kind == 'bucket':
            raise ValueError(f'{src.repo_id} is a bucket: buckets cannot go into the Hugging Face cache. '
                             'Pick another layout.')
        files = listed[n] if listed is not None and n in listed else list_source_files(src)
        for row in files:
            path, size, rel = row[:3]
            checksum = (row[3] if len(row) > 3 else None) or {}
            place = places.key(src.kind, src.repo_id, src.revision, path)
            if (path.startswith('.cache/') or path in {'.gitattributes'} and layout == 'flat'
                    or (include and not matches(path, include)) or (exclude and matches(path, exclude))):
                filtered += 1
                left_out.add(place)
                continue
            if place in chosen:
                used.add(place)
                dest = chosen[place]
            else:
                dest = layout_dest(src, rel, layout)
            items.append(PlanItem(src.kind, src.repo_id, src.revision, path, size, dest,
                                  sha256=checksum.get('sha256'), blob_id=checksum.get('blob_id'),
                                  # the cache layout keeps the branch: a download by commit writes no refs/<branch>
                                  commit=None if layout == 'cache' else checksum.get('commit')))
    unique: dict[tuple, PlanItem] = {}  # a repo and one of its folders in the basket list a file twice
    for i in items:
        unique.setdefault((*_identity(i), i.dest), i)
    lost = chosen.keys() - used
    return Plan(list(unique.values()), filtered, layout, lost - left_out, lost & left_out)


# --------------------------------------------------------------------------------------------------
# Acting on an instance: always through the Conn the page or dialog was opened for
# --------------------------------------------------------------------------------------------------

def _refuse_if_switched(conn: Conn, nothing: str, again: str) -> None:
    """Refuse when the attached instance is no longer the one this action was opened for (another tab attached
    another one, or detached). A courtesy: what keeps the files and the token on the right machine is that every
    action goes through ``Remote(conn)``, never through whatever is attached at that moment."""
    now = attached()
    if now is None:
        raise VastError(f'The instance was detached while this was open: {nothing}. Attach one on the vast.ai page.')
    if not same_instance(conn, now):
        raise VastError(f'The attached instance changed to {now.title} while this was open: {nothing}. {again}')


_RELOAD = 'Reload the page to see its transfers.'


def hf_token() -> str:
    """The Hugging Face token this app uses ('' when there is none)."""
    return hub.configured_token() or hub.external_token() or ''


def _job_item(i: PlanItem) -> dict:
    """A plan item as the instance gets it: ``rev`` is the commit the file was planned at, when there is one."""
    item = asdict(i)
    commit = item.pop('commit', None)
    if commit:
        item['rev'] = commit
    return item


def transfer_workers(items: list[PlanItem]) -> int:
    """How many files the instance downloads at a time. Small files spend their time waiting for answers (two requests
    each), so many of them go 8 at a time; a plan with a big file, or one so long that it could run into the Hub's
    request limits, keeps 4."""
    return 8 if 16 <= len(items) <= 1000 and max(i.size for i in items) < 16 * 1024 * 1024 else 4


def _new_job_id() -> str:
    """Named here, not by the instance: when the connection drops after the start and the call is sent again, the helper
    sees that this transfer runs already. The time first (the instance lists by name), in UTC as instances use."""
    return f'{time.strftime("%Y%m%d-%H%M%S", time.gmtime())}-{secrets.token_hex(4)}'


def start_transfer(plan: Plan, dest: str, layout: str, title: str, conn: Conn, send_token: bool,
                   workers: int | None = None) -> dict:
    """Hand the plan to the instance ``conn`` reaches (the one the Send dialog showed). The Hugging Face token goes
    along only when ``send_token`` is True (see ``token_check``). Returns the job's first status (with its id)."""
    if not plan.items:
        raise VastError('Nothing to send: no file matches.')
    dest = dest.strip()
    if not dest:
        raise VastError('Choose where the files should go on the instance.')
    if clashes := plan.collisions():
        raise VastError(f'{hub.plural(len(clashes), "file")} would land on the same name ({", ".join(clashes[:3])}...). '
                        'Pick "Keep the repo\'s folders" or "In a new folder named after the repo".')
    if blocked := plan.in_the_way():
        raise VastError(f'"{blocked[0]}" is a file and also the folder of another file. Choose another place for one.')
    _refuse_if_switched(conn, 'nothing was sent', 'Open Send again.')
    job = {'id': _new_job_id(), 'title': title, 'dest': dest, 'mode': layout,
           'workers': workers or transfer_workers(plan.items), 'items': [_job_item(i) for i in plan.items]}
    token = hf_token() if send_token is True else ''
    return Remote(conn).call('start', timeout=120, job=job, token=token, source=runner_source())


def retry_transfer(job_id: str, conn: Conn, with_token: bool) -> dict:
    """Resume a transfer on the instance ``conn`` reaches; the token goes along only when ``with_token`` is True
    (``token_was_sent``, or the card's Retry with token)."""
    _refuse_if_switched(conn, 'nothing was retried', _RELOAD)
    token = hf_token() if with_token is True else ''
    return Remote(conn).call('retry', id=job_id, token=token, source=runner_source())


def cancel_transfer(job_id: str, conn: Conn) -> dict:
    _refuse_if_switched(conn, 'nothing was cancelled', _RELOAD)
    return Remote(conn).call('cancel', id=job_id)


def forget_transfer(job_id: str, conn: Conn) -> dict:
    _refuse_if_switched(conn, 'nothing was removed', _RELOAD)
    return Remote(conn).call('forget', id=job_id)


def token_check(sources: list[Source]) -> tuple[bool | None, str | None]:
    """Whether the Hugging Face token must go to the instance: (True when any repo or bucket is private or gated, False
    when all are public, None when a lookup failed; the first repo whose lookup failed). One lookup per repo. A
    known private or gated repo beats a failed lookup: the token goes anyway. Not known: no token (it fails closed: a
    public transfer never needs it, and Retry with token is there if a private one fails)."""
    repos = list(dict.fromkeys((s.kind, s.repo_id) for s in sources))
    if not repos:
        return False, None

    def needs(repo: tuple[str, str]) -> bool | None:
        try:
            info = hub.repo_summary(*repo)  # buckets: only "private"
        except Exception:  # noqa: BLE001  (any failure: unknown)
            return None
        return bool(info.get('private')) or info.get('gated') not in (None, False)

    with ThreadPoolExecutor(max_workers=min(8, len(repos))) as pool:
        answers = list(pool.map(needs, repos))
    if any(a is True for a in answers):
        return True, None
    failed = next((repo_id for (_, repo_id), a in zip(repos, answers) if a is None), None)
    return (None, failed) if failed else (False, None)


def token_note(needed: bool | None, failed_repo: str | None = None, have_token: bool = True) -> str:
    """The line the Send dialog shows before Send: whether the token goes to the instance, and why."""
    if not have_token:
        return 'No token is sent: no Hugging Face token is configured. Add one in Settings for private or gated repos.'
    if needed is True:
        return 'Your Hugging Face token is sent: a private or gated repo is in the list.'
    if needed is False:
        return 'No token is sent: every repo is public.'
    return (f'No token is sent: could not check whether {failed_repo or "a repo"} is private. '
            'If the transfer fails, use Retry with token.')


def token_was_sent(st: dict) -> bool:
    """Whether the transfer's last start or retry sent the token (the instance records ``token_sent``). Plain Retry
    does the same again. A job from before 1.8.3 has no record: it was started with the token."""
    return st.get('token_sent') is not False


def offers_token_retry(st: dict) -> bool:
    """A failed transfer that ran without the token gets a Retry with token button. Not a stopped one: its runner died
    (the instance restarted, the process was killed), which a token cannot cause (live test 2026-12-09)."""
    return st.get('state') == 'error' and st.get('token_sent') is False and not is_upload(st)


# --------------------------------------------------------------------------------------------------
# Save from the instance: it uploads its own files to Hugging Face
# --------------------------------------------------------------------------------------------------

# Why files are left out (remote_agent.Scan), in the words of the dialog and the card.
LEFT_OUT = {
    'protected': 'keys, logins or system files, which are never uploaded',
    'secret': 'files with a Hugging Face token or a private key written in them (take it out, then save again)',
    'linked': 'links to folders',
    'hidden': 'hidden files or folders',
    'half': 'unfinished downloads',
    'unreadable': 'files or folders that cannot be read',
    'odd': 'names Hugging Face cannot store',
    'special': 'not regular files',
    'internal': '.git or download cache folders',
}
# The same, for exactly one.
LEFT_OUT_ONE = {
    'protected': 'key, login or system file, which is never uploaded',
    'secret': 'file with a Hugging Face token or a private key written in it (take it out, then save again)',
    'linked': 'link to a folder',
    'hidden': 'hidden file or folder',
    'half': 'unfinished download',
    'unreadable': 'file or folder that cannot be read',
    'odd': 'name Hugging Face cannot store',
    'special': 'file that is not a regular file',
    'internal': '.git or download cache folder',
}


def is_upload(st: dict) -> bool:
    """Whether a transfer saves files from the instance (a job without a direction is a download)."""
    return st.get('direction') == 'up'


def scan_instance(conn: Conn, paths: list[str], hidden: bool = False) -> dict:
    """What a save of the ticked ``paths`` (absolute, on the instance) would send: {'files': [{'src', 'rel', 'size',
    'mtime'}], 'count', 'bytes', 'at': when the list was made, 'left_out': {reason: {'count', 'names'}}
    (``left_out_notes``), 'blocked': [{'path', 'why'}] for ticked items that are left out as a whole}."""
    _refuse_if_switched(conn, 'nothing was read', 'Open it again.')
    return Remote(conn).call('scan', timeout=300, paths=list(paths), hidden=hidden)


def left_out_notes(left_out: dict | None) -> list[str]:
    """One line per reason: '3 hidden files or folders: out/.cache/, out/.x, ...'."""
    notes = []
    for why, entry in (left_out or {}).items():
        count, names = int(entry.get('count') or 0), list(entry.get('names') or [])
        if count:
            more = ', ...' if count > len(names) else ''
            words = LEFT_OUT_ONE if count == 1 else LEFT_OUT
            notes.append(f'{count:,} {words.get(why, why)}: {", ".join(names)}{more}')
    return notes


def _clock(at: float) -> str:
    return time.strftime('%Y-%m-%d %H:%M', time.localtime(at))


def newer_note(st: dict) -> str:
    """What a save says about files that came after its list was made ('' when there are none). The instance looks for
    them at the end; a finished save that does not say that it did gets a warning too."""
    newer = st.get('newer') if isinstance(st.get('newer'), dict) else {}
    since = f'after the list was made ({_clock(st["listed_at"])})' if st.get('listed_at') else 'after the list was made'
    if 'count' not in newer:
        return (f'New files could not be checked: any file made {since} is NOT saved.'
                if newer.get('error') or upload_proven(st) else '')
    if not newer['count']:
        return ''
    names = list(newer.get('names') or [])
    more = ', ...' if newer['count'] > len(names) else ''
    files = '1 newer file' if newer['count'] == 1 else f'{newer["count"]:,} newer files'
    return f'NOT saved: {files}, made or finished {since}: {", ".join(names)}{more}. Start a new save for them.'


def not_saved(st: dict) -> str:
    """The warning of a save's card when files are not in it, a line for the newer ones and one for the ones left out
    ('' when none)."""
    notes = left_out_notes(st.get('left_out'))
    return '\n'.join(x for x in (newer_note(st), 'NOT saved: ' + '; '.join(notes) if notes else '') if x)


def upload_items(files: list[dict], kind: str, folder: str = '') -> list[dict]:
    """The scanned files (``scan_instance``'s rows) with the name each gets on the Hub, under ``folder`` there. Raises
    ``VastError`` when that cannot work."""
    folder = folder.strip().strip('/')
    if any(part in {'', '.', '..'} for part in folder.split('/')) and folder:
        raise VastError(f'"{folder}" is not a folder name Hugging Face can use.')
    items = [{'src': f['src'], 'dest': f'{folder}/{f["rel"]}' if folder else f['rel'], 'size': int(f['size']),
              'mtime': f.get('mtime')} for f in files]
    dests: set[str] = set()
    for i in items:
        if i['dest'] in dests:
            raise VastError(f'Two of the ticked files would get the same name ({i["dest"]}). Save them one after the '
                            'other, into different folders.')
        dests.add(i['dest'])
    for d in dests:
        parts = d.split('/')
        if any('/'.join(parts[:n]) in dests for n in range(1, len(parts))):
            raise VastError(f'A ticked file has the name of the folder of another one ({d}). Save them into different '
                            'folders.')
        if kind != 'bucket' and any(p in {'.git', '.cache'} for p in parts):
            raise VastError(f'A model or dataset repo takes no files in a .git or .cache folder ({d}). Leave them out, '
                            'or pick a bucket.')
    return items


def upload_token() -> tuple[str, str]:
    """The token a save sends to the instance and its kind: 'limited' (the upload token from Settings), else 'normal'
    (the one this app uses), or ('', '') when there is none."""
    if limited := config.get().vast_upload_token.strip():
        return limited, 'limited'
    normal = hf_token()
    return (normal, 'normal') if normal else ('', '')


def upload_token_note() -> str:
    """The line the Save dialog shows before Start: which token goes to the instance."""
    kind = upload_token()[1]
    if kind == 'limited':
        return 'The upload token from Settings goes to the instance.'
    if kind == 'normal':
        return ('Your normal Hugging Face token goes to the instance: whoever controls that machine could use it for '
                'everything it can do. Set an upload token in Settings that can only write to this place.')
    return 'No Hugging Face token is set: add one in Settings first.'


_token_roles: dict[str, tuple[float, str, str]] = {}  # token -> (when asked, its name, its permission)


def token_role(token: str, force: bool = False) -> tuple[str, str]:
    """(name, permission) of a token that is not the app's own ('read', 'write' or 'fineGrained'). Raises when the Hub
    refuses it or cannot be asked. Kept for a few minutes: the Hub limits this request heavily."""
    kept = _token_roles.get(token)
    if kept and not force and time.time() - kept[0] < 300:
        return kept[1:]
    info = hub.HfApi(token=token, library_name='rulz-hf-manager', library_version=__version__).whoami()
    access = (info.get('auth') or {}).get('accessToken') or {}
    found = str(access.get('displayName') or ''), str(access.get('role') or '')
    _token_roles.clear()  # there is one upload token: a replaced one is not kept
    _token_roles[token] = (time.time(), *found)
    return found


def upload_token_problem(force: bool = False) -> tuple[str, str]:
    """(kind of the token a save sends now, why it cannot save anything, '' when nothing speaks against it). A lookup
    that fails says nothing: the instance reports what the Hub answers. ``force`` asks anew: the user may just have
    changed what the token may do."""
    token, kind = upload_token()
    if not token:
        return '', upload_token_note()
    try:
        role = token_role(token, force)[1] if kind == 'limited' else getattr(hub.whoami(force), 'token_role', '')
    except Exception as e:  # noqa: BLE001
        if getattr(getattr(e, 'response', None), 'status_code', None) != 401:
            return kind, ''
        return kind, ('Hugging Face does not accept the upload token in Settings (any more). Replace or remove it '
                      'there.' if kind == 'limited' else
                      'Hugging Face does not accept your token (any more). Check it in Settings.')
    if role != 'read':
        return kind, ''
    return kind, ('The upload token in Settings can only read, so nothing can be saved with it. Replace or remove it '
                  'there.' if kind == 'limited' else
                  'Your Hugging Face token can only read, so nothing can be saved with it. Add one that can write, or '
                  'an upload token, in Settings.')


def target_privacy(kind: str, repo_id: str) -> bool | None:
    """True / False when the model, dataset or bucket is known to be private / public, None when that is not known."""
    try:
        private = hub.repo_summary(kind, repo_id).get('private')
    except Exception:  # noqa: BLE001  (any failure: unknown, which is asked about like public)
        return None
    return private if isinstance(private, bool) else None


def existing_files(kind: str, repo_id: str, dests: list[str]) -> dict[str, str]:
    """{name: what the Hub has there now} for the names that are taken: how many a save would replace, and what the
    instance compares with, so that a file changed after this look is not replaced. Raises when the Hub cannot say."""
    a = hub.api()

    def ask(some: list[str]) -> list:
        if kind == 'bucket':
            return list(a.get_bucket_paths_info(repo_id, some))
        return list(a.get_paths_info(repo_id, some, repo_type=kind, revision='main'))
    try:
        return {x.path.rstrip('/'): remote_agent.fingerprint(x)
                for infos in hub.each(ask, hub.chunks(dests, 500), workers=4) for x in infos}
    except Exception as e:
        raise VastError(f'Could not look up which files {repo_id} has already. '
                        f'{remote_agent.scrub(remote_agent.tidy(hub.friendly_error(e)))}') from e


def _ask_about(repo_id: str, private: bool | None, public_ok: bool, normal_token: bool) -> None:
    """Raise ``UploadNeedsOk`` when the user has to agree first."""
    public = private is not True and not public_ok
    texts = []
    if public:
        texts.append(f'{repo_id} is public: anyone can see the files saved there.' if private is False else
                     f'Could not check whether {repo_id} is public. If it is, anyone can see the files saved there.')
    if normal_token:
        texts.append('This save used your upload token, which is not in Settings any more: your normal Hugging Face '
                     'token would go to the instance.')
    if texts:
        raise UploadNeedsOk(' '.join(texts), public, normal_token)


def start_upload(items: list[dict], kind: str, repo_id: str, title: str, conn: Conn, *, folder: str = '',
                 left_out: dict | None = None, replace: bool = False, public_ok: bool = False,
                 existing: dict[str, str] | None = None, paths: list[str] | None = None, hidden: bool = False,
                 listed_at: float | None = None) -> dict:
    """Have the instance ``conn`` reaches save ``items`` (``upload_items``) to a model, dataset or bucket. ``existing``
    is what ``existing_files`` gave when the dialog showed how many names are taken (looked up now when None);
    ``left_out`` is the scan's. ``paths`` and ``hidden`` are what was scanned and ``listed_at`` its 'at': at the end the
    instance lists them again, to say which files came later and are not saved. Raises ``UploadNeedsOk``
    when the target is not known to be private and ``public_ok`` is not True. Returns the job's first status."""
    if not items:
        raise VastError('Nothing to save: no file is left.')
    if kind not in {'model', 'dataset', 'bucket'}:
        raise VastError('Files can be saved to a model, a dataset or a bucket.')
    token, token_kind = upload_token()
    if not token:
        raise VastError(upload_token_note())
    _refuse_if_switched(conn, 'nothing was saved', 'Open it again.')
    _ask_about(repo_id, target_privacy(kind, repo_id), public_ok is True, False)
    if existing is None:
        existing = existing_files(kind, repo_id, [i['dest'] for i in items])
    job = {'id': _new_job_id(), 'title': title, 'direction': 'up', 'target': {'kind': kind, 'repo': repo_id},
           'folder': folder.strip(' /'), 'replace': replace is True, 'public_ok': public_ok is True, 'left_out': left_out or {},
           'paths': list(paths or []), 'hidden': hidden is True, 'listed_at': listed_at,
           'items': [{**i, 'seen': existing.get(i['dest'], '')} for i in items]}
    with repo_guard.writing(kind, repo_id):  # until its list has the save (which purge.py asks for)
        return Remote(conn).call('start', timeout=120, job=job, token=token, token_kind=token_kind,
                                 source=runner_source())


def retry_upload(st: dict, conn: Conn, public_ok: bool = False, normal_token_ok: bool = False) -> dict:
    """Go on with a save (``st`` is its status). The target's privacy is looked up again, and ``UploadNeedsOk`` raised
    when it is not known to be private, or when the limited token it was started with is gone: ask the user, then call
    again with the matching ``..._ok=True``."""
    target = st.get('target') or {}
    token, token_kind = upload_token()
    if not token:
        raise VastError(upload_token_note())
    _refuse_if_switched(conn, 'nothing was retried', _RELOAD)
    _ask_about(target.get('repo') or '?', target_privacy(target.get('kind') or '', target.get('repo') or ''),
               public_ok is True, st.get('token_kind') == 'limited' and token_kind == 'normal'
               and normal_token_ok is not True)
    with repo_guard.writing(target.get('kind') or '', target.get('repo') or ''):  # as in start_upload
        return Remote(conn).call('retry', timeout=120, id=st['id'], token=token, token_kind=token_kind,
                                 public_ok=public_ok is True, source=runner_source())


def upload_proven(st: dict) -> bool:
    """Whether the instance says that every file of a save was compared with its copy on the Hub. "done" alone is not
    enough for the card to say so."""
    total = st.get('files_total') or 0
    return bool(st.get('state') == 'done' and total and st.get('verified') == total and st.get('verified_at'))


def verified_note(st: dict) -> str:
    """The line of a finished save's card ('' while it is not proven): which files were checked and when, never that
    the instance can go. Not included is said here in general, and what it is in ``not_saved``."""
    if not is_upload(st) or not upload_proven(st):
        return ''
    listed = f' listed at {_clock(st["listed_at"])}' if st.get('listed_at') else ''
    return (f'All {st["files_total"]} files{listed} ({hub.human_size(st.get("bytes_total") or 0)}) are on the Hub and '
            f'match the instance, checked {_clock(st["verified_at"])}. Files made after the list, or changed after the '
            'check, are not included.')


def remember_upload_target(kind: str, repo_id: str, folder: str = '') -> None:
    config.get().vast_upload_target = {'kind': kind, 'repo': repo_id, 'folder': folder.strip(' /')}
    config.save()


# (host, port, user, transfer id) -> the newest status a follow received over its open stream. By the full address,
# not Conn.key: a manual connection's key is its host only, and two of them on one host may share a transfer id.
_watched: dict[tuple[str, int, str, str], dict] = {}


def _watch_key(conn: Conn, job_id: str) -> tuple[str, int, str, str]:
    return conn.host.lower(), int(conn.port), conn.user, job_id


def watched_status(conn: Conn | None, job_id: str) -> dict | None:
    """The newest status a running follow of this transfer received (its ``watch`` stream sends one every 2 s over one
    ssh connection), or None when nobody follows it at ``conn``'s address right now. The page's cards use it between
    their own, slower refreshes."""
    return _watched.get(_watch_key(conn, job_id)) if conn else None


def _drop_watched(keys: set) -> None:
    for k in keys:
        _watched.pop(k, None)
    keys.clear()


def follow(job_id: str, job: Job | None = None, conn: Conn | None = None) -> dict:
    """Follow a transfer on the instance until it ends, reporting into ``job``. Reconnects when the connection drops;
    the transfer itself never depends on this. Each status is also kept for ``watched_status`` while its stream is
    open: it is dropped as soon as the stream ends or fails (never kept while this waits to reconnect, when the
    transfer may fail and be retried meanwhile)."""
    rem = Remote(conn) if conn else remote()
    keys: set = set()
    try:
        return _follow(rem, job_id, job, keys)
    finally:
        _drop_watched(keys)


def _follow(rem: Remote, job_id: str, job: Job | None, keys: set) -> dict:
    failures = 0
    while True:
        last: dict = {}
        try:
            for st in rem.stream('watch', id=job_id, interval=2, timeout=900):
                last = st
                failures = 0
                if st.get('state'):
                    key = _watch_key(rem.conn, job_id)  # the address it came from (a reconnect may have moved it)
                    keys.add(key)
                    _watched[key] = st
                if job:
                    report(job, st)
                if st.get('state') in {'done', 'error', 'cancelled', 'stopped'}:
                    return st
            _drop_watched(keys)  # the stream ended without a final state: what it said last may be old soon
            if not last:
                raise VastError('The instance sent no status.')
        except KeyRefused:
            _drop_watched(keys)
            raise  # waiting and reconnecting will not make it accept the key: say so now (the transfer itself goes on)
        except HostKeyChanged:
            _drop_watched(keys)
            # A restart may have moved the instance and its old address gone to another rental: look it up by id,
            # once, at once. When it still uses this address, or the lookup finds nothing, stop (the page offers to
            # forget the key): waiting will not change the key, and the other route would only go round it.
            failures += 1
            fresh = reconnect(rem.conn, key_changed=True) if rem.conn.instance_id and failures <= 8 else None
            if not fresh:
                raise
            rem = Remote(fresh)
            continue
        except VastError:
            _drop_watched(keys)  # before the wait below
            failures += 1
            if failures > 8:
                raise
            if job:
                job.set(detail=f'Connection lost, reconnecting ({failures})... the transfer keeps going')
            time.sleep(min(60, 5 * failures))
            # A route that answers with a changed host key raises HostKeyChanged out of reconnect, and so out of
            # follow at once: waiting never changes a key.
            if rem.conn.instance_id and (fresh := reconnect(rem.conn)):
                rem = Remote(fresh)
            continue
        if last.get('error') and not last.get('state'):
            raise VastError(last['error'])  # the helper itself refused (bad job id...): retrying will not help


def report(job: Job, st: dict) -> None:
    total = st.get('bytes_total') or 0
    done = (st.get('bytes_done') or 0) + (st.get('partial') or 0)
    progress = min(1.0, done / total) if total else None
    files = f'{st.get("files_done", 0)}/{st.get("files_total", 0)} files'
    size = f'{hub.human_size(done)} of {hub.human_size(total)}' if total else ''
    speed = st.get('speed') or 0
    detail = ' | '.join(x for x in (size, f'{hub.human_size(speed)}/s' if speed > 1024 else '') if x)
    state = st.get('state')
    if is_upload(st) and (doing := st.get('message')) not in {None, '', 'Uploading', 'Done'}:
        files += f' saved. {doing}'  # comparing big files takes minutes in which the bar stands still
    message = {'installing': st.get('message') or 'Preparing the instance...', 'queued': 'Starting on the instance...',
               'starting': 'Starting on the instance...'}.get(state or '', files)
    job.set(progress=progress, message=message, detail=detail)


def already_there(st: dict) -> str:
    """'4 already there, 1 of them checked by size only; 2 replaced' (or '' when none): files the instance had with the
    same size and checksum (or the same size only, where there was no checksum to compare), and same-size files whose
    content differed and were downloaded again."""
    skipped = int(st.get('skipped') or 0)
    by_size = min(int(st.get('skipped_by_size') or 0), skipped)
    replaced = int(st.get('replaced') or 0)
    parts = []
    if skipped:
        parts.append(f'{skipped} already there' + (', checked by size only' if by_size == skipped else
                                                   f', {by_size} of them checked by size only' if by_size else ''))
    if replaced:
        parts.append(f'{replaced} replaced')
    return '; '.join(parts)


def is_known(st: dict) -> bool:
    """Whether the instance has this transfer. Asked for one it does not have (removed from its list, or the instance
    was rebuilt), the helper answers "stopped" and nothing else: that is no outcome."""
    return st.get('state') != 'stopped' or any(st.get(k) for k in ('created', 'error', 'files_total'))


def transfer_seconds(st: dict) -> float | None:
    """How long an ended transfer ran, by the instance's own clock (None: it does not say)."""
    begin, end = st.get('started') or st.get('spawned') or st.get('created'), st.get('finished')
    if not isinstance(begin, (int, float)) or not isinstance(end, (int, float)):
        return None
    return max(0.0, end - begin)


def describe_outcome(st: dict) -> str:
    state = st.get('state')
    if is_upload(st):
        if state == 'done' and upload_proven(st):
            return '\n'.join(x for x in (f'{verified_note(st)} They are in {st.get("dest")}.', not_saved(st)) if x)
        if state == 'cancelled':
            raise TransferCancelled('Cancelled. Files already saved stay on the Hub; Retry sends the rest.')
        if state == 'done':
            raise VastError('The instance says it is done, but not that every file was checked. Press Retry.')
    n, total = st.get('files_done', 0), st.get('files_total', 0)
    there = already_there(st)
    extra = f' ({there})' if there else ''
    if state == 'done':
        return f'{hub.plural(n, "file")}, {hub.human_size(st.get("bytes_total") or 0)} on the instance in {st.get("dest")}{extra}'
    if state == 'cancelled':
        raise TransferCancelled('Cancelled on the instance.')
    failed = st.get('failed') or []
    first = f'\nFirst: {failed[0]["file"]}: {failed[0]["error"]}' if failed else ''
    raise VastError((st.get('error') or f'Stopped after {n}/{total} files.') + first)


def remember_destination(path: str) -> None:
    s = config.get()
    path = path.strip()
    if not path:
        return
    s.vast_recent_dests = [path] + [p for p in s.vast_recent_dests if p != path]
    del s.vast_recent_dests[10:]
    config.save()

