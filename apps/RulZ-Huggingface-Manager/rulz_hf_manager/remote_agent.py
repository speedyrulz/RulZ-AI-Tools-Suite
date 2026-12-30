"""The instance's side of "Send to vast.ai" and "Save from vast.ai". Standard library only, Python 3.8+ (a transfer
needs Python 3.10+, because huggingface_hub does: see install_hub).

RulZ Huggingface Manager pipes this file, compressed, into ``python -`` over ssh on every call, with the call's arguments
in the place of ``PAYLOAD`` below (compressed JSON as base64), so nothing has to be installed on the instance beforehand
and the instance always runs the same version as the app. Arguments never go on the command line: the Hugging Face token
travels in that program's text on stdin, and the background download gets it through its environment only.

Calls (``cmd`` in the payload): info, ls, df, scan, start, jobs, status, watch, cancel, retry, forget.

A transfer runs as a detached background process (``--run <job dir>``) that survives the ssh connection: closing the
app, or losing the network, does not stop it. Its state lives in ``~/.rulz-hf/jobs/<id>/status.json``.

Downloads use the instance's own internet connection, straight from Hugging Face: nothing passes through the user's
computer. So do uploads (``Uploader``, a job with ``direction: 'up'``), the other way round: an upload is "done" only
when every file of it was compared with its copy on Hugging Face. ``huggingface_hub`` is installed once into
``~/.rulz-hf/pylib-<python version>`` (it never touches the instance's own Python environments).
"""
from __future__ import annotations

import base64
import contextlib
import errno
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor

PAYLOAD = ''

STATE = os.path.join(os.path.expanduser('~'), '.rulz-hf')
JOBS = os.path.join(STATE, 'jobs')
HUB_REQUIREMENT = 'huggingface_hub[hf_xet]>=2.4,<3'
PIP_TIMEOUT = 15 * 60  # a stuck pip must not hold the install lock forever
REPORTER_JOIN_TIMEOUT = 10
FINAL = ('done', 'error', 'cancelled', 'stopped')
MAX_SCAN = 20000  # files of one save
COMFY_DIRS = ('checkpoints', 'diffusion_models', 'unet', 'loras', 'text_encoders', 'clip', 'vae', 'clip_vision',
              'controlnet', 'upscale_models', 'embeddings', 'model_patches', 'style_models', 'audio_encoders')


def out(obj) -> None:
    sys.stdout.write(json.dumps(obj) + '\n')
    sys.stdout.flush()


def expand(path: str) -> str:
    path = os.path.expanduser((path or '').strip() or '~')
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(os.path.expanduser('~'), path))


def nearest_existing(path: str) -> str:
    while path and not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return path or '/'


def disk(path: str) -> dict:
    try:
        u = shutil.disk_usage(nearest_existing(expand(path)))
        return {'free': u.free, 'total': u.total}
    except OSError:
        return {'free': None, 'total': None}


def read_json(path: str, default=None):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path: str, data) -> None:
    # A temp name of its own per process and thread: the runner, start/retry and cancel can all write status.json
    # at once, and a shared temp file would let one writer move the other's half-written file into place.
    tmp = '%s.%d.%d.tmp' % (path, os.getpid(), threading.get_ident())
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def pid_alive(pid) -> bool:
    if not pid:
        return False
    if os.name == 'nt':
        # The agent runs on Linux instances; this is only the test suite on Windows, where os.kill(pid, 0) does not
        # test anything: signal 0 is CTRL_C_EVENT, which presses Ctrl+C in the whole console.
        return True
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    try:  # a finished child that nobody reaped is a zombie: it still "exists" but is not running
        with open('/proc/%d/stat' % int(pid)) as f:
            return f.read().split(')')[-1].split()[0] != 'Z'
    except OSError:
        return True


def file_digest(path: str, kind: str, size: int = 0) -> str:
    """sha256 of a file, or its git blob id (needs the size; 'blob' in a sha1 repo, 'blob256' in a sha256 one), read in
    1 MiB chunks."""
    if kind in ('blob', 'blob256'):
        h = (hashlib.sha1 if kind == 'blob' else hashlib.sha256)(b'blob %d\0' % size)
    else:
        h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# A whole token: "hf_" and 34 letters and digits today, or an OAuth login's.
TOKEN = re.compile(r'(?<![A-Za-z0-9_])hf_(?:oauth_[\w.\-]{16,}|[A-Za-z0-9]{16,})')
SECRETS: list = []  # the token this process was given: never written anywhere, whatever it looks like


def scrub(text) -> str:
    """Text for a status, an error or the log, without any Hugging Face token in it."""
    text = str(text)
    for secret in SECRETS:
        text = text.replace(secret, 'hf_***')
    return TOKEN.sub('hf_***', text)


class Scrubbed:
    """The runner's log (stdout and stderr go to runner.log), without tokens."""

    def __init__(self, stream) -> None:
        self.stream = stream

    def write(self, text: str) -> int:
        self.stream.write(scrub(text))
        return len(text)

    def __getattr__(self, name: str):
        return getattr(self.stream, name)


NO_ACCESS = ('RepositoryNotFoundError', 'BucketNotFoundError', 'GatedRepoError', 'DisabledRepoError',
             'RevisionNotFoundError')
NO_NETWORK = ('ConnectError', 'ConnectTimeout', 'ReadTimeout', 'WriteTimeout', 'PoolTimeout', 'ReadError', 'WriteError',
              'CloseError', 'RemoteProtocolError', 'ProxyError', 'ConnectionError', 'Timeout')
HUB_NOISE = re.compile(r'\(Request ID:[^)]*\)|(?:Cannot access content at|for url):?\s*\S+'
                       r'|Make sure your token has the correct permissions\.|For more information check:|https?://\S+',
                       re.I)


def http_status(e: BaseException):
    return getattr(getattr(e, 'response', None), 'status_code', None)


def tidy(text) -> str:
    """An answer of the Hub without its addresses and request ids, on one line."""
    return ' '.join(HUB_NOISE.sub(' ', str(text or '')).split())[:300]


def plain_error(e: BaseException, where: str) -> str:
    """What went wrong while saving to ``where``, in words for the card. The whole error is in runner.log."""
    status, name = http_status(e), type(e).__name__
    said = tidy(getattr(e, 'server_message', None))
    says = ' Hugging Face says: %s' % said if said else ''
    # The library calls every 401 of a repo's address "not found"; the Hub's own words tell a bad token from that.
    bad_token = status == 401 and re.search('credential|password|token', said, re.I)
    if status == 404 or name in NO_ACCESS and not bad_token:
        return '%s was not found on Hugging Face, or the token has no access to it.%s' % (
            where, '' if 'not found' in said.lower() else says)
    if status == 401:
        return 'Hugging Face does not accept the token (any more). Check it in Settings.' + says
    if status == 403:
        if said:  # not always about the token: a full storage plan is a 403 too
            return 'Hugging Face does not allow this save to write to %s: %s' % (where, said)
        return 'The token may not write to %s. Set one in Settings that can.' % where
    if status == 429:
        return 'Hugging Face got too many requests and asks to wait (429). Try again in some minutes.'
    if status in (409, 412):
        return 'Something else keeps changing %s, so nothing could be added to it. Try again later.' % where
    if status and status >= 500:
        return 'Hugging Face has a problem at the moment (%s). Try again later.%s' % (status, says)
    if status and status >= 400:
        return 'Hugging Face did not take it (%s): %s' % (status, said or tidy(e) or name)
    if name in NO_NETWORK or isinstance(e, (ConnectionError, TimeoutError)):
        return 'The instance could not reach Hugging Face (%s). Try again later.' % name
    return '%s: %s' % (name, tidy(e))


def is_disk_full(e: BaseException) -> bool:
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if getattr(e, 'errno', None) == errno.ENOSPC or 'No space left on device' in str(e):
            return True
        e = e.__cause__ or e.__context__
    return False


def proc_cmdline(pid):
    """The NUL-separated arguments of a process as a list, or None when /proc cannot be read."""
    try:
        with open('/proc/%d/cmdline' % int(pid), 'rb') as f:
            raw = f.read()
    except (OSError, ValueError):
        return None
    return [a.decode('utf-8', 'replace') for a in raw.split(b'\0') if a]


def runner_alive(pid, folder: str) -> bool:
    """A live process that really is this job's runner (a pid can be reused by an unrelated process after a restart)."""
    if not pid_alive(pid):
        return False
    if os.name == 'nt':
        return True  # the Windows test suite: there is no /proc
    args = proc_cmdline(pid)
    if not args:
        return False
    norm = os.path.normpath(folder)
    return any(a.endswith('runner.py') for a in args) and any(a == folder or os.path.normpath(a) == norm for a in args)


# ------------------------------------------------------------------------------------------------ info & files

def hf_home_candidates() -> list:
    found = []
    for path in (os.environ.get('HF_HOME'), '/workspace/.hf_home', '/workspace/.cache/huggingface',
                 os.path.expanduser('~/.cache/huggingface')):
        if path and path not in found and (os.path.isdir(path) or not found):
            found.append(path)
    return found


def comfy_models_dirs() -> list:
    found = []
    for root in ('/workspace/ComfyUI', '/opt/ComfyUI', '/ComfyUI', os.path.expanduser('~/ComfyUI'),
                 '/workspace/comfyui', '/app/ComfyUI'):
        models = os.path.join(root, 'models')
        if os.path.isdir(models) and models not in found:
            found.append(os.path.realpath(models) if os.path.islink(models) else models)
    return found


def suggestions() -> list:
    """Folders worth one click in the app's destination box, the most likely first."""
    out_ = []

    def add(label: str, path: str, kind: str = 'folder') -> None:
        if path and all(s['path'] != path for s in out_):
            out_.append({'label': label, 'path': path, 'kind': kind})

    for models in comfy_models_dirs():
        for name in COMFY_DIRS:
            if os.path.isdir(os.path.join(models, name)):
                add('ComfyUI ' + name, os.path.join(models, name), 'comfy')
        add('ComfyUI models', models, 'comfy')
    for root in ('/workspace/RulzTrainer', '/workspace/rulztrainer'):
        if os.path.isdir(root):
            add('RulZ Trainer models', os.path.join(root, 'models'), 'trainer')
    if os.path.isdir('/workspace'):
        add('/workspace', '/workspace')
        add('/workspace/models', '/workspace/models')
    add('Home', os.path.expanduser('~'))
    return out_


def gpu_names() -> list:
    try:
        done = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        return [line.strip() for line in done.stdout.decode(errors='replace').splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def cmd_info(p: dict) -> dict:
    gpus = gpu_names()  # up to 10 s: before the transfer list, which the page shows as it is now
    jobs = list_jobs()
    return {
        'hostname': os.uname().nodename if hasattr(os, 'uname') else '',
        'home': os.path.expanduser('~'),
        'python': sys.executable, 'python_version': '%d.%d.%d' % sys.version_info[:3],
        'gpus': gpus,
        'workspace': disk('/workspace') if os.path.isdir('/workspace') else None,
        'home_disk': disk('~'),
        'hf_home': hf_home_candidates(),
        'suggestions': suggestions(),
        'running': sum(1 for j in jobs if j.get('state') not in FINAL),
        'jobs': jobs,  # saves the page a second login just for this list
    }


def shown(text: str) -> str:
    """Text the app can show: a name that is not UTF-8 (an old zip) comes from Linux with broken characters in it, and
    one of those would stop the app's whole page update."""
    return text.encode('utf-8', 'surrogateescape').decode('utf-8', 'replace')


def is_utf8(name: str) -> bool:
    try:
        name.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True


def cmd_ls(p: dict) -> dict:
    path = expand(p.get('path') or ('/workspace' if os.path.isdir('/workspace') else '~'))
    if not os.path.isdir(path):
        return {'error': 'No folder %s on the instance.' % path, 'path': path, 'parent': os.path.dirname(path),
                'exists': False, **disk(path)}
    dirs, files = [], []
    unreadable = 0  # folders left out: the app could not send such a name back to open it
    try:
        with os.scandir(path) as it:
            for e in it:
                try:
                    if e.is_dir():
                        if not is_utf8(e.name):
                            unreadable += 1
                            continue
                        dirs.append({'name': e.name, 'mtime': e.stat().st_mtime})
                    elif e.is_file():
                        st = e.stat()
                        files.append({'name': shown(e.name), 'size': st.st_size, 'mtime': st.st_mtime})
                except OSError:
                    continue
    except OSError as e:
        return {'error': shown(str(e)), 'path': path, 'parent': os.path.dirname(path), 'exists': True}
    hidden = bool(p.get('hidden'))
    dirs = sorted((d for d in dirs if hidden or not d['name'].startswith('.')), key=lambda d: d['name'].lower())
    files = sorted((f for f in files if hidden or not f['name'].startswith('.')), key=lambda f: f['name'].lower())
    return {'path': path, 'parent': os.path.dirname(path) if path != '/' else None, 'exists': True,
            'dirs': dirs[:3000], 'files': files[:3000], 'more': len(dirs) > 3000 or len(files) > 3000,
            'unreadable': unreadable, **disk(path)}


def cmd_df(p: dict) -> dict:
    path = expand(p.get('path') or '~')
    return {'path': path, 'exists': os.path.isdir(path), **disk(path)}


# ------------------------------------------------------------------------------------------------ what may be saved

# By name, anywhere (also in a copy of a home folder): files and folders that hold a login or a private key.
SECRET_NAME = re.compile(r'(?:^|/)(?:\.env(?:\.[^/]*)?|[._]netrc|\.git-credentials|id_(?:rsa|dsa|ed25519|ecdsa)[^/]*'
                         r'|stored_tokens|\.?vast_api_key|rclone\.conf|kaggle\.json|\.pypirc|\.pgpass|\.s3cfg|\.boto'
                         r'|\.(?:ssh|aws|gnupg|kaggle)|\.docker/config\.json|gh/hosts\.yml'
                         r'|[^/]*\.(?:pem|key|ppk))(?:/|\Z)', re.I)
# Still being written by a download. The file next to an "x.aria2" is x, which aria2 makes at its full size at once.
HALF_WRITTEN = re.compile(r'^\.rulz-(?:hf|part-)|\.(?:incomplete|part|aria2)\Z', re.I)
ODD_NAME = re.compile('[\x00-\x1f\x7f]')
# A token (at its real length, so stricter than TOKEN), or a private key: anywhere, because a comment, a BOM or JSON
# (a cloud login) can stand before it. PGP's block ends in "PRIVATE KEY BLOCK".
# With what is looked for first: finding plain bytes is many times faster than a pattern, and these patterns start with
# plain bytes for the same reason (the check of what stands before "hf_" comes after it).
WRITTEN_SECRETS = (
    (b'hf_', re.compile(rb'hf_(?<![A-Za-z0-9_]hf_)(?:oauth_[\w.\-]{16,}|[A-Za-z0-9]{30,})')),
    (b'PRIVATE KEY', re.compile(rb'---- ?BEGIN [A-Z0-9 ]*PRIVATE KEY')),
    (b'PuTTY-User-Key-File-', re.compile(rb'PuTTY-User-Key-File-\d')))
SMALL_FILE = 64 * 1024  # files up to this size are searched for a written-in token whatever is in them
TOKEN_SEARCH_LIMIT = 8 << 20  # bigger ones when they look like text (a notebook, a log), this far
SEARCH_OVERLAP = 512  # a token can lie across two pieces
LEFT_NAMES = 20


def outside_env() -> dict:
    """The Hugging Face and config folders the instance is set up with: {variable: {values}}. An ssh command does not
    always get the variables the container was started with, and a login folder we do not know of is not protected."""
    names = ('HF_HOME', 'HF_TOKEN_PATH', 'HF_STORED_TOKENS_PATH', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME')
    found = {n: set() for n in names}
    lines = ['%s=%s' % (n, os.environ[n]) for n in names if os.environ.get(n)]
    for path, end in (('/proc/1/environ', b'\0'), ('/etc/environment', b'\n')):
        try:
            with open(path, 'rb') as f:
                lines += [x.decode('utf-8', 'surrogateescape') for x in f.read().split(end)]
        except OSError:
            pass
    for line in lines:
        name, _, value = line.strip().partition('=')
        name, value = name.replace('export ', '').strip(), value.strip().strip('\'"')
        if name in found and value:
            found[name].add(os.path.expanduser(value))
    return found


def protected_roots() -> dict:
    """{real path: what it is} of files and folders that are never uploaded, nor anything inside them."""
    env = outside_env()
    homes = {os.path.expanduser('~'), '/root'}
    login = 'Hugging Face keeps your login there'
    roots = {}

    def add(path: str, what: str) -> None:
        if os.path.isabs(path):
            roots.setdefault(os.path.realpath(path), what)

    for path in list(env['HF_HOME']) + hf_home_candidates() + ['/workspace/.hf_home', '/workspace/.cache/huggingface']:
        add(path, login)
    for path in list(env['HF_TOKEN_PATH']) + list(env['HF_STORED_TOKENS_PATH']):
        add(path, login)
    for path in env['XDG_CACHE_HOME']:
        add(os.path.join(path, 'huggingface'), login)
    for path in env['XDG_CONFIG_HOME'] | {os.path.join(home, '.config') for home in homes}:
        add(os.path.join(path, 'vastai'), 'your vast.ai key')
        for name in ('gcloud', 'git', 'rclone', 'hub', 'gh', 'wandb', 'kaggle'):
            add(os.path.join(path, name), 'saved logins')
    for home in homes:
        add(os.path.join(home, '.cache', 'huggingface'), login)
        add(os.path.join(home, '.huggingface'), login)
        add(os.path.join(home, '.ssh'), 'ssh keys')
        add(os.path.join(home, '.rulz-hf'), "this app's own folder")
        add(os.path.join(home, '.vast_api_key'), 'your vast.ai key')
        for name in ('.netrc', '_netrc', '.git-credentials', '.aws', '.azure', '.boto', '.s3cfg', '.kaggle', '.gnupg',
                     '.pgpass', '.pypirc', '.npmrc', '.kube', os.path.join('.docker', 'config.json')):
            add(os.path.join(home, name), 'saved logins')
    add(STATE, "this app's own folder")
    add(JOBS, "this app's own folder")
    for path in ('/etc', '/proc', '/sys', '/dev', '/run'):
        add(path, 'system files')
    return roots


def why_protected(path: str, real: str, roots: dict) -> str:
    """Why ``path`` (``real`` is where it leads) is never uploaded, or ''."""
    at = real
    while True:
        if at in roots:
            return '%s is protected (%s)' % (at, roots[at])
        parent = os.path.dirname(at)
        if parent == at:
            break
        at = parent
    if SECRET_NAME.search(path) or SECRET_NAME.search(real):
        return 'by its name it holds a login or a private key'
    return ''


def secret_inside(path: str, size: int) -> bool:
    """Whether a file has a Hugging Face token or a private key written in it (a copy of the login file, a config, a
    workflow, a notebook, a log). A small file is searched whatever it is, a bigger one when it looks like text, and
    then its first 8 MiB. Read in pieces: a scan opens up to 20,000 files."""
    secrets = [x.encode('utf-8', 'surrogateescape') for x in SECRETS]
    with open(path, 'rb', buffering=0) as f:
        piece = f.read(8192)
        wide = piece[:2] in (b'\xff\xfe', b'\xfe\xff')  # UTF-16: every other byte of plain English is a zero
        if size > SMALL_FILE and b'\0' in piece and not wide:
            return False  # not text: a model, a picture, an archive
        left, tail = TOKEN_SEARCH_LIMIT, b''
        while piece:
            left -= len(piece)
            text = tail + (piece.replace(b'\0', b'') if wide else piece)
            if any(hint in text and pattern.search(text) for hint, pattern in WRITTEN_SECRETS):
                return True
            if any(x in text for x in secrets):
                return True
            tail = text[-SEARCH_OVERLAP:]
            piece = f.read(min(left, 1 << 20)) if left > 0 else b''
    return False


class TooMany(Exception):
    pass


class Scan:
    """The files under what the user ticked, and what is left out and why: nothing is left out silently.

    With ``known`` (the files of a save) it is the second look at its end: files that are not in the save, because they
    were made after the list, or were half-written then and are whole now, are noted as 'newer'."""

    def __init__(self, hidden: bool, known=None) -> None:
        self.hidden, self.known = hidden, known
        self.roots = protected_roots()
        self.rows: list = []
        self.left: dict = {}
        self.blocked: list = []

    def leave(self, why: str, rel: str) -> None:
        entry = self.left.setdefault(why, {'count': 0, 'names': []})
        entry['count'] += 1
        if len(entry['names']) < LEFT_NAMES:
            entry['names'].append(shown(rel))

    def block(self, path: str, why: str, text: str) -> None:
        """A ticked item that is left out as a whole: said with the reason."""
        self.leave(why, path)
        self.blocked.append({'path': shown(path), 'why': shown(text)})

    def pick(self, path: str) -> None:
        name = os.path.basename(path)
        if not os.path.lexists(path):
            return self.block(path, 'unreadable', 'It is not on the instance any more.')
        if not name:
            return self.block(path, 'protected', 'Pick a folder, not the whole disk.')
        real = os.path.realpath(path)
        if os.path.islink(path) and os.path.isdir(path):
            return self.block(path, 'linked', 'It is a link to the folder %s: open that folder and tick what is in it.'
                              % real)
        if why := why_protected(path, real, self.roots):
            return self.block(path, 'protected', 'It is never uploaded: %s.' % why)
        if not os.path.isdir(path):
            siblings = {name + '.aria2'} if os.path.exists(path + '.aria2') else set()
            return self.file(path, real, name, siblings)
        if name == '.git':
            return self.block(path, 'internal', 'A .git folder is not saved.')
        self.folder(path, real, name)

    def folder(self, top: str, top_real: str, top_rel: str) -> None:
        todo = [(top, top_real, top_rel)]
        while todo:
            path, real, rel = todo.pop()
            try:
                with os.scandir(path) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                self.leave('unreadable', rel + '/')
                continue
            names = {e.name for e in entries}
            below = []
            for e in entries:
                sub, sub_rel = os.path.join(path, e.name), rel + '/' + e.name
                try:
                    is_dir, is_link = e.is_dir(), e.is_symlink()
                except OSError:
                    self.leave('unreadable', sub_rel)
                    continue
                mark = sub_rel + '/' if is_dir else sub_rel
                sub_real = os.path.realpath(sub) if is_link else os.path.join(real, e.name)
                if not is_utf8(e.name) or ODD_NAME.search(e.name):
                    self.leave('odd', mark)
                elif is_dir and is_link:
                    self.leave('linked', mark)
                elif why_protected(sub, sub_real, self.roots):
                    self.leave('protected', mark)
                elif is_dir and (e.name == '.git' or (e.name == 'huggingface' and os.path.basename(path) == '.cache')):
                    self.leave('internal', mark)
                elif HALF_WRITTEN.search(e.name):
                    self.leave('half', mark)
                elif e.name.startswith('.') and not self.hidden:
                    self.leave('hidden', mark)
                elif is_dir:
                    below.append((sub, sub_real, sub_rel))
                else:
                    self.file(sub, sub_real, sub_rel, names)
            todo += reversed(below)

    def file(self, path: str, real: str, rel: str, siblings: set) -> None:
        if self.known is not None and path in self.known:
            return None  # the uploader itself says how it went with this one
        name = os.path.basename(path)
        if HALF_WRITTEN.search(name) or name + '.aria2' in siblings:
            return self.leave('half', rel)
        if ODD_NAME.search(name) or not is_utf8(path):
            return self.leave('odd', rel)
        try:
            st = os.stat(path)
            if not stat.S_ISREG(st.st_mode):
                return self.leave('special', rel)
            if not os.access(path, os.R_OK):
                return self.leave('unreadable', rel)
            if secret_inside(path, st.st_size):
                return self.leave('secret', rel)
        except OSError:  # a link that leads nowhere, or gone meanwhile
            return self.leave('unreadable', rel)
        if self.known is not None:
            return self.leave('newer', rel)
        if len(self.rows) >= MAX_SCAN:
            raise TooMany
        self.rows.append({'src': path, 'rel': rel, 'size': st.st_size, 'mtime': st.st_mtime})


def scan_ticked(paths: list, hidden: bool, known=None) -> Scan:
    scan = Scan(hidden, known)
    for path in dict.fromkeys(os.path.normpath(x) for x in paths if os.path.isabs(x)):
        scan.pick(path)
    return scan


def cmd_scan(p: dict) -> dict:
    """The files a save of ``paths`` would send: a ticked folder keeps its own name, a ticked file gives its name.
    ``at`` is when the list was begun, by this machine's clock: whatever is made after that is not in it."""
    at = time.time()
    try:
        scan = scan_ticked(p.get('paths') or [], bool(p.get('hidden')))
    except TooMany:
        return {'error': 'More than %s files: pick a smaller folder.' % format(MAX_SCAN, ',')}
    return {'files': scan.rows, 'count': len(scan.rows), 'bytes': sum(r['size'] for r in scan.rows), 'at': at,
            'left_out': scan.left, 'blocked': scan.blocked}


# ------------------------------------------------------------------------------------------------ jobs

def job_dir(job_id: str) -> str:
    if not job_id or '/' in job_id or job_id.startswith('.'):
        raise ValueError('bad job id')
    return os.path.join(JOBS, job_id)


def job_status(job_id: str) -> dict:
    folder = job_dir(job_id)
    st = read_json(os.path.join(folder, 'status.json'), None)
    # job.json lists every file (29 MB for 100,000) and a transfer is polled every 2 s: read it only when the status
    # lacks something, as one written by a helper from before 1.15.4 does.
    if st is not None and all(k in st for k in ('title', 'dest', 'mode', 'created', 'token_sent')):
        job = {}
    else:
        job = read_json(os.path.join(folder, 'job.json'), {}) or {}
    if st is None:
        st = {'state': 'stopped' if not os.path.isdir(folder) else 'queued'}
    st.setdefault('id', job_id)
    st.setdefault('title', job.get('title', job_id))
    st.setdefault('dest', upload_address(job) if job.get('direction') == 'up' else job.get('dest'))
    st.setdefault('mode', job.get('mode'))
    st.setdefault('created', job.get('created'))
    if job.get('direction') == 'up':  # its card and its Retry must know that it is a save, also without a status.json
        items = job.get('items') or []
        for key, value in dict(upload_status(job), files_total=len(items),
                               bytes_total=sum(int(i.get('size') or 0) for i in items)).items():
            st.setdefault(key, value)
    if 'token_sent' in job:  # absent for jobs from before 1.8.3: the app treats that as "sent"
        st['token_sent'] = job['token_sent']
    if st.get('state') not in FINAL and not runner_alive(runner_pid(folder, st), folder):
        started = st.get('spawned') or 0
        if time.time() - started > 20:  # give a fresh process time to write its first status
            st['state'] = 'stopped'
            st['last_seen'] = changed_at(os.path.join(folder, 'status.json'))  # a running one writes it all the time
            if not st.get('error'):  # the runner writes '' from its first status on
                st['error'] = 'The transfer process ended unexpectedly (instance restarted?). Retry resumes it.'
    return st


def changed_at(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def list_jobs() -> list:
    try:
        names = sorted(os.listdir(JOBS), reverse=True)
    except OSError:
        return []
    # Not a forgotten job's folder that is still being deleted (".forgotten-..."): not a job, and not a valid id.
    return [job_status(n) for n in names if not n.startswith('.') and os.path.isdir(os.path.join(JOBS, n))]


# Variables that must not reach an upload's runner: another address for Hugging Face would get the files and the token.
NOT_FOR_UPLOADS = ('HF_ENDPOINT', 'HF_HUB_OFFLINE', 'HF_DEBUG', 'HF_HUB_DISABLE_PROGRESS_BARS')


def spawn(folder: str, token: str, source: str, upload: bool = False) -> int:
    with open(os.path.join(folder, 'runner.py'), 'w', encoding='utf-8') as f:
        f.write(source)
    env = dict(os.environ)
    if token:
        env['HF_TOKEN'] = token
    env.update({'HF_HUB_DISABLE_TELEMETRY': '1', 'HF_HUB_DISABLE_PROGRESS_BARS': '1',
                'HF_XET_HIGH_PERFORMANCE': '1', 'PYTHONUNBUFFERED': '1'})
    if upload:  # its progress comes out of the library's progress bars (Uploader.watch_progress)
        for name in NOT_FOR_UPLOADS:
            env.pop(name, None)
    log = open(os.path.join(folder, 'runner.log'), 'ab')
    proc = subprocess.Popen([sys.executable, os.path.join(folder, 'runner.py'), '--run', folder],
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                            cwd=folder, start_new_session=True, close_fds=True)
    # In a file of its own, which the runner never writes: status.json belongs to the runner from here on, but a
    # Cancel that comes before the runner's first status still has to find the process.
    write_json(os.path.join(folder, 'runner.pid'), proc.pid)
    return proc.pid


def runner_pid(folder: str, st: dict):
    return st.get('pid') or read_json(os.path.join(folder, 'runner.pid'), None)


def upload_address(job: dict) -> str:
    """Where an upload goes, readable: hf://datasets/user/name/folder. In its status only: an upload's job.json has no
    'dest', so that the runner of an older app version, which knows only downloads, stops instead of running it."""
    target = job.get('target') or {}
    prefix = {'dataset': 'datasets/', 'bucket': 'buckets/'}.get(target.get('kind'), '')
    folder = (job.get('folder') or '').strip('/')
    return 'hf://%s%s%s' % (prefix, target.get('repo'), '/' + folder if folder else '')


def upload_status(job: dict) -> dict:
    """What an upload's status says from the first one on, beside what a download's has."""
    return {'direction': 'up', 'mode': 'upload', 'dest': upload_address(job), 'target': job.get('target'),
            'folder': job.get('folder') or '', 'replace': bool(job.get('replace')),
            'left_out': job.get('left_out') or {}, 'token_kind': job.get('token_kind') or '',
            'public_ok': bool(job.get('public_ok')), 'verified': 0, 'verified_at': None, 'failed_count': 0,
            # listed_at: when the list of its files was made; newer: files that came after that ({'count', 'names'}),
            # known only once the last check has looked for them ({'error'} when it could not)
            'listed_at': job.get('listed_at'), 'newer': None}


def upload_problem(job: dict, token: str) -> str:
    """Why this upload cannot start ('' when it can)."""
    target, items = job.get('target') or {}, job.get('items') or []
    if not token:
        return 'Saving to Hugging Face needs a token: nothing was started.'
    if target.get('kind') not in ('model', 'dataset', 'bucket') or str(target.get('repo') or '').count('/') != 1:
        return 'This is not a model, dataset or bucket the instance can save to: nothing was started.'
    if not items:
        return 'There is no file to save: nothing was started.'
    try:
        names = {'/'.join(Runner.parts(i['dest'], 'destination')) for i in items}
    except ValueError as e:
        return '%s: nothing was started.' % e
    if any(i['dest'] not in names or not os.path.isabs(i['src']) for i in items):
        return 'The list of files is not usable: nothing was started.'
    if len(names) != len(items):
        return 'Two files would get the same name on Hugging Face: nothing was started.'
    return ''


def start_upload(p: dict) -> dict:
    job, token = p['job'], p.get('token') or ''
    problem = upload_problem(job, token)
    if problem:
        return {'error': problem}
    job.pop('dest', None)  # see upload_address
    # token_sent False: the Retry of an app from before 1.17 goes by it, and would send the normal token without a word
    # (also when this save uses the limited one). For a save, token_kind says what was sent.
    job.update({'mode': 'upload', 'created': time.time(), 'token_sent': False,
                'token_kind': p.get('token_kind') or ''})
    job['id'] = job.get('id') or time.strftime('%Y%m%d-%H%M%S') + '-%04x' % (os.getpid() & 0xffff)
    folder = job_dir(job['id'])
    os.makedirs(folder, exist_ok=True)
    with job_lock(folder):
        if os.path.exists(os.path.join(folder, 'status.json')):  # the same start sent twice: see cmd_start
            return job_status(job['id'])
        write_json(os.path.join(folder, 'job.json'), job)
        write_json(os.path.join(folder, 'status.json'), dict(
            upload_status(job), id=job['id'], state='queued', title=job.get('title'), created=job['created'],
            token_sent=False, spawned=time.time(), files_total=len(job['items']), files_done=0,
            bytes_total=sum(int(i.get('size') or 0) for i in job['items']), bytes_done=0))
        spawn(folder, token, base64.b64decode(p['source']).decode('utf-8'), upload=True)
    return job_status(job['id'])


def cmd_start(p: dict) -> dict:
    job = p['job']
    if job.get('direction') == 'up':
        return start_upload(p)
    job_id = job.get('id') or time.strftime('%Y%m%d-%H%M%S') + '-%04x' % (os.getpid() & 0xffff)
    folder = job_dir(job_id)
    os.makedirs(folder, exist_ok=True)
    job['id'] = job_id
    job['dest'] = expand(job['dest'])
    job['created'] = time.time()
    job['token_sent'] = bool(p.get('token'))
    total = sum(int(i.get('size') or 0) for i in job.get('items', []))
    with job_lock(folder):
        # The same start sent twice (the connection dropped after the first): it runs already. Its files stay as they
        # are, the runner writes them.
        if os.path.exists(os.path.join(folder, 'status.json')):
            return job_status(job_id)
        write_json(os.path.join(folder, 'job.json'), job)
        write_json(os.path.join(folder, 'status.json'),
                   {'id': job_id, 'state': 'queued', 'title': job.get('title'), 'dest': job['dest'],
                    'mode': job.get('mode'), 'created': job['created'], 'token_sent': job['token_sent'],
                    'spawned': time.time(),
                    'files_total': len(job.get('items', [])), 'files_done': 0, 'bytes_total': total, 'bytes_done': 0})
        # From here on only the runner writes status.json (its first write, with its pid, comes as it starts): a write
        # from this side after the spawn could put an older state back over the runner's newer one.
        # Until then job_status counts a fresh "queued" job without a pid as starting (20 s grace).
        spawn(folder, p.get('token') or '', base64.b64decode(p['source']).decode('utf-8'))
    return job_status(job_id)


@contextlib.contextmanager
def job_lock(folder: str):
    """Hold an exclusive lock on a job while its status is checked, changed and (for a retry) the runner spawned: two
    app tabs sending Retry at once would both see a final state and both start a runner. POSIX only (the instance is
    Linux); anywhere else, or when the lock file cannot be made, it does nothing. The fd is closed on leaving, which
    releases the lock, and is never inherited by the runner."""
    try:
        import fcntl  # noqa: PLC0415
        fd = os.open(os.path.join(folder, '.lock'), os.O_RDWR | os.O_CREAT, 0o600)
    except (ImportError, OSError):
        yield
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            pass
        yield
    finally:
        os.close(fd)


def cmd_retry(p: dict) -> dict:
    folder = job_dir(p['id'])
    with job_lock(folder):
        if not os.path.isdir(folder):  # Forgotten (by another tab) while this waited for the lock
            return {'error': 'This transfer was forgotten: send the files again.'}
        st = job_status(p['id'])
        if st.get('state') not in FINAL:
            return st
        job = read_json(os.path.join(folder, 'job.json'), {}) or {}
        upload = 'up' in (job.get('direction'), st.get('direction'))
        if upload:
            # The app looks up the target's privacy and asks about the token first (vast.retry_upload), and says so
            # with token_kind: a retry without it did not go through that.
            problem = upload_problem(job, p.get('token') or '')
            if not problem and not p.get('token_kind'):
                problem = 'Use the Retry of this save: nothing was started.'
            if problem:
                return {'error': problem}
            job.update({'direction': 'up', 'token_kind': p['token_kind'], 'public_ok': bool(p.get('public_ok'))})
            st.update(upload_status(job))
        st.update({'state': 'queued', 'error': '', 'failed': [], 'spawned': time.time(), 'finished': None,
                   'pid': None})
        job['token_sent'] = bool(p.get('token')) and not upload  # see start_upload
        write_json(os.path.join(folder, 'job.json'), job)
        st['token_sent'] = job['token_sent']
        write_json(os.path.join(folder, 'status.json'), st)
        # the runner writes from now on
        source = base64.b64decode(p['source']).decode('utf-8')
        if upload:
            spawn(folder, p['token'], source, upload=True)
        else:
            spawn(folder, p.get('token') or '', source)
    return job_status(p['id'])


def cmd_cancel(p: dict) -> dict:
    folder = job_dir(p['id'])
    with job_lock(folder):
        return _cancel(p, folder)


def _cancel(p: dict, folder: str) -> dict:
    st = job_status(p['id'])
    if st.get('state') in FINAL:
        return st
    pid = runner_pid(folder, st)
    if pid and runner_alive(pid, folder):  # never signal a pid that is not our runner (it may have been reused)
        try:
            os.killpg(int(pid), signal.SIGTERM)
        except OSError:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except OSError:
                pass
        for _ in range(30):
            if not pid_alive(pid):
                break
            time.sleep(0.2)
        # The whole group, whether or not the runner itself went quietly: a child it started (pip installing
        # huggingface_hub, say) must not outlive a cancelled transfer.
        try:
            os.killpg(int(pid), signal.SIGKILL)
        except OSError:
            pass
    st = read_json(os.path.join(folder, 'status.json'), {}) or st
    if st.get('state') not in FINAL:
        st.update({'state': 'cancelled', 'finished': time.time()})
        write_json(os.path.join(folder, 'status.json'), st)
    return job_status(p['id'])


def cmd_forget(p: dict) -> dict:
    folder = job_dir(p['id'])
    with job_lock(folder):  # a Retry that holds the lock has spawned a runner: the state below says so
        st = job_status(p['id'])
        if st.get('state') not in FINAL:
            return {'error': 'The transfer is still running: cancel it first.'}
        job = read_json(os.path.join(folder, 'job.json'), {}) or {}
        staging = job.get('staging')
        if staging and os.path.basename(staging).startswith('.rulz-hf-partial-'):
            shutil.rmtree(staging, ignore_errors=True)
        # Moved out of the way in one step before the slow delete: the lock file is inside the folder, and a Retry
        # that came while it was half deleted would make a new lock file and run beside this. Now a waiting Retry
        # finds the folder gone, and a later one cannot open a lock file there at all.
        gone = os.path.join(os.path.dirname(folder), f'.forgotten-{p["id"]}-{os.getpid()}')
        try:
            os.rename(folder, gone)
        except OSError:
            gone = folder
    shutil.rmtree(gone, ignore_errors=True)
    return {'forgotten': p['id']}


def cmd_watch(p: dict) -> None:
    """Print the job's status as a JSON line every ``interval`` seconds until it ends or ``timeout`` passes."""
    end = time.time() + float(p.get('timeout') or 600)
    interval = max(0.5, float(p.get('interval') or 2))
    while True:
        st = job_status(p['id'])
        out(st)
        if st.get('state') in FINAL or time.time() > end:
            return
        time.sleep(interval)


def _marker_text(path):
    """The requirement recorded in the install marker, or '' when there is no marker yet."""
    try:
        with open(path, encoding='utf-8') as handle:
            return handle.read().strip()
    except OSError:
        return ''


def _pip(cmd):
    """Run pip. TimeoutExpired becomes the same RuntimeError as a failed install, so the lock is released."""
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=PIP_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout if isinstance(exc.stdout, bytes) else b''
        tail = output.decode(errors='replace').strip().splitlines()[-6:]
        detail = 'timed out after %d minutes' % (PIP_TIMEOUT // 60)
        if tail:
            detail += '\n' + '\n'.join(tail)
        raise RuntimeError('Could not install huggingface_hub on the instance:\n' + detail)


# ------------------------------------------------------------------------------------------------ the runner

# huggingface_hub 2.x downloads to "<etag>.<8 random hex>.incomplete" and never goes on with one of those later: after a
# Cancel or a killed runner it is only lost space. A plain "<etag>.incomplete" (an older one's) is resumed: not matched.
DEAD_PART = re.compile(r'\.[0-9a-f]{8}\.incomplete$')


class Runner:
    def __init__(self, folder: str) -> None:
        if os.environ.get('HF_TOKEN'):
            SECRETS.append(os.environ['HF_TOKEN'])
        self.folder = folder
        self.job = read_json(os.path.join(folder, 'job.json'), {})
        self.status_path = os.path.join(folder, 'status.json')
        old = read_json(self.status_path, {}) or {}
        if old.get('state') == 'cancelled':
            raise SystemExit(0)  # cancelled before this process got going: leave it cancelled, start nothing
        self.items = self.job.get('items', [])
        self.mode = self.job.get('mode') or 'keep'
        self.place()
        self.lock = threading.Lock()
        self.done_bytes = 0
        self.files_done = 0
        self.skipped = 0
        self.skipped_by_size = 0
        # Over the whole transfer, like files_done and bytes_done (which come out whole because a retry finds the files
        # done before as already there): a file replaced by an earlier run is already there now, so its replacing is
        # only in the earlier run's status (kept by cmd_retry). A status from an older helper without it: 0.
        # JSON allows Infinity and NaN: int() of those raises (OverflowError, ValueError), which would stop the Retry.
        try:
            replaced = float(old.get('replaced') or 0)
            self.replaced = int(replaced) if math.isfinite(replaced) and replaced > 0 else 0
        except (TypeError, ValueError, OverflowError):
            self.replaced = 0
        self.stale: set = set()  # leftovers of an earlier run in the shared cache: not this run's progress
        # file_of() of the files that go to several places -> where this run has it, once it has ('' until then)
        self.placed: dict = {}
        self.disk_full = False
        self.finished = False
        self.failed: list = []
        self.stop = threading.Event()
        self.st = {'id': self.job['id'], 'title': self.job.get('title'), 'dest': self.dest, 'mode': self.mode,
                   'created': self.job.get('created'), 'pid': os.getpid(), 'spawned': old.get('spawned'),
                   'started': time.time(), 'state': 'starting', 'files_total': len(self.items), 'files_done': 0,
                   'bytes_total': sum(int(i.get('size') or 0) for i in self.items), 'bytes_done': 0,
                   'message': '', 'error': '', 'failed': [], 'speed': 0,
                   'replaced': self.replaced}  # in the first status too: a runner killed before its next write keeps it
        if 'token_sent' in self.job:  # so that job_status need not read job.json for it
            self.st['token_sent'] = self.job['token_sent']
        self.st.update(self.more_status())
        write_json(self.status_path, self.st)  # "starting", with this process's pid: the status is ours now

    def place(self) -> None:
        """Where the files go, and the folder for unfinished ones, which Forget finds in job.json."""
        self.dest = self.job['dest']
        self.staging = os.path.join(self.dest, '.rulz-hf-partial-' + self.job['id'])
        self.job['staging'] = self.staging
        write_json(os.path.join(self.folder, 'job.json'), self.job)

    def more_status(self) -> dict:
        """What a subclass adds to the status, from the first one on."""
        return {}

    # ---- status
    def cache_dir(self) -> str:
        return self.dest if os.path.basename(self.dest.rstrip('/')) == 'hub' else os.path.join(self.dest, 'hub')

    def partial_dirs(self) -> list:
        if self.mode != 'cache':
            return [self.staging]
        repos = {(i['kind'], i['repo']) for i in self.items}
        return [os.path.join(self.cache_dir(), '%ss--%s' % (k, r.replace('/', '--')), 'blobs') for k, r in repos]

    def partial_bytes(self) -> int:
        total = 0
        for root, _dirs, files in (w for d in self.partial_dirs() if os.path.isdir(d) for w in os.walk(d)):
            for name in files:
                if os.path.join(root, name) in self.stale:
                    continue
                if name.endswith('.incomplete') or (self.mode != 'cache' and '.cache' not in root):
                    try:
                        total += os.path.getsize(os.path.join(root, name))
                    except OSError:
                        pass
        return total

    def set_leftovers_aside(self) -> None:
        """Before the downloads start: temporary files an earlier run left. In this transfer's own staging folder they
        are deleted (no other process uses it); in the shared cache one may belong to another program, so they are only
        not counted."""
        for root, _dirs, files in (w for d in self.partial_dirs() if os.path.isdir(d) for w in os.walk(d)):
            for name in files:
                path = os.path.join(root, name)
                if self.mode == 'cache' and name.endswith('.incomplete'):
                    self.stale.add(path)
                elif self.mode != 'cache' and DEAD_PART.search(name):
                    try:
                        os.remove(path)
                    except OSError:
                        self.stale.add(path)

    @staticmethod
    def drop_open_parts() -> None:
        """On Cancel: delete the temporary files this process is writing (it has them open, so they are its own)."""
        for fd in os.listdir('/proc/self/fd'):
            try:
                path = os.readlink('/proc/self/fd/' + fd)
                if DEAD_PART.search(path):
                    os.remove(path)
            except OSError:
                pass

    def write(self, **kw) -> None:
        self._write(False, kw)

    def _write(self, skip_if_finished: bool, kw: dict) -> None:
        with self.lock:
            if skip_if_finished and self.finished:  # the final status is out: no progress number may follow it
                return
            self.st.update(kw)
            self.st['bytes_done'] = self.done_bytes
            self.st['files_done'] = self.files_done
            self.st['skipped'] = self.skipped
            self.st['skipped_by_size'] = self.skipped_by_size
            self.st['replaced'] = self.replaced
            self.st['failed'] = [dict(f, error=scrub(f.get('error', ''))) for f in self.failed[:50]]
            for k in ('error', 'message'):
                self.st[k] = scrub(self.st.get(k) or '')
            write_json(self.status_path, self.st)

    def reporter(self) -> None:
        last = (time.time(), 0)
        while not self.stop.wait(2):
            try:
                partial = self.partial_bytes()
                now_bytes = self.done_bytes + partial
                t = time.time()
                speed = max(0.0, (now_bytes - last[1]) / max(0.1, t - last[0]))
                last = (t, now_bytes)
                self._write(True, {'partial': partial, 'speed': speed})
            except Exception:  # noqa: BLE001  (a status hiccup must never stop the downloads)
                pass

    # ---- huggingface_hub
    def hub(self):
        pylib = os.path.join(STATE, 'pylib-py%d%d' % sys.version_info[:2])
        marker = os.path.join(pylib, '.rulz-ok')
        # Two transfers started close together must not run pip into the same folder at once: the second waits
        # here, then reads the marker the first one left (the requirement it installed).
        if _marker_text(marker) != HUB_REQUIREMENT:
            os.makedirs(STATE, exist_ok=True)
            with open(pylib + '.lock', 'w') as lock:
                try:
                    import fcntl  # noqa: PLC0415  (POSIX only; the instance is Linux)
                    fcntl.flock(lock, fcntl.LOCK_EX)
                except (ImportError, OSError):
                    pass
                if _marker_text(marker) != HUB_REQUIREMENT:
                    self.install_hub(pylib, marker)
        sys.path.insert(0, pylib)
        import huggingface_hub  # noqa: PLC0415
        return huggingface_hub

    def install_hub(self, pylib: str, marker: str) -> None:
        if sys.version_info < (3, 10):  # pip's own words are a long list of versions
            raise RuntimeError('This machine has Python %d.%d. Transfers need Python 3.10 or newer, because '
                               'huggingface_hub does.' % sys.version_info[:2])
        self.write(state='installing', message='Installing huggingface_hub on the instance (once)...')
        cmd = [sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check',
               '--no-warn-script-location', '--upgrade', '--target', pylib, HUB_REQUIREMENT]
        done = _pip(cmd)
        if done.returncode != 0:
            ensure = _pip([sys.executable, '-m', 'ensurepip', '--upgrade'])
            if ensure.returncode == 0:
                done = _pip(cmd)
        if done.returncode != 0:
            tail = done.stdout.decode(errors='replace').strip().splitlines()[-6:]
            raise RuntimeError('Could not install huggingface_hub on the instance:\n' + '\n'.join(tail))
        with open(marker, 'w', encoding='utf-8') as handle:
            handle.write(HUB_REQUIREMENT)

    # ---- one file
    @staticmethod
    def parts(path: str, what: str) -> list:
        rel = (path or '').strip('/')
        if not rel or any(part in ('', '.', '..') for part in rel.split('/')):
            raise ValueError('bad %s path %r' % (what, path))
        return rel.split('/')

    def target(self, item: dict) -> str:
        return os.path.join(self.dest, *self.parts(item['dest'], 'destination'))

    def staging_for(self, item: dict) -> str:
        """Each repo (and revision) gets a staging folder of its own: two repos that both have a config.json are
        downloaded side by side by different workers and must never share, or swap, one temporary file."""
        name = '%s--%s' % (item['kind'], item['repo'].replace('/', '--'))
        if item.get('rev'):
            # Readable, plus a hash of the exact revision: "a/b" and "a_b" must not share a folder.
            readable = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in item['rev'])[:40]
            name += '@%s-%s' % (readable, hashlib.sha1(item['rev'].encode('utf-8')).hexdigest()[:8])
        return os.path.join(self.staging, name)

    @staticmethod
    def file_of(item: dict) -> tuple:
        """Which file on the Hub this is. A repo and one of its folders in one transfer have it for two places."""
        return item['kind'], item['repo'], item.get('rev') or None, item['path']

    def copy_of(self, item: dict) -> str:
        """The file for one more place: a copy, in the staging folder, of what this run has put in the first one. ''
        when there is none (any more): then it is downloaded."""
        first = self.placed.get(self.file_of(item))
        if not first:
            return ''
        # Named like huggingface_hub's own unfinished files: it counts as progress, and Cancel and Retry clear it. One
        # name per place: when it cannot be put there, the next try does not leave another copy behind.
        name = hashlib.sha1(item['dest'].encode('utf-8', 'surrogatepass')).hexdigest()[:8]
        part = os.path.join(self.staging, 'copy.%s.incomplete' % name)
        try:
            os.makedirs(self.staging, exist_ok=True)
            shutil.copyfile(first, part)
            if item.get('size') is None or os.path.getsize(part) == int(item['size']):
                return part
        except OSError as e:
            if is_disk_full(e):
                with contextlib.suppress(OSError):
                    os.remove(part)
                raise
        with contextlib.suppress(OSError):
            os.remove(part)
        return ''

    def fetch(self, hf, api, item: dict) -> None:
        kind, repo, path = item['kind'], item['repo'], item['path']
        size = item.get('size')
        if self.mode == 'cache':
            if kind == 'bucket':
                raise ValueError('buckets have no Hugging Face cache layout: pick a folder instead')
            hf.hf_hub_download(repo, path, repo_type=kind, revision=item.get('rev') or None,
                               cache_dir=self.cache_dir())
            return
        final = self.target(item)
        # Any file already there that the new one overwrites (other size, or same size with other content) counts as
        # replaced, once the new file is in place: the card tells the user an existing file was overwritten.
        replacing = os.path.isfile(final)
        # "Already there" = the same size and, when the app knows it, the same checksum (an empty file in the repo must
        # not keep an old big file, and a same-size file with other content must be replaced). A failed download goes
        # to the staging folder first, so the old file stays until the new one is complete.
        if size is not None and replacing and os.path.getsize(final) == int(size):
            sha256, blob_id = item.get('sha256'), item.get('blob_id')
            if sha256:
                same = file_digest(final, 'sha256') == str(sha256).lower()
            elif blob_id:
                same = file_digest(final, 'blob', int(size)) == str(blob_id).lower()
            else:
                same = None  # nothing to compare with: the size is all we have
            if same is not False:
                if same and self.file_of(item) in self.placed:
                    self.placed[self.file_of(item)] = final
                with self.lock:
                    self.skipped += 1
                    if same is None:
                        self.skipped_by_size += 1
                return
        staging = self.staging_for(item)
        staged = os.path.join(staging, *self.parts(path, 'repo file'))
        if copy := self.copy_of(item):
            staged = copy
        elif kind == 'bucket':
            os.makedirs(os.path.dirname(staged), exist_ok=True)
            api.download_bucket_files(repo, files=[(path, staged)], raise_on_missing_files=True)
        else:
            staged = hf.hf_hub_download(repo, path, repo_type=kind, revision=item.get('rev') or None,
                                        local_dir=staging)
        os.makedirs(os.path.dirname(final), exist_ok=True)
        try:
            os.replace(staged, final)
        except OSError:
            # Another volume: copy to a temporary name in the final folder, then replace in one step, so a copy that
            # fails half way (disk full) never leaves the old file truncated.
            # mkstemp picks a name nobody has: a fixed name would truncate any file that already has it.
            # A short fixed prefix: '.' + the file name + a suffix can pass NAME_MAX (255) for a long valid name.
            fd, part = tempfile.mkstemp(dir=os.path.dirname(final), prefix='.rulz-part-')
            os.close(fd)
            try:
                shutil.copyfile(staged, part)
                try:
                    shutil.copymode(staged, part)  # mkstemp files are private (0600); the file keeps the usual mode
                except OSError:
                    pass
                os.replace(part, final)
            except BaseException:
                try:
                    os.remove(part)
                except OSError:
                    pass
                raise
            try:
                os.remove(staged)
            except OSError:
                pass
        if self.file_of(item) in self.placed:
            self.placed[self.file_of(item)] = final
        if replacing:
            with self.lock:
                self.replaced += 1

    def one(self, hf, api, item: dict) -> None:
        label = item['repo'] + '/' + item['path']
        for attempt in range(4):
            if self.stop.is_set():
                return
            try:
                self.fetch(hf, api, item)
                break
            except Exception as e:  # noqa: BLE001
                if is_disk_full(e):  # nothing else can be written either: stop the whole job, no more tries
                    with self.lock:
                        self.disk_full = True
                        self.failed.append({'file': label, 'error': '%s: %s' % (type(e).__name__, str(e)[:400])})
                    self.stop.set()
                    traceback.print_exc()
                    return
                # 401/403 (bad or missing token, no access) will not start working on a retry.
                status = getattr(getattr(e, 'response', None), 'status_code', None)
                fatal = status in (401, 403) or type(e).__name__ in (
                    'RepositoryNotFoundError', 'GatedRepoError', 'EntryNotFoundError',
                    'RevisionNotFoundError', 'RemoteEntryNotFoundError', 'ValueError')
                if fatal or attempt == 3:
                    with self.lock:
                        self.failed.append({'file': label, 'error': '%s: %s' % (type(e).__name__, str(e)[:400])})
                    traceback.print_exc()
                    return
                self.stop.wait(3 * (attempt + 1))  # wakes at once when the job is stopped
        with self.lock:
            self.files_done += 1
            self.done_bytes += int(item.get('size') or 0)

    def run(self) -> None:
        def terminated(*_):
            self.stop.set()
            try:
                self.write(state='cancelled', message='Cancelled', finished=time.time())
                self.drop_open_parts()
            except Exception:  # noqa: BLE001  (no /proc, no space for the status: it ends all the same)
                traceback.print_exc()
            os._exit(0)
        signal.signal(signal.SIGTERM, terminated)
        try:
            hf = self.hub()
            api = self.make_api(hf)
            self.prepare()
            self.write(state='running', message=self.doing)
            self.reporter_thread = threading.Thread(target=self.reporter, daemon=True)
            self.reporter_thread.start()
            self.transfer(hf, api)
            self.stop.set()
            self.join_reporter()  # its last write must come before the final status, not after it
            self.cleanup()
            self.finish()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.stop.set()
            self.join_reporter()
            self.final_write(state='error', error='%s: %s' % (type(e).__name__, e), finished=time.time())

    # ---- the parts of run() that differ between a download and an upload
    doing = 'Downloading'

    def make_api(self, hf):
        return hf.HfApi()

    def prepare(self) -> None:
        os.makedirs(self.dest, exist_ok=True)
        self.set_leftovers_aside()

    def transfer(self, hf, api) -> None:
        # Big files first: they set the pace, and small ones fill the gaps.
        items = sorted(self.items, key=lambda i: -int(i.get('size') or 0))
        workers = max(1, min(int(self.job.get('workers') or 4), 8))
        lock = threading.Lock()
        # All places of a file are one worker's: it is downloaded for the first, and copied from there to the others.
        places: dict = {}
        for item in items:
            places.setdefault(self.file_of(item), []).append(item)
        self.placed = {which: '' for which, some in places.items() if len(some) > 1}
        queue = list(places.values())

        def worker() -> None:
            while not self.stop.is_set():
                with lock:
                    if not queue:
                        return
                    some = queue.pop(0)
                for item in some:
                    self.one(hf, api, item)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def cleanup(self) -> None:
        if self.mode != 'cache' and (not self.failed or self.disk_full):
            # On a full disk the partial downloads are what filled it: free them so the final status can be written.
            shutil.rmtree(self.staging, ignore_errors=True)

    def finish(self) -> None:
        if self.disk_full:
            self.final_write(state='error', finished=time.time(), partial=0,
                             error="The instance's disk is full: %d of %d files done. Free space, then Retry."
                                   % (self.files_done, len(self.items)))
        elif self.failed:
            self.final_write(state='error', finished=time.time(), partial=0,
                             error='%d of %d file%s failed. Retry resumes %s.'
                                   % (len(self.failed), len(self.items), '' if len(self.items) == 1 else 's',
                                      'it' if len(self.failed) == 1 else 'them'))
        else:
            self.final_write(state='done', finished=time.time(), partial=0, message='Done')

    def join_reporter(self) -> None:
        t = getattr(self, 'reporter_thread', None)
        if t is not None and t is not threading.current_thread():
            t.join(REPORTER_JOIN_TIMEOUT)

    def final_write(self, **kw) -> None:
        with self.lock:
            self.finished = True  # the reporter checks this under the same lock before it writes
        try:
            self.write(**kw)
        except OSError:  # e.g. still no space: leave a trace in runner.log rather than crash silently
            traceback.print_exc()


# ------------------------------------------------------------------------------------------------ the uploader

BUCKET_BATCH = (200, 2 << 30)  # files, bytes sent in one go (a bigger file goes alone)
REPO_BATCH = (1000, 20 << 30)  # each batch is a commit: big ones, so that a big save does not make hundreds
INLINE_BATCH = 100 << 20  # small text files go inside the commit request itself, which has a size limit on the Hub
INLINE_FILE = 10 << 20
SETTLE_SECONDS = 10  # a file changed less than this ago may still be being written
ASK_AGAIN = (0, 2, 5, 10)  # seconds before each look at the Hub after sending: its listing can lag behind
READ_BACK_ROOM = 512 << 20  # stays free on the disk when a copy is read back
FINAL_ROUNDS = 3
SAME_REASON = 3  # so many files in a row that the Hub refuses with the same words: the others would fail the same way


def fingerprint(info) -> str:
    """What the Hub says about the content of one path (a RepoFile, BucketFile or folder of huggingface_hub):
    'sha256:..', 'blob:..' (a git blob id), 'xet:..' or 'folder'. The app (vast.py) uses it too."""
    if type(info).__name__ in ('RepoFolder', 'BucketFolder') or getattr(info, 'type', '') in ('directory', 'folder'):
        return 'folder'
    lfs = getattr(info, 'lfs', None)
    sha = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
    if sha:
        return 'sha256:' + str(sha).lower()
    if getattr(info, 'xet_hash', None):
        return 'xet:' + str(info.xet_hash).lower()
    blob = getattr(info, 'blob_id', None)
    return 'blob:' + str(blob).lower() if blob and lfs is None else ''


class Refused(Exception):
    """One file cannot be saved: the text says why."""


class StopSaving(Exception):
    """Nothing more can be saved in this run: the text says why."""


class Local:
    """A file of the instance as it was when it was looked at: any write, replacement or changed link shows in ``sig``.
    ctime is in it because mtime can be set back (cp -p, tar, rsync)."""

    def __init__(self, src: str, roots: dict) -> None:
        self.real = os.path.realpath(src)
        why = why_protected(src, self.real, roots)
        if why:
            raise Refused('It is never uploaded: %s.' % why)
        try:
            st = os.stat(self.real)
        except OSError as e:
            raise Refused('It cannot be read on the instance any more (%s).' % (e.strerror or e))
        if not stat.S_ISREG(st.st_mode):
            raise Refused('It is not a regular file any more.')
        self.size = st.st_size
        self.mtime_ms = int(st.st_mtime * 1000)  # as huggingface_hub sends it with a bucket file
        self.sig = (self.real, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev)
        self.age = time.time() - max(st.st_mtime, st.st_ctime)


class Uploader(Runner):
    """Saves files of the instance to a model, dataset or bucket. The rule for all of it: a file counts as saved only
    after the Hub was asked what it holds under that name and this was compared with the file on the disk, and the
    whole job is done only when every file passed that, and passed it again at the end. The user may delete the
    instance on the strength of "done", so whatever could not be checked ends as an error."""

    doing = 'Uploading'

    def __init__(self, folder: str) -> None:
        self.ledger_path = os.path.join(folder, 'files.json')
        super().__init__(folder)
        # Out of the environment: a child (pip) must not get it.
        self.token = os.environ.pop('HF_TOKEN', '')
        os.environ.pop('HUGGING_FACE_HUB_TOKEN', None)
        target = self.job.get('target') or {}
        self.kind, self.repo = target.get('kind'), target.get('repo')
        self.bucket = self.kind == 'bucket'
        self.replace = bool(self.job.get('replace'))
        self.by_dest = {i['dest']: i for i in self.items}
        self.sizes = {d: int(i.get('size') or 0) for d, i in self.by_dest.items()}
        self.roots = protected_roots()
        self.saved: dict = {}  # dest -> {'local': Local, 'hub': fingerprint, 'sha256': of a copy read back}
        self.trouble: set = set()  # the dests in ``failed``
        self.before: dict = {}  # dest -> what the Hub had there when this run first looked ('' = nothing)
        self.sending: dict = {}  # dest -> size, the batch on its way
        self.sent_now = 0  # bytes of it that are through, from the library
        self.stopped = ''  # why nothing more can be saved
        self.checked_at = None  # when every file was last found unchanged, once the final check has passed
        self.exposed = ''  # what to say about a target that is not private though the user did not agree to that
        self.reason, self.reason_count = '', 0  # why the Hub refused the last files, and how many in a row
        # What this job uploaded itself, over all its runs: dest -> {'sent': fingerprint, 'tried': [fingerprints of what
        # was about to be committed], 'sending': [size, mtime_ms]}, and 'refused': the Hub did not take the file.
        # A Retry may replace its own without asking, and nothing else the Hub has got since Start.
        ledger = read_json(self.ledger_path, {})
        self.ledger = ledger if isinstance(ledger, dict) else {}

    def place(self) -> None:
        self.dest = upload_address(self.job)
        self.staging = ''
        self.drop_read_back()

    def more_status(self) -> dict:
        return upload_status(self.job)

    def make_api(self, hf):
        return hf.HfApi(token=self.token)

    def prepare(self) -> None:
        pass  # nothing to make on the instance

    def cleanup(self) -> None:
        self.drop_read_back()

    def drop_open_parts(self) -> None:
        """On Cancel. The folder stays in job.json: the library may still be writing into it until this process ends."""
        folder = self.job.get('staging') or ''
        if os.path.basename(folder).startswith('.rulz-hf-partial-'):
            shutil.rmtree(folder, ignore_errors=True)

    # ---- progress
    def partial_bytes(self) -> int:
        with self.lock:
            return min(self.sent_now, sum(self.sending.values()))

    def watch_progress(self) -> None:
        """Take the bytes sent out of huggingface_hub's own progress bars. They are not part of its public interface:
        when they are not there any more, the bar moves once per batch."""
        owner = self

        class Meter:
            def __init__(self, *_a, **_k) -> None:
                owner.sent_now = 0

            def update_progress(self, group, *_a) -> None:
                owner.sent_now = int(getattr(group, 'total_bytes_completed', 0) or 0)

            def reset_for_next_commit(self) -> None:
                owner.sent_now = 0

            def __getattr__(self, _name):  # close(), and whatever a later version calls
                return lambda *_a, **_k: None

        try:
            from huggingface_hub.utils import _xet_progress_reporting as bars  # noqa: PLC0415
            bars.XetUploadProgressReporter  # noqa: B018  (raises when it is gone)
            bars.XetUploadProgressReporter = Meter
        except Exception:  # noqa: BLE001
            try:
                from huggingface_hub.utils import disable_progress_bars  # noqa: PLC0415
                disable_progress_bars()
            except Exception:  # noqa: BLE001
                pass

    def resize(self, dest: str, size: int) -> None:
        """The file has another size now than when it was listed (call it with the lock held)."""
        self.st['bytes_total'] += size - self.sizes[dest]
        self.sizes[dest] = size

    def uncount(self, dest: str) -> None:
        self.sending.pop(dest, None)
        if self.saved.pop(dest, None) is not None:
            self.files_done -= 1
            self.done_bytes -= self.sizes[dest]

    # ---- what happened to a file
    def fail(self, dest: str, why: str) -> None:
        with self.lock:
            self.uncount(dest)
            if dest not in self.trouble:
                self.failed.append({'file': dest, 'error': why[:600]})
                self.st['failed_count'] = len(self.failed)  # 'failed' itself is cut off at 50
            self.trouble.add(dest)

    def keep(self, dest: str, local: Local, hub_has: str, sha256: str = '') -> None:
        """The file is on the Hub: ``hub_has`` was just compared with what ``local`` saw."""
        with self.lock:
            self.uncount(dest)
            self.resize(dest, local.size)
            self.saved[dest] = {'local': local, 'hub': hub_has, 'sha256': sha256}
            self.files_done += 1
            self.done_bytes += local.size

    def note_sent(self, dest: str, **what) -> None:
        entry = self.ledger.get(dest)
        self.ledger[dest] = dict(entry if isinstance(entry, dict) else {}, **what)

    def is_ours(self, dest: str, hub_has: str, info) -> bool:
        """Whether this job itself put there what the Hub has under this name."""
        entry = self.ledger.get(dest)
        if not isinstance(entry, dict):
            return False
        # 'tried': it was committed, but the answer was lost or the process killed before it could look.
        if hub_has and (entry.get('sent') == hub_has or hub_has in (entry.get('tried') or [])):
            return True
        # The same for a bucket, which keeps the time the uploaded file was changed.
        mtime = getattr(info, 'mtime', None)
        if not self.bucket or mtime is None or not entry.get('sending'):
            return False
        try:
            return entry['sending'] == [int(info.size), int(round(mtime.timestamp() * 1000))]
        except (AttributeError, TypeError, ValueError):
            return False

    # ---- the instance's files
    def settle(self, dests: list) -> dict:
        """{dest: Local} of the files that can be read now; the others fail. A file changed a moment ago gets time to
        be finished: one that changes meanwhile is still being written."""
        found, fresh = {}, []
        for dest in dests:
            src = self.by_dest[dest]['src']
            try:
                local = Local(src, self.roots)
                if os.path.exists(local.real + '.aria2'):
                    raise Refused('It is still being downloaded: Retry when it is finished.')
                if secret_inside(local.real, local.size):
                    raise Refused('It is never uploaded: a Hugging Face token or a private key is written in it.')
                found[dest] = local
                if local.age < SETTLE_SECONDS:
                    fresh.append(dest)
            except (Refused, OSError) as e:
                self.fail(dest, str(e))
        if fresh:
            self.stop.wait(SETTLE_SECONDS)
        for dest in fresh:
            if not self.unchanged(dest, found[dest]):
                del found[dest]
                self.fail(dest, 'It is still being written: Retry when it is finished.')
        return found

    def unchanged(self, dest: str, local: Local) -> bool:
        try:
            return Local(self.by_dest[dest]['src'], self.roots).sig == local.sig
        except Refused:
            return False

    # ---- the Hub
    def look(self, api, last: bool = False):
        """The commit the repo's main branch is at (None for a bucket). A target that has become public since the user
        was asked gets nothing more: this runs again right before everything that is sent. ``last``: at the end there
        is nothing to stop, ``exposed`` then makes the job end as an error."""
        if self.bucket:
            info, commit = api.bucket_info(self.repo), None
        else:
            info = api.repo_info(self.repo, repo_type=self.kind, revision='main')
            commit = getattr(info, 'sha', None)
            if not commit:
                raise StopSaving('The Hub does not say which version of %s is the current one.' % self.repo)
        private = getattr(info, 'private', None)
        if private is True or self.job.get('public_ok'):
            self.exposed = ''
        elif private is False:
            self.exposed = ('%s is public now, and you did not agree to that. Anyone can see the files saved there. %s'
                            % (self.repo, 'Make it private, or Retry, which asks you.' if last else
                               'Nothing more was sent. Retry asks you first.'))
        else:
            self.exposed = ('Hugging Face does not say whether %s is private. %s'
                            % (self.repo, 'Look at it there; Retry checks again.' if last else
                               'Nothing more was sent. Retry asks you first.'))
        if self.exposed and not last:
            raise StopSaving(self.exposed)
        return commit

    def ask(self, api, paths: list, commit) -> dict:
        """{path: what the Hub has there} for the paths that exist."""
        found = {}
        for i in range(0, len(paths), 500):
            some = paths[i:i + 500]
            infos = (api.get_bucket_paths_info(self.repo, some) if self.bucket else
                     api.get_paths_info(self.repo, some, repo_type=self.kind, revision=commit))
            for info in infos:
                found[info.path.rstrip('/')] = info
        return found

    def same(self, api, looked: dict, read_back: set) -> dict:
        """Compare files with the Hub: ``looked`` is {dest: (Local, info)}, the answer {dest: (verdict, sha256)}, the
        verdict 'same', 'different' or 'unproven'. Copies in ``read_back`` may be downloaded to find out."""
        out_, digests, xet = {}, [], []
        for dest, (local, info) in looked.items():
            kind, _, value = fingerprint(info).partition(':')
            size = getattr(info, 'size', None)
            if size is None or not value:
                out_[dest] = ('unproven', '')
            elif int(size) != local.size:
                out_[dest] = ('different', '')
            elif local.size == 0:
                out_[dest] = ('same', '')
            elif kind == 'xet':
                xet.append((dest, local, info, value))
            else:
                digests.append((dest, local, 'blob256' if kind == 'blob' and len(value) == 64 else kind, value))

        def digest(row) -> tuple:
            dest, local, kind, value = row
            try:
                return dest, 'same' if file_digest(local.real, kind, local.size) == value else 'different'
            except OSError:
                return dest, 'unproven'
        if digests:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for dest, verdict in pool.map(digest, digests):
                    out_[dest] = (verdict, '')
        if xet:
            hashes = self.xet_hashes([local.real for _d, local, _i, _v in xet])
            for dest, local, info, value in xet:
                # Other hash, same size: not proof of other content. The hash depends on how the uploading program cut
                # the file into chunks, and ours can differ for a file another program wrote.
                if hashes.get(local.real) == value:
                    out_[dest] = ('same', '')
                else:
                    out_[dest] = self.read_back(api, local, info) if dest in read_back else ('unproven', '')
        for dest, (local, _info) in looked.items():
            if out_[dest][0] == 'same' and not self.unchanged(dest, local):  # it changed while it was read
                out_[dest] = ('moving', '')
        return out_

    @staticmethod
    def xet_hashes(paths: list) -> dict:
        try:
            from hf_xet import hash_files  # noqa: PLC0415
        except ImportError:
            return {}

        def ask(some: list) -> dict:
            rows = hash_files(some)
            return {p: str(r.hash).lower() for p, r in zip(some, rows)} if len(rows) == len(some) else {}
        try:
            return ask(paths)
        except Exception:  # noqa: BLE001  (one unreadable file fails the whole call)
            found = {}
            for p in paths:
                try:
                    found.update(ask([p]))
                except Exception:  # noqa: BLE001
                    pass
            return found

    def read_back(self, api, local: Local, info) -> tuple:
        """Download the Hub's copy of a bucket file, compare the contents and delete it again."""
        if not self.bucket:
            return 'unproven', ''
        for base in (self.folder, os.path.dirname(local.real)):
            try:
                if shutil.disk_usage(base).free > local.size + READ_BACK_ROOM:
                    break
            except OSError:
                pass
        else:
            return 'unproven', ''
        self.write(message='Reading the copy of %s back from the Hub' % os.path.basename(local.real))
        # Forget (and the next run) finds it in job.json, also when this process is killed.
        folder = os.path.join(base, '.rulz-hf-partial-' + self.job['id'])
        self.job['staging'] = folder
        write_json(os.path.join(self.folder, 'job.json'), self.job)
        copy = os.path.join(folder, 'copy')
        try:
            os.makedirs(folder, exist_ok=True)
            # The entry itself, not its path: the bytes of exactly the version that was listed.
            api.download_bucket_files(self.repo, files=[(info, copy)])
            if os.path.getsize(copy) != local.size:
                return 'unproven', ''
            sha256 = file_digest(copy, 'sha256')
            return ('same', sha256) if file_digest(local.real, 'sha256') == sha256 else ('different', '')
        except OSError as e:
            if is_disk_full(e) or isinstance(e, FileNotFoundError):
                return 'unproven', ''
            raise
        finally:
            self.drop_read_back()
            self.write(message='Checking the copies on the Hub')

    def drop_read_back(self) -> None:
        folder = self.job.get('staging') or ''
        if os.path.basename(folder).startswith('.rulz-hf-partial-'):
            shutil.rmtree(folder, ignore_errors=True)
        if folder:
            self.job['staging'] = ''
            write_json(os.path.join(self.folder, 'job.json'), self.job)

    # ---- one batch
    def batches(self) -> list:
        most_files, most_bytes = BUCKET_BATCH if self.bucket else REPO_BATCH
        out_, batch, total, inline = [], [], 0, 0

        def was_refused(dest: str) -> bool:
            entry = self.ledger.get(dest)
            return isinstance(entry, dict) and bool(entry.get('refused'))
        # Last what the Hub refused in an earlier run: some of these in a row stop the job, and the others go first.
        for dest in sorted(self.by_dest, key=was_refused):
            # In a repo, README.md goes alone: with a wrong header the Hub refuses the whole commit it is in. And
            # .gitignore goes last: from then on the Hub leaves out what it lists.
            if not self.bucket and dest in ('README.md', '.gitignore'):
                continue
            size = self.sizes[dest]
            text = 0 if self.bucket else self.inline_size(dest)
            if batch and (len(batch) >= most_files or total + size > most_bytes or inline + text > INLINE_BATCH):
                out_.append(batch)
                batch, total, inline = [], 0, 0
            batch.append(dest)
            total, inline = total + size, inline + text
        if batch:
            out_.append(batch)
        if not self.bucket:
            out_ += [[d] for d in ('README.md', '.gitignore') if d in self.by_dest]
        return out_

    def inline_size(self, dest: str) -> int:
        """How much a file adds to the commit request: a small text file goes inside it, anything else beside it."""
        size = self.sizes[dest]
        if size > INLINE_FILE:
            return 0
        try:
            with open(self.by_dest[dest]['src'], 'rb') as f:
                return 0 if b'\0' in f.read(8000) else size
        except OSError:
            return 0

    def save_batch(self, hf, api, dests: list) -> None:
        """Send the files that are not on the Hub yet, and compare each with what the Hub has then. After a failure the
        Hub is asked again before anything is sent again: part of the batch may have got there."""
        left = list(dests)
        tries = moved = 0
        reasons: dict = {}
        last, invalid = '', False
        while left and not self.stop.is_set():
            try:
                self.write(message='Looking at what is on the Hub already')
                commit = self.look(api)
                to_send = self.sort_out(api, left, commit)
                left = list(to_send)
                if not left:
                    return
                if tries >= 4:
                    break
                self.send(hf, api, to_send, commit)
                return
            except StopSaving:
                raise
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                left = [d for d in left if d not in self.saved and d not in self.trouble]  # decided before it failed
                status, last, invalid = http_status(e), plain_error(e, self.repo), False
                if is_disk_full(e):
                    raise StopSaving("The instance's disk is full. Free space, then Retry.")
                if status in (401, 403) or type(e).__name__ in NO_ACCESS:
                    raise StopSaving(last)
                failures = getattr(e, 'failures', None)  # a bucket says which files of a batch it did not take
                if failures:
                    reasons = {f.get('path'): str(f.get('error') or last) for f in failures if isinstance(f, dict)}
                elif status in (409, 412) and not self.bucket and moved < 20:
                    # Somebody committed since the check: look again before anything is replaced.
                    moved += 1
                    self.stop.wait(min(moved, 5))
                    continue
                elif status in (400, 413, 422) or (isinstance(e, ValueError)
                                                   and not isinstance(e, json.JSONDecodeError)):
                    if len(left) > 1:  # one file the Hub does not take must not keep the others from being saved
                        half = len(left) // 2
                        self.save_batch(hf, api, left[:half])
                        self.save_batch(hf, api, left[half:])
                        return
                    tries, invalid = max(tries, 3), True  # sending it again would not help
                tries += 1
                if tries > 6:  # not even the last look works
                    break
                self.stop.wait(0 if tries == 4 else 60 if status == 429 else 3 * tries)
        for dest in left:
            if not self.stop.is_set():
                self.fail(dest, reasons.get(dest) or last or 'It could not be sent.')
                if invalid:
                    self.refused(dest, last)

    def refused(self, dest: str, why: str) -> None:
        """The Hub did not take this file on its own either. When the next ones get the same answer, it is not about
        the files: with a thousand of them, asking for each would run into the Hub's limits and take hours."""
        again = bool((self.ledger.get(dest) or {}).get('refused'))
        self.note_sent(dest, refused=True)
        write_json(self.ledger_path, self.ledger)
        if again:  # known from an earlier run: counted once more, these would stop every Retry before the last files
            return
        reason = why.replace(dest, '')
        self.reason_count = self.reason_count + 1 if reason == self.reason else 1
        self.reason = reason
        if self.reason_count >= SAME_REASON and any(d not in self.saved and d not in self.trouble
                                                    for d in self.by_dest):
            raise StopSaving('%d files in a row were refused for the same reason, so the others were not tried. '
                             'Retry begins with those. %s' % (self.reason_count, why))

    def sort_out(self, api, dests: list, commit) -> dict:
        """{dest: (Local, info)} of the files to send now (info: what the Hub has under the name, or None). The ones
        already there are kept, the ones that may not be sent fail."""
        self.roots = protected_roots()
        files = self.settle(dests)
        parents = set()
        if not self.bucket:  # a bucket has no folders: a file "a" and a file "a/b" do not touch each other
            for dest in files:
                parts = dest.split('/')
                parents.update('/'.join(parts[:n]) for n in range(1, len(parts)))
        there = self.ask(api, list(files) + sorted(parents - set(files)), commit)
        looked = {d: (local, there[d]) for d, local in files.items() if d in there}
        may_send, ticked = set(), set()
        for dest, (_local, info) in looked.items():
            has = fingerprint(info)
            self.before.setdefault(dest, has)
            if self.replace and has and self.by_dest[dest].get('seen') == has:
                ticked.add(dest)
            if dest in ticked or self.is_ours(dest, has, info):
                may_send.add(dest)
        for dest in files:
            self.before.setdefault(dest, '')
        # Not worth reading a copy back when the user said that it may be replaced.
        verdicts = self.same(api, looked, set(looked) - ticked)
        to_send = {}
        for dest, local in files.items():
            info = there.get(dest)
            parts = dest.split('/')
            above = [] if self.bucket else ['/'.join(parts[:n]) for n in range(1, len(parts))]
            in_way = next((p for p in above if p in there and fingerprint(there[p]) != 'folder'), '')
            if in_way:
                self.fail(dest, 'On the Hub %s is a file, not a folder.' % in_way)
            elif info is None:
                to_send[dest] = (local, None)
            elif fingerprint(info) == 'folder':
                self.fail(dest, 'On the Hub this is the name of a folder.')
            elif verdicts[dest][0] == 'same':
                if self.before[dest] == fingerprint(info):
                    self.skipped += 1
                    self.keep(dest, local, fingerprint(info), verdicts[dest][1])
                else:  # an earlier try of this batch failed, but this file got there
                    self.arrived(dest, local, fingerprint(info), verdicts[dest][1])
            elif verdicts[dest][0] == 'moving':
                self.fail(dest, 'It is still being written: Retry when it is finished.')
            elif dest in may_send:
                to_send[dest] = (local, info)
            elif self.replace:
                self.fail(dest, 'The file on the Hub was changed after this save was started, so it was not replaced. '
                                'Start a new save to replace it.')
            elif verdicts[dest][0] == 'different':
                self.fail(dest, 'A different file with this name is already on the Hub (Replace was not ticked).')
            else:
                self.fail(dest, 'A file with this name is already on the Hub, and could not be compared with this one '
                                '(Replace was not ticked).')
        return to_send

    def arrived(self, dest: str, local: Local, hub_has: str, sha256: str) -> None:
        if self.before.get(dest) and self.before[dest] != hub_has:
            self.replaced += 1
        self.note_sent(dest, sent=hub_has, refused=False)
        self.reason_count = 0
        self.keep(dest, local, hub_has, sha256)

    def drop_changed(self, to_send: dict) -> None:
        for dest in [d for d in to_send if not self.unchanged(d, to_send[d][0])]:
            # Also a link that leads somewhere else by now.
            del to_send[dest]
            self.fail(dest, 'It is still being written: Retry when it is finished.')

    def send(self, hf, api, to_send: dict, commit) -> None:
        self.drop_changed(to_send)  # comparing the others of the batch can take minutes
        if not to_send:
            return
        with self.lock:
            self.sent_now = 0
            for dest, (local, _info) in to_send.items():
                self.resize(dest, local.size)
            self.sending = {d: local.size for d, (local, _i) in to_send.items()}
        self.write(message=self.doing)
        self.look(api)  # comparing took a while: is it still private?
        if self.bucket:
            self.drop_taken(api, to_send)
            if not to_send:
                return
            for dest, (local, _info) in to_send.items():
                self.note_sent(dest, sending=[local.size, local.mtime_ms])
            write_json(self.ledger_path, self.ledger)
            # The real path, so that a link changed since the check cannot lead to another file.
            api.batch_bucket_files(self.repo, add=[(local.real, d) for d, (local, _i) in to_send.items()])
            at = None
        else:
            files = [hf.CommitOperationAdd(path_in_repo=d, path_or_fileobj=local.real)
                     for d, (local, _i) in to_send.items()]
            # The contents first, which can take hours; nobody sees them before the commit. So the last look at the
            # repo comes right before that, and what will be committed is written down first.
            api.preupload_lfs_files(self.repo, files, repo_type=self.kind, revision='main')
            by_dest = dict(zip(to_send, files))
            self.drop_changed(to_send)  # half of an old and half of a new version must not replace a good file
            files = [by_dest[d] for d in to_send]
            if not files:
                return
            for op, (dest, (local, _info)) in zip(files, to_send.items()):
                tried = (self.ledger.get(dest) or {}).get('tried') or []
                self.note_sent(dest, tried=(tried + self.will_be(op, local, commit))[-8:])
            write_json(self.ledger_path, self.ledger)
            self.look(api)
            done = api.create_commit(self.repo, files,
                                     commit_message='Add %d file%s' % (len(files), '' if len(files) == 1 else 's'),
                                     repo_type=self.kind, revision='main', parent_commit=commit)
            at = done.oid
            self.st['commit'] = at
        self.write(message='Checking the copies on the Hub')
        self.prove(api, to_send, at)

    def drop_taken(self, api, to_send: dict) -> None:
        """A bucket has no "only if nothing changed" and keeps no earlier version: ask once more what is under the names
        just before they are written, and leave out the ones that got something else since they were checked. It cannot
        close the gap (the dialog says not to save the same names from two places), only make it small."""
        there = self.ask(api, list(to_send), None)
        for dest, (local, was) in list(to_send.items()):
            now = there.get(dest)
            if now is None or fingerprint(now) == (fingerprint(was) if was is not None else ''):
                continue
            if self.is_ours(dest, fingerprint(now), now):
                to_send[dest] = (local, now)
                continue
            del to_send[dest]
            self.fail(dest, 'Something else was saved under this name on the Hub while this save was running, so it '
                            'was not replaced. Start a new save to decide about it.')

    @staticmethod
    def will_be(op, local: Local, commit) -> list:
        """The fingerprints a file can have once it is committed: its sha256 when the Hub stores it as a big file, its
        git blob id when as a small text."""
        found, info = [], getattr(op, 'upload_info', None)
        if info is None:
            found.append('sha256:' + file_digest(local.real, 'sha256'))
        elif getattr(info, 'is_hashed', True):  # else it was not sent as a big file: not read all of it for this
            found.append('sha256:' + info.sha256.hex())
        if local.size <= INLINE_FILE:
            found.append('blob:' + file_digest(local.real, 'blob256' if len(commit) == 64 else 'blob', local.size))
        return found

    def prove(self, api, sent: dict, commit) -> None:
        """Compare what was sent with what the Hub has now, at the commit just made. Files that are not there, or not
        the same, are looked at again a few times; then they fail."""
        left = dict(sent)
        judged: dict = {}  # dest -> (what the Hub had, the verdict): the same answer is not compared twice
        for wait in ASK_AGAIN:
            if self.stop.wait(wait):
                return
            last_look = wait == ASK_AGAIN[-1]
            there = self.ask(api, list(left), commit)
            looked = {}
            for dest, (local, was) in left.items():
                info = there.get(dest)
                if info is None:
                    judged.pop(dest, None)
                    continue
                has = fingerprint(info)
                if was is not None and fingerprint(was) == has:
                    if not last_look:
                        continue  # still the file from before: the listing lags behind, or the content is the same
                elif not self.bucket or self.is_ours(dest, '', info):
                    # Written down before the comparison: also a copy that turns out different (the file changed while
                    # it was sent) is this job's own, and Retry may replace it.
                    self.note_sent(dest, sent=has)
                if judged.get(dest, ('',))[0] != has:
                    looked[dest] = (local, info)
            write_json(self.ledger_path, self.ledger)
            for dest, (verdict, sha256) in self.same(api, looked, set(looked)).items():
                judged[dest] = (fingerprint(there[dest]), verdict)
                if verdict == 'same':
                    self.arrived(dest, left.pop(dest)[0], fingerprint(there[dest]), sha256)
            for dest in [d for d in left if not self.unchanged(d, left[d][0])]:
                del left[dest]
                self.fail(dest, 'It changed while it was being saved: Retry when it is finished.')
            if not left:
                break
        write_json(self.ledger_path, self.ledger)
        for dest in left:
            self.fail(dest, {
                '': 'It was sent, but it is not on the Hub (a .gitignore there can leave files out).',
                'different': 'It was sent, but the Hub has something else under this name. Retry sends it again.',
            }.get(judged.get(dest, ('', ''))[1], 'Uploaded, but could not be checked: the Hub has a file of the same '
                                                 'size, and there was no way to compare it.'))

    # ---- the whole job
    def transfer(self, hf, api) -> None:
        """In a thread of its own: a signal handler runs in the main thread, and only when that is not inside a long
        call of the library, so Cancel would not work."""
        def work() -> None:
            try:
                self.save_all(hf, api)
            except StopSaving as e:
                self.stopped = str(e)
            except BaseException as e:  # noqa: BLE001  (a panic in hf_xet is not an Exception)
                traceback.print_exc()
                self.stopped = plain_error(e, self.repo)
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        thread.join()

    def save_all(self, hf, api) -> None:
        if not self.token:
            raise StopSaving('No Hugging Face token was given: nothing was sent.')
        self.watch_progress()
        for batch in self.batches():
            if self.stop.is_set():
                return
            self.save_batch(hf, api, batch)
        self.final_check(api)

    def final_check(self, api) -> None:
        """Between a file's own check and the end of the job a training can have written it again, and somebody can have
        changed the target: every file is looked at once more, here and on the Hub."""
        self.write(message='Checking all files once more')
        for _ in range(FINAL_ROUNDS):
            # The time the card shows. Taken before both looks at the disk: a file made or changed after it may be
            # missing in them, one from before cannot.
            at = time.time()
            self.look_for_newer()
            self.roots = protected_roots()
            changed = [d for d in list(self.saved) if not self.unchanged(d, self.saved[d]['local'])]
            if not changed:
                break
            self.check_changed(changed)
        else:
            at = time.time()
            self.look_for_newer()
            for dest in list(self.saved):
                if not self.unchanged(dest, self.saved[dest]['local']):
                    self.fail(dest, 'It keeps changing: Retry when it is finished.')
        for attempt in range(4):
            try:
                there = self.ask(api, list(self.saved), self.look(api, last=True))
                break
            except StopSaving:
                raise
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                if attempt == 3:
                    raise StopSaving('The last check on the Hub did not work, so nothing is certain. Retry checks '
                                     'again. ' + plain_error(e, self.repo))
                if self.stop.wait(3 * (attempt + 1)):
                    return
        for dest in list(self.saved):
            info = there.get(dest)
            if info is None:
                self.fail(dest, 'It was saved, but it is not on the Hub any more.')
            elif fingerprint(info) != self.saved[dest]['hub']:
                self.fail(dest, 'It was saved, but the file on the Hub was changed after that.')
        self.stopped = self.exposed
        self.checked_at = at

    def look_for_newer(self) -> None:
        """What the user ticked, listed again: a training goes on writing, and its newest checkpoint is not in a list
        made before it. The job is done all the same, for what was listed; the card says what is NOT saved."""
        paths = self.job.get('paths')
        try:
            if not paths:
                raise ValueError('the job does not say what was ticked')
            scan = scan_ticked(paths, bool(self.job.get('hidden')), {i['src'] for i in self.items})
            self.st['newer'] = scan.left.pop('newer', {'count': 0, 'names': []})
            self.st['left_out'] = scan.left  # as it is now: a download that has started since is unfinished, say
        except Exception:  # noqa: BLE001  (whatever it is, the card must say that nobody looked)
            traceback.print_exc()
            self.st['newer'] = {'error': 'New files could not be checked.'}

    def check_changed(self, dests: list) -> None:
        """Files whose date, size or place changed after they were saved: the same content is fine."""
        saved = {d: self.saved[d] for d in dests}
        files = self.settle(dests)  # fails the ones that are gone or being written
        for dest in dests:
            if dest not in files:
                continue
            local, was = files[dest], saved[dest]
            kind, _, value = was['hub'].partition(':')
            same = False
            try:
                if local.size != was['local'].size:
                    pass
                elif local.size == 0:
                    same = True
                elif was['sha256']:  # proven by reading the copy back: its Xet hash says nothing here
                    same = file_digest(local.real, 'sha256') == was['sha256']
                elif kind == 'xet':
                    same = self.xet_hashes([local.real]).get(local.real) == value
                else:
                    kind = 'blob256' if kind == 'blob' and len(value) == 64 else kind
                    same = file_digest(local.real, kind, local.size) == value
            except OSError:
                pass
            if same:
                self.keep(dest, local, was['hub'], was['sha256'])
            else:
                self.fail(dest, 'It changed after it was saved: Retry saves the new version.')

    def finish(self) -> None:
        total = len(self.items)
        if (total and not self.stopped and not self.failed and self.checked_at and len(self.saved) == total
                and len(self.by_dest) == total):
            self.final_write(state='done', finished=time.time(), partial=0, message='Done', verified=total,
                             verified_at=self.checked_at)
            return
        text = '%d of %d file%s %s not saved.' % (total - len(self.saved), total, '' if total == 1 else 's',
                                                  'is' if total - len(self.saved) == 1 else 'are')
        if self.stopped:
            text = self.stopped if len(self.saved) == total else self.stopped + '\n' + text
        else:
            text += ' Retry tries them again.'
        self.final_write(state='error', finished=time.time(), partial=0, error=text)


COMMANDS = {'info': cmd_info, 'ls': cmd_ls, 'df': cmd_df, 'scan': cmd_scan, 'start': cmd_start,
            'jobs': lambda p: {'jobs': list_jobs(), 'now': time.time()}, 'status': lambda p: job_status(p['id']),
            'cancel': cmd_cancel, 'retry': cmd_retry, 'forget': cmd_forget}


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == '--run':
        sys.stdout, sys.stderr = Scrubbed(sys.stdout), Scrubbed(sys.stderr)
        job = read_json(os.path.join(sys.argv[2], 'job.json'), {}) or {}
        (Uploader if job.get('direction') == 'up' else Runner)(sys.argv[2]).run()
        return
    payload = json.loads(zlib.decompress(base64.b64decode(PAYLOAD)).decode('utf-8')) if PAYLOAD else {'cmd': 'info'}
    cmd = payload.get('cmd')
    try:
        if cmd == 'watch':
            cmd_watch(payload)
            return
        if cmd not in COMMANDS:
            out({'error': 'unknown command %r' % cmd})
            return
        out(COMMANDS[cmd](payload))
    except Exception as e:  # noqa: BLE001
        out({'error': scrub('%s: %s' % (type(e).__name__, e))})


if __name__ == '__main__':
    main()
