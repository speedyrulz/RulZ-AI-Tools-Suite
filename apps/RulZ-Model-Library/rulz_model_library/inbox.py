"""0.10.0: the Downloads inbox. The app notices finished model downloads in one Windows folder, hashes them, suggests
the ComfyUI folder for each, and moves the ones the user ticks after one plan and one confirm. It never moves anything
on its own. See docs/contract.md, "0.10.0: Downloads inbox".

The inbox is an in-memory root (ROOT_ID, kind 'downloads') that is never saved in the settings' roots and never walked
by a scan: only the files the poller found ready are indexed (scan.scan_root with `only`)."""
from __future__ import annotations

import hashlib
import json
import logging
import ntpath
import os
import stat
import threading
import time

from . import fsops, headers, scan
from .config import INBOX_KIND, Root
from .fileops import OpFailed

log = logging.getLogger(__name__)

ROOT_ID = 'downloads-inbox'
ROOT_LABEL = 'Downloads inbox'
OP = 'inbox-batch'
POLL_SECONDS = 30.0  # owner's decision: poll every 30 s, no file-watcher library
STABLE_SECONDS = 60.0  # owner's decision: finished = unchanged for 60 s, and no partial name or side file
PARTIAL_EXTS = ('.part', '.crdownload', '.tmp', '.download', '.aria2')
WATCH_EXTS = ('.crdownload', '.part')  # a browser download in progress somewhere in the folder

# the ComfyUI model-type folder per Civitai model type (lower case, spaces taken out) and per header kind
CIVITAI_KINDS = {'lora': 'loras', 'locon': 'loras', 'dora': 'loras', 'lycoris': 'loras',
                 'checkpoint': 'checkpoints', 'vae': 'vae', 'textualinversion': 'embeddings',
                 'controlnet': 'controlnet', 'upscaler': 'upscale_models'}
HEADER_KINDS = {'lora': 'loras', 'checkpoint': 'checkpoints', 'vae': 'vae', 'text_encoder': 'text_encoders',
                'diffusion_model': 'diffusion_models', 'clip_vision': 'clip_vision', 'controlnet': 'controlnet',
                'upscaler': 'upscale_models', 'embedding': 'embeddings'}

WAIT_WHY = {
    'changing': 'Still changing: it is listed once it has been unchanged for a minute.',
    'partial': 'A download in progress (a partial file is there).',
    'empty': 'The file is empty (0 bytes): a download that has not started writing yet?',
    'download': 'Another download in this folder is still being written: waiting for it.',
}

# The real profile at import (tests replace USERPROFILE per test, after this module is imported)
_REAL_PROFILE = os.environ.get('USERPROFILE') or ''


# ------------------------------------------------------------------ the Downloads folder

def _known_downloads() -> str:
    """SHGetKnownFolderPath(FOLDERID_Downloads), '' when it cannot be read (or not on Windows)."""
    if not fsops.IS_WINDOWS:
        return ''
    try:
        import ctypes
        from ctypes import wintypes

        class GUID(ctypes.Structure):
            _fields_ = [('Data1', wintypes.DWORD), ('Data2', wintypes.WORD), ('Data3', wintypes.WORD),
                        ('Data4', ctypes.c_ubyte * 8)]

        folder_id = GUID(0x374DE290, 0x123F, 0x4565,
                         (ctypes.c_ubyte * 8)(0x91, 0x64, 0x39, 0xC4, 0x92, 0x5E, 0x46, 0x7B))
        ptr = ctypes.c_void_p()
        fn = ctypes.WinDLL('shell32').SHGetKnownFolderPath
        fn.argtypes = [ctypes.POINTER(GUID), wintypes.DWORD, wintypes.HANDLE, ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_long
        hr = fn(ctypes.byref(folder_id), 0, None, ctypes.byref(ptr))
        try:
            return ctypes.wstring_at(ptr.value) if hr == 0 and ptr.value else ''
        finally:
            if ptr.value:
                ctypes.WinDLL('ole32').CoTaskMemFree(ptr)
    except Exception:  # noqa: BLE001 - only a suggestion: never fails the caller
        log.debug('SHGetKnownFolderPath failed', exc_info=True)
        return ''


def downloads_folder() -> str:
    """The user's Downloads folder (the known folder, else %USERPROFILE%\\Downloads); '' when neither is there."""
    for p in (_known_downloads(), os.path.join(os.environ.get('USERPROFILE') or '', 'Downloads')
              if os.environ.get('USERPROFILE') else ''):
        if p and os.path.isdir(p):
            return os.path.normpath(p)
    return ''


def _real_downloads() -> list[str]:
    """The real Downloads folders of this user, by name (for the test guard)."""
    out = [_known_downloads()]
    if _REAL_PROFILE:
        out.append(os.path.join(_REAL_PROFILE, 'Downloads'))
    if os.environ.get('HOMEDRIVE') and os.environ.get('HOMEPATH'):  # the tests do not replace these
        out.append(os.path.join(os.environ['HOMEDRIVE'] + os.environ['HOMEPATH'], 'Downloads'))
    return [os.path.normcase(os.path.normpath(p)) for p in out if p]


def test_guard(path: str) -> str:
    """While the test suite runs (RULZ_ML_TEST_ROOT): why this folder may not be the inbox ('' = it may)."""
    if not os.environ.get(fsops.TEST_ROOT_ENV):
        return ''
    norm = os.path.normcase(os.path.normpath(path))
    if norm in _real_downloads():
        return 'Test run: the real Downloads folder is never used as the inbox.'
    if fsops.outside_test_root(path):
        return 'Test run: the inbox folder %s is outside the test folders.' % path
    return ''


# ------------------------------------------------------------------ which folder may be the inbox

def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p))


def _overlap(a: str, b: str) -> str:
    """'same', 'inside' (a in b), 'contains' (b in a) or ''. Both normalized Windows paths."""
    if a == b:
        return 'same'
    if a.startswith(b.rstrip('\\/') + os.sep):
        return 'inside'
    if b.startswith(a.rstrip('\\/') + os.sep):
        return 'contains'
    return ''


def _win_form(lib, side: str, path: str) -> str:
    """A source or folder as a normalized Windows path ('' for a WSL folder outside /mnt/<d>)."""
    if side == 'win':
        return _norm(path)
    try:
        w = lib._mnt_to_win(path)
    except Exception:  # noqa: BLE001
        w = ''
    return _norm(w) if w else ''


def check_path(lib, path: str, must_exist: bool = True) -> str:
    """The inbox folder as it is stored (normalized), or ValueError with the refusal. See the contract."""
    path = (path or '').strip()
    if not path:
        raise ValueError('Choose a folder.')
    drive, rest = ntpath.splitdrive(path)
    if len(drive) != 2 or drive[1] != ':' or not rest.startswith(('\\', '/')):
        raise ValueError('Give the inbox as a full Windows folder path, like C:\\Users\\me\\Downloads.')
    path = os.path.normpath(path)
    if os.path.splitdrive(path)[1] in ('\\', '/', ''):
        raise ValueError('A whole drive cannot be the inbox: choose a folder.')
    why = test_guard(path)
    if why:
        raise ValueError(why)
    if must_exist and not os.path.isdir(path):
        raise ValueError('That folder does not exist: %s' % path)
    me = _norm(path)
    if any(seg.lower() == fsops.HOLDING_NAME for seg in me.split(os.sep)):
        raise ValueError('A holding folder cannot be the inbox.')
    override = lib._holding_override('win')
    if override and _overlap(me, _norm(override)):
        raise ValueError('The inbox cannot overlap the holding folder (%s).' % override)
    for r in lib._settings.roots:
        other = _win_form(lib, r.side, r.path)
        how = _overlap(me, other) if other else ''
        if how == 'same':
            raise ValueError('That folder is a source already (%s): it cannot be the inbox too.' % r.label)
        if how == 'inside':
            raise ValueError('That folder is inside %s, which is scanned: it cannot be the inbox.' % r.label)
        if how == 'contains':
            raise ValueError('That folder contains %s, which is scanned: it cannot be the inbox.' % r.label)
    for f in lib._settings.workflow_folders:
        other = _win_form(lib, f.side, f.path)
        if other and _overlap(me, other):
            raise ValueError('That folder overlaps the workflow folder %s: it cannot be the inbox.' % f.label)
    if _overlap(me, _norm(str(lib._dir))):
        raise ValueError("That folder overlaps the app's own data folder: it cannot be the inbox.")
    return path


def overlap_refusal(lib, side: str, path: str, what: str = 'That folder') -> str:
    """Why a new source or workflow folder cannot be added because of the inbox ('' = it can)."""
    root = lib._inbox_root_obj
    if root is None:
        return ''
    other = _win_form(lib, side, path)
    if not other:
        return ''
    how = _overlap(other, _norm(root.path))
    if how == 'same':
        return '%s is the Downloads inbox.' % what
    if how == 'inside':
        return '%s is inside the Downloads inbox.' % what
    if how == 'contains':
        return '%s contains the Downloads inbox.' % what
    return ''


# ------------------------------------------------------------------ readiness

class Poller:
    """What the inbox folder holds, looked at every POLL_SECONDS. Memory only: after a restart every file needs
    STABLE_SECONDS again. `now` is the caller's monotonic clock (tests give their own)."""

    def __init__(self, path: str, created: float) -> None:
        self.path = path
        self.created = created
        self.state: dict[str, tuple] = {}  # path -> (size, mtime_ns, stable_since)
        self.watch: dict[str, tuple] = {}  # name of a *.crdownload / *.part file -> (size, mtime_ns)
        self.ready: dict[str, tuple] = {}  # path -> (size, mtime_ns)
        self.waiting: list[dict] = []
        self.error = ''
        self.last_poll: float | None = None  # wall time
        self.polls = 0
        self._bin: dict[str, tuple] = {}  # path -> ((size, mtime_ns), is a model)

    def _bin_model(self, path: str, size: int, mtime_ns: int) -> bool:
        got = self._bin.get(path)
        if got is not None and got[0] == (size, mtime_ns):
            return got[1]
        ok = headers.bin_is_model(path)
        self._bin[path] = ((size, mtime_ns), ok)
        return ok

    def poll(self, now: float, wall: float | None = None) -> bool:
        """One look at the folder. True when the ready set changed. A folder that cannot be listed changes nothing."""
        wall = time.time() if wall is None else wall
        why = test_guard(self.path)
        if why:
            self.error = why
            return False
        try:
            names = sorted(os.listdir(self.path))
        except OSError as e:
            self.error = 'The inbox folder cannot be read: %s' % (e.strerror or e)
            return False
        self.error = ''
        self.polls += 1
        self.last_poll = wall
        lower = {n.lower() for n in names}
        watch: dict[str, tuple] = {}
        for n in names:
            if n.lower().endswith(WATCH_EXTS):
                try:
                    st = os.stat(os.path.join(self.path, n))
                except OSError:
                    continue
                watch[n] = (st.st_size, st.st_mtime_ns)
        # a browser download in progress somewhere in the folder: new or changed since the last poll
        active = any(self.watch.get(n) != v for n, v in watch.items())
        self.watch = watch
        state: dict[str, tuple] = {}
        ready: dict[str, tuple] = {}
        waiting: list[dict] = []
        for n in names:
            low = n.lower()
            p = os.path.join(self.path, n)
            ext = os.path.splitext(n)[1].lower()
            fmt = headers.FORMATS.get(ext)
            if not fmt:
                if low.endswith(PARTIAL_EXTS):
                    base = n[:n.rfind('.')]
                    if headers.FORMATS.get(os.path.splitext(base)[1].lower()) or low.endswith('.crdownload'):
                        try:
                            size = os.stat(p).st_size
                        except OSError:
                            continue
                        waiting.append({'name': n, 'path': p, 'size': size, 'reason': 'partial',
                                        'why': WAIT_WHY['partial'], 'since': None})
                continue
            try:
                if stat.S_ISLNK(os.lstat(p).st_mode):
                    continue  # links are never candidates
                st = os.stat(p)  # by path: a directory entry lags for a file another program has open
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            size, mtime_ns = st.st_size, st.st_mtime_ns
            if fmt in headers.SMALL_SKIPPED and size < headers.SMALL_FILE:
                continue  # the scanner's rule
            prev = self.state.get(p)
            since = prev[2] if prev is not None and prev[:2] == (size, mtime_ns) else now
            state[p] = (size, mtime_ns, since)
            stem = n[:-len(ext)].lower()
            reason = ''
            if stem.endswith(PARTIAL_EXTS) or any(low + x in lower for x in PARTIAL_EXTS):
                reason = 'partial'
            elif size == 0:
                reason = 'empty'
            elif now - since < STABLE_SECONDS:
                reason = 'changing'
            elif active:
                reason = 'download'
            if fmt == 'bin' and size > 0 and not self._bin_model(p, size, mtime_ns):
                continue  # a .bin is listed only when its start reads as a model
            if reason:
                waiting.append({'name': n, 'path': p, 'size': size, 'reason': reason, 'why': WAIT_WHY[reason],
                                'since': wall - (now - since) if reason == 'changing' else None})
            else:
                ready[p] = (size, mtime_ns)
        for p in list(self._bin):
            if p not in state:
                del self._bin[p]
        self.state = state
        self.waiting = waiting
        changed = ready != self.ready
        self.ready = ready
        return changed

    def is_ready(self, path: str, size=None, mtime=None) -> bool:
        """The file is ready now (and, given size/mtime, still the one that was ready)."""
        got = self.ready.get(path)
        if got is None:
            return False
        if size is None:
            return True
        from .index import same_stat
        return same_stat(size, mtime, got[0], got[1] / 1e9)


# ------------------------------------------------------------------ the Library side: on/off, poller thread, scan

def effective_root(lib) -> tuple:
    """(Root or None, error text) for the current settings."""
    s = lib._settings
    path = s.inbox_path or ''
    if not path or lib._inert:
        return None, ''
    if any(r.id == ROOT_ID for r in s.roots):
        return None, ('A source in settings.json has the id %s, which the Downloads inbox uses: the inbox is off.'
                      % ROOT_ID)
    try:
        norm = check_path(lib, path, must_exist=False)
    except ValueError as e:
        return None, 'The Downloads inbox is off: %s' % e
    return Root(id=ROOT_ID, label=ROOT_LABEL, side='win', path=norm, kind=INBOX_KIND, enabled=True,
                detected=False), ''


def configure(lib) -> None:
    """Set the inbox root from the settings, drop rows of another inbox folder (rows only), and (re)start polling.
    Called at start and after the inbox setting changed."""
    stop_thread(lib)
    root, err = effective_root(lib)
    with lib._lock:
        lib._inbox_root_obj = root
        lib._inbox_error = err
        lib._inbox_poller = None
        lib._inbox_applied = None
    if err:
        log.warning('%s', err)
    if lib._inert or lib._index_damaged:
        return
    want = root.path if root is not None else ''
    try:
        stored = lib._index.get_meta('inbox_path')
        if (stored or '') != want or (not want and lib._index.has_rows(ROOT_ID)):
            with lib._write_lock:
                gone = lib._index.delete_root(ROOT_ID)
                lib._index.set_meta('inbox_path', want)
            if gone:
                log.info('Downloads inbox is now %s (was %s): dropped %d inbox rows', want or 'off', stored, gone)
    except Exception:
        log.exception('could not update the inbox rows')
    if root is not None and not lib._closed:
        with lib._lock:
            lib._inbox_poller = Poller(root.path, lib._inbox_clock())
        if not os.environ.get(fsops.TEST_ROOT_ENV) or lib.INBOX_THREAD_IN_TESTS:
            start_thread(lib)


def start_thread(lib) -> None:
    stop = threading.Event()
    lib._inbox_stop = stop
    t = threading.Thread(target=_loop, args=(lib, stop), name='ml-inbox', daemon=True)
    lib._inbox_thread = t
    t.start()


def stop_thread(lib, timeout: float = 10.0) -> None:
    t, stop = lib._inbox_thread, lib._inbox_stop
    if stop is not None:
        stop.set()
    lib._inbox_wake.set()
    if t is not None and t is not threading.current_thread() and t.ident is not None:
        t.join(timeout)
    lib._inbox_thread = None


def _loop(lib, stop: threading.Event) -> None:
    try:
        while not stop.is_set() and not lib._shutdown.is_set():
            try:
                tick(lib)
            except Exception:
                log.exception('the Downloads inbox check failed')
            lib._inbox_wake.wait(lib.INBOX_POLL_SECONDS)
            lib._inbox_wake.clear()
    finally:
        lib._release_index()


def _rows(lib) -> list[dict]:
    return [r for r in (lib._index.get(k) for k in lib._index.keys_for_root(ROOT_ID)) if r]


def _rows_sig(lib) -> frozenset:
    return frozenset((r['key'], r['size'], r['mtime']) for r in _rows(lib))


def busy(lib) -> bool:
    """The automatic rescan's idle rule, except that hashing of inbox files does not hold the inbox back."""
    with lib._lock:
        if lib._scan['running'] or lib._act['running'] or lib._closed:
            return True
    init = lib._init_thread
    if not lib._ready.is_set() or (init is not None and init.is_alive()) or lib.index_rebuild_pending():
        return True
    hs = lib._hash.status()
    if hs.get('mode') == 'verify':
        return bool(hs.get('hash_queue'))
    if hs.get('running') or hs.get('queue'):
        keys = set(lib._hash.queued_keys())
        cur = lib._hash.current_key()
        if cur:
            keys.add(cur)
        return not keys <= set(lib._index.keys_for_root(ROOT_ID))
    return False


def tick(lib, now: float | None = None, wall: float | None = None) -> bool:
    """One poll, then the scan of the ready files when they differ from what the index holds. True when the scan
    ran."""
    now = lib._inbox_clock() if now is None else now
    root, poller = lib._inbox_root_obj, lib._inbox_poller
    if root is None or poller is None or poller.path != root.path or lib._closed or lib._inert:
        return False
    poller.poll(now, wall)
    if poller.error or now - poller.created < STABLE_SECONDS:
        return False  # rows of an earlier run keep their hashes until the files had time to settle again
    snap = dict(poller.ready)
    if lib._inbox_applied == (frozenset(snap.items()), _rows_sig(lib)):
        return False
    if busy(lib):
        return False
    return apply(lib, root, snap)


def _listed(lib, root: Root) -> bool:
    cur = lib._inbox_root_obj
    return cur is not None and cur.path == root.path and not lib._closed


def apply(lib, root: Root, snap: dict) -> bool:
    """Index exactly the ready files (rows of the others leave), then queue hashing of the ones without a hash."""
    with lib._lock:
        if lib._closed or lib._scan['running'] or lib._act['running'] or lib._inbox_scanning:
            return False
        lib._inbox_scanning = True
    try:
        recs: list[dict] = []
        errors: list[str] = []
        complete = scan.scan_root(root, '', recs.append, errors, lib._shutdown, known=lib._index.get, only=snap)
        with lib._write_lock:
            if not _listed(lib, root):
                return False
            scan_id = lib._index.begin_scan([root.id])
            lib._index.upsert_files(recs, scan_id)
            if complete:
                lib._index.finish_root(root.id, scan_id)
        for e in errors:
            log.warning('Downloads inbox: %s', e)
        need = [r['key'] for r in recs if not lib._hash_ok(lib._index.get(r['key']) or {'size': None, 'mtime': None})]
        lib._inbox_applied = (frozenset(snap.items()), _rows_sig(lib))
        if need and not lib._closed:
            lib._hash.start(need)  # a move needs the hash, whatever hash_auto says; Civitai follows civitai_auto
        log.info('Downloads inbox: %d ready file(s) listed, %d to hash', len(recs), len(need))
        return True
    finally:
        with lib._lock:
            lib._inbox_scanning = False


# ------------------------------------------------------------------ suggestions

def target_root(lib) -> tuple:
    """(the ComfyUI source the inbox suggests, or None; why none)."""
    comfy = [r for r in lib._settings.roots if r.enabled and r.kind == 'comfyui']
    tid = lib._settings.inbox_target_root or ''
    if tid:
        r = next((r for r in comfy if r.id == tid), None)
        return r, '' if r else 'The ComfyUI folder chosen for the inbox is turned off or no longer listed: choose ' \
                               'another in Settings.'
    if len(comfy) == 1:
        return comfy[0], ''
    if comfy:
        return None, 'There are several ComfyUI folders: choose the one for the inbox in Settings.'
    return None, 'No ComfyUI folder is turned on: add one in Settings.'


def _diffusion_only(lib, rec: dict) -> bool:
    key = (rec['path'], rec['size'], rec['mtime'])
    cache = lib._inbox_tensor_cache
    if key not in cache:
        if len(cache) > 200:
            cache.clear()
        cache[key] = headers.diffusion_only(rec['path'], rec['format'])
    return cache[key]


def suggest_kind(lib, rec: dict) -> tuple:
    """(ComfyUI kind folder or '', 'civitai' | 'header' | '')."""
    civ = rec.get('civitai') or {}
    ctype = str(civ.get('type') or '').lower().replace(' ', '')
    kind, src = CIVITAI_KINDS.get(ctype, ''), 'civitai'
    if not kind:
        kind, src = HEADER_KINDS.get(rec.get('kind') or '', ''), 'header'
    if not kind:
        return '', ''
    if kind == 'checkpoints' and _diffusion_only(lib, rec):
        kind = 'diffusion_models'
    return kind, src


def _records(lib) -> tuple:
    records, by_key = lib._assemble()
    return records, by_key


def inbox_list(lib) -> list[dict]:
    root, poller = lib._inbox_root_obj, lib._inbox_poller
    if root is None or poller is None:
        return []
    records, by_key = _records(lib)
    queued, current = lib._hash.queued_keys(), lib._hash.current_key()
    by_sha: dict[str, list] = {}
    for r in records:
        if r['root_id'] != ROOT_ID and r['sha256'] and r['hash_state'] == 'done':
            by_sha.setdefault(r['sha256'], []).append(r)
    target, target_why = target_root(lib)
    out = []
    for rec in records:
        if rec['root_id'] != ROOT_ID or not poller.is_ready(rec['path'], rec['size'], rec['mtime']):
            continue
        rec = lib._overlay(rec, queued, current)
        done = rec['hash_state'] == 'done' and bool(rec['sha256'])
        have = [{'key': o['key'], 'path': o['path'], 'root_label': o['root_label']}
                for o in by_sha.get(rec['sha256'], []) if done]
        kind, src = suggest_kind(lib, rec)
        try:
            found, shared = fsops.side_files(rec['path'])
            side = [os.path.basename(p) for p, _ in found]
        except fsops.OpError:
            side, shared = [], ''
        unfinished = not rec['header_ok']
        civ = rec.get('civitai')
        why = ''
        if unfinished:
            why = 'It may be an unfinished download (%s).' % (rec['error'] or 'the header cannot be read')
        elif have:
            why = 'You have this file already: %s.' % have[0]['path']
        elif not done:
            why = 'Not hashed yet.' if rec['hash_state'] in ('none', 'queued', 'hashing') else \
                'It could not be hashed: %s' % (rec.get('hash_error') or rec['hash_state'])
        elif not kind:
            why = 'The kind of model is not known: choose the folder.'
        elif target is None:
            why = target_why
        out.append({
            'key': rec['key'], 'name': rec['name'], 'path': rec['path'], 'size': rec['size'], 'mtime': rec['mtime'],
            'kind': rec['kind'], 'format': rec['format'],
            'base_model': rec['base_model'] or ((civ or {}).get('base_model') or ''),
            'civitai': ({k: civ.get(k) for k in ('model', 'version', 'type', 'base_model', 'url')} if civ else None),
            'hash_state': rec['hash_state'], 'sha256': rec['sha256'] or '',
            'suggest_kind': kind, 'suggest_from': src,
            'suggest_root_id': target.id if (target is not None and kind) else '',
            'suggest_root_label': target.label if (target is not None and kind) else '',
            'suggest_folder': kind if target is not None else '',
            'side_files': side, 'shared': shared,
            'already_have': have, 'maybe_unfinished': unfinished,
            'ticked_by_default': not why, 'why_not_ticked': why,
        })
    out.sort(key=lambda x: x['name'].lower())
    return out


def inbox_waiting(lib) -> list[dict]:
    poller = lib._inbox_poller
    return [dict(w) for w in poller.waiting] if poller is not None else []


def status(lib) -> dict:
    root, poller = lib._inbox_root_obj, lib._inbox_poller
    t = lib._inbox_thread
    return {'on': root is not None, 'path': root.path if root else (lib._settings.inbox_path or ''),
            'polling': bool(t is not None and t.is_alive()),
            'last_poll': poller.last_poll if poller else None,
            'ready': len(poller.ready) if poller else 0, 'waiting': len(poller.waiting) if poller else 0,
            'scanning': bool(lib._inbox_scanning),
            'error': (poller.error if poller and poller.error else '') or lib._inbox_error}


# ------------------------------------------------------------------ moving: one plan, one confirm, one worker

def _model_file(info: dict) -> dict:
    return next((f for f in info.get('files') or [] if f.get('model')), (info.get('files') or [{}])[0])


def _ready_row(lib, key: str) -> tuple:
    """(row, '') or (None, why not)."""
    row = lib._index.get(key or '')
    if row is None or row['root_id'] != ROOT_ID:
        return None, 'That file is not in the Downloads inbox any more.'
    poller = lib._inbox_poller
    if poller is None or not poller.is_ready(row['path'], row['size'], row['mtime']):
        return None, 'It is not a finished download right now: wait until it has been unchanged for a minute.'
    return row, ''


def plan(lib, items) -> tuple:
    """(answer, entries): see the contract. Blocks (dry runs, WSL free space): call it off the UI loop."""
    lib._refuse_if_inert()
    items = [dict(i) for i in (items or []) if isinstance(i, dict)]
    if not items:
        raise ValueError('Choose at least one file.')
    if lib._inbox_root_obj is None:
        raise ValueError('The Downloads inbox is off.')
    _records_all, by_key = _records(lib)
    have_sha = {}
    for r in _records_all:
        if r['root_id'] != ROOT_ID and r['sha256'] and r['hash_state'] == 'done':
            have_sha.setdefault(r['sha256'], r['path'])
    out, entries = [], []
    seen_keys, targets = set(), set()
    free: dict[str, object] = {}
    used: dict[str, int] = {}
    total = 0
    any_cross = False
    for it in items:
        key, rid, folder = str(it.get('key') or ''), str(it.get('root_id') or ''), str(it.get('folder') or '')
        row = lib._index.get(key)
        e = {'key': key, 'name': row['name'] if row else '', 'path': row['path'] if row else '', 'size': 0,
             'root_id': rid, 'folder': folder, 'target': '', 'cross': False, 'files': [], 'refusal': '',
             'warnings': [], 'included': False}
        out.append(e)
        try:
            if key in seen_keys:
                raise ValueError('This file is listed twice.')
            seen_keys.add(key)
            row, why = _ready_row(lib, key)
            if why:
                raise ValueError(why)
            if not lib._hash_ok(row):
                raise ValueError('Wait until it is hashed: the move checks the file against its hash.')
            rec = by_key.get(key) or {}
            if not row['header_ok']:
                raise ValueError('It may be an unfinished download (%s): it is not moved.'
                                 % (row.get('error') or 'the header cannot be read'))
            if row['sha256'] in have_sha:
                raise ValueError('You have this file already (%s): nothing to move. Move it to Holding instead.'
                                 % have_sha[row['sha256']])
            dest = lib._root_by_id(rid)
            if dest is None or not dest.enabled or dest.kind in ('hf_cache', INBOX_KIND):
                raise ValueError('Choose a source that is turned on.' if dest is None or not dest.enabled
                                 or dest.kind == 'hf_cache' else 'Files cannot be moved into the Downloads inbox.')
            info = lib._plan('move', key=key, root_id=rid, folder=folder)
            tnorm = (info['dest'].side, _norm(info['target']) if info['dest'].side == 'win' else info['target'])
            if tnorm in targets:
                raise ValueError('Another file of this list goes to the same name in that folder.')
            size = sum(int(f['size'] or 0) for f in info['files'])
            if info['cross']:
                d = info['dest']
                if d.id not in free:
                    try:
                        free[d.id] = int(lib._op(d.side, {'op': 'free', 'path': d.path,
                                                          'roots': lib._action_roots(d.side)})['free'])
                    except OpFailed as err:
                        free[d.id] = err
                got = free[d.id]
                if isinstance(got, OpFailed):
                    raise OpFailed(got.code, 'The free space in %s could not be read: %s' % (d.label, got.message))
                if got < used.get(d.id, 0) + size + fsops.FREE_MARGIN:
                    raise OpFailed('nospace', 'Not enough free space in %s for this file and the ones before it in '
                                              'the list (plus 1 GiB).' % d.label)
                used[d.id] = used.get(d.id, 0) + size
                any_cross = True
            targets.add(tnorm)
        except (ValueError, OpFailed) as err:
            e['refusal'] = getattr(err, 'message', None) or str(err)
            continue
        e.update(size=size, target=info['target'], cross=bool(info['cross']), included=True,
                 files=[{'path': f['path'], 'size': f['size'], 'model': f['model']} for f in info['files']],
                 warnings=list(info.get('warnings') or []))
        total += size
        item = {'key': key, 'name': row['name'], 'path': row['path'], 'root_id': rid, 'folder': folder,
                'sha256': row['sha256'], 'target': info['target'], 'cross': bool(info['cross']),
                'shared': info.get('shared') or '', 'kind': rec.get('kind') or ''}
        entries.append({'item': item, 'info': info})
    warnings = []
    if any_cross:
        drive = ntpath.splitdrive(lib._inbox_root_obj.path)[0] or 'its drive'
        warnings.append('The originals go to the holding folder after each copy is verified: the space in Downloads '
                        '(%s) is freed only when the holding folder is emptied.' % drive)
    answer = {'items': out, 'included': len(entries), 'refused': len(out) - len(entries), 'total_bytes': total,
              'warnings': warnings, 'fingerprint': fingerprint(entries)}
    return answer, entries


def plan_moves(lib, items) -> dict:
    """The plan's answer only (Library.inbox_plan_moves)."""
    return plan(lib, items)[0]


def _file_sig(info: dict) -> list:
    return [[f.get('path'), f.get('size'), f.get('ident'), bool(f.get('model'))] for f in info.get('files') or []]


def fingerprint(entries: list) -> str:
    """Over what the user confirms: per file its key, target source and folder, target path, cross, SHA-256 and every
    file of its plan with size and identity. Not the copy's op_id or partial names (new at every plan)."""
    data = [[e['item']['key'], e['item']['root_id'], e['item']['folder'], e['info']['target'],
             bool(e['info']['cross']), e['item']['sha256'], _file_sig(e['info'])] for e in entries]
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode('utf-8')).hexdigest()


def move_many(lib, items, fingerprint_: str | None) -> None:
    from .service import PlanChanged
    lib._refuse_if_inert()
    if not fingerprint_:
        raise ValueError('Confirm the plan first: moving needs the fingerprint of the plan you were shown.')
    lib._check_idle()
    answer, entries = plan(lib, items)
    if answer['fingerprint'] != fingerprint_:
        raise PlanChanged()
    if not entries:
        raise ValueError('None of these files can be moved.')
    bid = os.urandom(6).hex()
    if not lib._take_slot(OP, '%d file%s' % (len(entries), '' if len(entries) == 1 else 's')):
        lib._check_idle()
        raise ValueError('Another file action is running: wait for it to finish.')
    with lib._lock:
        lib._act.update(batch_done=0, batch_total=len(entries))
    t = threading.Thread(target=run_moves, args=(lib, bid, entries), name='ml-action', daemon=True)
    lib._act_thread = t
    t.start()


def _changed(confirmed: dict, now: dict, item: dict) -> str:
    """Why the plan made now is not the confirmed one ('' = it is)."""
    if now.get('target') != confirmed.get('target') or bool(now.get('cross')) != bool(confirmed.get('cross')):
        return 'its target changed since you looked.'
    if now['row'].get('sha256') != item['sha256'] or now['row'].get('path') != item['path']:
        return 'it changed since you looked.'
    a, b = _model_file(confirmed), _model_file(now)
    if [a.get('path'), a.get('size'), a.get('ident')] != [b.get('path'), b.get('size'), b.get('ident')]:
        return 'it changed since you looked.'
    if item.get('shared'):
        # the side files were shared with a same-stem model (also listed): once that one moved, the side files that
        # are this file's alone go with it
        return ''
    if _file_sig(confirmed) != _file_sig(now):
        return 'its side files changed since you looked.'
    return ''


def _set_kind(lib, key: str, folder: str) -> None:
    """After a move: the row's kind follows its new ComfyUI model-type folder."""
    first = (folder or '').replace('\\', '/').split('/')[0].lower()
    kind = headers.FOLDER_KINDS.get(first)
    if kind and key:
        try:
            lib._index.set_kind(key, kind)
        except Exception:
            log.exception('could not set the kind of %s', key)


def run_moves(lib, bid: str, entries: list) -> None:
    """The worker: per file in order, stop on Cancel or closing (between files), the file still ready, planned again
    (it must be the confirmed one), then the single-action body (_run_one). The first failure stops; files already
    moved stay moved."""
    total = len(entries)
    done: list = []
    ok, message, code = True, '', ''
    lib._current_batch = bid
    lib._log_action({'event': 'start', 'action': bid, 'op': OP, 'kind': OP, 'side': 'win',
                     'paths': [e['item']['path'] for e in entries],
                     'sizes': [sum(int(f['size'] or 0) for f in e['info']['files']) for e in entries],
                     'target': '', 'targets': [e['info']['target'] for e in entries], 'partials': [], 'entries': []})
    try:
        for i, e in enumerate(entries):
            item = e['item']
            if lib._shutdown.is_set():
                ok, code, message = False, 'cancelled', 'Stopped: the app is closing.'
                break
            if lib._act_cancel.is_set():
                ok, code, message = False, 'cancelled', 'Cancelled.'
                break
            with lib._lock:
                lib._act.update(name=item['name'], batch_done=i, phase='')
            _row, why = _ready_row(lib, item['key'])
            if not why:
                try:
                    info = lib._plan('move', key=item['key'], root_id=item['root_id'], folder=item['folder'])
                    why = _changed(e['info'], info, item)
                except (ValueError, OpFailed) as err:
                    code = getattr(err, 'code', '') or 'changed'
                    why = getattr(err, 'message', None) or str(err)
            if why:
                ok, code = False, code or 'changed'
                message = '%s was not moved: %s' % (item['path'], why)
                break
            if lib._shutdown.is_set():
                ok, code, message = False, 'cancelled', 'Stopped: the app is closing.'
                break

            def still_allowed(key=item['key']) -> None:
                if lib._shutdown.is_set():
                    raise OpFailed('cancelled', 'Stopped: the app is closing.')
                _r, why_now = _ready_row(lib, key)
                if not why_now:
                    why_now = lib._refusal(_r)
                if why_now:
                    raise OpFailed('changed', why_now)

            one_ok, one_msg, one_code, result = lib._run_one(info, batch=bid, before=still_allowed)
            if not one_ok:
                ok, code = False, one_code or 'os'
                message = '%s was not moved: %s' % (item['path'], one_msg)
                break
            _set_kind(lib, (result or {}).get('key') or '', item['folder'])
            done.append({'name': item['name'], 'path': item['path'], 'key': item['key'],
                         'to': (result or {}).get('path') or item['target']})
            with lib._lock:
                lib._act['batch_done'] = i + 1
        else:
            message = 'Moved %d file%s from Downloads.' % (len(done), '' if len(done) == 1 else 's')
    except Exception as err:
        log.exception('the inbox move %s failed', bid)
        ok, code, message = False, 'os', str(err) or 'The move failed.'
    finally:
        if not ok and done:
            message += ' %d file%s moved before this stay moved.' % (len(done), '' if len(done) == 1 else 's')
        done_keys = {x['key'] for x in done}
        not_done = [{'name': e['item']['name'], 'path': e['item']['path'], 'key': e['item']['key']}
                    for e in entries if e['item']['key'] not in done_keys]
        lib._log_action({'event': 'end', 'action': bid, 'op': OP, 'ok': ok, 'code': code, 'message': message,
                         'result': {'done': done, 'not_done': not_done}})
        lib._current_aid = None
        lib._current_batch = None
        (log.info if ok else log.warning)('inbox move %s %s: %s', bid, 'done' if ok else 'stopped', message)
        with lib._lock:
            lib._act.update(running=False, phase='', message=message if ok else '', error='' if ok else message,
                            error_code=code,
                            last={'op': OP, 'ok': ok, 'code': code, 'message': message, 'time': time.time(),
                                  'done': done, 'not_done': not_done, 'total': total, 'key': None, 'from_key': None})
            lib._act.pop('batch_done', None)
            lib._act.pop('batch_total', None)
        lib._inbox_wake.set()  # look at the folder again soon: the moved files are gone from it
        lib._start_pickle_check()
        lib._release_index()
