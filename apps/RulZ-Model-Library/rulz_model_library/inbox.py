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
import posixpath
import re
import stat
import threading
import time

from . import fsops, headers, scan, workflows, wslhost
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
                'upscaler': 'upscale_models', 'embedding': 'embeddings',
                # 0.18.0: a header never says these, only the user does
                'style_model': 'style_models', 'model_patch': 'model_patches',
                'latent_upscaler': 'latent_upscale_models', 'audio_encoder': 'audio_encoders',
                'hypernetwork': 'hypernetworks', 'gligen': 'gligen', 'photomaker': 'photomaker',
                'ipadapter': 'ipadapter'}

MAX_SUBFOLDERS = 4  # a workflow's model name with more folders than this is not used as a destination
NEEDED_SHOWN = 10  # an inbox row names at most this many workflows per list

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


class Unresolvable(ValueError):
    """A folder whose real location cannot be told."""


def _forms(path: str) -> set:
    """A Windows folder as written and where it really leads (links and junctions resolved), both normalized.
    Unresolvable when the real location cannot be told."""
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError) as e:
        raise Unresolvable('The real location of %s cannot be told (%s).' % (path, e))
    return {_norm(path), _norm(real)}


def _win_form(lib, side: str, path: str) -> str:
    """A source or folder as a normalized Windows path ('' for a WSL folder outside /mnt/<d>)."""
    if side == 'win':
        return _norm(path)
    try:
        w = lib._mnt_to_win(path)
    except Exception:  # noqa: BLE001
        w = ''
    return _norm(w) if w else ''


def _other_forms(lib, side: str, path: str) -> set:
    """Every form of a source, workflow or holding folder to compare with the inbox: as written and resolved (a WSL
    folder under /mnt/<d> by its Windows form). A folder that cannot be resolved is compared as written."""
    w = _win_form(lib, side, path)
    if not w:
        return set()
    try:
        return _forms(w)
    except Unresolvable:
        return {w}


def _overlap_any(mine: set, others: set) -> str:
    """The first overlap of any form with any other ('same' before 'inside' before 'contains'), '' for none."""
    found = {_overlap(a, b) for a in mine for b in others} - {''}
    for how in ('same', 'inside', 'contains'):
        if how in found:
            return how
    return ''


def check_path(lib, path: str, must_exist: bool = True) -> str:
    """The inbox folder as it is stored (normalized, as written), or ValueError with the refusal. Every comparison is
    made both as written and where the folder really leads (links and junctions resolved): an inbox that is a
    junction into a source is refused like the source itself. See the contract."""
    path = (path or '').strip()
    if not path:
        raise ValueError('Choose a folder.')
    drive, rest = ntpath.splitdrive(path)
    if len(drive) != 2 or drive[1] != ':' or not rest.startswith(('\\', '/')):
        raise ValueError('Give the inbox as a full Windows folder path, like C:\\Users\\me\\Downloads.')
    path = os.path.normpath(path)
    try:
        mine = _forms(path)
    except Unresolvable as e:
        raise ValueError('%s It cannot be the inbox.' % e)
    for form in sorted(mine):
        if os.path.splitdrive(form)[1] in ('\\', '/', ''):
            raise ValueError('A whole drive cannot be the inbox: choose a folder.')
        why = test_guard(form)
        if why:
            raise ValueError(why)
        if any(seg.lower() == fsops.HOLDING_NAME for seg in form.split(os.sep)):
            raise ValueError('A holding folder cannot be the inbox.')
        if headers.under_backup(form):  # 0.16.0
            raise ValueError('A backup folder cannot be the inbox.')
    if must_exist and not os.path.isdir(path):
        raise ValueError('That folder does not exist: %s' % path)
    override = lib._holding_override('win')
    if override and _overlap_any(mine, _other_forms(lib, 'win', override)):
        raise ValueError('The inbox cannot overlap the holding folder (%s).' % override)
    for r in lib._settings.roots:
        how = _overlap_any(mine, _other_forms(lib, r.side, r.path))
        if how == 'same':
            raise ValueError('That folder is a source already (%s): it cannot be the inbox too.' % r.label)
        if how == 'inside':
            raise ValueError('That folder is inside %s, which is scanned: it cannot be the inbox.' % r.label)
        if how == 'contains':
            raise ValueError('That folder contains %s, which is scanned: it cannot be the inbox.' % r.label)
    for f in lib._settings.workflow_folders:
        if _overlap_any(mine, _other_forms(lib, f.side, f.path)):
            raise ValueError('That folder overlaps the workflow folder %s: it cannot be the inbox.' % f.label)
    if _overlap_any(mine, _other_forms(lib, 'win', str(lib._dir))):
        raise ValueError("That folder overlaps the app's own data folder: it cannot be the inbox.")
    if os.path.lexists(path) and not fsops._plain_dir(path):
        # after the overlap checks (their messages say more); a link to a harmless folder is refused too, as the
        # holding folder refuses one: give the real folder
        raise ValueError('That folder is a link or junction (or another reparse point): give the real folder it '
                         'leads to instead.')
    return path


def overlap_refusal(lib, side: str, path: str, what: str = 'That folder') -> str:
    """Why a new source or workflow folder cannot be added because of the inbox ('' = it can). Compared as written
    and resolved, both sides; a new folder whose real location cannot be told is refused while the inbox is on."""
    # the inbox in use and the one in the settings (set_inbox saves before configure takes it up: both count)
    inboxes = {p for p in ((lib._inbox_root_obj.path if lib._inbox_root_obj is not None else ''),
                           getattr(lib._settings, 'inbox_path', '') or '') if p}
    if not inboxes:
        return ''
    w = _win_form(lib, side, path)
    if not w:
        return ''
    try:
        new = _forms(w)
    except Unresolvable as e:
        return '%s Turn the Downloads inbox off first, or choose another folder.' % e
    others: set = set()
    for p in inboxes:
        others |= _other_forms(lib, 'win', p)
    how = _overlap_any(new, others)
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
                lst = os.lstat(p)
                if stat.S_ISLNK(lst.st_mode) or fsops._is_reparse(lst):
                    continue  # links, junctions and cloud placeholders (OneDrive) are never candidates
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
            if reason in ('partial', 'empty', 'download') or active:
                # the minute starts only once nothing is writing (aria2 pre-allocates the full size and keeps it
                # steady beside its .aria2 file; a file in its first minute shown as 'changing' earns no time
                # either while another download in the folder is active)
                state[p] = (size, mtime_ns, now)
                since = now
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

    def forget(self, path: str) -> None:
        """The file is not finished after all: it needs STABLE_SECONDS again from the next poll."""
        self.ready.pop(path, None)
        self.state.pop(path, None)

    def look(self) -> dict | None:
        """One listing of the folder now, for fresh_problem: the lower-case names and whether a browser download
        (.crdownload / .part) differs from the last poll. None when the folder cannot be listed. One call serves
        any number of files (Hash all, the pickle check, Civitai)."""
        try:
            names = os.listdir(self.path)
        except OSError:
            return None
        active = False
        for n in names:
            if n.lower().endswith(WATCH_EXTS):
                try:
                    w = os.stat(os.path.join(self.path, n))
                except OSError:
                    continue
                if self.watch.get(n) != (w.st_size, w.st_mtime_ns):
                    active = True
                    break
        return {'lower': {n.lower() for n in names}, 'active': active}

    def fresh_problem(self, path: str, look: dict | None = None) -> str:
        """Look at a ready file again now, between polls: '' when it is still exactly as the poll found it, else why
        not (and it is not ready any more). One lstat and one stat of the file, plus `look` (made here when not
        given). Checked before a plan, right before each move, and before anything acts on an inbox row."""
        snap = self.ready.get(path)
        if snap is None:
            return 'It is not a finished download right now: wait until it has been unchanged for a minute.'
        look = self.look() if look is None else look
        why = ''
        try:
            if look is None:
                raise OSError('the folder cannot be listed')
            lst = os.lstat(path)
            st = os.stat(path)
        except OSError:
            why = 'It is not in the Downloads folder any more.'
        else:
            low = os.path.basename(path).lower()
            stem = os.path.splitext(low)[0]
            if stat.S_ISLNK(lst.st_mode) or fsops._is_reparse(lst):
                why = 'It is a link or a cloud placeholder now, not a downloaded file.'
            elif (st.st_size, st.st_mtime_ns) != tuple(snap):
                why = 'It started downloading again: it changed since it was found finished.'
            elif stem.endswith(PARTIAL_EXTS) or any(low + x in look['lower'] for x in PARTIAL_EXTS):
                why = 'It started downloading again: a partial download file for it is there now.'
            elif look['active']:
                why = 'Another download in the Downloads folder is being written now: wait for it.'
        if why:
            self.forget(path)
        return why


UNPROVEN_REFUSAL = ('This file in the Downloads inbox may be an unfinished download (%s): it is not moved or renamed '
                    'here. Move it by hand if you know it is complete.')
UNPROVEN_DELETE_WARNING = 'This file in the Downloads inbox may still be downloading: its format does not show that ' \
                          'the whole file is there.'


def unproven(row: dict | None) -> bool:
    """An inbox row whose format does not prove it whole (header_ok False, headers.inbox_unfinished): no Move or
    Rename, never hashed; Delete (to Holding, no hash) is allowed with a warning."""
    return bool(row and row.get('root_id') == ROOT_ID and not row.get('header_ok'))


def no_hash(lib, row: dict | None, look=None) -> bool:
    """An inbox row that is not hashed: not ready now, or maybe unfinished (its format does not prove it whole)."""
    if row and row.get('root_id') == ROOT_ID and not row.get('header_ok'):
        return True
    return not_ready(lib, row, look)


class Look:
    """One folder listing shared by many not_ready calls (made at the first inbox row that needs it)."""

    def __init__(self):
        self.done, self.value = False, None


def not_ready(lib, row: dict | None, look=None, quick: bool = False) -> bool:
    """An inbox row whose file is not ready now: not in the latest poll's ready set with the same size and mtime, or
    changed since (Poller.fresh_problem: lstat/stat of the file, partials, active downloads). Such a row stays in the
    index with its hash, but nothing acts on it: no action, no hashing, no pickle check, no Civitai lookup. `look`
    (a Look) lets one listing of the folder serve a whole pass over many rows. quick: only what the latest poll found,
    without a look at the folder."""
    if not row or row.get('root_id') != ROOT_ID:
        return False
    poller = lib._inbox_poller
    if poller is None or not poller.is_ready(row['path'], row['size'], row['mtime']):
        return True
    if quick:
        return False
    if look is None:
        return bool(poller.fresh_problem(row['path']))
    if not look.done:
        look.done, look.value = True, poller.look()
    if look.value is None:
        return True
    return bool(poller.fresh_problem(row['path'], look.value))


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
    Called at start and after the inbox setting changed. Under lib._inbox_cfg_lock (with set_inbox and close): the
    running poller thread is kept across a folder change (each tick reads the current root and poller, and a scan of
    the old folder is dropped by apply's _listed check); it is stopped only when the inbox goes off, and never a
    second one is started while one lives."""
    with lib._inbox_cfg_lock:
        _configure(lib)


def _configure(lib) -> None:
    root, err = effective_root(lib)
    with lib._lock:
        lib._inbox_root_obj = root
        lib._inbox_error = err
        lib._inbox_poller = None
        lib._inbox_applied = None
    if err:
        log.warning('%s', err)
    if root is None:
        stop_thread(lib)
    if lib._inert or lib._index_damaged:
        return
    from . import repairs  # it imports this module
    want = root.path if root is not None else ''
    try:
        stored = lib._index.get_meta('inbox_path')
        if (stored or '') != want or (not want and lib._index.has_rows(ROOT_ID)):
            with lib._write_lock:
                gone = lib._index.delete_root(ROOT_ID, keep=repairs.keep_keys(lib))
                lib._index.set_meta('inbox_path', want)
            if gone:
                log.info('Downloads inbox is now %s (was %s): dropped %d inbox rows', want or 'off', stored, gone)
    except Exception:
        log.exception('could not update the inbox rows')
    if root is not None:
        with lib._lock:
            if lib._closed:  # checked with _closed under the same locks close() takes before stopping the thread
                return
            lib._inbox_poller = Poller(root.path, lib._inbox_clock())
        if not os.environ.get(fsops.TEST_ROOT_ENV) or lib.INBOX_THREAD_IN_TESTS:
            start_thread(lib)
        lib._inbox_wake.set()


def drop_rows_when_off(lib) -> None:
    """The rows an open repair kept although the inbox is off go when that repair ends."""
    if lib._inbox_root_obj is None:
        from . import repairs
        with lib._write_lock:
            lib._index.delete_root(ROOT_ID, keep=repairs.keep_keys(lib))


def thread_alive(lib) -> bool:
    t = lib._inbox_thread
    return t is not None and t.is_alive()


def start_thread(lib) -> bool:
    """Start the poller thread unless one lives (it then goes on with the new root). False when the living one was
    told to stop and has not ended yet: no second one is started."""
    with lib._inbox_cfg_lock:
        t = lib._inbox_thread
        if t is not None and t.is_alive():
            stop = lib._inbox_stop
            return not (stop is not None and stop.is_set())
        with lib._lock:
            if lib._closed:
                return False
        stop = threading.Event()
        lib._inbox_stop = stop
        t = threading.Thread(target=_loop, args=(lib, stop), name='ml-inbox', daemon=True)
        lib._inbox_thread = t
        t.start()
        return True


STOP_WAIT = 10.0  # seconds stop_thread waits for the poller thread


def stop_thread(lib, timeout: float | None = None) -> bool:
    """Tell the poller thread to stop and wait for it. True when it has ended; the handle is kept while it lives
    (close() then keeps the index open, and no second thread starts). A tick in progress ends at its next file when
    the app closes (the inbox scan watches lib._shutdown); a header read is bounded (100 MB safetensors header, 16 MB
    GGUF key budget, a zip's central directory)."""
    timeout = STOP_WAIT if timeout is None else timeout
    with lib._inbox_cfg_lock:
        t, stop = lib._inbox_thread, lib._inbox_stop
        if stop is not None:
            stop.set()
        lib._inbox_wake.set()
        if t is None:
            return True
        if t is not threading.current_thread() and t.ident is not None:
            t.join(timeout)
        if t.is_alive():
            log.warning('the Downloads inbox check did not end in %.0f s', timeout)
            return False
        lib._inbox_thread = None
        return True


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
    """Index exactly the ready files (rows of the others leave, but not the file of an open repair), then queue hashing
    of the ones without a hash."""
    from . import repairs  # it imports this module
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
                lib._index.finish_root(root.id, scan_id, keep=repairs.keep_keys(lib))
        if lib._repairs:  # as after a scan of the other sources
            repairs.after_scan(lib, {root.id} if complete else set())
        for e in errors:
            log.warning('Downloads inbox: %s', e)
        # a file that may be unfinished (header_ok False) is not hashed: it is never moved from the inbox, and
        # hashing it would read a file that may still be growing
        need = [r['key'] for r in recs if r['header_ok']
                and not lib._hash_ok(lib._index.get(r['key']) or {'size': None, 'mtime': None})]
        lib._inbox_applied = (frozenset(snap.items()), _rows_sig(lib))
        lib._files_changed()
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
    return None, 'No detected ComfyUI folder is turned on. In Settings, under Folders to scan, turn it on or press ' \
                 'Detect folders (a folder you added by hand cannot be used here).'


_CACHE_LOCK = threading.Lock()
_TENSOR_CACHE_MAX = 5000  # three booleans per file; far above what one inbox lists (each list asks for all of them)


def _tensor_facts(lib, rec: dict) -> dict:
    """headers.tensor_facts, cached per (path, size, mtime). A concurrent inbox_list may clear the cache: the value
    read or computed here is the one returned."""
    key = (rec['path'], rec['size'], rec['mtime'])
    cache = lib._inbox_tensor_cache
    with _CACHE_LOCK:
        got = cache.get(key)
    if got is not None:
        return got
    got = headers.tensor_facts(rec['path'], rec['format'])  # outside the lock: it reads the file's header
    with _CACHE_LOCK:
        if len(cache) > _TENSOR_CACHE_MAX:
            cache.clear()
        cache[key] = got
    return got


def suggest_kind(lib, rec: dict) -> tuple:
    """(ComfyUI kind folder or '', 'you' | 'civitai' | 'header' | ''). 0.18.0: a kind the user set decides, as it is
    (one without a folder here gives no suggestion). Then a Civitai type, when Civitai knows the file; a
    Civitai type that has no folder here (MotionModule, Hypernetwork, Other, ...) gives no suggestion at all, not a
    guess from the header. The Library's own kind (classify) is left as it is: only the suggestion reads the tensor
    names again, so a file with ss_* metadata but diffusion tensors and no LoRA marker is not suggested as a LoRA."""
    if rec.get('kind_from') == 'you':
        kind = HEADER_KINDS.get(rec.get('kind') or '', '')
        return kind, 'you' if kind else ''
    civ = rec.get('civitai') or {}
    ctype = str(civ.get('type') or '').lower().replace(' ', '')
    if ctype:
        kind, src = CIVITAI_KINDS.get(ctype, ''), 'civitai'
        if not kind:
            return '', ''
    else:
        src = 'header'
        hk = rec.get('kind') or ''
        if hk == 'lora' and rec.get('format') in ('safetensors', 'sft'):
            facts = _tensor_facts(lib, rec)
            if not facts['lora'] and facts['diffusion']:
                hk = 'checkpoint'
        kind = HEADER_KINDS.get(hk, '')
    if not kind:
        return '', ''
    if kind == 'checkpoints' and _tensor_facts(lib, rec)['diffusion_only']:
        kind = 'diffusion_models'
    return kind, src


def ref_folder(name, directory):
    """The folder, as parts, that a workflow's model name asks for below a ComfyUI models folder: `directory` (only
    when it is one of ComfyUI's, workflows.MODEL_DIRS) and the name's own subfolders. None when the name, as written
    (before workflows.clean_name drops a leading slash), could lead out of that folder, into one the scan skips, or is
    not a name both Windows and Linux take: the folder is then not used."""
    if not isinstance(name, str) or name.startswith(('/', '\\')) or re.match(r'[A-Za-z]:', name):
        return None
    parts = re.split(r'[\\/]', name)
    while len(parts) > 1 and parts[0] == '.':
        parts.pop(0)
    if len(parts) - 1 > MAX_SUBFOLDERS:
        return None
    try:
        for p in parts:
            p.encode('utf-8')  # a lone surrogate from the JSON
            fsops.check_segment(p)  # also refuses '', '.' and '..'
    except (fsops.OpError, ValueError):  # ValueError: UnicodeEncodeError too
        return None
    subs = parts[:-1]
    if any(p.lower() in headers.SKIP_DIRS or p.lower().startswith('.venv') or headers.in_backup(p) for p in subs):
        return None
    return ([directory] if directory in workflows.MODEL_DIRS else []) + subs


def _titles(flows: dict) -> list:
    """The workflow titles of {(side, path): title}, sorted."""
    return sorted(flows.values(), key=lambda t: (t.lower(), t))


def _needed(groups: list, file_name: str, kind: str, side: str) -> tuple:
    """What the workflows that miss a model of this file name (Library._unmet entries) ask for: (the row's needed_*
    fields, the folder parts to suggest or None). kind: the suggested kind folder of the file ('' = not known), used
    for a ref that gives no folder; side: of the target folder ('' = none), Windows folders differ not by case. A
    folder is returned only when all of them agree and at least one of them said something about it."""
    flows: dict = {}
    folders: dict = {}  # what makes two folders the same -> [parts, {(side, path): title}, said by a workflow]
    unsafe = False
    spellings: set = set()  # how the workflows write the file's name
    for g in groups:
        mine = {(w['side'], w['path']): w['workflow'] for w in g['workflows']}
        flows.update(mine)
        spellings.add(workflows.clean_name(g['name']).rsplit('/', 1)[-1])
        parts = ref_folder(g['name'], g['directory'])
        if parts is None:
            unsafe = True
            continue
        said = bool(parts)
        if g['directory'] not in workflows.MODEL_DIRS:
            if not kind:
                continue
            parts = [kind] + parts
        rest = tuple(p.lower() if side == 'win' else p for p in parts[1:])
        got = folders.setdefault((headers.FOLDER_KINDS.get(parts[0], parts[0]), rest), [parts, {}, False])
        if got[0][0] in workflows.LEGACY_DIRS:
            got[0] = parts
        got[1].update(mine)
        got[2] = got[2] or said
    note = ''
    if unsafe:
        note = 'A workflow that needs it gives a folder name that could not be used.'
    elif side == 'wsl' and spellings - {file_name}:  # WSL tells names apart by their case
        if len(spellings) == 1:
            note = "On WSL, ComfyUI will only find it under the workflow's spelling: %s." % next(iter(spellings))
        else:
            note = 'The workflows spell the name differently: %s.' % ', '.join(sorted(spellings)[:NEEDED_SHOWN])
    differ = [{'folder': '/'.join(parts), 'workflows': _titles(who)[:NEEDED_SHOWN]}
              for parts, who, _said in folders.values()] if len(folders) > 1 else []
    differ.sort(key=lambda d: d['folder'].lower())
    one = next(iter(folders.values())) if len(folders) == 1 else None
    return ({'needed_by': _titles(flows)[:NEEDED_SHOWN], 'needed_total': len(flows), 'needed_folders': differ,
             'needed_note': note}, one[0] if one is not None and one[2] else None)


def _records(lib) -> tuple:
    records, by_key = lib._assemble()
    return records, by_key


def inbox_list(lib) -> list[dict]:
    root, poller = lib._inbox_root_obj, lib._inbox_poller
    if root is None or poller is None:
        return []
    needed: dict = {}  # file name (lower case) -> the missing models of that name
    # asked first: it may build the records, and then the call below gets the same ones (one view at a time)
    for g in lib._unmet():
        needed.setdefault(workflows.clean_name(g['name']).rsplit('/', 1)[-1].lower(), []).append(g)
    records, _ = _records(lib)
    queued, current = lib._hash.queued_keys(), lib._hash.current_key()
    wanted = {r['sha256'] for r in records if r['root_id'] == ROOT_ID and r['sha256']}
    listings: dict = {}  # folder -> its entries (None: cannot be read), for this list only
    by_sha: dict[str, list] = {}
    for r in records if wanted else []:
        if r['sha256'] in wanted and r['root_id'] != ROOT_ID and r['hash_state'] == 'done':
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
            folder = os.path.dirname(rec['path'])
            if folder not in listings:
                listings[folder] = None
                listings[folder] = fsops.FolderIndex(folder)
            found, shared = fsops.side_files(rec['path'], listings[folder]) if listings[folder] is not None else ([], '')
            side = [os.path.basename(p) for p, _ in found]
        except fsops.OpError:
            side, shared = [], ''
        unfinished = not rec['header_ok']
        civ = rec.get('civitai')
        need, parts = _needed(needed.get(rec['name'].lower(), []), rec['name'], kind,
                              target.side if target is not None else '')
        folder_kind = parts[0] if parts else kind
        why = ''
        if unfinished:
            why = 'It may be an unfinished download (%s).' % (rec['error'] or 'the header cannot be read')
        elif have:
            why = 'You have this file already: %s.' % have[0]['path']
        elif not done:
            why = 'Not hashed yet.' if rec['hash_state'] in ('none', 'queued', 'hashing') else \
                'It could not be hashed: %s' % (rec.get('hash_error') or rec['hash_state'])
        elif need['needed_folders'] and target is not None:
            why = 'The workflows that need it name different folders: choose one.'
        elif not folder_kind:
            why = 'The kind of model is not known: choose the folder.'
        elif target is None:
            why = target_why
        elif parts and not kind:
            why = 'The kind you set has no folder of its own: check the folder.' if rec.get('kind_from') == 'you' else \
                'Neither the file nor Civitai says what kind of model it is: check the folder.'
        elif parts and headers.FOLDER_KINDS.get(parts[0], parts[0]) != headers.FOLDER_KINDS.get(kind, kind):
            why = 'The workflows put it in %s, but %s it belongs in %s: check the folder.' \
                  % ('/'.join(parts), {'you': 'you say', 'civitai': 'Civitai says'}.get(src, 'the file says'), kind)
        out.append({
            'key': rec['key'], 'name': rec['name'], 'path': rec['path'], 'size': rec['size'], 'mtime': rec['mtime'],
            'kind': rec['kind'], 'format': rec['format'],
            'base_model': rec['base_model'] or ((civ or {}).get('base_model') or ''),
            'civitai': ({k: civ.get(k) for k in ('model', 'version', 'type', 'base_model', 'url')} if civ else None),
            'hash_state': rec['hash_state'], 'sha256': rec['sha256'] or '',
            'suggest_kind': folder_kind, 'suggest_from': 'workflow' if parts else src,
            'suggest_root_id': target.id if (target is not None and folder_kind) else '',
            'suggest_root_label': target.label if (target is not None and folder_kind) else '',
            'suggest_folder': ('/'.join(parts) if parts else kind) if target is not None else '',
            **need,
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


def _ready_row(lib, key: str, look=None) -> tuple:
    """(row, '') or (None, why not). look (a Look): one listing of the folder for a whole plan; without it the folder
    is looked at now."""
    row = lib._index.get(key or '')
    if row is None or row['root_id'] != ROOT_ID:
        return None, 'That file is not in the Downloads inbox any more.'
    poller = lib._inbox_poller
    if poller is None or not poller.is_ready(row['path'], row['size'], row['mtime']):
        return None, 'It is not a finished download right now: wait until it has been unchanged for a minute.'
    if look is not None and not look.done:
        look.done, look.value = True, poller.look()
    # the poll can be 30 s old: look again now (a listing that failed is tried again, and refuses when it fails again)
    why = poller.fresh_problem(row['path'], look.value if look is not None else None)
    if why:
        return None, why
    return row, ''


def _dest_space(lib, d, target: str, cache: dict) -> tuple:
    """(file system key, free bytes or OpFailed) for the folder a cross move writes into. The key is the side plus
    the device number of that folder (its nearest existing parent) as the side's own stat reports it; when that
    cannot be read, the folder itself (so nothing is summed that might not share a disk)."""
    pm = ntpath if d.side == 'win' else posixpath
    ddir = pm.dirname(target)
    roots = lib._action_roots(d.side)
    if ('dir', d.side, ddir) in cache:
        return cache[('dir', d.side, ddir)]
    fs = (d.side, 'dir', ddir)
    try:
        dev = (lib._op(d.side, {'op': 'stat', 'path': target, 'roots': roots, 'dev_of': [ddir]}).get('dev') or {})
        if ddir in dev:
            fs = (d.side, 'dev', dev[ddir])
    except OpFailed:
        pass
    if fs not in cache:
        try:
            cache[fs] = int(lib._op(d.side, {'op': 'free', 'path': ddir, 'roots': roots})['free'])
        except OpFailed as err:
            cache[fs] = err
    cache[('dir', d.side, ddir)] = (fs, cache[fs])
    return fs, cache[fs]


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
    look = Look()  # one for the plan; run_moves looks again right before each move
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
            row, why = _ready_row(lib, key, look)
            if why:
                raise ValueError(why)
            if not row['header_ok']:
                raise ValueError('It may be an unfinished download (%s): it is not moved.'
                                 % (row.get('error') or 'the header cannot be read'))
            if not lib._hash_ok(row):
                raise ValueError('Wait until it is hashed: the move checks the file against its hash.')
            rec = by_key.get(key) or {}
            if row['sha256'] in have_sha:
                raise ValueError('You have this file already (%s): nothing to move. Move it to Holding instead.'
                                 % have_sha[row['sha256']])
            why = _dest_problem(lib, rid)
            if why:
                raise ValueError(why)
            info = lib._plan('move', key=key, root_id=rid, folder=folder, look=look)
            tnorm = (info['dest'].side, _norm(info['target']) if info['dest'].side == 'win' else info['target'])
            if tnorm in targets:
                raise ValueError('Another file of this list goes to the same name in that folder.')
            size = sum(int(f['size'] or 0) for f in info['files'])
            if info['cross']:
                d = info['dest']
                # free space where the file goes (its folder), summed per file system: two sources on one disk
                # share its free space
                fs, got = _dest_space(lib, d, info['target'], free)
                if isinstance(got, OpFailed):
                    raise OpFailed(got.code, 'The free space in %s could not be read: %s' % (d.label, got.message))
                if got < used.get(fs, 0) + size + fsops.FREE_MARGIN:
                    raise OpFailed('nospace', 'Not enough free space in %s for this file and the ones before it in '
                                              'the list that go to the same disk (plus 1 GiB).' % d.label)
                used[fs] = used.get(fs, 0) + size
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
        if item['shared']:
            # the side files stay with neither model while both are here: bind the ones this file takes once the
            # same-stem model has moved earlier in this batch (see _changed)
            item['shared_with_key'] = 'win:' + os.path.join(os.path.dirname(row['path']), item['shared'])
            item['shared_sides'] = _stem_side_files(row['path'])
        entries.append({'item': item, 'info': info})
    warnings = []
    if any_cross:
        drive = ntpath.splitdrive(lib._inbox_root_obj.path)[0] or 'its drive'
        warnings.append('The originals go to the holding folder after each copy is verified: the space in Downloads '
                        '(%s) is freed only when the holding folder is emptied.' % drive)
    onto_wsl = [e['info'] for e in entries if lib._onto_wsl_disk(e['info'])]
    if onto_wsl:
        short = wslhost.shortfall(sum(int(f['size'] or 0) for info in onto_wsl for f in info['files']),
                                  lib._wsl_host(), 'these folders are')
        if short:
            warnings.append(short)
    answer = {'items': out, 'included': len(entries), 'refused': len(out) - len(entries), 'total_bytes': total,
              'warnings': warnings, 'fingerprint': fingerprint(entries)}
    return answer, entries


def _file_sig(info: dict) -> list:
    return [[f.get('path'), f.get('size'), f.get('ident'), bool(f.get('model'))] for f in info.get('files') or []]


def _stem_side_files(path: str) -> list:
    """The side files named like the model (<stem> + a side suffix) next to it, whether or not a same-stem model
    shares them: sorted [name, size, mtime_ns]. Names, size and mtime_ns only, so a copy planned through WSL (/mnt
    paths, other inode numbers) compares the same."""
    folder, name = os.path.split(path)
    ext = fsops.model_ext(name)
    if not ext:
        return []
    stem = name[:-len(ext)].lower()
    suffixes = {s.lower() for s in fsops.SIDE_SUFFIXES}
    out = []
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    for n in names:
        if not n.lower().startswith(stem) or n[len(stem):].lower() not in suffixes or fsops.model_ext(n):
            continue
        try:
            lst = os.lstat(os.path.join(folder, n))
        except OSError:
            continue
        if stat.S_ISREG(lst.st_mode):
            out.append([n, lst.st_size, lst.st_mtime_ns])
    return sorted(out)


def _side_sig(info: dict) -> list:
    """The side files a plan takes, as _stem_side_files lists them."""
    return sorted([os.path.basename(str(f.get('path')).replace('/', os.sep)), f.get('size'),
                   (f.get('ident') or {}).get('mtime_ns')] for f in info.get('files') or [] if not f.get('model'))


def fingerprint(entries: list) -> str:
    """Over what the user confirms: per file its key, target source and folder, target path, cross, SHA-256 and every
    file of its plan with size and identity (and, for a file whose side files are shared with a same-stem model, those
    side files). Not the copy's op_id or partial names (new at every plan)."""
    data = [[e['item']['key'], e['item']['root_id'], e['item']['folder'], e['info']['target'],
             bool(e['info']['cross']), e['item']['sha256'], _file_sig(e['info'])]
            + ([e['item'].get('shared_with_key'), e['item'].get('shared_sides')] if e['item'].get('shared') else [])
            for e in entries]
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
    refused = [{'name': i['name'], 'path': i['path'], 'key': i['key'], 'why': i['refusal']}
               for i in answer['items'] if not i['included']]
    t = threading.Thread(target=run_moves, args=(lib, bid, entries, refused), name='ml-action', daemon=True)
    lib._act_thread = t
    t.start()


def _changed(confirmed: dict, now: dict, item: dict, moved: set = frozenset()) -> str:
    """Why the plan made now is not the confirmed one ('' = it is)."""
    if now.get('target') != confirmed.get('target') or bool(now.get('cross')) != bool(confirmed.get('cross')):
        return 'its target changed since you looked.'
    if now['row'].get('sha256') != item['sha256'] or now['row'].get('path') != item['path']:
        return 'it changed since you looked.'
    a, b = _model_file(confirmed), _model_file(now)
    if [a.get('path'), a.get('size'), a.get('ident')] != [b.get('path'), b.get('size'), b.get('ident')]:
        return 'it changed since you looked.'
    if _file_sig(confirmed) == _file_sig(now):
        return ''
    # The side files were shared with a same-stem model at plan time: only when that model moved earlier in this
    # batch may this file take them now, and they must be exactly the ones bound in the plan. Compared by the same
    # Windows look that bound them (_stem_side_files): a plan made through the WSL agent reports Linux mtimes of the
    # /mnt paths (whole seconds on drvfs), so only its names and sizes are compared with the bound ones.
    if item.get('shared') and item.get('shared_with_key') in moved:
        bound = item.get('shared_sides') or []
        taken = [[n, s] for n, s, _m in _side_sig(now)]
        if taken == [[n, s] for n, s, _m in bound] and _stem_side_files(item['path']) == bound:
            return ''
    return 'its side files changed since you looked.'


def _set_kind(lib, key: str, folder: str) -> None:
    """After a move: the row's kind follows its new ComfyUI model-type folder."""
    first = (folder or '').replace('\\', '/').split('/')[0].lower()
    kind = headers.FOLDER_KINDS.get(first)
    if kind and key:
        try:
            lib._index.set_kind(key, kind)
        except Exception:
            log.exception('could not set the kind of %s', key)


def batch_pin(lib, distro: str):
    from .batch import _pinned
    return _pinned(lib, distro)


def _dest_problem(lib, rid: str) -> str:
    """Why the destination source cannot take a file now ('' = it can): present, turned on, a ComfyUI folder."""
    dest = lib._root_by_id(rid)
    if dest is None or not dest.enabled:
        return 'The ComfyUI folder it goes to is turned off or no longer listed.'
    if dest.kind != 'comfyui' or dest.id == ROOT_ID:
        return 'Files from the inbox go to a ComfyUI folder only.'
    return ''


def run_moves(lib, bid: str, entries: list, refused: list | None = None) -> None:
    """The worker: per file in order, stop on Cancel or closing (between files), the file still ready, planned again
    (it must be the confirmed one), then the single-action body (_run_one). The first failure stops; files already
    moved stay moved."""
    total = len(entries)
    done: list = []
    moved: set = set()  # keys moved earlier in this batch
    stop_key, stop_why = None, ''  # the file that stopped the batch, and why
    refused = list(refused or [])
    ok, message, code = True, '', ''
    distro = lib._active or ''  # pinned for each file's move and cleanup, as batch.py does
    lib._current_batch = bid
    lib._log_action({'event': 'start', 'action': bid, 'op': OP, 'kind': OP, 'side': 'win',
                     'paths': [e['item']['path'] for e in entries],
                     'sizes': [sum(int(f['size'] or 0) for f in e['info']['files']) for e in entries],
                     'target': '', 'targets': [e['info']['target'] for e in entries], 'partials': [], 'entries': []})
    try:
        for i, e in enumerate(entries):
            item = e['item']
            stop_key = item['key']
            if lib._shutdown.is_set():
                ok, code, message = False, 'cancelled', 'Stopped: the app is closing.'
                stop_why = 'Not started: the app is closing.'
                break
            if lib._act_cancel.is_set():
                ok, code, message = False, 'cancelled', 'Cancelled.'
                stop_why = 'Not started: cancelled.'
                break
            with lib._lock:
                lib._act.update(name=item['name'], batch_done=i, phase='')
            _row, why = _ready_row(lib, item['key'])
            if not why:
                try:
                    info = lib._plan('move', key=item['key'], root_id=item['root_id'], folder=item['folder'],
                                     warnings=False)
                    why = _changed(e['info'], info, item, moved)
                except (ValueError, OpFailed) as err:
                    code = getattr(err, 'code', '') or 'changed'
                    why = getattr(err, 'message', None) or str(err)
            if why:
                ok, code = False, code or 'changed'
                message = '%s was not moved: %s' % (item['path'], why)
                stop_why = why
                break
            if lib._shutdown.is_set():
                ok, code, message = False, 'cancelled', 'Stopped: the app is closing.'
                stop_why = 'Not started: the app is closing.'
                break
            if lib._act_cancel.is_set():
                ok, code, message = False, 'cancelled', 'Cancelled.'
                stop_why = 'Not started: cancelled.'
                break

            def still_allowed(key=item['key'], rid=item['root_id']) -> None:
                if lib._shutdown.is_set():
                    raise OpFailed('cancelled', 'Stopped: the app is closing.')
                if lib._act_cancel.is_set():
                    raise OpFailed('cancelled', 'Cancelled.')
                _r, why_now = _ready_row(lib, key)
                if not why_now and not lib._hash_ok(_r):
                    why_now = 'It changed since it was hashed: it is not moved.'
                if not why_now:
                    why_now = _dest_problem(lib, rid)
                if not why_now:
                    why_now = lib._refusal(_r)
                if why_now:
                    raise OpFailed('changed', why_now)

            with batch_pin(lib, distro):  # while the app closes, a copy's own cleanup still reaches WSL
                one_ok, one_msg, one_code, result = lib._run_one(info, batch=bid, before=still_allowed)
            if one_code == 'index':  # the file is in its new place; only the library list could not be written
                done.append({'name': item['name'], 'path': item['path'], 'key': item['key'], 'to': item['target']})
                ok, code, message = False, 'index', '%s: %s' % (item['path'], one_msg)
                break
            if not one_ok:
                ok, code = False, one_code or 'os'
                message = '%s was not moved: %s' % (item['path'], one_msg)
                stop_why = one_msg
                break
            moved.add(item['key'])
            stop_key = None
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
        stop_why = message
    finally:
        before = len(done) - (code == 'index')  # that file is in `done` too, and the message already names it
        if not ok and before > 0:
            message += ' %d file%s moved before this stay moved.' % (before, '' if before == 1 else 's')
        done_keys = {x['key'] for x in done}
        not_done = [{'name': e['item']['name'], 'path': e['item']['path'], 'key': e['item']['key'],
                     'why': (stop_why or message) if e['item']['key'] == stop_key
                     else 'Not started: the batch stopped before this file.'}
                    for e in entries if e['item']['key'] not in done_keys]
        lib._log_action({'event': 'end', 'action': bid, 'op': OP, 'ok': ok, 'code': code, 'message': message,
                         'result': {'done': done, 'not_done': not_done, 'refused': refused}})
        lib._current_aid = None
        lib._current_batch = None
        (log.info if ok else log.warning)('inbox move %s %s: %s', bid, 'done' if ok else 'stopped', message)
        with lib._lock:
            lib._act.update(running=False, phase='', message=message if ok else '', error='' if ok else message,
                            error_code=code,
                            last={'op': OP, 'ok': ok, 'code': code, 'message': message, 'time': time.time(),
                                  'done': done, 'not_done': not_done, 'refused': refused, 'total': total,
                                  'key': None, 'from_key': None})
            lib._act.pop('batch_done', None)
            lib._act.pop('batch_total', None)
        lib._inbox_wake.set()  # look at the folder again soon: the moved files are gone from it
        lib._start_pickle_check()
        lib._release_index()
