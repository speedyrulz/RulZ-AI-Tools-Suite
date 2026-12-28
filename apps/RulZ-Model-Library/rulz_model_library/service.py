"""The Library facade: the only thing the UI calls.

Scanning, hashing and lookups only read model files. The file actions of 0.2.0 (rename, move, delete to the holding
folder, restore, empty) change them, one at a time on one worker thread, always through fsops (in this process for
Windows files, through the WSL agent for WSL files). Every action is logged to actions.log (a start line and an end
line)."""
from __future__ import annotations

import codecs
import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import logging
import ntpath
import os
import posixpath
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import batch, civitai, config, family, fileops, fsops, hashing, headers, notes, overrides, picklescan, previews
from . import runs, scan, sources, updates, verify, wsl
from . import wslhost
from . import space as space_calc
from . import backups, inbox, keeps, repairs, workflows
from .config import Root, RootKind, Settings, Side, WorkflowFolder
from .fileops import OpFailed
from .hashing import HashQueue
from .index import Index, IndexDamaged, same_stat

log = logging.getLogger(__name__)

__all__ = ['Library', 'Root', 'Settings', 'Side', 'RootKind']

FLAG_ORDER = ('damaged?', 'changed on disk', 'copies differ', 'hash mismatch', 'unsafe pickle', 'duplicate')
SCAN_BATCH = 50  # scanned files collected in memory before one short write transaction
MISSING_FILES = 5  # missing_models() names at most this many files per model, and says how many there are
SCAN_FLUSH_SECONDS = 0.5  # ... or this long since the last write, whichever comes first
DISCOVERY_TIMEOUT = 30.0  # the whole distro search at start; after it no distro is resolved
STARTUP_WAIT_MAX = 90.0  # no job waits for the startup longer than this
DISTROS_MAX_AGE = 300.0  # seconds before the cached distro list is refreshed in the background
ACTIONS_LOG = 'actions.log'
HOLDINGS_FILE = 'holding-folders.json'  # the holding folders in use (see _known_holdings)
ACTIONS_LOG_MAX = 5 * 1024 * 1024  # actions.log is rotated (to actions.log.1, one generation) when it passes this size
# "Rebuild index" on the Settings tab writes this file in the data folder; the next start that holds the instance lock
# removes it and makes a new, empty index (the old one is kept as index.sqlite.before-rebuild-<time>)
INDEX_REBUILD_MARKER = 'index.rebuild-requested'
HASH_RELEASE_TIMEOUT = 120.0  # how long an action waits for the hash worker to let go of its file
AUTO_EMPTY_WAIT = 900.0  # the auto-empty waits this long at most for a running scan or action to end
DAY = 86400.0
CLEANUP_DELAY = 2.0  # after a failed WSL copy, wait this long before removing what a killed helper left
# Empty and the auto-empty remove held entries in batches: at most this many ids per operation (one agent run on
# WSL), and on WSL each request at most this many characters as it goes on wsl.exe's command line
EMPTY_BATCH_IDS = 25
EMPTY_BATCH_CHARS = 8000
# F10: the automatic rescan looks at its schedule this often, and never starts in the first minute after the start
AUTO_RESCAN_TICK = 15.0
AUTO_RESCAN_QUIET = 60.0
HISTORY_MAX = 500  # the history of file actions shows at most this many (the newest)
CSV_COLUMNS = ('name', 'kind', 'base model', 'size (bytes)', 'modified', 'source', 'side', 'path', 'sha256',
               'hash state', 'Civitai model', 'Civitai version', 'linked run', 'favourite', 'tags', 'note',
               'used_by', 'update_version')
UPDATES_QUIET = 120.0  # 0.8.0: the daily Civitai update check never starts in the first two minutes after the start
# 0.3.0: previews and the pickle check
PREVIEW_SAMPLES = previews.MAX_RUN_SAMPLES  # the linked run's pictures shown under the main one
RUNS_CACHE_SECONDS = 30.0  # the Trainer's run records are read again after this long (a preview asks for them)
PICKLE_WAIT = 60.0  # a file action waits this long for the pickle check to let go of its file
# 0.9.0: close() waits this long for a batch to finish its current file: every step it may still take, each at its
# own time limit (hash release, two pickle waits, up to six WSL agent runs: keeper stat, hold, held-list, stat,
# keeper stat, restore), plus a margin. It does not close the index while the batch is still running after that.
# 0.9.0: Empty of a Holding entry whose kept copy (Keep one copy of each) was never confirmed after the move
PENDING_WARNING = "This file's kept copy was never confirmed after the move. It may be the only copy."
# why set_notes_many left a file out
NOTES_GONE = 'Not in the library any more.'
NOTES_UNHASHED = 'Not hashed yet.'
NOTES_TOO_MANY = 'It would have more than %d tags.' % notes.MAX_TAGS
EMPTY_ALL_PENDING = ("Its kept copy was never confirmed after the move, so Empty all leaves it out. Check the kept "
                     "copy, then empty this entry on its own.")
BATCH_CLOSE_WAIT = HASH_RELEASE_TIMEOUT + 2 * PICKLE_WAIT + 6 * fileops.WSL_IDLE_TIMEOUT + 60.0
WORKFLOW_PLAN_NAMES = 10  # a rename, move or delete plan names at most this many workflows that use the file
PICKLE_KEEP = 200  # at most this many references of each kind are kept in the index per file
PREVIEW_CACHE_SECONDS = 3.0  # one open file asks for its picture list ~13 times: they share one listing this long
PREVIEW_QUEUE_MAX = 5000
_PREVIEW_NAME = re.compile(r'^[0-9a-f]{64}\.(?:png|jpg|webp|gif)$')


def _norm_path(side: str, path: str) -> str:
    if side == 'win':
        if not fsops.IS_WINDOWS:
            # side "win" on a Linux host is this machine's own file system: case-sensitive, and a backslash is an
            # ordinary character of a name
            return posixpath.normpath(path)
        return ntpath.normcase(ntpath.normpath(path))
    return posixpath.normpath(path.replace('\\', '/'))


def _is_inside(side: str, child: str, parent: str) -> bool:
    """child is the same folder as parent or below it (both already normalized)."""
    sep = '\\' if side == 'win' and fsops.IS_WINDOWS else '/'
    return child == parent or child.startswith(parent.rstrip(sep) + sep)


def _broken_link(r: dict) -> bool:
    """A link whose target is missing (an unfinished download): nothing to rename, move or hash."""
    return bool(r.get('is_link') and not r.get('size') and r.get('error'))


def find_overlap(side: str, path: str, roots) -> tuple[Root, str] | None:
    """The first root on this side that is the same folder as path, holds it ('inside') or sits in it
    ('contains'). A file row has one root, so overlapping roots would take each other's files."""
    me = _norm_path(side, path)
    for r in roots:
        if r.side != side:
            continue
        other = _norm_path(side, r.path)
        if me == other:
            return r, 'same'
        if _is_inside(side, me, other):
            return r, 'inside'
        if _is_inside(side, other, me):
            return r, 'contains'
    return None


class PlanChanged(ValueError):
    """The files are not what the confirm dialog showed: plan again and ask again."""
    code = 'changed'

    def __init__(self, message: str = 'The files changed since you looked: check the new list and confirm '
                                      'again.') -> None:
        super().__init__(message)
        self.message = message


def _dir_stamp(path: str):
    try:
        return os.stat(path).st_mtime_ns if path else None
    except OSError:
        return None


def _pickle_rules():
    """The version of the pickle scanner's rules: a stored verdict made by other rules is checked again."""
    return getattr(picklescan, 'RULES_VERSION', 1)


class Library:
    AUTO_EMPTY = True  # empty held entries older than holding_days once at each start (tests turn it off)
    # 0.10.0: the Downloads inbox poller thread does not start under the test guard unless a test sets this
    INBOX_THREAD_IN_TESTS = False
    INBOX_POLL_SECONDS = inbox.POLL_SECONDS

    def __init__(self, settings: Settings | None = None, data_dir: Path | None = None,
                 allow_index_rebuild: bool = False) -> None:
        """allow_index_rebuild: this process holds the instance lock of the data folder (main.py), so it may act on a
        rebuild the user asked for (index.rebuild-requested). A Library built any other way never does."""
        self._dir = Path(data_dir) if data_dir else config.data_dir()
        self._dir.mkdir(parents=True, exist_ok=True)
        config.setup_logging(self._dir)
        if settings is not None:  # injected (tests): counts as read cleanly
            self._settings, self._settings_status = settings, config.SettingsStatus('ok')
        else:
            self._settings, self._settings_status = config.read_settings(self._dir)
        # A settings problem (unreadable, damaged, or folder entries that cannot be read): the Library is inert for
        # the life of the process. Nothing is written, scanned, hashed or removed; the user picks a way out on the page.
        self._inert = self._settings_status.problem
        self._resolved = ''  # 'backup' or 'reset' once the user picked a way out (then: restart)
        # Set by the first successful settings save in this run: the whole file was written from memory, so every
        # field in it is valid from then on (the status read at start stays as it was).
        self._rewritten = False
        self._backup_info: tuple[int, int] | None = None  # (folders, holding_days) of a clean backup
        if self._inert:
            log.warning('settings.json could not be used (%s: %s): nothing is changed in this run',
                        self._settings_status.state, self._settings_status.detail)
            self._settings = Settings(roots=[])
            b = config.read_backup(self._dir) if self._settings_status.backup_at is not None else None
            if b is not None:
                self._backup_info = (len(b[0].roots), b[0].holding_days)
        elif self._settings_status.state == 'invalid':
            log.warning('settings.json has values that were not accepted (%s): no automatic removal in this run',
                        ', '.join(self._settings_status.invalid_fields))
        elif settings is None and self._settings_status.state == 'ok':
            config.ensure_backup(self._dir)
        for dup in self._settings_status.duplicate_roots:  # not a problem: the first entry with the id is used
            log.warning('settings.json lists the folder id %s more than once: the later entry was ignored', dup)
        # The automatic emptying runs only in a process whose settings.json itself read cleanly at start.
        self._may_auto_empty = self._settings_status.state == 'ok' and not self._inert
        self._dismissed: set[str] = set()  # notices the user closed (per process, not per page)
        # A settings problem changes nothing, the index included: a damaged index is left as it is and the page gets
        # an empty scratch index in a temp folder (removed in close()). It is checked again at the next start.
        self._index_damaged = False
        self._scratch_dir: str | None = None
        # A rebuild the user asked for: only the process with the instance lock, and never in the inert state (then
        # the request and the index are both left as they are). The request is taken first, so a crash or a failed
        # move cannot make the following start rebuild a second time.
        self._rebuild_failed = ''
        # 0.17.0: the open repairs (repairs.py). Only the process with the instance lock starts or finishes one.
        self._repairs = repairs.RepairStore(self._dir)
        self._may_repair = bool(allow_index_rebuild) and not self._inert
        self._repair_busy: set[str] = set()  # the records the action worker is on
        self._repair_blocks: set[tuple] = set()  # the files kept out of the hash queue for the open repairs
        self._repair_lock = threading.Lock()
        self._repair_failed: dict[str, dict] = {}  # healthy copies that gave wrong contents in this run: id -> identity
        # an open repair needs the rows of its file: the request waits for a start without one
        rebuild = bool(allow_index_rebuild) and not self._inert and not self._repairs and self._take_rebuild_request()
        try:
            self._index = Index(config.index_path(self._dir), repair=not self._inert, rebuild=rebuild)
        except IndexDamaged as e:
            self._index_damaged = True
            self._scratch_dir = tempfile.mkdtemp(prefix='rulz-ml-scratch-')
            log.warning('the index could not be checked or looks damaged (%s); with the settings problem it is left '
                        'as it is, and an empty scratch index is used in this run', e)
            self._index = Index(Path(self._scratch_dir) / 'index.sqlite')
        rebuilt = getattr(self._index, 'rebuilt', None)
        if rebuilt:
            log.warning('the index was damaged and was rebuilt; the damaged file was kept as %s', rebuilt.get('kept'))
        if not self._inert:
            self._index.mark_old_roots(self._settings.roots)
        # _lock guards the small in-memory state and is never held while waiting for SQLite (the scan thread holds
        # SQLite's write lock while it takes _lock in emit).
        self._lock = threading.RLock()
        # Taken around "is this source still listed? then write its rows" in the scan, and around the deletion of a
        # removed source's rows, so a scan can never put back rows of a source that was removed meanwhile. Held only
        # for one short index write; never while taking _lock.
        self._write_lock = threading.Lock()
        # 0.10.0: the Downloads inbox (inbox.py): an in-memory root, its poller and its thread
        self._inbox_root_obj: Root | None = None
        self._inbox_error = ''
        self._inbox_poller = None
        self._inbox_applied = None  # (ready snapshot, inbox rows) after the latest inbox scan
        self._inbox_scanning = False  # the inbox scan writes its rows: file actions wait
        self._inbox_thread: threading.Thread | None = None
        self._inbox_stop: threading.Event | None = None
        self._inbox_wake = threading.Event()
        self._inbox_clock = time.monotonic
        self._inbox_tensor_cache: dict = {}
        # set_inbox, configure, the poller thread's start and stop, and close's stop of it run one at a time
        self._inbox_cfg_lock = threading.RLock()
        self._distros_cache: tuple[float, list[str]] = (0.0, [])
        self._distros_busy = False
        self._distros_asked = False
        # The WSL distro is fixed for the life of the process: the startup thread resolves it once and syncs the
        # index to it; every WSL job waits for that (_ready). A new choice in the settings takes effect on restart.
        self._boot_settings = dataclasses.replace(self._settings)  # what the startup thread resolves from
        self._started_with = self._settings.wsl_distro  # the setting this process was started with
        self._active = ''
        self._ready = threading.Event()
        self._shutdown = threading.Event()  # close() was called: nothing waits, nothing new starts
        self._startup_cancel = threading.Event()  # stops the distro search (timeout or close)
        self._held_problems: list[str] = []  # why the last held() could not list a side
        self._unanswered = False  # the distro search timed out: WSL did not answer
        # the hash worker's wait for the startup ends when the queue is cancelled (cancel() + wait_idle())
        self._hash = HashQueue(self._index, lambda: self._wsl_distro(self._hash._cancel),
                               on_idle=self._after_hashing, on_verify_done=self._verify_done)
        self._wall = time.time  # the clock of the re-check schedule (tests replace it)
        self._scan_cancel = threading.Event()
        self._scan = {'running': False, 'root': '', 'files': 0, 'errors': [], 'finished_at': self._index.last_finished()}
        self._cache: tuple | None = None
        self._cache_lock = threading.Lock()
        self._read_lock = threading.RLock()  # one thread at a time reads the list: see _assemble
        self._view = threading.local()  # .records: what this thread is shown instead, see shown_from
        # derived from the records of _assemble() on demand: (the records, the result), valid while those are current
        self._dup_cache: tuple | None = None
        self._real_cache: tuple | None = None
        self._unmet_cache: tuple | None = None  # (signature, _unmet())
        self._files_rev = 0  # finished scans, file actions and inbox reads (part of missing_version)
        # (side, path) -> source id of the model files restored from Holding that no scan has listed yet
        self._restored: dict[tuple, str] = {}
        self._civ = {'running': False, 'done': 0, 'total': 0, 'errors': 0, 'stopped': ''}
        # 0.8.0: the Civitai update check (see updates.py): its own status, thread and daily schedule
        self._upd = {'running': False, 'done': 0, 'total': 0, 'errors': 0, 'stopped': ''}
        self._upd_thread: threading.Thread | None = None
        self._upd_next: float | None = None  # monotonic time the next daily check is due (None = not scheduled)
        self._upd_last: dict | None = None  # {'at', 'checked', 'errors', 'stopped'} of the latest run
        self._civ_again = False  # files were hashed while a lookup run was going: another run follows it
        self._upd_again = False  # a lookup run ended while a check was going: check again once it ends (new matches)
        self._closed = False
        self._init_thread: threading.Thread | None = None
        self._scan_thread: threading.Thread | None = None
        self._wf_thread: threading.Thread | None = None  # finds the workflow folders of a start that has none
        # file actions: one at a time, on one worker thread
        self._act = {'running': False, 'op': '', 'name': '', 'phase': '', 'done': 0, 'total': 0, 'message': '',
                     'error': '', 'error_code': '', 'last': None}
        self._act_cancel = threading.Event()
        self._act_thread: threading.Thread | None = None
        self._holdings_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._log_rotate_floor = 0  # the size actions.log must pass before it is rotated again (see _rotate_actions_log)
        self._held_seen: dict[str, dict] = {}  # entry string -> entry, from the latest held() listing
        self._current_aid: str | None = None  # id of the file action the worker is running (action_history: "running")
        self._current_batch: str | None = None  # 0.9.0: id of the batch the worker is running (its own "running" row)
        self._current_check: str | None = None  # 0.9.0: id of a batch's after-move check while it runs
        self._op_pin = threading.local()  # 0.9.0: batch.py's distro for its after-move steps while the app closes
        # 0.3.0: notes, tags and favourites live in notes.json in the data folder (outside the index, keyed by SHA-256)
        self._notes = notes.NotesStore(self._dir)
        # 0.18.0: the base model and kind the user set, in overrides.json, keyed by SHA-256 like the notes
        self._overrides = overrides.OverridesStore(self._dir)
        self._keeps = keeps.KeepStore(self._dir)  # 0.20.0: the duplicate groups kept on purpose, keep-both.json
        self._backups = backups.BackupStore(self._dir)  # 0.16.0
        self._backup_cfg_lock = threading.RLock()  # one change of the backup folder at a time
        self._backup_known = ''  # the last state backups.connection saw ('' = not looked yet)
        self._backup_read_only = ''  # the backup folder that refused a write
        self._extra_rev = 0  # bumped by a notes change or a finished preview download (part of view_version)
        # Civitai preview pictures: downloaded one at a time by a small worker, paced like the lookups
        self._pv_queue: dict[str, str] = {}  # sha256 -> picture URL, in the order asked
        self._pv_thread: threading.Thread | None = None
        self._pv_errors: dict[str, str] = {}  # sha256 -> why the picture could not be downloaded (this run)
        self._pv_gens: dict[str, int] = {}  # sha256 -> the generation current when the picture was queued
        self._pv_gen = 0  # bumped by "Remove downloaded previews" and by close(): a download started before is dropped
        self._pv_save_lock = threading.Lock()  # held while a downloaded picture is saved, and while the gen is bumped
        self._runs_cache: tuple[float, dict[str, dict]] = (0.0, {})
        self._runs_lock = threading.Lock()
        self._relink_lock = threading.Lock()  # one run-link calculation at a time (scan end and hash-queue end)
        self._pv_cache: dict[str, tuple[float, tuple, list]] = {}  # key -> (when, record signature, entries)
        self._pv_cache_lock = threading.Lock()
        # the pickle check: one background thread, only while nothing else works on the files
        self._pickle_thread: threading.Thread | None = None
        # every pickle thread until it has really ended: _pickle_thread is cleared when the check decides to stop
        # (so a new one can start at once), before the thread closes its index connection; close() waits for these
        self._pickle_threads: list[threading.Thread] = []
        self._pickle_again = False  # asked to start while the check was still running: it looks once more
        self._pickle_idle = threading.Event()  # set while the pickle check holds no file open
        self._pickle_idle.set()
        # automatic rescan (F10): see _auto_rescan_tick
        self._auto_clock = time.monotonic
        self._started_mono = self._auto_clock()
        self._auto_next: float | None = None  # when the next automatic rescan is due (None = not scheduled)
        self._auto_minutes = 0  # the setting the schedule was made for
        self._note_unfinished_actions()
        recover = repairs.take_at_start(self)  # 0.17.0: before the inbox and every thread can touch those files
        try:
            inbox.configure(self)
        except Exception:
            log.exception('the Downloads inbox could not be set up')
        self._startup_thread = threading.Thread(target=self._startup, name='ml-startup', daemon=True)
        self._startup_thread.start()
        if recover:
            self._act_thread = threading.Thread(target=repairs.recover, args=(self,), name='ml-action', daemon=True)
            self._act_thread.start()
        self._refresh_distros()  # fills the cache in the background; wsl.exe -l can take seconds
        if not self._settings.roots and self._may_first_start():
            self._init_thread = threading.Thread(target=self._first_start, name='ml-first-start', daemon=True)
            self._init_thread.start()
        elif self._settings.roots and not self._settings.workflow_folders and self._may_first_start():
            # an install from before 0.7.0 (it has folders, and no workflow folders yet)
            self._wf_thread = threading.Thread(target=self._auto_workflow_folders, name='ml-wf-detect', daemon=True)
            self._wf_thread.start()
        if self.AUTO_EMPTY and self._may_auto_empty:
            threading.Thread(target=self._auto_empty, name='ml-auto-empty', daemon=True).start()
        elif self.AUTO_EMPTY:
            log.warning('no automatic removal of old deleted files in this run: settings.json was %s',
                        self._settings_status.state)
        # the timer of the automatic rescan: always there, does nothing while auto_rescan_minutes is 0; ends in close()
        threading.Thread(target=self._auto_rescan_loop, name='ml-auto-rescan', daemon=True).start()

    # ------------------------------------------------------------------ settings and roots

    SETTINGS_PROBLEM = ('The settings file could not be read, so nothing is changed until that is solved: see the '
                        'message at the top of the page.')

    def _may_first_start(self) -> bool:
        """The automatic first-start detection saves settings by itself: only for a clean file (or injected settings)
        or a missing file with no backup. Never in the settings-problem or the invalid state."""
        return not self._inert and self._settings_status.first_start

    @property
    def closed(self) -> bool:
        return self._closed

    def _refuse_if_inert(self) -> None:
        """Every writer, scan, hash, lookup and file action calls this first."""
        if self._inert:
            raise ValueError(self.SETTINGS_PROBLEM)

    def settings_status(self) -> dict:
        """How settings.json read at start, for the page. problem: the Library is inert in this run. resolved: the way
        out the user picked ('backup' / 'reset'; a restart is needed)."""
        st = self._settings_status
        b = self._backup_info
        return {'state': st.state, 'detail': st.detail, 'invalid_fields': list(st.invalid_fields),
                'backup_at': st.backup_at if (b is not None or not self._inert) else None,
                'backup_roots': b[0] if b else None, 'backup_holding_days': b[1] if b else None,
                'problem': self._inert, 'resolved': self._resolved, 'auto_empty': self._may_auto_empty,
                'index_damaged': self._index_damaged, 'backup_exists': st.backup_exists,
                'backup_state': st.backup_state, 'rewritten': self._rewritten,
                'duplicate_roots': list(st.duplicate_roots)}

    def settings_notes(self) -> list[str]:
        """Short info lines for the Settings tab: a folder id that settings.json holds twice (the later entry was
        ignored; not a problem). Gone once the user closed it, and after the first settings save of this run (the
        whole file is then written from memory, without the ignored entry)."""
        if self._inert or self._rewritten or 'duplicate-roots' in self._dismissed:
            return []
        return ['A second folder with the id %s in settings.json was ignored.' % i
                for i in self._settings_status.duplicate_roots]

    def _write_settings(self, s: Settings) -> None:
        """The one place the settings writers save settings.json (under self._lock)."""
        config.save_settings(s, self._dir)
        self._rewritten = True

    def _way_out(self, which: str) -> None:
        with self._lock:
            if not self._inert:
                raise ValueError('The settings are fine: there is nothing to repair.')
            if self._resolved:
                raise ValueError('Already done: restart RulZ Model Library.')
            if self._settings_status.state == 'unreadable':
                raise ValueError('The settings file is in use by another program. Close that program and start '
                                 'RulZ Model Library again. Nothing was changed.')
            kept = config.settings_use_backup(self._dir) if which == 'backup' else config.settings_reset(self._dir)
            self._resolved = which
            if kept is None:
                log.warning('settings: %s chosen; there was no settings.json to keep aside; restart needed', which)
            else:
                log.warning('settings: %s chosen; the old file was kept as %s; restart needed', which, kept)

    def settings_use_backup(self) -> None:
        """Only after a settings problem, chosen by the user: the clean backup becomes settings.json, the bad file is
        kept as settings.json.broken-<time>. Takes effect when the app is started again."""
        self._way_out('backup')

    def settings_reset(self) -> None:
        """Only after a settings problem, chosen by the user: a new settings.json with only "holding_days": 0 (folders
        are detected again at the next start, automatic removal is off until set). The bad file is kept."""
        self._way_out('reset')

    def notices(self) -> list[dict]:
        """Things the page shows once above the tabs until the user closes them: {'id', 'kind', 'text', ...}."""
        out = []
        if self._inert:  # nothing is rebuilt, scanned or hashed in that state; the settings banner says it all
            return out
        rebuilt = getattr(self._index, 'rebuilt', None)
        if rebuilt and 'index-rebuilt' not in self._dismissed:
            out.append(dict(rebuilt, id='index-rebuilt', kind='info',
                            civitai_auto=bool(self._settings.civitai_auto), hash_auto=bool(self._settings.hash_auto)))
        replaced = getattr(self._index, 'replaced', None)
        if replaced and 'index-replaced' not in self._dismissed:  # the rebuild the user asked for, done at this start
            out.append(dict(replaced, id='index-replaced', kind='info',
                            civitai_auto=bool(self._settings.civitai_auto), hash_auto=bool(self._settings.hash_auto)))
        failed = self._rebuild_failed or getattr(self._index, 'rebuild_failed', '')
        if not failed:
            self._dismissed.discard('index-rebuild-failed')  # a later failure shows again
        if failed and 'index-rebuild-failed' not in self._dismissed:  # asked for, but nothing was changed
            out.append({'id': 'index-rebuild-failed', 'kind': 'warn', 'reason': str(failed)})
        st = self._notes.status()
        if not st['read_only']:
            self._dismissed.discard('notes-problem')  # a later problem shows again
        if st['read_only'] and 'notes-problem' not in self._dismissed:  # unreadable or damaged: notes are read-only
            out.append({'id': 'notes-problem', 'kind': 'warn', 'state': st['state'], 'detail': st['detail'],
                        'backup_ok': bool(st['backup_ok'])})
        st = self._overrides.status()
        if not st['read_only']:
            self._dismissed.discard('overrides-problem')
        if st['read_only'] and 'overrides-problem' not in self._dismissed:  # 0.18.0: no base model or kind can be set
            out.append({'id': 'overrides-problem', 'kind': 'warn', 'state': st['state'], 'detail': st['detail'],
                        'backup_ok': bool(st['backup_ok'])})
        st = self._keeps.status()
        if not st['read_only']:
            self._dismissed.discard('keeps-problem')
        if st['read_only'] and 'keeps-problem' not in self._dismissed:  # 0.20.0: nothing counts as kept
            out.append({'id': 'keeps-problem', 'kind': 'warn', 'state': st['state'], 'detail': st['detail'],
                        'backup_ok': bool(st['backup_ok'])})
        st = self._repairs.status()
        if st['read_only'] and 'repairs-problem' not in self._dismissed:  # 0.17.0: no repair can start
            out.append({'id': 'repairs-problem', 'kind': 'warn', 'state': st['state'], 'detail': st['detail'],
                        'path': st['path']})
        return out

    def dismiss_notice(self, notice_id: str) -> None:
        if notice_id == repairs.AT_START:  # 0.17.0: a page opened from now on does not say it again
            with self._lock:
                if self._act['last']:
                    self._act['last'] = {k: v for k, v in self._act['last'].items() if k != 'at_start'}
            return
        self._dismissed.add(notice_id)

    def settings(self) -> Settings:
        return self._settings

    def save_settings(self, s: Settings) -> None:
        """Save the settings: written first, then published (a failed write leaves the old settings in place). A
        different wsl_distro is stored in settings.json only: the distro in use never changes while the app runs
        (see active_distro / distro_restart_needed)."""
        self._refuse_if_inert()
        # 0.10.0: the inbox is never a saved source, and its folder and target are changed only by set_inbox and
        # set_inbox_target (with their checks): a settings object brings neither in
        # (0.16.0: the same for the backup folder and its id)
        with self._lock:
            s = dataclasses.replace(s, inbox_path=self._settings.inbox_path,
                                    inbox_target_root=self._settings.inbox_target_root,
                                    backup_path=self._settings.backup_path, backup_id=self._settings.backup_id)
            self._check_inbox_sources(s)
            repairs.check_roots(self, s)
            self._write_settings(s)
            self._settings = s

    def _check_inbox_sources(self, new: Settings) -> None:
        """0.10.0, under self._lock: settings saved as a whole (save_settings, update_settings) hold no source with
        the inbox's id or kind, and no new or changed source or workflow folder overlaps the inbox (the rule of
        add_root / add_workflow_folder) or is in a backup folder (0.16.0). ValueError with the refusal."""
        if any(r.id == inbox.ROOT_ID or r.kind == config.INBOX_KIND for r in new.roots):
            raise ValueError('The Downloads inbox is not a source: set it with set_inbox.')
        old_roots = {(r.id, r.side, r.path) for r in self._settings.roots}
        for r in new.roots:
            if (r.id, r.side, r.path) not in old_roots:
                why = self._folder_refusal(r.side, r.path, 'The source %s' % r.label)
                if why:
                    raise ValueError(why)
        old_wf = {(f.id, f.side, f.path) for f in self._settings.workflow_folders}
        for f in new.workflow_folders:
            if (f.id, f.side, f.path) not in old_wf:
                why = self._folder_refusal(f.side, f.path, 'The workflow folder %s' % f.label)
                if why:
                    raise ValueError(why)

    def _folder_refusal(self, side: str, path: str, what: str = 'That folder') -> str:
        """Why a new source or workflow folder cannot be added ('' = it can): it overlaps the Downloads inbox or is in a
        backup folder."""
        return inbox.overlap_refusal(self, side, path, what) or backups.folder_refusal(self, side, path, what)

    def update_settings(self, **changes) -> None:
        """Change single settings fields on the current settings, under the lock (so nothing saved in between is
        overwritten). Raises ValueError for an unknown field."""
        self._refuse_if_inert()
        names = {f.name for f in dataclasses.fields(Settings)}
        bad = [k for k in changes if k not in names]
        if bad:
            raise ValueError('Unknown setting: %s' % ', '.join(bad))
        if 'inbox_path' in changes or 'inbox_target_root' in changes:
            raise ValueError('The Downloads inbox is set with set_inbox and set_inbox_target.')
        if 'backup_path' in changes or 'backup_id' in changes:
            raise ValueError('The backup folder is set with set_backup_folder.')
        with self._lock:
            new = dataclasses.replace(self._settings, **changes)
            self._check_inbox_sources(new)
            repairs.check_roots(self, new)
            self._write_settings(new)
            self._settings = new

    def set_wsl_distro(self, name: str) -> None:
        """Save the WSL distro to use from the next start ('' = auto-detect). The distro in use does not change."""
        self.update_settings(wsl_distro=name or '')

    def set_root_enabled(self, root_id: str, enabled: bool) -> None:
        self._refuse_if_inert()
        if root_id == inbox.ROOT_ID:
            raise ValueError('The Downloads inbox is turned on and off in its own setting.')
        with self._lock:
            roots = [dataclasses.replace(r, enabled=bool(enabled)) if r.id == root_id else r
                     for r in self._settings.roots]
            new = dataclasses.replace(self._settings, roots=roots)
            repairs.check_roots(self, new)
            self._write_settings(new)
            self._settings = new

    def add_detected_roots(self, found: list[Root]) -> int:
        """Add detected folders that are not listed and do not overlap a listed one. Returns how many were added."""
        self._refuse_if_inert()
        with self._lock:
            roots = list(self._settings.roots)
            used = {x.id for x in roots}
            added = 0
            for r in found:
                if find_overlap(r.side, r.path, roots) is None and not self._folder_refusal(r.side, r.path) \
                        and r.id != inbox.ROOT_ID:
                    rid, n = r.id, 2
                    while rid in used:  # a second detected LLM folder must not reuse 'win-llm' (lost on reload)
                        rid = '%s-%d' % (r.id, n)
                        n += 1
                    used.add(rid)
                    roots.append(dataclasses.replace(r, id=rid))
                    added += 1
            if added:
                new = dataclasses.replace(self._settings, roots=roots)
                self._write_settings(new)
                self._settings = new
            return added

    # ------------------------------------------------------------------ workflow folders (0.7.0)

    def workflow_folders(self) -> list[WorkflowFolder]:
        return list(self._settings.workflow_folders)

    @staticmethod
    def _free_workflow_id(used) -> str:
        n = 1
        while 'wf-%d' % n in used:
            n += 1
        return 'wf-%d' % n

    def detect_workflow_folders(self) -> list[WorkflowFolder]:
        """The user/<name>/workflows and user/<name>/subgraphs folders of the ComfyUI folders already listed, minus those
        that overlap a workflow folder already listed. Nothing is saved. May look at a WSL folder: call it off the UI
        loop."""
        self._refuse_if_inert()
        distro = self._wsl_distro()
        kept: list[WorkflowFolder] = []
        for f in sources.detect_workflow_folders(list(self._settings.roots), distro):
            if find_overlap(f.side, f.path, list(self._settings.workflow_folders) + kept) is None \
                    and not self._folder_refusal(f.side, f.path):
                kept.append(f)
        return kept

    def add_detected_workflow_folders(self, found: list[WorkflowFolder]) -> int:
        """Add detected workflow folders that do not overlap a listed one. Returns how many were added."""
        self._refuse_if_inert()
        with self._lock:
            folders = list(self._settings.workflow_folders)
            used = {f.id for f in folders}
            added = 0
            for f in found:
                if find_overlap(f.side, f.path, folders) is None and not self._folder_refusal(f.side, f.path):
                    fid = self._free_workflow_id(used)
                    used.add(fid)
                    folders.append(dataclasses.replace(f, id=fid))
                    added += 1
            if added:
                new = dataclasses.replace(self._settings, workflow_folders=folders)
                self._write_settings(new)
                self._settings = new
            return added

    @staticmethod
    def _full_win_path(path: str) -> str:
        """A Windows folder the user typed, normalised; 'D:' means the drive. A path that depends on the folder the app
        was started in is refused."""
        if fsops.IS_WINDOWS and re.match(r'[A-Za-z]:\Z', path):
            path += '\\'
        path = os.path.normpath(path)
        if not os.path.isabs(path) or (fsops.IS_WINDOWS and not ntpath.splitdrive(path)[0]):
            raise ValueError('Give the full path of the folder, like D:\\models.')
        return path

    def _checked_folder(self, side: Side, path: str, example: str) -> str:
        """The full path of a folder the user named, which must be there. example: such a path inside WSL."""
        path = (path or '').strip()
        if side not in ('win', 'wsl') or not path:
            raise ValueError('Choose a folder.')
        if side == 'win':
            path = self._full_win_path(path)
            if not os.path.isdir(path):
                raise ValueError('That folder does not exist: %s' % path)
            return path
        path = posixpath.normpath(path.replace('\\', '/'))
        distro = self._wsl_distro()
        if not distro:
            raise ValueError('WSL did not answer.' if self._unanswered else 'WSL is not available.')
        if not path.startswith('/'):
            raise ValueError('Give the folder as a path inside WSL, like %s.' % example)
        if not os.path.isdir(wsl.unc_path(distro, path)):
            raise ValueError('That folder does not exist in %s: %s' % (distro, path))
        return path

    def add_workflow_folder(self, side: Side, path: str, label: str = '') -> WorkflowFolder:
        """Add a folder of workflow files the user named. The folder must exist and not overlap a listed one."""
        self._refuse_if_inert()
        path = self._checked_folder(side, path, '/home/me/ComfyUI/user/default/workflows')
        with self._lock:
            why = self._folder_refusal(side, path)
            if why:
                raise ValueError(why)
            hit = find_overlap(side, path, self._settings.workflow_folders)
            if hit is not None:
                other, how = hit
                if how == 'same':
                    raise ValueError('That folder is already in the list.')
                if how == 'inside':
                    raise ValueError('That folder is inside %s, which is already read.' % other.label)
                raise ValueError('That folder contains %s, which is already read.' % other.label)
            fid = self._free_workflow_id({f.id for f in self._settings.workflow_folders})
            base = ntpath.basename(path.rstrip('\\/')) if side == 'win' else posixpath.basename(path.rstrip('/'))
            folder = WorkflowFolder(id=fid, label=label.strip() or ('%s (WSL)' % (base or path) if side == 'wsl'
                                                                    else (base or path)),
                                    side=side, path=path, enabled=True, detected=False)
            new = dataclasses.replace(self._settings,
                                      workflow_folders=list(self._settings.workflow_folders) + [folder])
            self._write_settings(new)
            self._settings = new
        return folder

    def set_workflow_folder_enabled(self, folder_id: str, enabled: bool) -> None:
        """Turn a workflow folder on or off. Turning it off forgets its files in the index (rows only)."""
        self._refuse_if_inert()
        with self._lock:
            folders = [dataclasses.replace(f, enabled=bool(enabled)) if f.id == folder_id else f
                       for f in self._settings.workflow_folders]
            new = dataclasses.replace(self._settings, workflow_folders=folders)
            self._write_settings(new)
            self._settings = new
        if not enabled:
            with self._write_lock:
                self._index.delete_workflow_folder(folder_id)

    def remove_workflow_folder(self, folder_id: str) -> None:
        """Forget a workflow folder and its rows. Nothing on disk is touched."""
        self._refuse_if_inert()
        with self._lock:
            new = dataclasses.replace(self._settings, workflow_folders=[f for f in self._settings.workflow_folders
                                                                        if f.id != folder_id])
            self._write_settings(new)
            self._settings = new
        with self._write_lock:
            self._index.delete_workflow_folder(folder_id)

    def rescan_workflow_folder(self, folder_id: str) -> None:
        """Read this one workflow folder again, in the background (same refusals as rescan)."""
        self._refuse_if_inert()
        f = next((x for x in self._settings.workflow_folders if x.id == folder_id), None)
        if f is None:
            raise ValueError('That workflow folder is not in the list.')
        if not f.enabled:
            raise ValueError('Turn the folder on first.')
        self.rescan(workflow_ids=[folder_id])

    def _auto_workflow_folders(self, scan_after: bool = True) -> int:
        """Find the workflow folders of the ComfyUI folders listed, once (an install that has none). Returns how many
        were added. It runs in its own thread, or in the first-start thread (scan_after False: the first scan follows)."""
        try:
            if self._inert or not self._wait_startup():
                return 0
            if self._settings.workflow_folders or self._index.get_meta('workflow_folders_detected'):
                return 0
            found = self.detect_workflow_folders()
            if not found or self._closed:
                return 0
            added = self.add_detected_workflow_folders(found)
            if added:
                with self._write_lock:
                    self._index.set_meta('workflow_folders_detected', str(time.time()))
                if scan_after and not self._closed:
                    try:
                        self.rescan(workflow_ids=[f.id for f in self._settings.workflow_folders])
                    except ValueError as e:
                        log.info('the first workflow folder scan did not start: %s', e)
            return added
        except Exception:
            log.exception('finding the workflow folders failed')
            return 0
        finally:
            self._release_index()

    # ------------------------------------------------------------------ the WSL distro (fixed per process)

    @staticmethod
    def _auto_distro(settings: Settings, cancel: threading.Event | None = None) -> str:
        return sources.pick_distro(settings, cancel)

    def _startup(self) -> None:
        """Resolve the distro once, then make the index match it, before any WSL job may run. The search is bounded
        (DISCOVERY_TIMEOUT); when it times out no distro is resolved and WSL roots report that WSL did not answer.
        _ready is always set at the end."""
        timer = threading.Timer(DISCOVERY_TIMEOUT, self._startup_cancel.set)
        timer.daemon = True
        timer.start()
        try:
            try:
                distro = self._started_with or self._auto_distro(self._boot_settings, self._startup_cancel)
            except wsl.WslTimeout:
                distro = ''
                self._startup_cancel.set()  # reported like a search that ran out of time: WSL did not answer
            if self._shutdown.is_set():
                return
            if not distro and self._startup_cancel.is_set():
                self._unanswered = True
                log.warning('the WSL distro search timed out: no distro in use')
            if distro and not self._inert:  # a settings problem: the index is not changed at all
                self._sync_wsl_rows(distro)
            self._active = distro or ''
            log.info('WSL distro in use: %s', self._active or '(none)')
        except Exception:
            log.exception('resolving the WSL distro failed')
        finally:
            timer.cancel()
            self._ready.set()
            self._release_index()

    def _sync_wsl_rows(self, distro: str) -> None:
        """The WSL rows (and their hashes) belong to the distro they were scanned in. When the distro in use is
        another one, drop all WSL rows (rows only, never files) so the next scan rebuilds them."""
        stored = self._index.get_meta('wsl_distro')
        if stored != distro:
            if stored is not None or self._index.count_side('wsl'):
                removed = self._index.delete_side('wsl', keep=repairs.keep_keys(self))
                log.info('WSL distro is now %s (was %s): dropped %d WSL rows', distro, stored, removed)
            # the workflow files read through the old distro would look unchanged (same path, size, mtime) next time
            self._index.delete_workflow_side('wsl')
            self._index.set_meta('wsl_distro', distro)

    def _release_index(self) -> None:
        """A background thread's last step: close this thread's database connection (see Index.release_thread)."""
        try:
            self._index.release_thread()
        except Exception:
            log.exception('could not close the thread index connection')

    def _wait_startup(self, cancel: threading.Event | None = None) -> bool:
        """Wait (bounded) for the startup thread. False on shutdown, when `cancel` is set or when it takes too
        long."""
        end = time.monotonic() + STARTUP_WAIT_MAX
        while not self._ready.wait(0.2):
            if self._shutdown.is_set() or time.monotonic() > end or (cancel is not None and cancel.is_set()):
                return False
        return not self._shutdown.is_set()

    def _wsl_distro(self, cancel: threading.Event | None = None) -> str:
        """The distro in use ('' = none, or the app is closing). Waits for the startup thread: every WSL job calls
        this first."""
        return self._active if self._wait_startup(cancel) else ''

    def active_distro(self) -> str:
        """The distro this process uses for WSL folders ('' when there is none, or it is not resolved yet)."""
        return self._active

    def distro_restart_needed(self) -> bool:
        """True when the saved wsl_distro setting differs from the one this process was started with."""
        return self._settings.wsl_distro != self._started_with

    def roots(self) -> list[Root]:
        return list(self._settings.roots)

    def detect_roots(self) -> list[Root]:
        """Default folders that exist, minus those that overlap a folder already listed or an earlier detected one."""
        self._refuse_if_inert()
        kept: list[Root] = []
        distro = self._wsl_distro()  # waits for the startup thread: WSL detection must use the distro in use
        if distro:
            found = sources.detect_roots(dataclasses.replace(self._settings, wsl_distro=distro),
                                         cancel=self._shutdown)  # close() stops the discovery runs
        else:
            found = sources.detect_roots(self._settings, wsl=False, cancel=self._shutdown)  # Windows folders only
        for r in found:

            if find_overlap(r.side, r.path, list(self._settings.roots) + kept) is None \
                    and not self._folder_refusal(r.side, r.path):
                kept.append(r)
            else:
                log.info('detected folder %s skipped: it overlaps a folder that is already listed', r.path)
        return kept

    @staticmethod
    def _list_distros() -> list[str]:
        return wsl.distros()

    def _refresh_distros(self) -> None:
        with self._lock:
            if self._distros_busy or self._closed:
                return
            self._distros_busy = True
            self._distros_asked = True

        def work() -> None:
            try:
                names = self._list_distros()
                self._distros_cache = (time.monotonic(), list(names))
            except Exception:
                log.exception('listing the WSL distros failed')
            finally:
                self._distros_busy = False

        threading.Thread(target=work, name='ml-distros', daemon=True).start()

    def wsl_distros(self) -> list[str]:
        """The cached distro list (never blocks); refreshed in the background when older than five minutes."""
        at, names = self._distros_cache
        if not self._distros_asked or time.monotonic() - at > DISTROS_MAX_AGE:
            self._refresh_distros()
        return list(names)

    def add_root(self, side: Side, path: str, label: str = '') -> Root:
        self._refuse_if_inert()
        path = self._checked_folder(side, path, '/home/me/models')
        with self._lock:
            why = self._folder_refusal(side, path)
            if why:
                raise ValueError(why)
            hit = find_overlap(side, path, self._settings.roots)
            if hit is not None:
                other, how = hit
                if how == 'same':
                    raise ValueError('That folder is already in the list.')
                if how == 'inside':
                    raise ValueError('That folder is inside %s, which is already scanned.' % other.label)
                raise ValueError('That folder contains %s, which is already scanned.' % other.label)
            used = {r.id for r in self._settings.roots}
            n = 1
            while 'custom-%d' % n in used:
                n += 1
            base = ntpath.basename(path.rstrip('\\/')) if side == 'win' else posixpath.basename(path.rstrip('/'))
            root = Root(id='custom-%d' % n, label=label.strip() or ('%s (WSL)' % (base or path) if side == 'wsl'
                                                                   else (base or path)),
                        side=side, path=path, kind='custom', enabled=True, detected=False)
            new = dataclasses.replace(self._settings, roots=list(self._settings.roots) + [root])
            self._write_settings(new)  # written first, published only when that worked
            self._settings = new
        return root

    # ---- "Rebuild index": asked for now, done at the next start (before anything uses the index)

    def rebuild_blocker(self) -> str:
        """Why a rebuild cannot be asked for (or a request cancelled) now: the settings problem, or (only for a new
        request, 0.17.0) a repair that is open or running; '' otherwise. The rebuild itself happens at the next start,
        before any scan, hashing, lookup or file action, so nothing else that runs now stands in its way."""
        if self._inert:
            return self.SETTINGS_PROBLEM
        return repairs.OPEN_REBUILD if self._repairing() and not self.index_rebuild_pending() else ''

    def _repairing(self) -> bool:
        with self._lock:
            return bool(self._repairs) or (self._act['running'] and self._act['op'] == repairs.OP)

    def _rebuild_marker(self) -> Path:
        return self._dir / INDEX_REBUILD_MARKER

    def index_rebuild_pending(self) -> bool:
        """A rebuild was asked for and is done at the next start (the request file is there)."""
        return os.path.lexists(self._rebuild_marker())

    def request_index_rebuild(self) -> None:
        """The user asked for a clean index: it is made when the app starts again. Writes the request file
        (index.rebuild-requested: temp file, flushed, replaced). Refused (ValueError) while the Library is inert.
        Nothing else changes now. Refused too while a repair is open or running (0.17.0)."""
        self._refuse_if_inert()
        if self._repairing():
            raise ValueError(repairs.OPEN_REBUILD)
        raw = (json.dumps({'requested_at': time.time()}) + '\n').encode('utf-8')
        config._write_atomic(self._rebuild_marker(), raw)
        log.warning('a rebuild of the index was asked for: it is done at the next start')

    def cancel_index_rebuild(self) -> None:
        """Take a request back: the request file (the app's own) is removed. Refused (ValueError) while the Library is
        inert, like every other change in that state."""
        self._refuse_if_inert()
        try:
            os.unlink(self._rebuild_marker())
        except FileNotFoundError:
            return
        log.warning('the requested rebuild of the index was cancelled')

    def _take_rebuild_request(self) -> bool:
        """(At start, before the index is opened.) True when a rebuild was asked for and its request file is now
        removed: the request is taken before the move, so a crash or a failed move never makes a second start
        rebuild again. A file that cannot be read or parsed still counts (only the app writes it). A file that
        cannot be removed means no rebuild at this start (else every start would rebuild); the page says so. A file
        that is gone when it is removed was cancelled meanwhile (from another copy of the app): no request, no
        notice."""
        marker = self._rebuild_marker()
        if not os.path.lexists(marker):
            return False
        try:
            asked = json.loads(marker.read_text(encoding='utf-8'))
            when = asked.get('requested_at') if isinstance(asked, dict) else None
        except (OSError, ValueError) as e:
            when = None
            log.warning('the index rebuild request %s could not be read (%s); it counts as a request', marker.name, e)
        try:
            os.unlink(marker)
        except FileNotFoundError:
            log.warning('the index rebuild request %s was gone before it could be taken (cancelled meanwhile): the '
                        'index is not rebuilt', marker.name)
            return False
        except OSError as e:
            self._rebuild_failed = 'the request file %s could not be removed (%s)' % (marker.name, e)
            log.warning('the index is not rebuilt: %s', self._rebuild_failed)
            return False
        log.warning('the index is rebuilt at this start, as asked (request time %r)', when)
        return True

    def remove_root(self, root_id: str) -> None:
        """Forgets the root and its index rows. Nothing on disk is touched."""
        self._refuse_if_inert()
        if root_id == inbox.ROOT_ID:
            raise ValueError('The Downloads inbox is turned off in its own setting.')
        self._remember_root_holdings([r for r in self._settings.roots if r.id == root_id])
        with self._lock:
            # A rename or a move writes the file's row when it is done on disk: without the row it would be reported as
            # failed although the file moved.
            if self._act['running'] and self._act['op'] != 'auto-empty':
                raise ValueError('A file action is running: remove the source when it has finished.')
            new = dataclasses.replace(self._settings, roots=[r for r in self._settings.roots if r.id != root_id])
            repairs.check_roots(self, new)
            self._write_settings(new)
            self._settings = new
        # After the source is gone from the settings: a scan that is still running checks that under this lock before
        # each write, so it writes nothing of this source after the rows are deleted here (and what it wrote before
        # is deleted here).
        with self._write_lock:
            self._index.delete_root(root_id)
        self._forget_restored(root_id=root_id)

    def _first_start(self) -> None:
        if not self._may_first_start():  # never started then; kept as a second guard
            return
        try:
            roots = self.detect_roots()
        except Exception:
            log.exception('first-start detection failed')
            return
        if self._closed or self._shutdown.is_set() or not roots:
            return
        with self._lock:
            if self._settings.roots or not self._may_first_start():
                return
            new = dataclasses.replace(self._settings, roots=roots)
            try:
                self._write_settings(new)
            except OSError:
                log.exception('could not save the detected folders')
                return
            self._settings = new
        self._auto_workflow_folders(scan_after=False)
        while not self._shutdown.is_set():
            try:
                self.rescan()
                return
            except ValueError:
                log.warning('the first scan waits: a file action is running')
            while self._act['running'] and not self._shutdown.wait(0.2):  # 0.17.0: a repair being looked at
                pass

    # ------------------------------------------------------------------ scanning

    def cancel_scan(self) -> None:
        """Stop a running scan. The root being scanned counts as incomplete, so its rows are kept."""
        with self._lock:
            if self._scan['running']:
                self._scan_cancel.set()

    def rescan(self, root_ids: list[str] | None = None, workflow_ids: list[str] | None = None) -> bool:
        """Start a scan in the background (False, and nothing happens, when one is running). ValueError while a file action
        runs: scans and actions exclude each other. A scan of all folders (no root_ids) reads the workflow folders
        too; workflow_ids scans only those workflow folders (and no model folder)."""
        self._refuse_if_inert()
        with self._lock:
            if self._act['running'] and self._act['op'] != 'auto-empty':  # it only touches holding folders
                raise ValueError('A file action is running: scan when it has finished.')
            if self._scan['running'] or self._closed:
                return False
            self._scan.update(running=True, root='', files=0, errors=[])
            self._scan_cancel.clear()
        if workflow_ids is not None:
            t = threading.Thread(target=self._workflow_scan_worker, args=(list(workflow_ids),), name='ml-scan',
                                 daemon=True)
        else:
            t = threading.Thread(target=self._scan_worker, args=(root_ids,), name='ml-scan', daemon=True)
        self._scan_thread = t
        t.start()
        return True

    def scan_status(self) -> dict:
        with self._lock:
            s = dict(self._scan)
            s['errors'] = list(s['errors'])
            return s

    # ---- automatic rescan (F10): setting auto_rescan_minutes, 0 = off

    def _auto_rescan_loop(self) -> None:
        """The one background timer: wakes every AUTO_RESCAN_TICK seconds, ends when close() sets _shutdown."""
        while not self._shutdown.wait(AUTO_RESCAN_TICK):
            try:
                self._auto_rescan_tick()
            except Exception:
                log.exception('the automatic rescan check failed')
            try:
                self._auto_verify_tick()
            except Exception:
                log.exception('the scheduled re-check failed')
            try:
                self._auto_updates_tick()
            except Exception:
                log.exception('the daily Civitai update check failed')

    def _auto_rescan_busy(self) -> bool:
        """A scan, a hashing pass (running or still queued), a file action, an index rebuild request or the start-up
        is going on: the automatic rescan waits (it looks again at the next tick, it does not skip its turn)."""
        with self._lock:
            if self._scan['running'] or self._act['running']:
                return True
        init = self._init_thread
        if not self._ready.is_set() or (init is not None and init.is_alive()):
            return True
        hs = self._hash.status()
        if hs.get('mode') == 'verify':  # a re-check in progress (it can take hours) does not hold the rescan back
            # but a queued hash job does, and so does a paused re-check: the hashing after a scan would resume it
            return bool(hs.get('hash_queue') or hs.get('paused')) or self.index_rebuild_pending()
        return bool(hs.get('running') or hs.get('queue') or self.index_rebuild_pending())

    def _auto_rescan_tick(self, now: float | None = None) -> bool:
        """One look at the schedule. True when an automatic rescan was started. It is due `auto_rescan_minutes` after
        the setting was first seen (a changed number starts the wait again). It never starts in the first minute after
        the start, nor while the Library is inert, closing or busy. The next turn is set before the scan starts, so a
        scan that fails (it is logged and shown like any scan) or a start that is refused is never tried again sooner
        than the number of minutes."""
        now = self._auto_clock() if now is None else now
        minutes = self._settings.auto_rescan_minutes
        if self._closed or self._inert or not isinstance(minutes, int) or minutes <= 0:
            self._auto_next = None
            self._auto_minutes = 0
            return False
        if self._auto_next is None or minutes != self._auto_minutes:
            self._auto_minutes = minutes
            self._auto_next = now + minutes * 60.0
            return False
        if now < self._auto_next or now - self._started_mono < AUTO_RESCAN_QUIET:
            return False
        if self._auto_rescan_busy():
            return False
        self._auto_next = now + minutes * 60.0
        try:
            self.rescan()
        except ValueError as e:  # a file action started in between
            log.info('the automatic rescan did not start: %s', e)
            return False
        log.info('automatic rescan started (every %d minutes)', minutes)
        return True

    def _still_listed(self, root: Root) -> bool:
        """The source a scan took at its start is still in the settings, as the same folder (an id that was removed and
        then given to another folder is not it)."""
        cur = self._root_by_id(root.id)
        return cur is not None and cur.side == root.side and cur.path == root.path

    def _scan_worker(self, root_ids: list[str] | None) -> None:
        finished = False
        try:
            roots = [r for r in self._settings.roots if r.enabled and (not root_ids or r.id in root_ids)]
            distro: str | None = None  # looked up when the first WSL root comes: Windows roots do not wait
            scan_id = self._index.begin_scan([r.id for r in roots])
            try:
                self._index.clear_unchecked_pickle()  # files the pickle check could not read are tried again
            except Exception:
                log.exception('could not reset the unchecked pickle files')
            errors: list[str] = self._scan['errors']
            read_whole: set[str] = set()  # the sources this scan saw completely
            for root in roots:
                if self._scan_cancel.is_set():
                    break
                with self._lock:
                    self._scan['root'] = root.id
                count = {'n': 0}

                if root.side == 'wsl' and distro is None:
                    distro = self._wsl_distro()
                    if self._scan_cancel.is_set() or self._shutdown.is_set():
                        break  # close() woke the wait: the index may be closing

                # Records are collected in memory and written in one short transaction: the write lock is never held
                # while the next file's header is read (that can take seconds), so the hash thread can always write.
                batch: list[dict] = []
                last_write = {'t': time.monotonic()}

                def flush(batch=batch, last_write=last_write, root=root) -> None:
                    if batch:
                        with self._write_lock:
                            if self._still_listed(root):  # a removed source gets no rows back
                                self._index.upsert_files(list(batch), scan_id)
                        batch.clear()  # only after the write went through (or was not wanted): a failed batch is tried again
                    last_write['t'] = time.monotonic()

                def emit(rec: dict, batch=batch, last_write=last_write, flush=flush) -> None:
                    batch.append(rec)
                    count['n'] += 1
                    with self._lock:
                        self._scan['files'] += 1
                    if len(batch) >= SCAN_BATCH or time.monotonic() - last_write['t'] >= SCAN_FLUSH_SECONDS:
                        flush()

                try:
                    if root.side == 'wsl' and not distro and self._unanswered:
                        errors.append('%s: WSL did not answer' % root.label)
                        complete = False
                    else:
                        complete = scan.scan_root(root, (distro or '') if root.side == 'wsl' else '', emit, errors,
                                                  self._scan_cancel, known=self._index.get,
                                                  has_known=lambda rid=root.id: self._index.has_rows(rid))
                except Exception as e:
                    log.exception('scanning %s failed', root.id)
                    errors.append('%s: %s' % (root.label, e))
                    complete = False
                # Always write what was collected, before finish_root (which deletes the rows of this root that
                # this scan did not see: an unwritten record would lose its row and its hash). This covers the end
                # of the root, a cancel and an exception alike. A write that fails keeps the root "not complete".
                try:
                    flush()
                except Exception as e:
                    log.exception('writing the scan of %s failed', root.id)
                    errors.append('%s: could not write the scan: %s' % (root.label, e))
                    complete = False
                if complete:
                    with self._write_lock:
                        listed = self._still_listed(root)
                        # an open repair's file may be missing for now: its row (SHA-256 and flag) stays
                        gone = self._index.finish_root(root.id, scan_id, keep=repairs.keep_keys(self)) if listed else 0
                    if listed:
                        log.info('scanned %s: %d files, %d no longer there', root.id, count['n'], gone)
                    else:
                        log.info('scan of %s: the source was removed meanwhile; nothing kept', root.id)
                else:
                    log.warning('scan of %s was not complete; rows kept', root.id)
                with self._write_lock:
                    listed = self._still_listed(root)
                    if listed:
                        self._index.set_root_read(root.id, root.side, root.path, complete)
                if listed and complete:
                    read_whole.add(root.id)
                    self._forget_restored(root_id=root.id)  # their rows are in the index now
            if self._repairs and not self._shutdown.is_set():  # before anything is hashed
                try:
                    repairs.after_scan(self, read_whole)
                except Exception:
                    log.exception('the open repairs could not be looked at after the scan')
            if not root_ids and not self._scan_cancel.is_set():  # a scan of all folders reads the workflow folders too
                try:
                    self._scan_workflow_folders(None)
                except Exception as e:
                    log.exception('reading the workflow folders failed')
                    errors.append('workflow folders: %s' % e)
            # A cancelled scan (the user's Cancel, or the app closing) is not a finished one: the scan log and
            # "finished_at" record only a scan that went through its list of sources. close() sets _shutdown before
            # it cancels the scan, so a scan that ends in between is not a finished one either.
            if not self._scan_cancel.is_set() and not self._shutdown.is_set():
                self._index.finish_scan(scan_id)
                finished = True
            if not self._shutdown.is_set():  # closing waits for this thread; the next start's scan links the runs
                self._relink()
            if self._settings.hash_auto and not self._scan_cancel.is_set():
                try:
                    self._start_hash(None)
                except Exception:
                    log.exception('could not start hashing')
        except Exception as e:
            log.exception('scan failed')
            self._scan['errors'].append('scan failed: %s' % e)
        finally:
            self._bump_extra()  # pages look again once: a preview or sample next to an unchanged file is not in the index
            with self._lock:
                self._scan.update(running=False, root='')
                if finished:
                    self._scan['finished_at'] = time.time()
            self._files_changed()
            self._start_pickle_check()
            self._release_index()

    def _workflow_scan_worker(self, ids: list[str]) -> None:
        """A scan of some workflow folders only (their own Rescan)."""
        try:
            self._scan_workflow_folders(ids)
        except Exception as e:
            log.exception('reading the workflow folders failed')
            self._scan['errors'].append('workflow folders: %s' % e)
        finally:
            with self._lock:
                self._scan.update(running=False, root='')
            self._files_changed()
            self._start_pickle_check()  # it stopped for this scan
            self._release_index()

    def _scan_workflow_folders(self, only: list[str] | None) -> None:
        """Read the workflow folders that are on (only those in `only` when given). A scan of all of them also drops
        the rows of folders that are off or gone. Reads workflow files, writes only the index rows."""
        if only is None:
            with self._write_lock:
                self._index.keep_workflow_folders([f.id for f in self._settings.workflow_folders if f.enabled])
        folders = [f for f in self._settings.workflow_folders if f.enabled and (only is None or f.id in only)]
        errors = self._scan['errors']
        for f in folders:
            if self._scan_cancel.is_set() or self._shutdown.is_set():
                break
            with self._lock:
                self._scan['root'] = 'workflows'
            try:
                self._scan_workflow_folder(f, errors)
            except Exception as e:
                log.exception('reading the workflow folder %s failed', f.id)
                errors.append('%s: %s' % (f.label, e))

    def _workflow_folder_listed(self, f: WorkflowFolder) -> bool:
        cur = next((x for x in self._settings.workflow_folders if x.id == f.id), None)
        return cur is not None and cur.enabled and cur.side == f.side and cur.path == f.path

    def _scan_workflow_folder(self, f: WorkflowFolder, errors: list[str]) -> None:
        """One workflow folder: the files whose size and mtime did not change are kept as they are, the others are read
        again, files that are gone lose their rows. Rows are written in short transactions."""
        scan_id = int(time.time() * 1000)
        parser_key, parser = 'workflow_parser:%s' % f.id, str(workflows.PARSER_VERSION)
        if self._index.get_meta(parser_key) != parser:  # an older parser found less: every file is read once more
            with self._write_lock:
                self._index.reread_workflows(f.id)
                self._index.set_meta(parser_key, parser)
        known = self._index.workflow_known(f.id)
        stored = self._index.workflow_paths(f.id)
        unread: list[str] = []
        batch: list[dict] = []
        touched: list[str] = []
        problems: list[str] = []

        def note(path: str, message: str) -> None:
            problems.append(message)
            if len(errors) < scan.MAX_ERRORS:
                errors.append('%s: %s' % (path, message))

        def flush() -> None:
            if batch or touched:
                with self._write_lock:
                    if self._workflow_folder_listed(f):  # a folder that was removed meanwhile gets no rows back
                        if batch:
                            self._index.put_workflows(f.id, f.side, list(batch), scan_id)
                        if touched:
                            self._index.touch_workflows(f.id, f.side, list(touched), scan_id)
                batch.clear()
                touched.clear()

        def on_same(path: str, size=None, mtime=None) -> None:
            touched.append(path)
            if len(touched) >= 500:
                flush()

        def on_row(row: dict) -> None:
            if row['error'].startswith(workflows.UNREADABLE):  # in use by another program: the next scan tries again
                unread.append(row['path'])
                if len(errors) < scan.MAX_ERRORS:
                    errors.append('%s: %s' % (row['path'], row['error']))
                if row['path'] in stored:  # what an earlier scan read stays
                    on_same(row['path'])
                    return
            batch.append(row)
            if len(batch) >= SCAN_BATCH:
                flush()

        if f.side == 'win':
            _count, complete = workflows.scan_folder(f.path, known, on_row, on_same, note, self._scan_cancel)
        else:
            distro = self._wsl_distro()
            if not distro:
                note(f.path, 'WSL did not answer' if self._unanswered else 'WSL is not available')
                return
            state = {'done': False}

            def on_line(line: dict) -> None:
                kind = line.get('type')
                if kind == 'workflow' and isinstance(line.get('path'), str):
                    refs = line.get('refs')
                    on_row({'path': line['path'], 'size': int(line.get('size') or 0),
                            'mtime': float(line.get('mtime') or 0), 'kind': line.get('kind') or '',
                            'refs': refs if isinstance(refs, list) else [], 'error': line.get('error') or ''})
                elif kind == 'same' and isinstance(line.get('path'), str):
                    on_same(line['path'])
                elif kind == 'error':
                    note(line.get('path') or f.path, line.get('message') or 'error')
                elif kind == 'done':
                    state['done'] = True

            data = ''.join(json.dumps({'path': p, 'size': v[0], 'mtime': v[1]}) + '\n'
                           for p, v in known.items()).encode('ascii') if known else None
            rc = wsl.run_agent(distro, ['workflows', f.path], on_line, self._scan_cancel,
                               idle_timeout=scan.WSL_IDLE_TIMEOUT, input_data=data)
            complete = rc == 0 and state['done'] and not self._scan_cancel.is_set()
            if rc != 0 and not self._scan_cancel.is_set():
                note(f.path, 'the WSL read of the workflow folder did not finish (exit code %s)' % rc)
        try:
            flush()
        except Exception as e:
            log.exception('writing the workflows of %s failed', f.id)
            note(f.path, 'could not write the workflows: %s' % e)
            complete = False
        done = complete and not problems and not self._scan_cancel.is_set()
        with self._write_lock:
            if self._workflow_folder_listed(f):
                if done:
                    gone = self._index.finish_workflow_folder(f.id, scan_id)
                    log.info('read workflow folder %s: %d files no longer there', f.id, gone)
                # "scanned" is a fact about the last read, not about having files: a folder with none is scanned too.
                # With a file that could not be opened no model can be called "never used".
                self._index.set_workflow_scanned(f.id, f.side, done and not unread)

    # ------------------------------------------------------------------ reading

    def _roots_all(self) -> list[Root]:
        """0.10.0: the sources plus the in-memory Downloads inbox root (while it is on). roots() and the scan of the
        sources use the settings' roots only."""
        ir = self._inbox_root_obj
        return list(self._settings.roots) + ([ir] if ir is not None else [])

    def _enabled_ids(self) -> tuple:
        return tuple(sorted(r.id for r in self._roots_all() if r.enabled))

    def _workflow_ids(self) -> tuple:
        return tuple(sorted(f.id for f in self._settings.workflow_folders if f.enabled))

    def view_version(self) -> tuple:
        """Cheap: changes whenever anything files(), file(), facets() or totals() return may have changed (an index
        write, the sources or the WSL distro, the hash queue or the file being hashed). Equal values mean the page
        can keep what it shows. (Hash progress bytes are not part of it: hash_status() has those.)"""
        return (self._index.revision, self._enabled_ids(), self._active,
                tuple(sorted((r.id, r.kind, r.label) for r in self._roots_all())), self._hash.version,
                self._extra_rev, self._workflow_ids(), self._updates_on(), self._overrides.revision,
                self._keeps.revision)

    def _records_sig(self) -> tuple:
        return (self._index.revision, self._enabled_ids(), self._active,
                tuple(sorted((r.id, r.kind) for r in self._roots_all())), self._workflow_ids(), self._updates_on(),
                self._overrides.revision, self._keeps.revision)

    # A list this long takes a noticeable part of a second to read (1 to 2 s for 20,000 files). The page has it read in
    # a worker thread first, so it does not freeze on every change of the index.
    READ_AHEAD_FILES = 2000

    def records_to_read(self) -> bool:
        """The next look at the list (files(), file(), facets(), ...) reads all of it again, and it is a long one: call
        read_records() in a worker thread first, then draw inside shown_from()."""
        if getattr(self._view, 'records', None) is not None:
            return False  # inside shown_from(): nothing is read
        cache = self._cache
        return not (cache and cache[0] == self._records_sig()) and self._index.count() >= self.READ_AHEAD_FILES

    def read_records(self) -> tuple[list[dict], dict[str, dict]]:
        """The list as it is now, for shown_from(). Slow for a long list: off the UI loop."""
        return self._assemble()

    def last_records(self) -> tuple[list[dict], dict[str, dict]] | None:
        """The list as it was read last, however old, for shown_from(): to show something at once. None while it is
        being read (the old one is let go first)."""
        cache = self._cache
        return (cache[1], cache[2]) if cache else None

    def recent_records(self) -> tuple[list[dict], dict[str, dict]]:
        """last_records(), after waiting for a read that runs; without any the list is read now. Off the UI loop."""
        with self._read_lock:
            return self.last_records() or self.read_records()

    @contextlib.contextmanager
    def shown_from(self, read: tuple[list[dict], dict[str, dict]]):
        """Until the end of the `with`, this thread is answered from these records, also when the index has changed
        since: a running job changes it all the time, and each change would have the whole list read again here."""
        before, self._view.records = getattr(self._view, 'records', None), read
        try:
            yield
        finally:
            self._view.records = before

    def _assemble(self) -> tuple[list[dict], dict[str, dict]]:
        shown = getattr(self._view, 'records', None)
        if shown is not None:
            return shown
        sig = self._records_sig()
        with self._cache_lock:
            if self._cache and self._cache[0] == sig:
                return self._cache[1], self._cache[2]
        with self._read_lock:  # a second thread waits for the first one's answer: reading at once takes twice as long
            sig = self._records_sig()
            with self._cache_lock:
                if self._cache and self._cache[0] == sig:
                    return self._cache[1], self._cache[2]
                # let the old records go before the new ones are read, or both are in memory at once
                self._cache = self._dup_cache = self._real_cache = None
            return self._read_all(sig)

    def _read_all(self, sig: tuple) -> tuple[list[dict], dict[str, dict]]:
        """(Inside _assemble.) Read every record and keep them under `sig`."""
        enabled = set(sig[1])
        root_kinds = dict(sig[3])
        rows = [r for r in self._index.all_files() if r['root_id'] in enabled]
        civ = self._index.civitai_map()
        pickles = self._index.pickle_map()
        vmap = self._index.verify_map()
        chosen = self._overrides.items()
        wf_on = set(sig[4])
        upd_map = self._index.update_map() if sig[5] else {}
        wf_rows = [w for w in self._index.workflow_rows() if w['folder_id'] in wf_on] if wf_on else []
        # complete: at least one enabled folder was read fully (only then can a file be "never used"); the names a
        # folder read only in part gave are still shown, never hidden
        wf_complete = bool(wf_on & self._index.workflow_scanned_ids())
        wf_scanned = wf_complete or bool(wf_rows)
        used_by = workflows.used_by_map(wf_rows, rows) if wf_rows else {}
        done = [r for r in rows if r['sha256'] and r['hash_state'] == 'done']

        # one id per real file: D:\\x and WSL's /mnt/d/x (a link in WSL to a file on a Windows drive) are the same file
        real_ids = {r['key']: batch.physical(r['side'], r['real_path'] or r['path'], (sig[2],), long_names=False)
                    for r in rows}
        by_sha: dict[str, set] = {}
        for r in done:
            by_sha.setdefault(r['sha256'], set()).add(real_ids[r['key']])
        dup_shas = {s for s, real in by_sha.items() if len(real) > 1}
        # the one rule of "kept on purpose": flag, totals, Space, badge and Keep one copy all read the record's answer
        kept_shas = self._keeps.kept({s: by_sha[s] for s in dup_shas})

        groups: dict[tuple, list[dict]] = {}
        for r in done:
            if not r['header_ok'] or not r.get('sig'):
                continue
            hf = r.get('hf')
            gk = ('hf', hf['repo'], hf['file'], r['size'], r['sig']) if hf else \
                ('f', r['name'].lower(), r['size'], r['sig'])
            groups.setdefault(gk, []).append(r)
        differ_keys: set[str] = set()
        def parent(m: dict) -> str:
            return m['rel'].replace('\\', '/').rsplit('/', 1)[0].rsplit('/', 1)[-1].lower() if '/' in m['rel'] else ''

        for members in groups.values():
            # Copies of one file: in different sources (a Trainer LoRA copied into ComfyUI) or in folders of the same
            # name. Same-named files in different folders of one source are usually different files (the Trainer's
            # state_000200/lora.safetensors and state_000805/lora.safetensors), not copies.
            # Counted, not compared pair by pair (a group can hold thousands of files): a member differs when a
            # member with another hash has the same parent folder name, or is in another source.
            shas = Counter(m['sha256'] for m in members)
            if len(shas) < 2:
                continue
            in_root = Counter(m['root_id'] for m in members)
            both = Counter((m['root_id'], m['sha256']) for m in members)
            by_parent: dict[str, set] = {}
            for m in members:
                by_parent.setdefault(parent(m), set()).add(m['sha256'])
            for m in members:
                root, sha = m['root_id'], m['sha256']
                elsewhere = len(members) - shas[sha] - in_root[root] + both[root, sha]
                if elsewhere or len(by_parent[parent(m)]) > 1:
                    differ_keys.add(m['key'])

        records = []
        done = groups = members = m = r = None  # they hold rows, which would outlive the loop below
        for i, r in enumerate(rows):
            rows[i] = None  # each row is let go once its record is made
            sha = r['sha256']
            is_done = bool(sha) and r['hash_state'] == 'done'
            hf = r.get('hf')
            if hf:
                exp = hf.get('expected_sha256')
                hf = dict(hf, ok=(sha == exp) if (exp and is_done) else None)
            flags = []
            if not r['header_ok']:
                flags.append('damaged?')
            if r['key'] in differ_keys:
                flags.append('copies differ')
            if hf and hf['ok'] is False:
                flags.append('hash mismatch')
            kept_copies = is_done and sha in kept_shas
            if is_done and sha in dup_shas and not kept_copies:
                flags.append('duplicate')
            pickle = self._pickle_record(r, pickles.get(r['key']))
            if pickle and pickle['verdict'] == 'danger':
                flags.append('unsafe pickle')
            vres = verify.valid_result(r, vmap.get((r['side'], r['real_path'])))
            if vres and vres['state'] == 'changed':
                flags.append(verify.FLAG)
            # 0.18.0: the final kind and base model, and where they come from (a choice of the user and Civitai's
            # answer count only while the hash is current)
            mine = chosen.get(sha) if is_done else None
            answer = civ.get(sha) if is_done else None
            in_folder = headers.folder_kind(r['rel'])
            kind_auto = in_folder or r['kind']
            kind = (mine and mine['kind']) or kind_auto
            raw = r['base_model'] or ''
            base_auto, base_from = family.derive(kind, r['meta'], answer, r.get('run'), '', raw)
            base_model = base_auto
            if mine and mine['base_model']:
                base_model, base_from = mine['base_model'], 'you'
            records.append({
                'key': r['key'], 'side': r['side'], 'path': r['path'], 'name': r['name'], 'folder': r['folder'],
                'root_id': r['root_id'], 'root_label': r['root_label'], 'rel': r['rel'], 'size': r['size'],
                'mtime': r['mtime'], 'format': r['format'], 'kind': kind, 'base_model': base_model,
                'kind_auto': kind_auto,
                'kind_from': 'you' if mine and mine['kind'] else 'folder' if in_folder else 'header',
                'base_model_raw': raw, 'base_model_auto': base_auto, 'base_model_from': base_from,
                'override_ok': is_done, 'kept_copies': kept_copies,
                'meta': r['meta'], 'tensors': r['tensors'], 'header_ok': r['header_ok'], 'error': r['error'] or '',
                'is_link': r['is_link'], 'real_path': r['real_path'], 'real_id': real_ids[r['key']], 'sha256': sha,
                'hash_state': r['hash_state'] or 'none', 'hash_error': r.get('hash_error') or '',
                'hf': hf, 'civitai': answer, 'run': r.get('run'),
                'update': self._update_record(answer, upd_map) if sig[5] else None,
                'pickle': pickle, 'verify': verify.public(vres), 'notes_ok': is_done,
                'used_by': used_by.get(r['key'], []) if wf_scanned else None,
                'used_by_complete': wf_complete,
                'flags': [f for f in FLAG_ORDER if f in flags],
                'actions_allowed': (root_kinds.get(r['root_id']) not in (None, 'hf_cache')
                                    and not _broken_link(r) and not (r['side'] == 'wsl' and not self._active)),
                # 0.10.0: Move and Rename besides; False for a Downloads inbox file that may be unfinished (Delete
                # stays allowed with a warning)
                'move_allowed': not inbox.unproven(r),
            })
        records.sort(key=lambda x: (x['root_label'].lower(), x['rel'].lower()))
        by_key = {x['key']: x for x in records}
        with self._cache_lock:
            self._cache = (sig, records, by_key)
        return records, by_key

    def _overlay(self, rec: dict, queued: set, current: str | None, notes_items: dict | None = None) -> dict:
        out = dict(rec)
        if out['key'] == current:
            out['hash_state'] = 'hashing'
        elif out['key'] in queued:
            out['hash_state'] = 'queued'
        # notes, tags and the favourite flag belong to the content (SHA-256), and only while the hash is current
        e = None
        if rec.get('notes_ok') and rec.get('sha256'):
            e = notes_items.get(rec['sha256']) if notes_items is not None else self._notes.get(rec['sha256'])
        out['favourite'] = bool(e and e['favourite'])
        out['tags'] = list(e['tags']) if e else []
        out['note'] = e['note'] if e else ''
        return out

    def files(self, search: str = '', root_id: str = '', kind: str = '', base_model: str = '',
              flag: str = '', linked_only: bool = False, favourites_only: bool = False, tag: str = '',
              never_used: bool = False, update: bool = False) -> list[dict]:
        records, _ = self._assemble()
        words = [w for w in (search or '').lower().split() if w]
        queued, current = self._hash.queued_keys(), self._hash.current_key()
        items = self._notes.items()
        tag_key = (tag or '').strip().casefold()
        out = []
        for r in records:
            if root_id and r['root_id'] != root_id:
                continue
            if kind and r['kind'] != kind:
                continue
            if base_model and r['base_model'] != base_model:
                continue
            if flag and flag not in r['flags']:
                continue
            if linked_only and not r['run']:
                continue
            if update and not r.get('update'):
                continue
            if never_used and (r.get('used_by') != [] or not r.get('used_by_complete')):  # None: no workflow folder is read, so nothing is known
                continue
            e = items.get(r['sha256']) if r.get('notes_ok') and r.get('sha256') else None
            if favourites_only and not (e and e['favourite']):
                continue
            if tag_key and not (e and any(t.casefold() == tag_key for t in e['tags'])):
                continue
            if words:
                hay = self._haystack(r)
                if e:  # the search also looks in the note and the tags
                    hay += ' ' + ' '.join(e['tags'] + [e['note']]).lower()
                if not all(w in hay for w in words):
                    continue
            out.append(self._overlay(r, queued, current, items))
        return out

    @staticmethod
    def _haystack(r: dict) -> str:
        parts = [r['name'], r['rel'], r['path'], r['kind'], r['base_model'], r['format'], r['root_label'],
                 r.get('base_model_raw') or '']
        if r['run']:
            parts += [r['run'].get('job', ''), r['run'].get('trigger_word', '')]
        if r['civitai']:
            parts += [r['civitai'].get('model', ''), r['civitai'].get('version', '')]
        if r['hf']:
            parts.append(r['hf']['repo'])
        return ' '.join(str(p) for p in parts).lower()

    def file(self, key: str) -> dict | None:
        _, by_key = self._assemble()
        r = by_key.get(key)
        return self._overlay(r, self._hash.queued_keys(), self._hash.current_key()) if r else None

    def facets(self) -> dict:
        records, _ = self._assemble()
        out = {'kinds': {}, 'base_models': {}, 'roots': {}, 'flags': {}, 'tags': {}, 'favourites': 0,
               'update': sum(1 for r in records if r.get('update'))}  # 0.8.0: 0 while the setting is off
        items = self._notes.items()
        spelled: dict[str, str] = {}
        if any(r.get('used_by_complete') for r in records):  # a workflow folder is on and has been read fully
            out['workflows'] = {'never_used': sum(1 for r in records if r.get('used_by') == [])}
        for r in records:
            e = items.get(r['sha256']) if r.get('notes_ok') and r.get('sha256') else None
            if e:
                out['favourites'] += 1 if e['favourite'] else 0
                for t in e['tags']:
                    name = spelled.setdefault(t.casefold(), t)  # "Anime" and "anime" count as one tag
                    out['tags'][name] = out['tags'].get(name, 0) + 1
            out['kinds'][r['kind']] = out['kinds'].get(r['kind'], 0) + 1
            if r['base_model']:
                out['base_models'][r['base_model']] = out['base_models'].get(r['base_model'], 0) + 1
            out['roots'][r['root_id']] = out['roots'].get(r['root_id'], 0) + 1
            for f in r['flags']:
                out['flags'][f] = out['flags'].get(f, 0) + 1
        return out

    def totals(self) -> dict:
        records, _ = self._assemble()
        seen, total = set(), 0
        for r in records:
            real = r['real_id']
            if real not in seen:
                seen.add(real)
                total += int(r['size'] or 0)
        hashed = sum(1 for r in records if r['sha256'] and r['hash_state'] == 'done')
        return {'files': len(records), 'bytes': total, 'hashed': hashed,
                'duplicate_bytes': sum(g['wasted'] for g in self._dup_groups() if not g['kept'])}

    def _dup_groups(self) -> list[dict]:
        """duplicates() with the shared records themselves: read only, never handed out. Kept while the records are the
        current ones (the table's footer asks again on every filter and search)."""
        records, _ = self._assemble()
        cached = self._dup_cache
        if cached is not None and cached[0] is records:
            return cached[1]
        groups: dict[str, list[dict]] = {}
        for r in records:
            if r['sha256'] and r['hash_state'] == 'done':
                groups.setdefault(r['sha256'], []).append(r)
        out = []
        for sha, members in groups.items():
            real = {m['real_id'] for m in members}
            if len(real) < 2:
                continue
            size = int(members[0]['size'] or 0)
            out.append({'sha256': sha, 'size': size, 'count': len(real), 'wasted': size * (len(real) - 1),
                        'kept': members[0]['kept_copies'], 'files': members})
        out.sort(key=lambda g: (-g['wasted'], g['sha256']))
        self._dup_cache = (records, out)
        return out

    def duplicates(self) -> list[dict]:
        """Every group of identical files, the ones kept on purpose too ('kept' True)."""
        return [dict(g, files=[dict(m) for m in g['files']]) for g in self._dup_groups()]

    # ------------------------------------------------------------------ duplicates kept on purpose (0.20.0)

    def keeps_status(self) -> dict:
        """{'state': ok|missing|unreadable|damaged, 'detail', 'read_only', 'backup_ok'} of keep-both.json."""
        return self._keeps.status()

    def restore_keeps_backup(self) -> None:
        """Only for a damaged keep-both.json with a clean backup (the damaged file is kept). ValueError otherwise."""
        self._refuse_if_inert()
        self._keeps.restore_backup()

    def keep_copies(self, sha: str, keys) -> None:
        """Keep the duplicate group of sha on purpose, as it is now. keys: the file keys the user was shown. ValueError,
        with a sentence for the user, when the group now has other files or a file action runs (nothing is stored then),
        or the choice cannot be saved. No model file is touched."""
        self._refuse_if_inert()
        group = next((g for g in self._dup_groups() if g['sha256'] == sha), None)
        if group is None or {m['key'] for m in group['files']} != set(keys):
            raise ValueError('The copies of this file changed since the list was drawn. Look at it again.')
        with self._lock:  # a batch planned before this mark would still move a copy: never both at once
            if self._act['running'] and self._act['op'] != 'auto-empty':
                raise ValueError('A file action is running: wait for it to finish.')
            self._keeps.set(sha, {m['real_id'] for m in group['files']})

    def unkeep_copies(self, sha: str) -> None:
        """Stop keeping the copies of sha on purpose: they count as duplicates again. ValueError when the choice
        cannot be saved."""
        self._refuse_if_inert()
        self._keeps.remove(sha)

    def problems(self) -> list[dict]:
        """The records with a flag other than 'duplicate'. 0.17.0: repairable ("Changed on disk", and nothing known here
        refuses a repair; repair_donors says whether there is a healthy copy), repair_refusal (why such a file cannot be
        repaired) and repair_blocker (see that method)."""
        records, _ = self._assemble()
        out = []
        for r in records:
            if any(f != 'duplicate' for f in r['flags']):
                changed = verify.FLAG in r['flags']
                why = self.repair_refusal(r) if changed else ''
                out.append(dict(r, repairable=changed and not why, repair_refusal=why,
                                repair_blocker=self.repair_blocker(r)))
        return out

    def repair_blocker(self, rec: dict) -> str:
        """Why nothing can be done with this file (a record of files()) now: a repair of it is open. '' = none is. From
        memory (0.17.0)."""
        return repairs.refusal_for(self, rec)

    def repair_refusal(self, rec: dict) -> str:
        """Why this file could not be repaired from a healthy copy (a link, look-only, an open repair, ...), as far as
        that is known without a look at a drive. '' = not known to be impossible (0.17.0)."""
        return repairs.cannot(self, rec)

    # ------------------------------------------------------------------ free space for the new look's meters (0.12.0)

    def disk_space(self) -> list[dict]:
        """Free and total bytes of each disk that holds a turned-on folder: one entry per Windows drive (label 'C:')
        and one for WSL (label 'WSL'), in the order of the folders. A disk that cannot be read now is left out. The
        WSL entry is that of WSL's own disk (a folder under /mnt/<x> counts for the drive X:) and, when the disk file is found,
        also has host_label, host_free and host_total of the Windows drive that holds it. Only asks the file system
        for sizes (and the registry for the disk file); nothing is written. Can wait on a slow disk: call it off the
        event loop."""
        out: list[dict] = []
        seen: set[str] = set()
        for r in list(self._settings.roots):
            if not r.enabled:
                continue
            path = r.path if r.side == 'win' else wsl.mnt_to_win(r.path)
            if path:
                drive = ntpath.splitdrive(path)[0]
                label = drive.upper() if drive else path
                local = path if fsops.IS_WINDOWS else ''
            else:
                label = 'WSL'
                local = self._local_path('wsl', r.path)
            if label in seen or not local:
                continue
            seen.add(label)
            try:
                usage = shutil.disk_usage(fsops.nearest_existing(local))
            except (OSError, ValueError):
                continue
            entry = {'label': label, 'free': int(usage.free), 'total': int(usage.total)}
            if not path:
                host = wslhost.distro_disk(getattr(self, '_active', ''))
                if host:
                    entry.update({k: host[k] for k in ('host_label', 'host_free', 'host_total')})
            out.append(entry)
        return out

    def _wsl_host(self) -> dict | None:
        """wslhost.distro_disk of the distro in use (None when there is none or it cannot be read)."""
        return wslhost.distro_disk(self._active) if self._active else None

    def wsl_disk(self) -> dict | None:
        """The active distro's virtual disk: {'distro', 'vhdx', 'vhdx_bytes' (size on disk), 'used' and
        'free_inside' (as WSL sees them), 'host_label', 'host_free', 'host_total' (the Windows drive holding the file),
        'held_back' (size on disk minus used, at least 0: an estimate of what Windows still holds)}. None when no
        turned-on WSL folder is on WSL's own disk or anything cannot be read. Can start the distro: call it off the
        UI loop."""
        distro = self._active
        if not distro or not any(r.enabled and r.side == 'wsl' and not wsl.mnt_to_win(r.path)
                                 for r in self._settings.roots):
            return None
        host = self._wsl_host()
        if host is None:
            return None
        try:
            usage = shutil.disk_usage(wsl.unc_path(distro, '/').rstrip('\\') + '\\')  # Windows wants it on a share
        except (OSError, ValueError):
            return None
        return dict(host, distro=distro, used=int(usage.used), free_inside=int(usage.free),
                    held_back=max(0, host['vhdx_bytes'] - int(usage.used)))

    # ------------------------------------------------------------------ space overview (0.6.0)

    def space(self) -> dict:
        """Where the disk space goes (see space.py). Lists the holding folders (one WSL agent run when WSL folders are
        on), so it may block: call it off the UI loop, like held(). 'wsl_disk' (see wsl_disk()) is there only when it
        is known."""
        records, _ = self._assemble()
        try:
            held = self.held()
        except Exception:
            log.exception('the holding folders could not be listed for the space overview')
            held = []
        out = space_calc.space(records, held)
        if self._held_problems:
            out['holding']['unread'] = self.held_problems()
        disk = self.wsl_disk()
        if disk:
            out['wsl_disk'] = disk
        return out

    # ------------------------------------------------------------------ disk health re-check (0.6.0)

    def _verify_last_start(self) -> float | None:
        try:
            raw = self._index.get_meta('verify_last_start')
            return float(raw) if raw else None
        except (ValueError, TypeError, sqlite3.Error):
            return None

    def _verify_last(self) -> dict | None:
        try:
            raw = self._index.get_meta('verify_last')
            data = json.loads(raw) if raw else None
        except (ValueError, TypeError, sqlite3.Error):
            return None
        if not isinstance(data, dict):
            return None
        return {k: data.get(k) for k in ('started', 'files', 'bytes', 'changed', 'errors')}

    def verify_status(self) -> dict:
        st = self._hash.verify_state()
        days = self._settings.verify_days
        return {'running': st['running'], 'done': st['done'], 'total': st['total'], 'bytes_done': st['bytes_done'],
                'bytes_total': st['bytes_total'], 'last': self._verify_last(),
                'next_due': verify.next_due(days, self._verify_last_start(), self._wall())}

    def _verify_done(self, run: dict) -> None:
        """The re-check jobs of a run are all over (the hash worker calls this): remember how it went."""
        if self._closed:
            return  # closing: the index is about to be closed
        last = {'started': run.get('started'), 'files': run.get('files', 0), 'bytes': run.get('bytes', 0),
                'changed': run.get('changed', 0), 'errors': run.get('errors', 0)}
        try:
            self._index.set_meta('verify_last', json.dumps(last))
        except Exception:
            log.exception('could not store the result of the re-check run')
        log.info('re-check finished: %s files, %s bytes, %s changed, %s errors', last['files'], last['bytes'],
                 last['changed'], last['errors'])

    def _verify_busy_reason(self) -> str:
        with self._lock:
            if self._scan['running']:
                return 'A scan is running: re-check when it has finished.'
            if self._act['running']:
                return 'A file action is running: re-check when it has finished.'
        init = self._init_thread
        if not self._ready.is_set() or (init is not None and init.is_alive()):
            return 'The app is still starting: try again in a moment.'
        if self.index_rebuild_pending():
            return 'A new index was asked for: restart the app first.'
        hs = self._hash.status()
        if hs.get('running') or hs.get('queue') or hs.get('hash_queue'):
            return 'Hashing is running: re-check when it has finished.'
        return ''

    def _begin_verify(self, now: float | None = None) -> int:
        """Pick the files that are due and queue them. Sets verify_last_start. Returns how many were queued."""
        s = self._settings
        gb = s.verify_budget_gb if isinstance(s.verify_budget_gb, int) and s.verify_budget_gb > 0 else 200
        rows = self._index.light_rows()
        if not self._active:  # WSL is not available: its files would only use up the budget, run after run
            rows = [r for r in rows if r['side'] != 'wsl']
        vmap = self._index.verify_map()
        # 0.10.0: not the Downloads inbox (files about to be sorted)
        due = verify.due_rows(rows, vmap, set(self._enabled_ids()) - {inbox.ROOT_ID}, gb * verify.GB)
        now = self._wall() if now is None else now
        self._index.set_meta('verify_last_start', repr(now))
        try:
            self._index.prune_verify()
        except Exception:
            log.exception('could not drop old re-check results')
        if not due:
            self._index.set_meta('verify_last', json.dumps({'started': now, 'files': 0, 'bytes': 0, 'changed': 0,
                                                            'errors': 0}))
            return 0
        return self._hash.start_verify([verify.job_from_row(r) for r in due])

    def start_verify(self) -> int:
        """Re-check now, with the budget of the settings. ValueError (a sentence for the user) when something is
        running. Returns how many files were queued (0: nothing is due)."""
        self._refuse_if_inert()
        with self._lock:
            if self._closed:
                raise ValueError('The app is closing.')
        if self._hash.verify_state()['running']:
            raise ValueError('A re-check is already running.')
        why = self._verify_busy_reason()
        if why:
            raise ValueError(why)
        return self._begin_verify()

    def verify_again(self, key: str) -> bool:
        """Re-check just this file now (first in line among the re-check jobs). ValueError when it cannot be."""
        self._refuse_if_inert()
        with self._lock:
            if self._closed:
                raise ValueError('The app is closing.')
            if self._act['running']:
                raise ValueError('A file action is running: re-check when it has finished.')
        row = self._index.get(key)
        if row is None:
            raise ValueError('That file is not in the library any more.')
        why = repairs.refusal_for(self, row)
        if why:
            raise ValueError(why)
        if not verify.hash_is_current(row):
            raise ValueError('Hash this file first: a re-check compares the file with its stored hash.')
        return bool(self._hash.start_verify([verify.job_from_row(row)], front=True))

    def _disk_stat(self, row: dict) -> tuple:
        """(size, mtime) of the file on the disk right now. Reads the disk (WSL: one agent run): call it off the UI
        loop. ValueError when it cannot be told."""
        if row['side'] == 'win':
            try:
                st = os.stat(row['path'])
            except OSError as e:
                raise ValueError('The file could not be looked at (%s): use Hash again first.' % (e.strerror or e))
            return st.st_size, st.st_mtime
        got: dict = {}

        def on_line(line: dict) -> None:
            if line.get('type') == 'stat':
                got.update(size=int(line['size']), mtime=float(line['mtime']))
            elif line.get('type') == 'error':
                got.setdefault('error', line.get('message') or 'error')

        distro = self._wsl_distro()
        if not distro:
            raise ValueError('WSL is not available: try again when it is.')
        wsl.run_agent(distro, ['stat', row['path']], on_line, idle_timeout=30.0)
        if 'size' not in got:
            raise ValueError('The file could not be looked at (%s): use Hash again first.' % got.get('error', 'no answer'))
        return got['size'], got['mtime']

    def accept_new_contents(self, key: str) -> dict:
        """The file's contents changed on disk and the user says the new contents are right: the hash the re-check
        found becomes the file's hash, and the notes, tags and favourite of the old hash are copied to it when it has
        none, and so are the base model and kind the user set (0.18.0; the old hash keeps its own). The file itself
        is not touched. ValueError when the file has no changed result any more, while a file action runs and while a
        repair of the file is open (0.17.0: it takes the action slot, so neither can start in between). Returns {'ok': True, 'notes': 'copied' | 'exists' | 'none' | 'failed',
        'message': text}."""
        self._refuse_if_inert()
        with self._lock:
            before = dict(self._act)
            if not self._take_slot('accept', '', allow_scan=True):
                raise ValueError('The app is closing.' if self._closed else
                                 'A file action is running: accept the new contents when it has finished.')
        try:
            return self._accept(key)
        finally:
            with self._lock:
                self._act.update(before)

    def _accept(self, key: str) -> dict:
        rec = self.file(key)
        if rec is None:
            raise ValueError('That file is not in the library any more.')
        v = rec.get('verify')
        if not v or v.get('state') != 'changed' or not v.get('found'):
            raise ValueError('This file has no changed contents to accept.')
        row = self._index.get(key)
        vrow = self._index.get_verify(row['side'], row['real_path']) if row else None
        if row is None or vrow is None or vrow.get('state') != 'changed':
            raise ValueError('This file has no changed contents to accept.')
        why = repairs.refusal_for(self, row)
        if why:
            raise ValueError(why)
        size, mtime = self._disk_stat(row)  # the file as it is now, not as the index last saw it
        # same_stat (2 ms), like every other disk-versus-index check: the verify row holds the INDEX row's mtime, which
        # a rescan leaves as it was when the disk differs by less than that, so an exact compare could refuse forever
        if not same_stat(size, mtime, vrow['size'], vrow['mtime']):
            raise ValueError('The file changed since the re-check: use Hash again first.')
        old = row['sha256']
        taken = self._index.set_hash(row['side'], row['real_path'], vrow['found'], vrow['size'], vrow['mtime'])
        if not taken:
            raise ValueError('The file changed since the re-check: check it again.')
        self._index.set_verify_ok(row['side'], row['real_path'])
        try:
            outcome = self._notes.copy_to(old, vrow['found'])
        except ValueError as e:
            outcome = 'failed'
            log.warning('notes were not copied to the new hash: %s', e)
        kept = True
        try:
            self._overrides.copy_to(old, vrow['found'])
        except Exception as e:  # noqa: BLE001 - the new contents are accepted already
            kept = False
            log.warning('the base model and kind were not copied to the new hash: %s', e)
        self._bump_extra()
        text = {'copied': 'Notes, tags and favourite were copied from the old checksum.',
                'exists': 'The new checksum already has notes, so nothing was copied.',
                'none': '', 'failed': 'The notes could not be copied.'}[outcome]
        message = 'The new contents are now this file\'s checksum. The file itself was not changed.'
        if not kept:
            text = (text + ' The base model and kind you set could not be copied.').strip()
        return {'ok': True, 'notes': outcome, 'message': (message + ' ' + text).strip()}

    def _auto_verify_tick(self, now: float | None = None, wall: float | None = None) -> bool:
        """One look at the re-check schedule: due when verify_days > 0 and the last run started more than that many
        days ago (or never). Starts only when the automatic rescan would be allowed to start: not in the first minute
        after the start, not while inert, closing or busy. verify_last_start is set when the run starts."""
        now = self._auto_clock() if now is None else now
        wall = self._wall() if wall is None else wall
        days = self._settings.verify_days
        if self._closed or self._inert or not isinstance(days, int) or days <= 0:
            return False
        if not verify.is_due(days, self._verify_last_start(), wall):
            return False
        if now - self._started_mono < AUTO_RESCAN_QUIET or self._auto_rescan_busy():
            return False
        if self._hash.verify_state()['running']:
            return False
        try:
            queued = self._begin_verify(wall)
        except Exception:
            log.exception('the scheduled re-check could not start')
            return False
        log.info('scheduled disk health re-check started (%d files)', queued)
        return True

    # ------------------------------------------------------------------ hashing

    def start_hashing(self, keys: list[str] | None = None) -> None:
        """Hash these files (None: every file without a current hash). A file whose re-check found other contents is
        left out (0.17.0): a new hash would quietly replace the one the file should have. ValueError when a repair of
        the one file asked for is open."""
        self._refuse_if_inert()
        keys = None if keys is None else list(keys)
        if keys is not None and len(keys) == 1:
            row = self._index.get(keys[0])
            why = repairs.refusal_for(self, row) if row is not None else ''
            if why:
                raise ValueError(why)
        self._start_hash(keys)

    def _hash_stays(self, row: dict | None) -> bool:
        """The re-check found this file changed at the same size and time: its stored hash is what it should be."""
        vres = verify.valid_result(row, self._index.get_verify(row['side'], row['real_path'])) if row else None
        return bool(vres and vres['state'] == 'changed')

    def _start_hash(self, keys: list[str] | None) -> None:
        with self._lock:
            if self._closed or self._inert:
                return
        # "Hash all" (no keys) keeps to the sources that are turned on; explicit keys are hashed as asked. 0.10.0: a
        # Downloads inbox file only while it is ready now (its row and old hash stay; it is hashed once it settles)
        if keys is not None:
            look = inbox.Look()  # one listing of the inbox folder for the whole list
            rows = {k: self._index.get(k) for k in keys}
            self._hash.start([k for k in keys if not self._hash_stays(rows[k])
                              and not inbox.no_hash(self, rows[k], look)])
            return
        enabled = set(self._enabled_ids())
        self._hash.start(None, root_ids=enabled - {inbox.ROOT_ID})
        if inbox.ROOT_ID in enabled:
            look = inbox.Look()
            ready = [r['key'] for r in inbox._rows(self)
                     if not self._hash_ok(r) and not inbox.no_hash(self, r, look)]
            if ready:
                self._hash.start(ready)

    def pause_hashing(self) -> None:
        self._hash.pause()

    def hash_status(self) -> dict:
        return self._hash.status()

    def _after_hashing(self) -> None:
        self._relink()
        if self._settings.civitai_auto and not self._closed:
            with self._lock:  # a run that is going listed its files before these were hashed: another one follows it
                again = self._civ_again = self._civ['running']
            if not again:
                self.civitai_lookup_all()
        self._start_pickle_check()

    def _trainer_outputs(self) -> list[str]:
        outs = [r.path for r in self._settings.roots if r.kind == 'trainer' and r.side == 'win']
        try:
            extra = sources._trainer_root()
            if extra:
                outs.append(extra.path)
        except Exception:
            pass
        return outs

    def _relink(self) -> None:
        """Match files to RulZ AI Trainer runs (by folder, then by hash) and store the result."""
        try:
            with self._relink_lock:  # an older calculation must not write after a newer one: the later run reads newer rows
                all_runs = runs.load_runs(runs.history_dirs(self._trainer_outputs()))
                files, stored = [], {}  # not the whole rows: only what the matching and the comparison need
                for r in self._index.iter_light_rows():
                    files.append({'key': r['key'], 'side': r['side'], 'path': r['path'], 'mtime': r['mtime'],
                                  'sha256': r['sha256'] if r['hash_state'] == 'done' else None})
                    if r['run']:
                        stored[r['key']] = r['run']
                linked = runs.link(files, all_runs)
                changed = {f['key']: linked.get(f['key']) for f in files
                           if stored.get(f['key']) != linked.get(f['key'])}
                if changed:
                    self._index.set_runs(changed)
        except Exception:
            log.exception('linking runs failed')

    # ------------------------------------------------------------------ Civitai

    def civitai_lookup(self, key: str) -> dict:
        """Look one file up now (blocks for the request: call it off the UI loop). Raises ValueError when the file
        is not hashed yet, civitai.CivitaiError when Civitai cannot be reached."""
        self._refuse_if_inert()  # the answer is stored in the index
        rec = self.file(key)
        if rec is None:
            raise ValueError('That file is not in the library any more.')
        if not rec['sha256']:
            raise ValueError('Hash this file first: Civitai is asked by SHA-256.')
        if inbox.not_ready(self, rec):
            raise ValueError('This download is not finished right now: look it up once it has settled.')
        if rec['hash_state'] == 'stale':
            raise ValueError('The file changed since it was hashed: hash it again first.')
        res = civitai.lookup(rec['sha256'], self._index, force=True)
        self._queue_preview(rec['sha256'], res.get('preview_url') if isinstance(res, dict) else None)
        return self.file(key) or rec

    # ------------------------------------------------------------------ Civitai "Update available" (0.8.0)

    def _updates_on(self) -> bool:
        return bool(getattr(self._settings, 'civitai_updates', False))

    @staticmethod
    def _update_record(civ, upd_map: dict) -> dict | None:
        ids = updates.ids_from_answer(civ)
        return updates.update_for(civ, upd_map.get(ids[0])) if ids else None

    def check_updates(self) -> None:
        """Start the update check now (Settings: Check for updates now). ValueError, with a message for the user, while
        the setting is off or a Civitai lookup is running. Does nothing when a check is already running."""
        self._refuse_if_inert()
        if not self._updates_on():
            raise ValueError('Turn on "Check Civitai for newer versions" first.')
        with self._lock:
            if self._civ['running']:
                raise ValueError('A Civitai lookup is running. Check for updates when it has ended.')
        self._start_updates()

    def _start_updates(self) -> bool:
        """True when a run was started. Never two at once, never when off, inert or closing."""
        if self._inert or self._closed or not self._updates_on():
            return False
        with self._lock:
            if self._upd['running'] or self._closed:
                return False
            self._upd.update(running=True, done=0, total=0, errors=0, stopped='')
        t = threading.Thread(target=self._updates_worker, name='ml-civitai-updates', daemon=True)
        self._upd_thread = t
        t.start()
        return True

    def updates_status(self) -> dict:
        """{'running', 'done', 'total', 'errors', 'stopped', 'last_run'}; last_run: None, or {'at', 'checked',
        'errors', 'stopped'} of the latest run (kept in the index, so it survives a restart)."""
        with self._lock:
            out = dict(self._upd)
            last = self._upd_last
        if last is None:
            try:
                raw = self._index.get_meta('updates_last_run')
                last = json.loads(raw) if raw else None
            except Exception:
                last = None
            if not isinstance(last, dict):
                last = None
        out['last_run'] = dict(last) if last else None
        return out

    def _updates_pause(self) -> None:
        """A Civitai lookup run has the turn (they share Civitai's limits): the update check waits until it ends."""
        while not self._shutdown.is_set():
            with self._lock:
                if not self._civ['running']:
                    return
            self._shutdown.wait(1.0)

    def _updates_worker(self) -> None:
        try:
            records = self._assemble()[0]
            ids = updates.model_ids(r['civitai'] for r in records if r.get('civitai'))
            records = None  # the run takes long: the list may be replaced meanwhile and must not stay in memory
            # turning the setting off stops the run before its next request, like closing the app does
            updates.run(self._index, ids, self._upd, self._lock, lambda: self._closed or not self._updates_on(),
                        self._shutdown.wait, self._updates_pause)
            if not self._closed and not self._updates_on():
                with self._lock:
                    if not self._upd['stopped']:
                        self._upd['stopped'] = 'The check stopped because it was turned off.'
        except Exception:
            log.exception('civitai updates failed')
            if not self._closed:
                with self._lock:
                    self._upd['stopped'] = ('The check stopped because of an error in the app. '
                                            'The details are in app.log.')
        finally:
            with self._lock:
                self._upd['running'] = False
                again, self._upd_again = self._upd_again, False
                last = {'at': self._wall(), 'checked': self._upd['done'], 'errors': self._upd['errors'],
                        'stopped': self._upd['stopped']}
                self._upd_last = last
            self._upd_next = self._auto_clock() + updates.UPDATE_HOURS * 3600.0
            if not self._closed:
                try:
                    self._index.set_meta('updates_last_run', json.dumps(last))
                except Exception:
                    log.exception('could not store the time of the Civitai update check')
            if again and not self._closed:  # models matched by a lookup that ran meanwhile (fresh ones are skipped)
                try:
                    self._start_updates()
                except Exception:
                    log.exception('civitai updates could not start again')
            self._release_index()

    def _auto_updates_tick(self, now: float | None = None) -> bool:
        """The daily check: due UPDATES_QUIET seconds after the start, then every 24 hours, only while the setting is
        on and the Library is neither inert nor closing, and never while a Civitai lookup run or a check is going.
        True when a check was started."""
        now = self._auto_clock() if now is None else now
        if self._closed or self._inert or not self._updates_on():
            return False
        if now - self._started_mono < UPDATES_QUIET or not self._ready.is_set():
            return False
        if self._upd_next is not None and now < self._upd_next:
            return False
        with self._lock:
            if self._civ['running'] or self._upd['running']:
                return False
        return self._start_updates()

    def civitai_lookup_all(self) -> None:
        self._refuse_if_inert()
        with self._lock:
            if self._civ['running'] or self._closed:
                return
            self._civ.update(running=True, done=0, total=0, errors=0, stopped='')
        threading.Thread(target=self._civitai_worker, name='ml-civitai', daemon=True).start()

    def civitai_status(self) -> dict:
        with self._lock:
            return dict(self._civ)

    def _civitai_worker(self) -> None:
        try:
            records = self._assemble()[0]
            shas = []
            seen = set()
            look = inbox.Look()  # one listing of the inbox folder for the whole run
            for r in records:
                sha = r['sha256']
                if inbox.not_ready(self, r, look):  # 0.10.0: a Downloads file that is not finished right now
                    continue
                if sha and r['hash_state'] == 'done' and sha not in seen:
                    seen.add(sha)
                    cached = r['civitai']  # read only: the record is shared
                    if not civitai.fresh(cached):
                        shas.append(sha)
                    else:  # known already: only the picture is missing (when the setting is on)
                        self._queue_preview(sha, (cached or {}).get('preview_url'))
            # the run takes long: the list may be replaced meanwhile and must not stay in memory
            records = r = cached = None
            with self._lock:
                self._civ['total'] = len(shas)
            streak = 0
            stop = ''
            for sha in shas:
                if self._closed:
                    break
                slowdowns = 0  # waits for this file after 429 / 503
                while True:
                    try:
                        res = civitai.lookup(sha, self._index)
                        self._queue_preview(sha, res.get('preview_url') if isinstance(res, dict) else None)
                        streak = 0
                        break
                    except civitai.CivitaiError as e:
                        if e.code in (429, 503):
                            if slowdowns >= 3:
                                stop = ('Civitai asked to slow down three times. The lookup stopped; '
                                        'start it again later.')
                                with self._lock:  # this file is counted before the run stops
                                    self._civ['errors'] += 1
                                    self._civ['done'] += 1
                                break
                            wait = (min(e.retry_after, updates.RETRY_AFTER_MAX) if e.retry_after is not None
                                    else updates.SLOWDOWN_WAITS[slowdowns])
                            slowdowns += 1
                            log.warning('civitai: %s, waiting %d s (%d of 3)', e, wait, slowdowns)
                            if self._shutdown.wait(wait):  # close() ends the wait at once
                                break
                            continue
                        streak += 1
                        with self._lock:
                            self._civ['errors'] += 1
                        log.warning('civitai: %s', e)
                        break
                    except Exception:  # not Civitai's fault and not the run's end: this file failed
                        streak += 1
                        with self._lock:
                            self._civ['errors'] += 1
                        log.exception('civitai: lookup of one file failed')
                        break
                if stop or self._closed:
                    break
                if streak >= updates.FAILURE_STREAK:
                    log.warning('civitai: five failures in a row, stopping')
                    stop = ('Five lookups in a row failed. The lookup stopped; check the internet connection and '
                            'start it again.')
                    with self._lock:
                        self._civ['done'] += 1
                    break
                with self._lock:
                    self._civ['done'] += 1
            if stop:
                with self._lock:
                    self._civ['stopped'] = stop
        except Exception:
            log.exception('civitai lookup failed')
            if not self._closed:
                with self._lock:
                    self._civ['stopped'] = ('The lookup stopped because of an error in the app. '
                                            'The details are in app.log.')
        finally:
            with self._lock:
                self._civ['running'] = False
                again, self._civ_again = self._civ_again and not self._civ['stopped'], False
            if again and self._settings.civitai_auto and not self._closed:
                try:
                    self.civitai_lookup_all()  # files known by now are skipped; its end starts the update check
                except Exception:
                    log.exception('the civitai lookup could not start again')
            elif not self._closed:  # 0.8.0: the update check follows a lookup run (only while its setting is on)
                try:
                    with self._lock:  # a check that is going now read the model list before this lookup's matches
                        if self._upd['running']:
                            self._upd_again = True
                    self._start_updates()
                except Exception:
                    log.exception('civitai updates could not start')
            self._release_index()

    # ------------------------------------------------------------------ notes, tags, favourites (0.3.0, F6)
    #
    # Kept in notes.json in the data folder, outside the index, per file content (SHA-256): they follow renames, moves
    # and identical copies, and an index rebuild never touches them.

    def _bump_extra(self) -> None:
        with self._lock:
            self._extra_rev += 1

    def notes_status(self) -> dict:
        """{'state': ok|missing|unreadable|damaged, 'detail', 'read_only', 'backup_ok'} of notes.json."""
        return self._notes.status()

    def restore_notes_backup(self) -> None:
        """Only for a damaged notes file with a clean backup (the damaged file is kept aside). ValueError otherwise."""
        self._refuse_if_inert()
        self._notes.restore_backup()
        self._bump_extra()

    def all_tags(self) -> list[str]:
        return self._notes.all_tags()

    def set_notes(self, key: str, note: str | None = None, tags: list[str] | None = None,
                  favourite: bool | None = None) -> dict:
        """Change the note, the tags and/or the favourite flag of the content of this file (only the fields given).
        ValueError, with a sentence for the user, when the file is not hashed yet (nothing is ever stored by path),
        the notes are read-only, or a value is not accepted. Returns the new entry."""
        self._refuse_if_inert()
        rec = self.file(key)
        if rec is None:
            raise ValueError('That file is not in the library any more.')
        if not rec.get('notes_ok') or not rec.get('sha256'):
            raise ValueError('Hash this file first: notes belong to the content of a file, not to its name.')
        before = self._notes.get(rec['sha256'])
        entry = self._notes.set(rec['sha256'], note=note, tags=tags, favourite=favourite)
        if entry != before:
            self._bump_extra()
        return entry

    def set_notes_many(self, keys, favourite: bool | None = None, add_tags: list[str] | None = None,
                       remove_tags: list[str] | None = None) -> dict:
        """0.21.0: set or clear the favourite flag, add and/or remove tags for many files in one save of notes.json
        (NotesStore.set_many). Returns {'changed': files of `keys` whose notes changed, 'others': files not in `keys`
        that changed with them because they have the same content, 'skipped': [{'key', 'name', 'reason'}]} (skipped:
        gone, not hashed, or over the tag limit). ValueError, with a sentence, when the Library is inert, the notes
        are read-only, a value is not accepted or the file cannot be saved; nothing is changed then."""
        self._refuse_if_inert()
        keys = [keys] if isinstance(keys, str) else list(dict.fromkeys(keys or []))
        records, by_key = self._assemble()
        wanted: dict[str, list[dict]] = {}
        skipped = []
        for key in keys:
            rec = by_key.get(key)
            if rec is None:
                skipped.append({'key': key, 'name': str(key).replace('\\', '/').rsplit('/', 1)[-1],
                                'reason': NOTES_GONE})
            elif not rec.get('notes_ok') or not rec.get('sha256'):
                skipped.append({'key': key, 'name': rec['name'], 'reason': NOTES_UNHASHED})
            else:
                wanted.setdefault(rec['sha256'], []).append(rec)
        done = self._notes.set_many(list(wanted), favourite=favourite, add_tags=add_tags or (),
                                    remove_tags=remove_tags or ())
        for sha in done['over_limit']:
            skipped += [{'key': r['key'], 'name': r['name'], 'reason': NOTES_TOO_MANY} for r in wanted[sha]]
        shas = set(done['changed'])
        if shas:
            self._bump_extra()
        ticked = set(keys)
        changed = sum(len(wanted[sha]) for sha in shas)
        others = sum(1 for r in records if r['notes_ok'] and r['sha256'] in shas and r['key'] not in ticked)
        return {'changed': changed, 'others': others, 'skipped': skipped}

    # ------------------------------------------------------------------ base model and kind (0.18.0)
    #
    # Records have the final `kind` and `base_model`, what they are without the user's choice (`kind_auto`,
    # `base_model_auto`), where they come from (`kind_from`, `base_model_from`) and the file's own text
    # (`base_model_raw`). The index keeps the automatic kind and the raw text only.

    def overrides_status(self) -> dict:
        """{'state': ok|missing|unreadable|damaged, 'detail', 'read_only', 'backup_ok'} of overrides.json."""
        return self._overrides.status()

    def restore_overrides_backup(self) -> None:
        """Only for a damaged overrides.json with a clean backup (the damaged file is kept). ValueError otherwise."""
        self._refuse_if_inert()
        self._overrides.restore_backup()

    def set_override(self, key: str, kind: str | None = None, base_model: str | None = None) -> dict:
        """Set the kind and/or the base model of the content of this file by hand (None leaves a field, '' makes it
        automatic again). A base model that is a known label but for its case takes the label's spelling. ValueError,
        with a sentence for the user, when the file is not hashed yet, the store is read-only or a value is not
        accepted. Returns the new entry {'kind', 'base_model', 'updated_at'}."""
        self._refuse_if_inert()
        rec = self.file(key)
        if rec is None:
            raise ValueError('That file is not in the library any more.')
        if not rec.get('override_ok') or not rec.get('sha256'):
            raise ValueError('Hash this file first: the base model and kind you set belong to the content of a file, '
                             'not to its name.')
        if isinstance(base_model, str):
            base_model = family.spelling(base_model.strip())
        return self._overrides.set(rec['sha256'], kind=kind, base_model=base_model)

    def family_choices(self) -> list[str]:
        """The base model names to offer: those in use (known labels and the names the user set), then the other known
        labels."""
        records, _ = self._assemble()
        used = {r['base_model'] for r in records if r['base_model']}
        own = {r['base_model'] for r in records if r['base_model_from'] == 'you'} - set(family.FAMILIES)
        return ([f for f in family.FAMILIES if f in used] + sorted(own, key=lambda f: (f.casefold(), f))
                + [f for f in family.FAMILIES if f not in used])

    # ------------------------------------------------------------------ previews (0.3.0, F5)
    #
    # A picture for a file: next to the file, else the newest sample of the linked RulZ Trainer run, else the Civitai
    # picture in the data folder's previews/ (only downloaded when the setting is on). The browser never names a file:
    # it asks for the n-th picture of a file key, and the Library lists what it may serve.

    def _local_path(self, side: str, path: str) -> str:
        """A path this process can open for a file of that side ('' when there is none)."""
        if side == 'wsl' and fsops.IS_WINDOWS:
            distro = self._active or self._index.get_meta('wsl_distro') or ''
            return wsl.unc_path(distro, path) if distro else ''
        return path

    def _local_dir(self, path: str) -> str:
        """A folder written by the Trainer (a Windows or a WSL path) as a path this process can open."""
        if fsops.IS_WINDOWS:
            # /mnt/c/x (the Trainer ran in WSL) is C:\\x: no distro needed
            return (wsl.mnt_to_win(path) or self._local_path('wsl', path)) if path.startswith('/') else path
        return wsl.to_wsl_path(path) if re.match(r'^[A-Za-z]:[\\/]', path) else path

    def _run_record(self, rid: str) -> dict:
        """The record of a run as runs.load_runs gives it ({} when it cannot be found). The records are read again at
        most every RUNS_CACHE_SECONDS."""
        with self._runs_lock:
            at, cache = self._runs_cache
            if not at or time.monotonic() - at > RUNS_CACHE_SECONDS:
                try:
                    found = runs.load_runs(runs.history_dirs(self._trainer_outputs()))
                except Exception:
                    log.exception('reading the run records for previews failed')
                    found = []
                cache = {r['run_id']: r for r in found}
                self._runs_cache = (time.monotonic(), cache)
        return cache.get(rid) or {}

    def _run_dir(self, run: dict) -> str:
        """The job folder of a linked run ('' when its record cannot be found)."""
        rid = run.get('run_id')
        if not rid:
            return ''
        jd = self._run_record(rid).get('job_dir') or ''
        return self._local_dir(jd) if jd else ''

    @staticmethod
    def _mature(value) -> bool:
        """Civitai's nsfwLevel (1 = none, 2 and up = soft, mature, X, XXX) or its older true/false flag."""
        if value is False:
            return False  # the older flag: not mature
        if value is True:
            return True
        if isinstance(value, (int, float)):
            return value > 1
        return True  # a level this code does not know, or none at all: shown blurred

    def _preview_entries(self, rec: dict) -> list[dict]:
        """[{'source': 'local'|'run'|'civitai', 'path', 'mature', 'rev'}]: the main picture first, then the other
        pictures of the linked run (at most PREVIEW_SAMPLES). Empty while the settings have a problem.

        One open file asks for this list about 13 times (the list, then each picture), so the answer is kept for
        PREVIEW_CACHE_SECONDS per file key. It is tied to what the list is made from (the record's path, size,
        mtime, run, hash and Civitai answer, and the preview-download counter), so a list is never used for another
        file or after the file, its run or the downloaded pictures changed. It holds paths only: preview_file
        still checks every picture again when it is asked for it."""
        if self._inert:
            return []
        key = rec.get('key')
        run = rec.get('run') if isinstance(rec.get('run'), dict) else {}
        civ = rec.get('civitai') if isinstance(rec.get('civitai'), dict) else {}
        try:
            model_path = self._local_path(rec['side'], rec['path'])
            jd = self._run_dir(run) if run else ''
        except Exception:
            model_path, jd = '', ''
        # the folders the pictures come from: a picture added or removed there changes their mtime
        stamps = tuple(_dir_stamp(d) for d in ((os.path.dirname(model_path) if model_path else ''),
                                               os.path.join(jd, 'samples') if jd else '',
                                               os.path.join(jd, 'probes') if jd else ''))
        sig = (rec.get('side'), rec.get('path'), rec.get('size'), rec.get('mtime'), run.get('run_id'), jd, stamps,
               rec.get('sha256'), rec.get('hash_state'), repr(civ.get('preview_nsfw')), self._extra_rev)
        now = time.monotonic()
        if key:
            with self._pv_cache_lock:
                hit = self._pv_cache.get(key)
            if hit and hit[1] == sig and now - hit[0] < PREVIEW_CACHE_SECONDS:
                again = self._revalidate_entries(hit[2])  # every picture is still there and still a picture
                if again is not None:
                    return again
        out = self._build_preview_entries(rec)
        if key and out:  # an empty answer is cheap to make again and is never kept
            with self._pv_cache_lock:
                if len(self._pv_cache) >= 64:
                    self._pv_cache = {k: v for k, v in self._pv_cache.items() if now - v[0] < PREVIEW_CACHE_SECONDS}
                self._pv_cache[key] = (now, sig, [dict(e) for e in out])
        return out

    @staticmethod
    def _revalidate_entries(entries: list[dict]) -> list[dict] | None:
        """Copies of the kept entries with their 'rev' read again, or None when one of the pictures is gone, has
        changed into something that is not a picture, or is too large now (the list is then made again)."""
        out = []
        for e in entries:
            try:
                rev = int(os.stat(e['path']).st_mtime)
            except OSError:
                return None
            if not previews.servable(e['path']):
                return None
            out.append(dict(e, rev=rev))
        return out

    def _build_preview_entries(self, rec: dict) -> list[dict]:
        if self._inert:
            return []
        try:
            main = None
            model_path = self._local_path(rec['side'], rec['path'])
            for p in previews.local_candidates(model_path) if model_path else []:
                if previews.servable(p):
                    main = {'source': 'local', 'path': p, 'mature': False}
                    break
            samples: list[str] = []
            if isinstance(rec.get('run'), dict):
                jd = self._run_dir(rec['run'])
                if jd:
                    samples = previews.run_samples({'job_dir': jd}, PREVIEW_SAMPLES)
            if main is None and samples:
                main = {'source': 'run', 'path': samples[0], 'mature': False}
                samples = samples[1:]
            if main is None and rec.get('sha256') and rec.get('hash_state') in ('done', 'queued', 'hashing'):
                cached = previews.civitai_preview_path(self._dir, rec['sha256'])
                if cached.is_file() and previews.servable(cached):
                    civ = rec.get('civitai') if isinstance(rec.get('civitai'), dict) else {}
                    main = {'source': 'civitai', 'path': str(cached), 'mature': self._mature(civ.get('preview_nsfw'))}
            out = ([main] if main else []) + [{'source': 'run', 'path': p, 'mature': False} for p in samples]
            for e in out:
                try:
                    e['rev'] = int(os.stat(e['path']).st_mtime)
                except OSError:
                    e['rev'] = 0
            return out
        except Exception:  # a picture that cannot be read never stops the page
            log.exception('listing the previews of %s failed', rec.get('key'))
            return []

    def preview_list(self, key: str) -> list[dict]:
        """The pictures of a file as [{'n', 'source', 'mature', 'rev'}] (no paths): n 0 is the main picture."""
        rec = self.file(key)
        if rec is None:
            return []
        return [{'n': i, 'source': e['source'], 'mature': e['mature'], 'rev': e['rev']}
                for i, e in enumerate(self._preview_entries(rec))]

    def preview_file(self, key: str, n: int) -> tuple[str, str] | None:
        """(a path this process can open, media type) of the n-th picture of the file with this key, or None. Only a
        picture this Library listed for that key, that really is a picture and is at most 20 MiB, is ever returned."""
        rec = self.file(key or '')
        if rec is None or isinstance(n, bool) or not isinstance(n, int) or n < 0:
            return None
        entries = self._preview_entries(rec)
        if n >= len(entries):
            return None
        path = entries[n]['path']
        media = previews.servable(path)
        return (path, media) if media else None

    def preview_hint(self, key: str) -> dict:
        """What the detail panel says about Civitai pictures: {'enabled', 'cached', 'queued', 'error', 'can_download',
        'lookup_again'}. lookup_again: the switch is on and the stored Civitai answer is from before 0.3.0 (it has no
        picture address): the single lookup gets one."""
        out = {'enabled': False, 'cached': False, 'queued': False, 'error': '', 'can_download': False,
               'lookup_again': False}
        rec = self.file(key or '')
        if rec is None or self._inert:
            return out
        out['enabled'] = bool(self._settings.civitai_previews)
        sha = rec.get('sha256') or ''
        civ = rec.get('civitai') if isinstance(rec.get('civitai'), dict) else None
        if not out['enabled'] or not sha or not civ or not civ.get('model'):
            return out
        try:
            out['cached'] = previews.civitai_preview_path(self._dir, sha).is_file()
        except ValueError:
            return out
        with self._lock:
            out['queued'] = sha in self._pv_queue
        out['error'] = self._pv_errors.get(sha, '')
        if not out['cached']:
            if civ.get('preview_url'):
                out['can_download'] = not out['queued']
            elif 'preview_url' not in civ:
                out['lookup_again'] = True
        return out

    def request_preview(self, key: str) -> None:
        """Download the Civitai picture of this file (its address is already known) in the background."""
        self._refuse_if_inert()
        if not self._settings.civitai_previews:
            raise ValueError('Turn on "Download Civitai preview pictures" in Settings first.')
        rec = self.file(key or '')
        civ = rec.get('civitai') if rec and isinstance(rec.get('civitai'), dict) else None
        if not rec or not rec.get('sha256') or not civ or not civ.get('preview_url'):
            raise ValueError('There is no Civitai picture to download for this file: look it up on Civitai first.')
        self._pv_errors.pop(rec['sha256'], None)
        self._queue_preview(rec['sha256'], civ['preview_url'])

    def _queue_preview(self, sha: str, url) -> None:
        """Queue one Civitai picture. Nothing happens while the setting is off, the settings have a problem, the
        picture is already there or already queued."""
        if not url or not isinstance(url, str) or self._inert or self._closed or not self._settings.civitai_previews:
            return
        try:
            if previews.civitai_preview_path(self._dir, sha).is_file():
                return
        except ValueError:
            return
        with self._lock:
            if sha in self._pv_queue or len(self._pv_queue) >= PREVIEW_QUEUE_MAX:
                return
            self._pv_queue[sha] = url
            self._pv_gens[sha] = self._pv_gen
            t = self._pv_thread
            if t is None or not t.is_alive():
                self._pv_thread = threading.Thread(target=self._preview_worker, name='ml-previews', daemon=True)
                self._pv_thread.start()

    def _preview_worker(self) -> None:
        """Downloads the queued pictures one at a time, with the same pacing as the lookups (one request a second).
        Ends when the queue is empty, the setting is turned off (the queue is dropped) or the app closes."""
        try:
            while not self._shutdown.is_set():
                with self._lock:
                    if self._inert or not self._settings.civitai_previews:
                        self._pv_queue.clear()
                        self._pv_gens.clear()
                    if not self._pv_queue:
                        self._pv_thread = None
                        return
                    sha = next(iter(self._pv_queue))
                    url = self._pv_queue[sha]
                    gen = self._pv_gens.get(sha, self._pv_gen)  # from when it was queued, not from now
                civitai._wait_turn()
                if self._shutdown.is_set() or not self._settings.civitai_previews:
                    continue
                if gen != self._pv_gen:
                    continue  # removed or closed while it waited its turn: the queue was cleared, drop it
                try:
                    previews.download_civitai_preview(url, self._dir, sha, guard=lambda: self._pv_save_guard(gen))
                    self._pv_errors.pop(sha, None)
                except previews.PreviewCancelled:
                    log.info('civitai preview of %s dropped: previews removed or app closing', sha[:12])
                except previews.PreviewError as e:
                    self._pv_errors[sha] = str(e)
                    log.warning('civitai preview of %s: %s', sha[:12], e)
                except Exception:
                    self._pv_errors[sha] = 'The picture could not be downloaded.'
                    log.exception('civitai preview of %s failed', sha[:12])
                with self._lock:
                    if self._pv_gens.get(sha, gen) == gen:  # not queued again since
                        self._pv_queue.pop(sha, None)
                        self._pv_gens.pop(sha, None)
                self._bump_extra()
        finally:
            with self._lock:
                if self._pv_thread is threading.current_thread():
                    self._pv_thread = None

    @contextlib.contextmanager
    def _pv_save_guard(self, gen: int):
        """Held while a downloaded picture is saved: True when it may be (nothing was removed or closed since the
        download started)."""
        with self._pv_save_lock:
            yield gen == self._pv_gen and not self._closed

    def _preview_cache_files(self) -> list[tuple[str, int]]:
        """(path, size) of the downloaded pictures: only <data folder>/previews/<sha256>.<ext>, never a link."""
        folder = self._dir / previews.CACHE_DIR
        found: list[tuple[str, int]] = []
        if not previews.cache_dir_ok(self._dir):
            return found  # the previews folder is a link out of the data folder: nothing in it is ours
        try:
            with os.scandir(folder) as it:
                for e in it:
                    try:
                        if _PREVIEW_NAME.match(e.name) and e.is_file(follow_symlinks=False):
                            found.append((e.path, e.stat(follow_symlinks=False).st_size))
                    except OSError:
                        continue
        except OSError:
            pass
        return found

    def preview_cache_info(self) -> dict:
        """{'count', 'bytes'} of the Civitai pictures downloaded so far."""
        files = self._preview_cache_files()
        return {'count': len(files), 'bytes': sum(s for _p, s in files)}

    def remove_downloaded_previews(self) -> dict:
        """Delete the downloaded Civitai pictures (only files named <sha256>.<png|jpg|webp|gif> inside the data
        folder's previews/ folder). Returns {'removed', 'bytes', 'failed'}."""
        self._refuse_if_inert()
        if not previews.cache_dir_ok(self._dir):
            raise ValueError('The previews folder in the data folder is a link to somewhere else, so nothing was '
                             'removed.')
        with self._pv_save_lock:
            self._pv_gen += 1  # a download in flight is dropped instead of saved
        with self._lock:
            self._pv_queue.clear()
            self._pv_gens.clear()
        removed = size = failed = 0
        for path, n in self._preview_cache_files():
            try:
                os.unlink(path)
                removed += 1
                size += n
            except OSError:
                failed += 1
                log.warning('could not remove the downloaded preview %s', path)
        if removed:
            self._bump_extra()
        return {'removed': removed, 'bytes': size, 'failed': failed}

    # ------------------------------------------------------------------ the pickle check (0.3.0, F8)
    #
    # .ckpt, .pt, .pth and .bin files may hold Python pickles, and loading one can run code. picklescan lists what a
    # file refers to without loading it. One background thread checks the files that have no result for their current
    # size and mtime, one file at a time, only while no scan, hashing or file action runs. The result is cached in the
    # index (pickle_scans); a file that could not be read is marked "unchecked" and tried again at the next scan.

    @staticmethod
    def _pickle_record(row: dict, entry: dict | None) -> dict | None:
        """The 'pickle' field of a record: None for a file that is not a pickle-type name."""
        if not picklescan.is_pickle_name(row['path']):
            return None
        out = {'state': 'pending', 'verdict': '', 'format': '', 'dangerous': [], 'unknown': [], 'expected': [],
               'unresolved': 0, 'reduce': 0, 'error': ''}
        if entry and same_stat(entry['size'], entry['mtime'], row['size'], row['mtime']) \
                and entry.get('rules') == _pickle_rules():
            res = entry['result']
            out.update(format=str(res.get('format') or ''), dangerous=list(res.get('dangerous') or []),
                       unknown=list(res.get('unknown') or []), expected=list(res.get('expected') or []),
                       unresolved=int(res.get('unresolved') or 0), reduce=int(res.get('reduce') or 0),
                       error=str(res.get('error') or ''))
            if entry['verdict'] == 'unchecked':
                out.update(state='not-checked', verdict='')
            else:
                out.update(state='checked', verdict=str(entry['verdict']))
        return out

    def _start_pickle_check(self) -> None:
        with self._lock:
            if self._closed or self._inert:
                return
            t = self._pickle_thread
            if t is not None and t.is_alive():
                self._pickle_again = True  # it looks once more before it ends
                return
            self._pickle_again = False
            t = threading.Thread(target=self._pickle_worker, name='ml-pickle', daemon=True)
            try:
                t.start()
            except RuntimeError:  # no thread could be made: the next scan tries again; close() never joins it
                log.exception('could not start the pickle check')
                return
            self._pickle_thread = t
            self._pickle_threads = [x for x in self._pickle_threads if x.is_alive()] + [t]

    def _pickle_turn(self) -> bool:
        """The pickle check may open one file now: nothing else scans, hashes or acts. On True the check holds the
        'busy' mark (_pickle_idle is cleared) and must call _pickle_idle.set() when it has let go of the file."""
        hs = self._hash.status()
        if hs.get('running') or hs.get('queue'):
            return False
        with self._lock:
            if self._closed or self._inert or self._shutdown.is_set() or self._act['running'] \
                    or self._scan['running']:
                return False
            self._pickle_idle.clear()
            return True

    def _pickle_worker(self) -> None:
        try:
            while not self._shutdown.is_set():
                self._pickle_pass()
                with self._lock:
                    if not self._pickle_again:
                        self._pickle_thread = None
                        return
                    self._pickle_again = False
        except Exception:
            log.exception('the pickle check failed')
        finally:
            self._pickle_idle.set()
            with self._lock:
                if self._pickle_thread is threading.current_thread():
                    self._pickle_thread = None
            self._release_index()

    def _pickle_candidates(self, skip: set) -> list[dict]:
        enabled = set(self._enabled_ids())
        known = self._index.pickle_map()
        rules = _pickle_rules()
        out = []
        look = inbox.Look()
        for r in self._index.iter_light_rows():
            if r['root_id'] not in enabled or r['key'] in skip or _broken_link(r) \
                    or not picklescan.is_pickle_name(r['path']) or inbox.not_ready(self, r, look):
                continue
            e = known.get(r['key'])
            if e and same_stat(e['size'], e['mtime'], r['size'], r['mtime']) and e.get('rules') == rules:
                continue  # checked at this size and time by the current scanner rules
            out.append(r)
        return out

    def _pickle_pass(self) -> None:
        skip: set = set()
        while not self._shutdown.is_set():
            rows = self._pickle_candidates(skip)
            if not rows:
                break
            for row in rows:
                skip.add(row['key'])
                if not self._pickle_turn():
                    return  # busy: whatever ends that work starts the check again
                try:
                    self._pickle_one(row)
                except Exception:
                    log.exception('the pickle check of %s failed', row['key'])
                finally:
                    self._pickle_idle.set()
        if not self._shutdown.is_set():
            self._index.prune_pickle()

    def _pickle_one(self, row: dict) -> None:
        path = self._local_path(row['side'], row['path'])
        if not path:
            return
        try:
            st = os.stat(path)
        except OSError:
            return  # gone or not reachable now: the next scan decides
        if not same_stat(st.st_size, st.st_mtime, row['size'], row['mtime']):
            return  # changed since it was listed: the next scan updates the row, then it is checked
        res = picklescan.scan(path)
        try:
            st = os.stat(path)
        except OSError:
            return  # gone while it was read
        if not same_stat(st.st_size, st.st_mtime, row['size'], row['mtime']):
            return  # changed while it was read: the verdict belongs to bytes that are gone; the next scan decides
        for field in ('expected', 'dangerous', 'unknown'):
            res[field] = list(res.get(field) or [])[:PICKLE_KEEP]
        verdict = 'unchecked' if res.get('format') == 'unreadable' else picklescan.verdict(res)
        if verdict == 'unchecked':
            log.warning('the pickle check of %s could not read it: %s', row['key'], res.get('error'))
        self._index.put_pickle(row['key'], row['size'], row['mtime'], verdict, res, rules=_pickle_rules())

    # ------------------------------------------------------------------ file actions (0.2.0)
    #
    # The browser sends only keys, root ids, entry strings and names; every path is derived here. Each action is
    # planned (a dry run of the same fsops operation, on the file's own side) right before it starts, and every
    # operation re-checks the file's size and mtime against the row before it changes anything.

    def _root_by_id(self, root_id: str) -> Root | None:
        for r in self._roots_all():
            if r.id == root_id:
                return r
        return None

    def _action_roots(self, side: str) -> list[str]:
        """The folders the app may change on one side: enabled roots that are not a Hugging Face cache."""
        return [r.path for r in self._roots_all() if r.side == side and r.enabled and r.kind != 'hf_cache']

    def _all_roots(self, side: str) -> list[str]:
        return [r.path for r in self._roots_all() if r.side == side]

    @staticmethod
    def _holding_override(side: str) -> str:
        return os.environ.get('RULZ_ML_HOLDING_WIN' if side == 'win' else 'RULZ_ML_HOLDING_WSL', '') or ''

    def _refusal(self, row: dict, look=None, quick: bool = False) -> str:
        """Why no action may touch this row ('' = allowed). look: see inbox.not_ready (only for a plan of many files).
        quick (0.17.0): from memory only, for what the page shows."""
        root = self._root_by_id(row['root_id'])
        if root is None or not root.enabled:
            return 'That source is turned off or no longer listed.'
        if root.kind == 'hf_cache':
            return 'Hugging Face cache files are look-only.'
        if inbox.not_ready(self, row, look, quick):  # 0.10.0: kept with its hash, but nothing acts on it yet
            return 'This file in the Downloads inbox is not a finished download right now: wait until it has been ' \
                   'unchanged for a minute.'
        if _broken_link(row):
            return 'This link points to a missing file.'
        why = backups.row_refusal(row)  # 0.16.0
        if why:
            return why
        why = repairs.refusal_for(self, row)  # 0.17.0
        if why:
            return why
        if row['side'] == 'wsl' and not self._active:
            return 'WSL is not available.'
        return ''

    def _op(self, side: str, req: dict, cancel: threading.Event | None = None, track: bool = False,
            notify=None) -> dict:
        """Run one fsops operation on a side (Windows in this process, WSL through the agent)."""
        if side == 'win':
            return fileops.run_win(req, self._progress_add if track else None, cancel, notify)
        # 0.9.0: while the app closes, a batch's after-move steps for the file it just moved keep their distro
        distro = self._wsl_distro() or getattr(self._op_pin, 'distro', '') or ''
        if not distro:
            raise OpFailed('unsupported', 'WSL did not answer.' if self._unanswered else 'WSL is not available.')
        return fileops.run_wsl(distro, req, self._progress_set if track else None, cancel, notify)

    @staticmethod
    def _mnt_to_win(path: str) -> str:
        return wsl.mnt_to_win(path)

    def _win_holding_problem(self, wsl_holding: str, create: bool) -> str:
        """WSL's /mnt/<x>/.rulz-model-trash is the Windows folder <X>:\\.rulz-model-trash: its privacy is made and
        checked from the Windows side (ownership on drvfs means nothing). '' = fine, or not a /mnt holding."""
        win = self._mnt_to_win(wsl_holding)
        if not win or not fsops.IS_WINDOWS:
            return ''
        try:
            if create:
                fsops.guard_test_path(win)  # under the test suite this PC's real <X>:\.rulz-model-trash is never made
                return fsops.ensure_holding(win)
            return fsops.holding_problem(win) if os.path.lexists(win) else fsops.holding_volume_problem(win)
        except (OSError, fsops.OpError) as e:
            return 'The holding folder %s could not be made: %s' % (win, e)

    def _ready_holding(self, side: str, req: dict, planned: str | None) -> dict:
        """Before a real hold: use the holding folder the plan found, and for WSL's /mnt/<x> make it private from
        the Windows side first."""
        req = dict(req)
        if planned and not req.get('holding'):
            req['holding'] = planned
        if side == 'wsl' and req.get('holding'):
            problem = self._win_holding_problem(req['holding'], create=True)
            if problem:
                raise OpFailed('unsafe', problem)
        return req

    def _progress_add(self, n: int, phase: str) -> None:
        with self._lock:
            self._act['done'] += int(n)
            self._act['phase'] = phase

    def _progress_set(self, done: int, total: int, phase: str) -> None:
        with self._lock:
            base = self._act.get('_base', 0)
            self._act['done'] = base + int(done)
            if total:
                self._act['total'] = max(self._act['total'], base + int(total))
            self._act['phase'] = phase or self._act['phase']

    @staticmethod
    def _join(side: str, folder: str, *parts: str) -> str:
        # side "win" on a Linux host is this machine's own file system: slashes
        return (posixpath if side == 'wsl' or not fsops.IS_WINDOWS else ntpath).join(folder, *parts)

    @staticmethod
    def _to_mnt(win_path: str) -> str:
        p = wsl.to_wsl_path(win_path)
        if not p.startswith('/mnt/'):
            raise ValueError('Only files on a drive letter can be moved between Windows and WSL.')
        return p

    def _row_fields(self, side: str, path: str, root: Root, row: dict, real: str | None = None) -> dict:
        """The index fields of a file after an action moved it to path. real_path as the scan stores it: a link
        keeps its target's; any other file gets the real path of its folder + its name (headers.model_file_item),
        given by the operation that ran on the file's own side (real), else worked out here when this process
        is on that side. A WSL file seen from Windows without one keeps the row's previous real_path (never the
        unresolved path: the next scan sets it right)."""
        pm = posixpath if side == 'wsl' else ntpath
        if side == 'wsl':
            rel = posixpath.relpath(path, root.path)
        else:
            rel = ntpath.relpath(path, root.path).replace('\\', '/')
        if row.get('is_link'):
            real_path = row['real_path']
        elif isinstance(real, str) and real:
            real_path = real
        elif side == 'win' or not fsops.IS_WINDOWS:
            real_path = fsops.resolved_path(path)
        else:
            real_path = row.get('real_path') or path
        return {'key': '%s:%s' % (side, path), 'side': side, 'path': path, 'name': pm.basename(path),
                'folder': pm.dirname(path), 'root_id': root.id, 'root_label': root.label, 'rel': rel,
                'real_path': real_path}

    def _hash_ok(self, row: dict) -> bool:
        """The stored hash can stand in for an independent hash: state done and made at the row's size and mtime."""
        return bool(row.get('sha256')) and row.get('hash_state') == 'done' and \
            same_stat(row.get('sha_size'), row.get('sha_mtime'), row['size'], row['mtime'])

    def _parse_entry(self, entry: str) -> dict:
        """An entry string from the latest held() listing (others are refused)."""
        e = self._held_seen.get(entry or '')
        if e is None:
            raise ValueError('That holding entry is not in the latest list: refresh the Holding tab.')
        return e

    def _workflow_warning(self, op: str, row: dict) -> str:
        """The workflows that use this file (up to WORKFLOW_PLAN_NAMES by name), or '' when there are none or the
        workflow folders are not read."""
        try:
            rec = self._assemble()[1].get(row['key'])
        except Exception:
            log.exception('could not look up the workflows of %s', row.get('key'))
            return ''
        used = (rec or {}).get('used_by') or []
        if not used:
            return ''
        names = [w['workflow'] + (' (possible)' if w['match'] != 'yes' else '') for w in used[:WORKFLOW_PLAN_NAMES]]
        more = len(used) - len(names)
        what = {'rename': 'the rename', 'move': 'the move', 'delete': 'the delete'}.get(op, 'this')
        return 'These workflows use this file and will not find it after %s: %s%s.' % (
            what, ', '.join(names), ' (and %d more)' % more if more > 0 else '')

    def _by_real(self) -> dict[str, list[dict]]:
        """real_id -> the current records with it, in their order. Kept while the records are the current ones."""
        records = self._assemble()[0]
        cached = self._real_cache
        if cached is not None and cached[0] is records:
            return cached[1]
        out: dict[str, list[dict]] = {}
        for r in records:
            out.setdefault(r['real_id'], []).append(r)
        self._real_cache = (records, out)
        return out

    def _other_side_warning(self, op: str, row: dict) -> list[str]:
        """The rows of the other side (Windows, WSL) that are this very file or links to it."""
        real = batch.physical(row['side'], row['real_path'] or row['path'], (self._active,), long_names=False)
        others = [r for r in self._by_real().get(real, []) if r['side'] != row['side']]
        if not others:
            return []
        what = {'delete': 'will not find it any more', 'rename': 'will not find it under its old name'}.get(
            op, 'will not find it at its old place')
        return ['This file is also listed on the %s side, as the same file or a link to it, which %s: %s'
                % ('WSL' if row['side'] == 'win' else 'Windows', what, ', '.join(r['path'] for r in others[:5]))]

    def _warnings(self, op: str, row: dict, root: Root | None, cross: bool) -> list[str]:
        out = []
        if not row.get('is_link'):
            links = [r for r in self._index.rows_by_real(row['side'], row['real_path'])
                     if r['key'] != row['key'] and r.get('is_link')]
            if links:
                out.append('%d other listed file%s link%s to this file and will point to a missing file: %s'
                           % (len(links), '' if len(links) == 1 else 's', 's' if len(links) == 1 else '',
                              ', '.join(r['path'] for r in links[:5])))
            out.extend(self._other_side_warning(op, row))
        run = row.get('run') or {}
        if run.get('how') == 'folder':
            out.append('This file belongs to the RulZ AI Trainer run "%s" (found by its folder); after this the run '
                       'is found by hash only.' % (run.get('job') or run.get('run_id') or ''))
        named = self._workflow_warning(op, row)
        if named:
            out.append(named)
        elif root is not None and root.kind == 'comfyui':
            out.append('ComfyUI workflows that name this file need the new name.' if op != 'delete' else
                       'ComfyUI workflows that name this file will not find it.')
        days = self._settings.holding_days
        when = ('or the entry is %d days old' % days) if days > 0 else '(automatic removal is off)'
        if op == 'delete':
            out.append('Delete frees no space until the holding folder is emptied %s.' % when)
        if cross:
            out.append('The original goes to the holding folder after the copy is verified: the space is freed only '
                       'when the holding folder is emptied %s.' % when)
        return out

    def _hold_request(self, row: dict) -> dict:
        """The 'hold' request of a Delete of this index row (without dry_run and verify)."""
        side = row['side']
        return {'path': row['path'], 'roots': self._action_roots(side), 'expect_size': row['size'],
                'expect_mtime': row['mtime'], 'op': 'hold', 'holding': self._holding_override(side),
                'root_id': row['root_id'], 'reason': 'delete',
                'sha256': row['sha256'] if self._hash_ok(row) else None, 'all_roots': self._all_roots(side)}

    def _plan(self, op: str, key: str = '', new_name: str = '', root_id: str = '', folder: str = '',
              entry: str = '', listings: dict | None = None, hold_dry: dict | None = None,
              empty_all: bool = False, warnings: bool = True, look=None) -> dict:
        """Plan an action (dry runs, nothing changes). Raises ValueError or OpFailed with the refusal. listings
        (Empty only): one call's own holding folder listings, see _fresh_entry. hold_dry (Delete only, the batch):
        key -> (request, dry-run answer or the OpFailed it gave), used only when the request is the one this plan
        makes now; otherwise the dry run is made here as usual. warnings=False (a running batch, which shows no
        dialog): the texts for the dialog are left out; they need the whole library view, which each moved file resets.
        look: the inbox plan's one listing of the Downloads folder (inbox.Look)."""
        self._refuse_if_inert()
        if op in ('rename', 'move', 'delete'):
            row = self._index.get(key or '')
            if row is None:
                raise ValueError('That file is not in the library any more.')
            why = self._refusal(row, look)
            if why:
                raise ValueError(why)
            unproven = inbox.unproven(row)  # 0.10.0: a Downloads file whose format does not show it whole
            if unproven and op in ('rename', 'move'):
                # a move would hash the whole file (cross-drive) or put a half download into a model folder
                raise ValueError(inbox.UNPROVEN_REFUSAL % (row.get('error') or 'its format does not show it whole'))
            side = row['side']
            root = self._root_by_id(row['root_id'])
            base = {'path': row['path'], 'roots': self._action_roots(side), 'expect_size': row['size'],
                    'expect_mtime': row['mtime']}
            info = {'op': op, 'row': row, 'side': side, 'root': root, 'cross': False, 'needs_hash': False,
                    'name': row['name']}
            if op == 'rename':
                req = dict(base, op='rename', new_name=new_name or '')
                plan = self._op(side, dict(req, dry_run=True))
                info.update(kind='rename', req=req, target=plan['target'],
                            files=[{'path': f['path'], 'size': f['size'], 'model': f['model'],
                                    'ident': f.get('ident')} for f in plan['files']])
            elif op == 'delete':
                req = self._hold_request(row)
                ready = (hold_dry or {}).get(key)
                if ready is not None and ready[0] == req:  # the batch's one run for its side planned exactly this request
                    if isinstance(ready[1], Exception):
                        raise ready[1]
                    plan = ready[1]
                else:
                    plan = self._op(side, dict(req, dry_run=True))
                problem = self._win_holding_problem(plan['holding'], create=False) if side == 'wsl' else ''
                if problem:
                    raise OpFailed('unsafe', problem)
                info.update(kind='hold', req=req, target=plan['holding'], holding_planned=plan['holding'],
                            files=[{'path': f['orig_path'], 'size': f['size'], 'model': f['model'],
                                    'ident': f.get('ident')}
                                   for f in plan['files']])
            else:
                self._plan_move(info, base, root_id, folder)
            info['warnings'] = self._warnings(op, row, root, info['cross']) if warnings else []
            if unproven:  # Delete only (the others are refused above)
                info['warnings'].insert(0, inbox.UNPROVEN_DELETE_WARNING)
            if info.get('shared'):
                info['warnings'].append('The side files (previews, notes) are shared with %s and stay where they '
                                        'are.' % info['shared'])
            elif op != 'move' and plan.get('shared'):
                info['warnings'].append('The side files (previews, notes) are shared with %s and stay where they '
                                        'are.' % plan['shared'])
            # the inbox plan (look given) says this once for the whole list, see inbox.plan
            if warnings and look is None and self._onto_wsl_disk(info):
                short = wslhost.shortfall(sum(int(f['size'] or 0) for f in info['files']), self._wsl_host())
                if short:
                    info['warnings'].append(short)
            return info
        if op == 'restore':
            e = self._parse_entry(entry)
            self._entry_usable(e)
            why = repairs.entry_refusal(self, e)
            if why:
                raise ValueError(why)
            req = {'op': 'restore', 'holding': e['holding'], 'id': e['id'], 'new_name': new_name or '',
                   'roots': self._action_roots(e['side'])}
            plan = self._op(e['side'], dict(req, dry_run=True))
            warnings = []
            if plan.get('skipped'):
                warnings.append('Not in the holding folder, so not restored: %s' % ', '.join(plan['skipped']))
            root = self._root_by_id(e.get('root_id') or '')
            warnings.append('Rescan %s afterwards to list the file again.' % (root.label if root else 'its folder'))
            return {'op': op, 'kind': 'restore', 'side': e['side'], 'req': req, 'entry': e, 'cross': False,
                    'needs_hash': False, 'name': next((f['name'] for f in e['files'] if f.get('model')), e['id']),
                    'target': plan['files'][0]['path'] if plan['files'] else '',
                    'files': [{'path': f['path'], 'size': f['size'], 'model': i == 0, 'ident': f.get('ident'),
                               'from': f.get('from')}
                              for i, f in enumerate(plan['files'])], 'warnings': warnings}
        if op == 'empty':
            e = self._fresh_entry(self._parse_entry(entry), listings)
            self._entry_usable(e)
            why = repairs.entry_refusal(self, e)
            if why:
                raise ValueError(why)
            if not self._entry_finished(e):
                raise ValueError('The move into the holding folder did not finish for this entry, so Empty is '
                                 'switched off for it. Restore puts back the files that are there.')
            warnings = ['This removes the files for good. It cannot be undone.']
            if e.get('reason') == repairs.OP:  # 0.17.0: the damaged file of a repair
                if empty_all:
                    raise ValueError(repairs.EMPTY_ALL)
                warnings.insert(0, repairs.EMPTY_WARNING)
            elif e.get('check_pending'):  # 0.9.0
                if empty_all:
                    raise ValueError(EMPTY_ALL_PENDING)
                warnings.insert(0, PENDING_WARNING)
            return {'op': op, 'kind': 'empty', 'side': e['side'], 'entries': [e], 'cross': False,
                    'needs_hash': False, 'name': e['id'], 'target': e['holding'],
                    'files': [{'path': self._join(e['side'], e['holding'], e['id'], f['name']), 'size': f['size'],
                               'ident': f.get('ident'),
                               'model': bool(f.get('model'))} for f in e['files'] if f.get('present')],
                    'warnings': warnings}
        raise ValueError('Unknown action.')

    def _move_dest(self, root_id: str, folder: str) -> tuple:
        """(source, folder path) a file may be put into, or ValueError: a source that is turned on and takes files,
        and a plain folder below it that is not in a backup folder."""
        dest = self._root_by_id(root_id or '')
        if dest is None or not dest.enabled:
            raise ValueError('Choose a source that is turned on.')
        if dest.kind == 'hf_cache':
            raise ValueError('Files cannot be moved into a Hugging Face cache.')
        if dest.kind == config.INBOX_KIND:
            raise ValueError('Files cannot be moved into the Downloads inbox.')
        if dest.side == 'wsl' and not self._active:
            raise ValueError('WSL is not available.')
        try:
            segs = fsops.check_folder(folder or '')
        except fsops.OpError as e:
            raise ValueError(e.message)
        dest_dir = self._join(dest.side, dest.path, *segs) if segs else dest.path
        why = backups.folder_refusal(self, dest.side, dest_dir)  # 0.16.0
        if why:
            raise ValueError(why)
        return dest, dest_dir

    def _plan_move(self, info: dict, base: dict, root_id: str, folder: str) -> None:
        row, side = info['row'], info['side']
        dest, dest_dir = self._move_dest(root_id, folder)
        info.update(dest=dest, dest_dir=dest_dir)
        if dest.side == side:
            req = dict(base, op='move', dest_dir=dest_dir)
            try:
                plan = self._op(side, dict(req, dry_run=True))
                info.update(kind='move', req=req, target=plan['target'], shared=plan.get('shared') or '',
                            files=[{'path': f['path'], 'size': f['size'], 'model': f['model'],
                                    'ident': f.get('ident')} for f in plan['files']])
                return
            except OpFailed as e:
                if e.code != 'cross':
                    raise
        if row.get('is_link'):
            raise ValueError('A link cannot be moved to another drive: move the file it points to.')
        # a verified copy, then the original goes to its own side's holding folder
        if side == dest.side == 'win':
            runner, src, ddir = 'win', row['path'], dest_dir
            roots, dest_roots = self._action_roots('win'), []
        else:
            runner = 'wsl'
            src = row['path'] if side == 'wsl' else self._to_mnt(row['path'])
            ddir = dest_dir if dest.side == 'wsl' else self._to_mnt(dest_dir)
            roots = self._action_roots('wsl')
            dest_roots = []
            for p in self._action_roots('win'):
                try:
                    dest_roots.append(self._to_mnt(p))
                except ValueError:
                    pass
        req = {'op': 'copy', 'src': src, 'dest_dir': ddir, 'op_id': os.urandom(6).hex(), 'roots': roots,
               'dest_roots': dest_roots, 'expect_size': row['size'], 'expect_mtime': row['mtime']}
        plan = self._op(runner, dict(req, dry_run=True))
        hold_req = dict(base, op='hold', holding=self._holding_override(side), root_id=row['root_id'],
                        reason='move-source', all_roots=self._all_roots(side))
        # the original goes to its holding folder after the copy: check that now, before copying anything
        why = 'The original could not go to the holding folder afterwards, so it cannot be moved to another drive: '
        try:
            held_plan = self._op(side, dict(hold_req, dry_run=True))
        except OpFailed as e:
            raise OpFailed(e.code, why + e.message)
        problem = self._win_holding_problem(held_plan['holding'], create=False) if side == 'wsl' else ''
        if problem:
            raise OpFailed('unsafe', why + problem)
        target = self._join(dest.side, dest_dir, row['name'])
        info.update(kind='copy', req=req, hold_req=hold_req, runner=runner, target=target, cross=True,
                    holding_planned=held_plan['holding'],
                    needs_hash=not self._hash_ok(row), partials=plan['partials'], shared=plan.get('shared') or '',
                    files=[{'path': f['path'], 'size': f['size'], 'model': f['model'], 'ident': f.get('ident')}
                           for f in plan['files']])

    @staticmethod
    def _onto_wsl_disk(info: dict) -> bool:
        """A planned move that copies from another disk into a WSL folder that is not under /mnt/<x>."""
        return bool(info['op'] == 'move' and info['cross'] and info['dest'].side == 'wsl'
                    and not wsl.mnt_to_win(info['dest_dir']))

    @staticmethod
    def _inputs(op: str, key: str = '', new_name: str = '', root_id: str = '', folder: str = '',
                entry: str = '') -> dict:
        return {'op': op, 'key': key or '', 'new_name': new_name or '', 'root_id': root_id or '',
                'folder': folder or '', 'entry': entry or ''}

    @staticmethod
    def _fingerprint(info: dict, inputs: dict) -> str:
        """A hash over what the user is shown and asked to confirm: the action and its inputs, the target, and every
        file with its size and identity (size, mtime_ns, inode, device as lstat reads them now). For Empty: each
        entry's journal file list with what is present now."""
        data = {'inputs': inputs, 'target': info.get('target'), 'cross': bool(info.get('cross')),
                'files': [[f.get('path'), f.get('size'), f.get('ident')] for f in info.get('files') or []]}
        if info.get('kind') == 'empty':
            data['entries'] = [[e['holding'], e['id'], e.get('state'), e.get('held_at'),
                                [[f.get('name'), f.get('present'), f.get('ident')] for f in e.get('files') or []]]
                               + ([True] if e.get('check_pending') else [])  # 0.9.0: older fingerprints unchanged
                               for e in info.get('entries') or []]
        raw = json.dumps(data, sort_keys=True, default=str).encode('utf-8')
        return hashlib.sha256(raw).hexdigest()

    def plan_action(self, op: str, key: str = '', new_name: str = '', root_id: str = '', folder: str = '',
                    entry: str = '') -> dict:
        """Dry run for the confirm dialog. Blocks for a WSL file (one agent run): call it off the UI loop. The plan's
        'fingerprint' goes back with the action (rename/move/delete/restore/empty(..., fingerprint=...)): the action
        is refused (PlanChanged, code 'changed') when the files no longer match what the dialog showed."""
        return self._plan_answer(op, self._inputs(op, key, new_name, root_id, folder, entry),
                                 lambda: self._plan(op, key, new_name, root_id, folder, entry))

    def plan_empty_entries(self, entry_ids: list[str], empty_all: bool = False) -> list[dict]:
        """plan_action('empty', entry=e) for each entry, in order, with exactly its answer (refusal, files,
        fingerprint), but each holding folder is listed once for the whole call (one agent run on WSL), not once per
        entry. The listings are not kept after the call: the confirm lists again. Blocks for WSL entries: call it off
        the UI loop. empty_all (Empty all, 0.9.0): an entry whose kept copy was never confirmed is refused
        (EMPTY_ALL_PENDING), so it is left out; planned on its own it carries PENDING_WARNING."""
        listings: dict = {}
        return [self._plan_answer('empty', self._inputs('empty', entry=e),
                                  lambda e=e: self._plan('empty', entry=e, listings=listings, empty_all=empty_all))
                for e in entry_ids]

    def _plan_answer(self, op: str, inputs: dict, plan) -> dict:
        """plan_action's answer for one plan() call: the plan with its fingerprint, or the refusal."""
        out = {'ok': False, 'refusal': '', 'files': [], 'target': '', 'cross': False, 'needs_hash': False,
               'warnings': [], 'fingerprint': ''}
        try:
            info = plan()
        except (ValueError, OpFailed) as e:
            out['refusal'] = getattr(e, 'message', None) or str(e)
            return out
        except Exception as e:  # never let a dialog crash
            log.exception('planning %s failed', op)
            out['refusal'] = str(e)
            return out
        out.update(ok=True, files=info['files'], target=info['target'], cross=info['cross'],
                   needs_hash=info['needs_hash'], warnings=info['warnings'],
                   fingerprint=self._fingerprint(info, inputs))
        return out

    def rename(self, key: str, new_name: str, fingerprint: str | None = None) -> None:
        self._start_action('rename', fingerprint, key=key, new_name=new_name)

    def move(self, key: str, root_id: str, folder: str, fingerprint: str | None = None) -> None:
        self._start_action('move', fingerprint, key=key, root_id=root_id, folder=folder)

    def delete(self, key: str, fingerprint: str | None = None) -> None:
        self._start_action('delete', fingerprint, key=key)

    def restore(self, entry: str, new_name: str = '', fingerprint: str | None = None) -> None:
        self._start_action('restore', fingerprint, entry=entry, new_name=new_name)

    def empty(self, entries: list[str], fingerprint: str | list[str] | None = None, empty_all: bool = False) -> None:
        """Remove held entries for good (entries must come from the latest held() listing). fingerprint: one per
        entry (a list, in the same order), as plan_action('empty', entry=...) or plan_empty_entries gave them. Every
        entry is planned again now, in order, each holding folder listed once for this call (never the dialog's
        listing); the first entry that cannot be emptied refuses the whole call."""
        self._refuse_if_inert()
        entries = list(entries)  # first: an empty iterable must be refused too
        if not entries:
            raise ValueError('Choose an entry.')
        self._check_idle()
        listings: dict = {}
        infos = [self._plan('empty', entry=e, listings=listings, empty_all=empty_all) for e in entries]
        if fingerprint is not None:
            given = [fingerprint] if isinstance(fingerprint, str) else list(fingerprint)
            now = [self._fingerprint(i, self._inputs('empty', entry=e)) for i, e in zip(infos, entries)]
            if given != now:
                raise PlanChanged()
        info = {'op': 'empty', 'kind': 'empty', 'side': '', 'name': '%d entr%s' % (len(infos), 'y' if len(infos) == 1
                                                                                  else 'ies'),
                'entries': [i['entries'][0] for i in infos]}
        self._launch(info)

    # ---- 0.9.0: many files at once (batch.py), Keep one copy of each, LoRA run view

    def plan_batch(self, keys, keep: dict | None = None, include_no_space=()) -> dict:
        """Dry run of a batch move to Holding (Delete only): {'items': [{key, name, path, side, size, keeper_key,
        frees_no_space, refusal, warnings, model_ident, included, last_copy}], 'total_bytes', 'fingerprint'}.
        last_copy (0.21.0): '' or why no healthy copy of the file would be left ('only', 'last', 'unknown', see
        batch._warn_last_copies); the sentence is the first of its warnings. keep: key to
        delete -> key of the copy that is kept (Keep one copy of each). A hard link of its kept copy frees no space
        and is left out unless its key is in include_no_space. Blocks (one agent run for the WSL files): call it off
        the UI loop."""
        return batch.plan_batch(self, keys, keep, include_no_space)

    def delete_many(self, keys, keep: dict | None = None, include_no_space=(), fingerprint: str | None = None) -> None:
        """Move many files to Holding, one after the other on one worker thread (op 'batch' in action_status). Every
        file is planned again now; a fingerprint that is not the new plan's raises PlanChanged. The first failure
        stops the batch; the files already moved stay in Holding."""
        batch.delete_many(self, keys, keep, include_no_space, fingerprint)

    def keep_one_plan(self, rule: str, root_id: str = '') -> list[dict]:
        """Keep one copy of each duplicate group: rule 'folder' (members under root_id first, then oldest),
        'oldest', 'newest' or 'shortest' (path). Per group: keeper_key, delete_keys, left_alone, skipped."""
        return batch.keep_one_plan(self, rule, root_id)

    # ---- 0.10.0: the Downloads inbox (inbox.py; see the contract)

    def inbox_settings(self) -> dict:
        """{'path', 'on', 'target_root', 'target_root_effective', 'target_choices': [{'id', 'label', 'side'}],
        'error'}."""
        target, why = inbox.target_root(self)
        st = inbox.status(self)
        return {'path': self._settings.inbox_path or '', 'on': self._inbox_root_obj is not None,
                'target_root': self._settings.inbox_target_root or '',
                'target_root_effective': target.id if target is not None else '',
                'target_why': why,
                'target_choices': [{'id': r.id, 'label': r.label, 'side': r.side} for r in self._settings.roots
                                   if r.enabled and r.kind == 'comfyui'],
                'error': st['error']}

    def set_inbox(self, path: str) -> None:
        """Turn the inbox on for this Windows folder ('' = off). ValueError with the refusal. Saves the setting, drops
        the rows of the old inbox folder (files untouched) and (re)starts the polling."""
        self._refuse_if_inert()
        path = (path or '').strip()
        # One at a time with configure, the poller's start/stop and close (_inbox_cfg_lock); the check and the save
        # under self._lock, as add_root / add_workflow_folder do their overlap check and save, so neither can pass
        # its check against the other's old state.
        with self._inbox_cfg_lock:
            with self._lock:
                if self._closed:
                    raise ValueError('The app is closing.')
                if self._act['running'] and self._act['op'] != 'auto-empty':
                    raise ValueError('A file action is running: wait for it to finish.')
                if inbox.thread_alive(self) and self._inbox_stop is not None and self._inbox_stop.is_set():
                    raise ValueError('The Downloads inbox is still finishing its last look at the folder: try again '
                                     'in a moment.')
                norm = inbox.check_path(self, path) if path else ''
                cur = self._inbox_root_obj
                if norm and cur is not None and cur.path == norm and self._settings.inbox_path == norm:
                    return
                repairs.check_inbox(self)  # 0.17.0
                self._remember_root_holdings([cur] if cur is not None else [])
                new = dataclasses.replace(self._settings, inbox_path=norm)
                self._write_settings(new)
                self._settings = new
            inbox.configure(self)

    def set_inbox_target(self, root_id: str) -> None:
        """The ComfyUI source the inbox suggests ('' = the only turned-on one)."""
        self._refuse_if_inert()
        root_id = (root_id or '').strip()
        if root_id:
            r = self._root_by_id(root_id)
            if r is None or not r.enabled or r.kind != 'comfyui':
                raise ValueError('Choose a ComfyUI folder that is turned on.')
        with self._lock:
            new = dataclasses.replace(self._settings, inbox_target_root=root_id)
            self._write_settings(new)
            self._settings = new

    @staticmethod
    def downloads_folder() -> str:
        """The user's Downloads folder ('' when there is none): for a "Use my Downloads folder" button."""
        return inbox.downloads_folder()

    def inbox_status(self) -> dict:
        """{'on', 'path', 'polling', 'last_poll', 'ready', 'waiting', 'scanning', 'error'}."""
        return inbox.status(self)

    def inbox_list(self) -> list[dict]:
        """The finished downloads with their suggestion (see the contract, "Suggestions")."""
        return inbox.inbox_list(self)

    def inbox_waiting(self) -> list[dict]:
        """Files seen but not ready: [{'name', 'path', 'size', 'reason', 'why', 'since'}]."""
        return inbox.inbox_waiting(self)

    def inbox_plan_moves(self, items) -> dict:
        """One plan for moving the ticked files: items = [{'key', 'root_id', 'folder'}]. Blocks: off the UI loop."""
        return inbox.plan(self, items)[0]

    def inbox_move_many(self, items, fingerprint: str | None) -> None:
        """Start the confirmed move (PlanChanged when the plan is not the one confirmed); follow action_status()."""
        inbox.move_many(self, items, fingerprint)

    def inbox_check_now(self) -> None:
        """Look at the inbox folder at once (the polling thread wakes)."""
        self._inbox_wake.set()

    def _inbox_tick(self, now: float | None = None, wall: float | None = None) -> bool:
        """One poll and, when due, the inbox scan (the thread calls this; tests call it with their own clock)."""
        return inbox.tick(self, now, wall)

    # ---- 0.16.0: verified backup (backups.py; see the contract)

    def backup_look(self) -> dict:
        """The backup folder now: {'state', 'message', 'path', 'free', 'total', 'leftovers': [{'path', 'size'}],
        'store': {'state', 'detail', 'read_only', 'backup_ok'}}. state: 'off', 'connected', 'not_connected',
        'other_drive', 'copied_drive', 'needs_marker' or 'read_only'. Changes nothing. Blocks: off the UI loop."""
        return backups.look(self)

    def set_backup_folder(self, parent: str) -> dict:
        """Keep the backups in <parent>/RulZ-Model-Backup (or in that folder when it is given itself): made when it is
        missing, taken over when it is one already. The answer is backup_look()'s. ValueError with the refusal.
        Blocks: off the UI loop."""
        return backups.set_folder(self, parent)

    def use_backup_folder(self, new: bool = False) -> dict:
        """The user's yes to a folder in state 'needs_marker' (its marker is written again), or with new=True to one in
        state 'copied_drive' (it gets its own identity). Answer, errors and blocking as set_backup_folder."""
        return backups.use_folder(self, new)

    def turn_off_backup(self) -> None:
        """Forget the backup folder. Nothing on the drive changes, and its records are kept."""
        backups.turn_off(self)

    def restore_backup_store(self) -> None:
        """Only when the backup list is damaged and backup_ok: its previous version takes its place."""
        backups.restore_store(self)

    def rebuild_backup_store(self) -> None:
        """Only when the backup list is damaged and the drive is connected: a new list from what the backups on the
        drive say about themselves, each 'unchecked'. Blocks: off the UI loop."""
        backups.rebuild_store(self)

    def backup_list(self) -> dict:
        """{'state', 'connected', 'message', 'store', 'items'}: one item per content of the library and per backup (see
        the contract). Blocks for a sleeping drive: off the UI loop."""
        return backups.list_all(self)

    def backup_plan(self, shas) -> dict:
        """One plan for backing up these contents (SHA-256s); each refused one says why. ValueError when no plan can be
        made at all (not connected, the backup list is damaged). Blocks: off the UI loop."""
        return backups.plan(self, shas)[0]

    def backup_run(self, shas, fingerprint: str | None) -> None:
        """Start the confirmed backup (PlanChanged when the plan is not the one confirmed); follow action_status().
        Blocks while it plans again."""
        backups.start(self, shas, fingerprint)

    def backup_check(self, shas=None) -> None:
        """Read backups again and compare them with their SHA-256 (None: all of them); follow action_status(). Can be
        cancelled. Writes nothing to the backup drive."""
        backups.start_check(self, shas)

    def copy_back_plan(self, sha: str, root_id: str, folder: str, new_name: str = '') -> dict:
        """Dry run of copying one backup into a folder of a source; the answer is plan_action's. Blocks."""
        return backups.copy_back_plan(self, sha, root_id, folder, new_name)

    def copy_back(self, sha: str, root_id: str, folder: str, new_name: str = '',
                  fingerprint: str | None = None) -> None:
        """Start the confirmed copy back (PlanChanged when the plan is not the one confirmed); follow
        action_status(). The backup is only read, and no file is ever replaced. Blocks while it plans again."""
        backups.start_copy_back(self, sha, root_id, folder, new_name, fingerprint)

    def _do_backup(self, info: dict) -> tuple:
        return backups.do_backup(self, info)

    def _do_copy_back(self, info: dict) -> tuple:
        return backups.do_copy_back(self, info)

    # ---- 0.17.0: repair from a healthy copy (repairs.py; see the contract)

    def repair_donors(self, key: str) -> dict:
        """The healthy copies a file flagged "Changed on disk" can be repaired from, the best first: {'ok', 'refusal',
        'file': {'key', 'name', 'path', 'side', 'size'}, 'donors': [{'id', 'kind' ('library' | 'backup'), 'path',
        'source', 'side', 'status', 'warnings'}], 'none_text' (why there is none)}. Blocks: off the UI loop."""
        return repairs.donors(self, key)

    def repair_plan(self, key: str, donor_id: str) -> dict:
        """Dry run of a repair from that copy: {'ok', 'refusal', 'from', 'target', 'holding', 'size', 'free',
        'warnings', 'steps', 'fingerprint'}. Changes nothing. Blocks: off the UI loop."""
        return repairs.plan(self, key, donor_id)

    def repair(self, key: str, donor_id: str, fingerprint: str | None) -> None:
        """Start the confirmed repair (PlanChanged when the plan is not the one confirmed); follow action_status().
        Can be cancelled until the damaged file is moved. Blocks while it plans again."""
        repairs.start(self, key, donor_id, fingerprint)

    def repair_open(self) -> list[dict]:
        """The repairs that are not finished: [{'id', 'name', 'path', 'held_path', 'state', 'text', 'can_try'}]. One
        that is being worked on right now is left out. From memory."""
        return repairs.open_list(self)

    def repair_try_again(self, repair_id: str) -> None:
        """Look at an open repair again and finish or undo it; follow action_status(). ValueError when it cannot be."""
        repairs.try_again(self, repair_id)

    def repair_stop(self, repair_id: str) -> None:
        """The user gives an open repair up (after a confirmation): the message says where everything is. No model file
        is changed. The complete copy next to it is kept when nothing has the name of the file, or when it is not known
        what does (see fsops repair-stop). Follow action_status()."""
        repairs.stop(self, repair_id)

    def _do_repair(self, info: dict) -> tuple:
        return repairs.do_repair(self, info)

    def runs_view(self) -> list[dict]:
        """The RulZ Trainer runs with at least two linked files, with each file's epoch or step (see batch.py)."""
        return batch.runs_view(self)

    def _check_idle(self) -> None:
        self._refuse_if_inert()
        with self._lock:
            if self._closed:
                raise ValueError('The app is closing.')
            if self._act['running']:
                raise ValueError('Another file action is running: wait for it to finish.')
            if self._scan['running']:
                raise ValueError('A scan is running: wait for it to finish.')
            if self._inbox_scanning:
                raise ValueError('The Downloads inbox is being read: try again in a moment.')

    def _start_action(self, op: str, fingerprint: str | None = None, **kw) -> None:
        """Plan again right now; with a fingerprint the new plan must be the one the user confirmed."""
        self._check_idle()
        try:
            info = self._plan(op, **kw)
        except OpFailed as e:
            raise ValueError(e.message)
        if fingerprint is not None and self._fingerprint(info, self._inputs(op, **kw)) != fingerprint:
            raise PlanChanged()
        self._launch(info)

    def _take_slot(self, op: str, name: str, allow_scan: bool = False) -> bool:
        """Become the one running action. allow_scan: the auto-empty only touches holding folders, which scans
        skip, so it may run beside a scan (and a scan may start beside it)."""
        with self._lock:
            if self._closed or self._act['running'] or (self._scan['running'] and not allow_scan) \
                    or (self._inbox_scanning and not allow_scan):
                return False
            self._act.update(running=True, op=op, name=name, phase='', done=0, total=0, message='', error='',
                             error_code='', _base=0)
            self._act_cancel.clear()
            return True

    def _launch(self, info: dict) -> None:
        if not self._take_slot(info['op'], info.get('name', '')):
            self._check_idle()
            raise ValueError('Another file action is running: wait for it to finish.')
        t = threading.Thread(target=self._action_worker, args=(info,), name='ml-action', daemon=True)
        self._act_thread = t
        t.start()

    def action_status(self) -> dict:
        with self._lock:
            return {k: (dict(v) if isinstance(v, dict) else v) for k, v in self._act.items() if not k.startswith('_')}

    def cancel_action(self) -> None:
        """Stop a running copy (its partial copy is removed, the original stays). Other steps run to their end."""
        self._act_cancel.set()

    # ---- the worker

    def _action_worker(self, info: dict) -> None:
        row = info.get('row')
        ok, message, code, result = False, '', '', None
        try:
            ok, message, code, result = self._run_one(info)
        finally:
            with self._lock:
                self._act.update(running=False, phase='', message=message if ok else '',
                                 error='' if ok else message, error_code=code,
                                 last={'op': info['op'], 'ok': ok, 'message': message, 'time': time.time(),
                                       'key': (result or {}).get('key') if ok else None,
                                       'from_key': row['key'] if row is not None else None})
            self._start_pickle_check()
            self._release_index()

    def _run_one(self, info: dict, batch: str | None = None, before=None) -> tuple:
        """The body of one file action, shared by single actions and the batch (0.9.0): its own action id, the start
        and end lines in actions.log (with 'batch' naming the batch id when it runs in one), the hash-queue release
        and unblock for its file, the pickle-idle wait, then _do_<kind>. Returns (ok, message, code, result); never
        raises for a failed action. The caller updates the status, restarts the pickle check and releases the
        index. before (the batch): called after the waits, right before _do_<kind>; it raises OpFailed to refuse."""
        aid = os.urandom(6).hex()
        self._current_aid = aid
        row = info.get('row')
        released = None
        ok, message, code, result = False, '', '', None
        start = {'event': 'start', 'action': aid, 'op': info['op'], 'kind': info['kind'],
                 'side': info.get('side'), 'paths': [f['path'] for f in info.get('files') or []],
                 'sizes': [f['size'] for f in info.get('files') or []], 'target': info.get('target'),
                 'partials': info.get('partials') or [],
                 # Empty plans entries, not files: the history names what was removed from these
                 'entries': [{'holding': e.get('holding'), 'id': e.get('id'),
                              'names': [f.get('name') for f in e.get('files') or [] if f.get('present')]}
                             for e in info.get('entries') or []]}
        if batch:
            start['batch'] = batch
        start.update(info.get('log') or {})
        self._log_action(start)
        try:
            if row is not None:
                with self._lock:
                    self._act['phase'] = 'check' if info['op'] == repairs.OP else 'waiting for the hash queue'
                released = (row['side'], row['real_path'])
                if not self._hash.release(row['side'], row['real_path'], HASH_RELEASE_TIMEOUT):
                    raise OpFailed('busy', 'The file is still being hashed: try again in a moment.')
                # the pickle check never starts a file once an action runs; one it has open is let go of first
                if not self._pickle_idle.wait(PICKLE_WAIT):
                    raise OpFailed('busy', 'The file is still being checked for unsafe code: try again in a moment.')
            if before is not None:
                before()
            result, message = getattr(self, '_do_' + info['kind'])(info)
            ok = True
        except OpFailed as e:
            code, message = e.code, e.message
        except Exception as e:
            log.exception('file action %s failed', info['op'])
            code, message = 'os', str(e)
        finally:
            if released is not None:
                self._hash.unblock(*released)
            end = {'event': 'end', 'action': aid, 'op': info['op'], 'ok': ok, 'code': code, 'message': message,
                   'result': result}
            if batch:
                end['batch'] = batch
            self._log_action(end)
            self._current_aid = None
            self._files_changed()
            (log.info if ok else log.warning)('file action %s %s: %s', info['op'], 'done' if ok else 'failed',
                                              message)
        return ok, message, code, result

    @staticmethod
    def _index_row(done: str, write, *args, **kw) -> None:
        """The index write after a file operation that worked. When it fails (the index is locked, the disk is full) the
        message says what did happen to the file, not only 'database is locked'."""
        try:
            write(*args, **kw)
        except Exception as e:
            log.exception('the index row could not be updated after a file action')
            raise OpFailed('index', '%sthe library list could not be updated (%s): rescan its folder.' % (done, e))

    @staticmethod
    def _link_names(side: str, real_path: str) -> list[tuple]:
        """(side, real path) as the links to this file have it on either side: a link in WSL to a file on a Windows
        drive has /mnt/<d>/... ."""
        other = wsl.to_wsl_path(real_path) if side == 'win' else wsl.mnt_to_win(real_path)
        if not other or (side == 'win' and not other.startswith('/mnt/')):
            return [(side, real_path)]
        return [(side, real_path), ('wsl' if side == 'win' else 'win', other)]

    def _links_follow(self, row: dict, now: str = '') -> None:
        """The file of `row` left its place (now: the real path of its new one on the same side): the links to it in the
        list are broken from now on, not only after the next rescan. Until then they would count as a healthy copy of
        the file: a false duplicate, and its size twice in the totals."""
        if row.get('is_link'):
            return  # only the link went: what it points to is where it was
        side, old = row['side'], row['real_path']
        if now and batch.physical(side, old, (self._active,), long_names=False) == \
                batch.physical(side, now, (self._active,), long_names=False):
            return  # only the case of the name changed, and this file system does not tell them apart
        try:
            for where in self._link_names(side, old):
                self._index.links_lost(*where)
        except Exception:  # the file action itself worked: the next scan sets the links right
            log.exception('the links to %s could not be updated', row['path'])
        if now:
            self._links_back(side, now, row['size'], row['mtime'])

    def _links_back(self, side: str, real_path: str, size: int, mtime: float) -> None:
        """A file is at this place again: the links to it that _links_follow marked as broken lead to it."""
        try:
            for where in self._link_names(side, real_path):
                self._index.links_back(*where, size, mtime)
        except Exception:
            log.exception('the links to %s could not be updated', real_path)

    def _do_rename(self, info: dict) -> tuple:
        row = info['row']
        res = self._op(info['side'], self._bound(info))
        fields = self._row_fields(info['side'], res['path'], info['root'], row, res.get('real_path'))
        self._forget_restored(row['side'], row['path'])
        self._index_row('The file was renamed to %s, but ' % res['path'], self._index.move_row, row['key'], fields)
        self._links_follow(row, fields['real_path'])
        return {'path': res['path'], 'key': fields['key']}, \
            'Renamed to %s.' % posixpath.basename(res['path'].replace('\\', '/'))

    def _do_move(self, info: dict) -> tuple:
        row = info['row']
        res = self._op(info['side'], self._bound(info))
        fields = self._row_fields(info['side'], res['path'], info['dest'], row, res.get('real_path'))
        self._forget_restored(row['side'], row['path'])
        self._index_row('The file was moved to %s, but ' % res['path'], self._index.move_row, row['key'], fields)
        self._links_follow(row, fields['real_path'])
        return {'path': res['path'], 'key': fields['key']}, 'Moved to %s.' % info['dest_dir']

    def _do_hold(self, info: dict) -> tuple:
        row = info['row']
        req = self._ready_holding(info['side'], self._bound(info), info.get('holding_planned'))
        if info.get('hold_nonce'):  # 0.9.0 batch: its token in the journal (finds this entry if no answer comes)
            req['nonce'] = info['hold_nonce']
        if info.get('check_pending'):  # 0.9.0 keep pair: never emptied automatically until the keeper is confirmed
            req['check_pending'] = True
        res = self._op(info['side'], req)
        info['held_answer'] = {'id': res.get('id'), 'holding': res.get('holding')}  # moved: the batch needs this
        self._remember_holdings(info['side'], [res.get('holding')])
        self._forget_restored(info['side'], row['path'])
        # (a batch says itself that the file was moved)
        self._index_row('' if info.get('hold_nonce') else 'The file is in the holding folder (%s), but '
                        % res.get('holding'), self._index.delete_key, row['key'])
        self._links_follow(row)
        result = {'id': res.get('id'), 'holding': res.get('holding')}
        msg = 'Moved to the holding folder (%s).' % res.get('holding')
        if res.get('warning'):
            result['warning'] = res['warning']
            msg += self._hold_warning(res)
        return result, msg

    @staticmethod
    def _hold_warning(res: dict) -> str:
        """The hold moved the files in but its final journal update failed: the entry stays 'moving' (incomplete:
        never emptied, never removed automatically). Said in the action's message, naming the entry."""
        return (' But %s, so the holding entry %s shows as unfinished in Holding: use Restore there to put the files '
                'back; it is not removed automatically and cannot be emptied.' % (res['warning'], res.get('id')))

    def _hash_source(self, row: dict) -> str:
        """A separate hash pass over the source, made before the copy, so the copy is checked against a hash that
        does not come from the copy itself. Stored in the index like any hash."""
        with self._lock:
            self._act.update(phase='hash', done=0, total=int(row['size'] or 0) * 3, _base=0)
        if row['side'] == 'win':
            try:
                sha, st = fsops.sha256_file(row['path'], self._act_cancel, self._progress_add, 'hash')
            except fsops.OpError as e:
                raise OpFailed(e.code, e.message)
            except OSError as e:
                raise OpFailed('os', str(e))
            size, mtime = st.st_size, st.st_mtime
        else:
            got: dict = {}

            def on_line(line: dict) -> None:
                if line.get('type') == 'progress':
                    self._progress_set(int(line.get('done') or 0), 0, 'hash')
                elif line.get('type') == 'hash':
                    got.update(sha256=line['sha256'], size=int(line['size']), mtime=float(line['mtime']))
                elif line.get('type') == 'error':
                    got.setdefault('error', line.get('message') or 'error')

            wsl.run_agent(self._wsl_distro(), ['hash', row['path']], on_line, self._act_cancel,
                          idle_timeout=hashing.WSL_IDLE_TIMEOUT, stall_timeout=hashing.WSL_STALL_TIMEOUT)
            if self._act_cancel.is_set():
                raise OpFailed('cancelled', 'Cancelled.')
            if 'sha256' not in got:
                raise OpFailed('os', 'The file could not be hashed: %s' % got.get('error', 'no result'))
            sha, size, mtime = got['sha256'], got['size'], got['mtime']
        if not same_stat(size, mtime, row['size'], row['mtime']):
            raise OpFailed('changed', 'The file changed on disk since the last scan: rescan first.')
        self._index.set_hash(row['side'], row['real_path'], sha, size, mtime)
        return sha

    def _do_copy(self, info: dict) -> tuple:
        row, side, runner = info['row'], info['side'], info['runner']
        total = sum(int(f['size'] or 0) for f in info['files'])
        expected = row['sha256'] if not info['needs_hash'] else self._hash_source(row)
        with self._lock:
            base = int(row['size'] or 0) if info['needs_hash'] else 0
            self._act.update(phase='copy', done=base, total=base + 2 * total, _base=base)
        req = dict(self._bound(info), sha256=expected)
        res = self._tracked_copy(runner, req)
        dest = info['dest']
        target = info['target']  # the model's final path on the destination's own side
        if dest.side == 'win':
            st = os.stat(target)  # read on the destination's own side
            size, mtime = st.st_size, st.st_mtime
        else:
            size, mtime = int(res['size']), float(res['mtime'])
        if size != int(row['size'] or 0):
            # the verified copy was renamed into place and then changed size: keep both, delete nothing
            raise OpFailed('changed', 'The copy at %s changed size right after it was verified. The original is '
                                      'kept, and so is that copy (it is not in the library: check it, then rescan).'
                           % target)
        # the copy's own real path only when it ran on the destination's side (a WSL copy into a Windows folder
        # reports a /mnt path: that one is worked out here instead). Not the source's real path as a fallback.
        fields = self._row_fields(dest.side, target, dest, dict(row, is_link=False, real_path=target),
                                  res.get('real_path') if runner == dest.side else None)
        fields.update(is_link=False, size=size, mtime=mtime, sha256=expected, hash_state='done', hash_error=None,
                      sha_size=size, sha_mtime=mtime)
        with self._lock:
            self._act['phase'] = 'holding the original'
        # the hold takes exactly the files that were copied, unchanged (identity checked only on the side that
        # read them: a /mnt path shows other inode numbers than Windows does)
        verify = []
        for s in res.get('sources') or []:
            v = {'name': s['name'], 'size': s['size'], 'mtime_ns': s['mtime_ns']}
            if runner == side:
                v.update(ino=s.get('ino'), dev=s.get('dev'))
            verify.append(v)
        try:
            hold_req = self._ready_holding(side, dict(info['hold_req'], sha256=expected, verify=verify),
                                           info.get('holding_planned'))
            held = self._op(side, hold_req)
            self._remember_holdings(side, [held.get('holding')])
        except OpFailed as e:
            both = ('Copied and verified, but the original could not be moved to the holding folder (%s). Both copies '
                    'are there now' % e.message)
            try:
                self._index_row(both + ', but ', self._index.move_row, row['key'], fields, keep_old=True)
            except OpFailed as err:  # the hold's code: 'index' only when the whole move worked
                raise OpFailed(e.code, err.message)
            raise OpFailed(e.code, both + '.')
        self._forget_restored(side, row['path'])
        self._index_row('The file was copied, verified and moved to %s, and the original is in the holding folder, but '
                        % target, self._index.move_row, row['key'], fields, carry_verify=False)
        self._links_follow(row)
        result = {'path': target, 'key': fields['key'], 'sha256': expected, 'held': held.get('id')}
        msg = 'Copied, verified and moved to %s; the original is in the holding folder.' % info['dest_dir']
        if held.get('warning'):
            result['warning'] = held['warning']
            msg += self._hold_warning(held)
        return result, msg

    def _tracked_copy(self, runner: str, req: dict) -> dict:
        """Run a copy with progress and Cancel. After a failed WSL copy, whatever its helper made and did not take away
        is removed."""
        # what this copy created and has not taken away again: partials with the identity (st_dev, st_ino, gen)
        # they had when made, folders in creation order
        made: dict = {'partial': {}, 'dir': []}

        def notify(kind: str, path: str, ident=None) -> None:
            what, _, how = kind.partition('-')
            if what == 'partial':
                if how == 'created':
                    made['partial'][path] = ident  # kept whole: (st_dev, st_ino, gen), gen None without one
                else:
                    made['partial'].pop(path, None)
            elif how == 'created':
                made['dir'].append(path)
            elif path in made['dir']:
                made['dir'].remove(path)

        try:
            return self._op(runner, req, cancel=self._act_cancel, track=True, notify=notify)
        except OpFailed as e:
            if runner == 'wsl' and (made['partial'] or made['dir']):
                e = OpFailed(e.code, e.message + self._cleanup_after_copy(req, made))
            raise e

    def _cleanup_after_copy(self, req: dict, made: dict) -> str:
        """After a failed WSL copy: remove only the partials and folders this copy reported creating and not
        removing (the agent normally removes them itself; this is for a helper that was killed). Waits a moment
        first, so a helper that is still stopping is not raced. Returns a note for the error message."""
        time.sleep(CLEANUP_DELAY)
        roots = {'roots': req['roots'], 'dest_roots': req.get('dest_roots') or []}
        left = []
        for p, ident in list(made['partial'].items()):
            if not ident:  # no identity reported: not sure the file there is ours, so it stays
                left.append('%s (not removed: not sure it is the copy this action made)' % p)
                continue
            # removed only while it is still the very file the copy made: (st_dev, st_ino) and, where the file
            # system keeps one, its inode generation (ext4 gives a new file the inode number just freed)
            ask = dict(roots, op='cleanup-partial', path=p, dev=ident[0], ino=ident[1])
            gen = ident[2] if len(ident) > 2 else None
            if isinstance(gen, int) and not isinstance(gen, bool):
                ask['gen'] = gen
            try:
                self._op('wsl', ask)
            except OpFailed as e:
                left.append('%s (%s)' % (p, e.message))
                log.warning('could not remove the partial copy %s: %s', p, e.message)
        if made['dir']:
            try:
                res = self._op('wsl', dict(roots, op='cleanup-dirs', paths=list(made['dir'])))
                left += ['%s (folder not empty)' % d for d in res.get('left') or []]
            except OpFailed as e:
                left.append('folders %s (%s)' % (', '.join(made['dir']), e.message))
        self._log_action({'event': 'cleanup', 'partials': list(made['partial']), 'dirs': made['dir'], 'left': left})
        return (' Left behind: %s.' % '; '.join(left)) if left else ''

    def _do_restore(self, info: dict) -> tuple:
        res = self._op(info['side'], self._bound(info, key='from'))
        self._held_seen.pop(info['entry']['entry'], None)
        root_id = info['entry'].get('root_id') or ''
        if root_id and root_id != inbox.ROOT_ID:
            with self._lock:
                for f in res['files']:
                    if f['path'].lower().endswith(workflows.MODEL_EXTENSIONS):  # not the side files
                        self._restored[(info['side'], f['path'])] = root_id
        for f in res['files']:
            mtime_ns = (f.get('ident') or {}).get('mtime_ns')
            if mtime_ns is not None:
                here = info['side'] == 'win' or not fsops.IS_WINDOWS
                self._links_back(info['side'], fsops.resolved_path(f['path']) if here else f['path'],
                                 int(f['size'] or 0), mtime_ns / 1e9)
        msg = 'Restored %s. Rescan to list it again.' % ', '.join(
            (posixpath if info['side'] == 'wsl' else ntpath).basename(f['path']) for f in res['files'])
        if res.get('warning'):
            msg += ' ' + res['warning']
        return {'files': [f['path'] for f in res['files']]}, msg

    def _do_empty(self, info: dict) -> tuple:
        groups: dict[tuple, list] = {}
        expect: dict[str, list] = {}
        for e in info['entries']:
            groups.setdefault((e['side'], e['holding']), []).append(e['id'])
            # exactly the files the dialog listed, as they were then (name + identity)
            expect[e['id']] = [dict(f['ident'], name=f['name']) for f in e.get('files') or []
                               if f.get('present') and f.get('ident')]
        results, failed, freed = [], [], 0
        for (side, holding), ids in groups.items():
            for r in self._empty_ids(side, holding, ids, expect=expect):
                r = dict(r, side=side, holding=holding)
                results.append(r)
                self._log_action({'event': 'empty', 'side': side, 'holding': holding, 'id': r.get('id'),
                                  'ok': r.get('ok'), 'freed': r.get('freed'), 'error': r.get('error') or '',
                                  'warning': r.get('warning') or ''})
                if r.get('ok'):
                    freed += int(r.get('freed') or 0)
                    self._held_seen.pop('%s|%s|%s' % (side, holding, r.get('id')), None)
                else:
                    failed.append('%s: %s' % (r.get('id'), r.get('error')))
        if failed:
            raise OpFailed('os', 'Not emptied: %s' % '; '.join(failed))
        return {'results': results}, 'Emptied: %.1f GB freed.' % (freed / 1e9)

    # ---- the holding folders

    def _entry_usable(self, e: dict) -> None:
        """Refuse an entry that cannot be restored or emptied: a damaged journal, an entry folder without a
        journal, or a holding folder that is not private."""
        if e.get('state') in ('damaged', 'orphan'):
            raise ValueError(e.get('problem') or 'That holding entry cannot be used.')
        problem = self._win_holding_problem(e['holding'], create=False) if e['side'] == 'wsl' else ''
        if problem:
            raise ValueError(problem)

    @staticmethod
    def _entry_finished(e: dict) -> bool:
        """Empty (and Empty all) only for an entry whose move into the holding folder finished (state 'held'). One
        stuck in 'moving' can still be restored; the operation refuses to empty it too. An entry with files missing
        can be emptied by hand (what is there, then the journal); the auto-empty leaves it alone. One in 'moving' with
        none of its files there has nothing to restore: Empty takes it off the list."""
        files = e.get('files') or []
        return e.get('state') == 'held' or (e.get('state') == 'moving' and bool(files)
                                            and not any(f.get('present') for f in files))

    def _bound(self, info: dict, key: str = 'path') -> dict:
        """The operation request with 'verify': exactly the files the plan listed, with the identity they had then
        (the user confirmed that list; the operation refuses when the files differ)."""
        pm = posixpath if (info.get('runner') or info.get('side')) == 'wsl' else ntpath
        verify = [dict(f['ident'], name=pm.basename(f[key])) for f in info.get('files') or []
                  if f.get('ident') and f.get(key)]
        if key == 'from':  # restore: each file also bound to the place it goes back to (the plan's 'path')
            dest = {pm.basename(f['from']): f['path'] for f in info.get('files') or [] if f.get('from')}
            for v in verify:
                v['dest'] = dest.get(v['name'])
        return dict(info['req'], verify=verify)

    def _fresh_entry(self, e: dict, listings: dict | None = None) -> dict:
        """The entry as it is now (a listing of its holding folder), so Empty shows and removes the current files.
        listings: one call's own dict, (side, holding) -> that folder's listing or the error it gave, so a call that
        plans many entries lists each holding folder once (a failed listing is not tried again in that call). It is
        never kept past the call; without it every entry is listed afresh."""
        where = (e['side'], e['holding'])
        listed = listings.get(where) if listings is not None else None
        if listed is None:
            try:
                listed = self._op(e['side'], {'op': 'held-list', 'holdings': [e['holding']]})['entries']
            except Exception as err:
                listed = err
            if listings is not None:
                listings[where] = listed
        if isinstance(listed, OpFailed):
            raise ValueError(listed.message)
        if isinstance(listed, Exception):
            raise listed
        for x in listed:
            if x['id'] == e['id']:
                fresh = dict(x, entry=e['entry'], side=e['side'])
                self._held_seen[e['entry']] = fresh
                return fresh
        raise ValueError('That holding entry is not there any more: refresh the Holding tab.')

    def _empty_ids(self, side: str, holding: str, ids: list[str], older_than: float | None = None,
                   expect: dict | None = None) -> list[dict]:
        """Empty entries in batches, one operation (one agent run on WSL) per batch: at most EMPTY_BATCH_IDS ids, and
        on WSL a request of at most EMPTY_BATCH_CHARS characters as it goes on wsl.exe's command line (an entry whose
        own request is longer goes alone, whole). The operation empties each id on its own, reports each id and
        reports progress per id (the agent's stall timer then runs per entry): one id's failure never stops the
        others. A batch that fails as a whole (the helper did not answer) gives each of its ids that error, and the
        next batch still runs. expect (Empty by the user): each id's confirmed files, checked at the moment of
        deleting. older_than (the auto-empty): the operation itself checks again, at the moment of deleting, that
        each entry is still 'held', complete and older than that time."""
        if side == 'wsl':
            problem = self._win_holding_problem(holding, create=False)
            if problem:
                return [{'id': i, 'ok': False, 'error': problem} for i in ids]

        def request(batch: list[str]) -> dict:
            req = {'op': 'empty', 'holding': holding, 'ids': list(batch)}
            if older_than is not None:
                req['older_than'] = older_than
            if expect is not None:
                mine = {i: expect[i] for i in batch if i in expect}  # an id without one goes without, as before
                if mine:
                    req['expect'] = mine
            return req

        def too_long(batch: list[str]) -> bool:
            if side != 'wsl':
                return False  # no command line on the Windows side
            arg = json.dumps(dict(request(batch), side='wsl', cancel_on_eof=False))  # as fileops.run_wsl sends it
            return len(subprocess.list2cmdline([arg])) > EMPTY_BATCH_CHARS

        batches: list[list[str]] = []
        batch: list[str] = []
        for i in ids:
            if batch and (len(batch) >= EMPTY_BATCH_IDS or too_long(batch + [i])):
                batches.append(batch)
                batch = []
            batch.append(i)
        if batch:
            batches.append(batch)
        out = []
        for batch in batches:
            if self._shutdown.is_set():
                out += [{'id': i, 'ok': False, 'error': 'the app is closing'} for i in batch]
                continue
            try:
                results = list(self._op(side, request(batch))['results'])
            except OpFailed as e:
                out += [{'id': i, 'ok': False, 'error': e.message} for i in batch]
                continue
            out += results
            answered = [r.get('id') for r in results]
            for i in batch:  # every id sent has a result
                if i in answered:
                    answered.remove(i)
                else:
                    out.append({'id': i, 'ok': False,
                                'error': 'No result came back for this entry: refresh the Holding tab.'})
        return out

    # The holding folders used so far, per side, in the data folder (an index rebuild does not touch it): a drive whose
    # last source was removed still has its deleted files, and they must stay listed and expire.

    def _known_holdings(self, strict: bool = False) -> dict[str, list[str]]:
        """strict: OSError when the file is there but cannot be read now (its content must not be written over)."""
        try:
            data = json.loads((self._dir / HOLDINGS_FILE).read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            if strict and isinstance(e, OSError):
                raise
            log.warning('%s could not be read: %s', HOLDINGS_FILE, e)
            return {}
        if not isinstance(data, dict):
            return {}
        return {side: [h for h in data.get(side) or [] if self._is_holding(h)]
                for side in ('win', 'wsl') if isinstance(data.get(side), list)}

    @staticmethod
    def _is_holding(path) -> bool:
        return isinstance(path, str) and ntpath.basename(path) == fsops.HOLDING_NAME \
            and (path.startswith('/') or ntpath.isabs(path))

    def _remember_holdings(self, side: str, folders) -> None:
        """Never raises: a list that cannot be written must not fail the action that just moved a file."""
        if self._inert or self._holding_override(side):
            return
        try:
            with self._holdings_lock:
                known = self._known_holdings(strict=True)
                have = known.setdefault(side, [])
                same = ntpath.normcase if side == 'win' and fsops.IS_WINDOWS else str  # d:\x and D:\x are one folder
                seen = {same(h) for h in have}
                new = list({same(h): h for h in folders if self._is_holding(h) and same(h) not in seen}.values())
                if new:
                    have.extend(new)
                    config._write_atomic(self._dir / HOLDINGS_FILE, (json.dumps(known, indent=2) + '\n').encode('utf-8'))
        except Exception:
            log.exception('the holding folders in use could not be written down')

    def _remember_root_holdings(self, roots: list[Root]) -> None:
        """Before these sources leave the settings: their drives' holding folders (files deleted before 0.13.2 too), when
        they exist: a drive without one (a network drive has none) is not looked at any more."""
        for r in roots:
            if r.side == 'wsl':
                m = re.match(r'/mnt/[A-Za-z](?=/|\Z)', r.path)
                found = [m.group(0) + '/' + fsops.HOLDING_NAME] if m else []
                self._remember_holdings('wsl', [h for h in found if os.path.isdir(self._local_dir(h))])
            elif fsops.IS_WINDOWS:
                self._remember_holdings('win', [h for h in fsops._candidate_holdings([r.path])
                                                if not fsops.outside_test_root(h) and os.path.isdir(h)])

    def _list_held(self, side: str) -> list[dict]:
        override = self._holding_override(side)
        if side == 'win':
            holdings = [override] if override else fsops._candidate_holdings(self._all_roots('win')) \
                if fsops.IS_WINDOWS else []
            req = {'op': 'held-list', 'holdings': holdings}
        else:
            req = {'op': 'held-list', 'holding': override, 'roots': self._all_roots('wsl')}
        if not override:
            req['also'] = self._known_holdings().get(side) or []
        entries = self._op(side, req)['entries']
        self._remember_holdings(side, [e['holding'] for e in entries])
        if side == 'wsl':  # /mnt/<x> holding folders: privacy is checked from the Windows side
            problems: dict[str, str] = {}
            for e in entries:
                if e['holding'] not in problems:
                    problems[e['holding']] = self._win_holding_problem(e['holding'], create=False)
                if problems[e['holding']]:
                    e['problem'] = problems[e['holding']]
                    e['unsafe_holding'] = True  # _entry_usable refuses it (held() reports it as not emptiable)
        return entries

    def held(self) -> list[dict]:
        """Every holding entry on both sides. Blocks for WSL (one agent run): call it off the UI loop."""
        return self._held_listing()[0]

    def _held_listing(self) -> tuple[list[dict], list[str]]:
        """(held(), the sides 'win' / 'wsl' whose holding folders could not be read: the listing failed, or WSL does not
        answer). The entries returned are the ones restore and empty accept until the next listing."""
        out, seen, unread, problems = [], {}, [], []
        unsafe: dict[str, str] = {}  # Windows holding folder -> why Restore refuses it
        # a settings problem: the real number of days is not known, and the default of 30 would be a false date
        days = 0 if self._inert else self._settings.holding_days
        for side in ('win', 'wsl'):
            if side == 'wsl' and not self._wsl_distro():
                unread.append(side)
                if self._unanswered and any(r.side == 'wsl' for r in self._settings.roots):
                    problems.append('WSL: it did not answer when the app started')
                continue
            try:
                entries = self._list_held(side)
            except OpFailed as e:
                log.warning('listing the %s holding folders failed: %s', side, e.message)
                unread.append(side)
                problems.append('%s: %s' % ('WSL' if side == 'wsl' else 'Windows', e.message))
                continue
            for e in entries:
                ent = '%s|%s|%s' % (side, e['holding'], e['id'])
                e = dict(e, entry=ent, side=side)
                seen[ent] = e
                held_at = e.get('held_at')
                restorable = e.get('state') not in ('damaged', 'orphan') and not e.get('unsafe_holding')
                if restorable and side == 'win' and e.get('problem'):
                    if e['holding'] not in unsafe:
                        unsafe[e['holding']] = fsops.holding_problem(e['holding'])
                    restorable = not unsafe[e['holding']]
                note = ''
                rid = e.get('root_id') or ''
                if rid and e.get('state') not in ('damaged', 'orphan'):
                    root = self._root_by_id(rid)
                    if root is None or not root.enabled or root.kind == 'hf_cache':
                        # restore needs the root (S1); the entry still expires as usual
                        note = "Restore needs the source '%s' to be listed and on." % (root.label if root else rid)
                out.append({'entry': ent, 'side': side, 'id': e['id'], 'reason': e.get('reason') or '',
                            'note': note,
                            'state': e.get('state') or '',
                            'restorable': restorable,  # False: Restore refuses it, whatever the sources are
                            # the rules of _entry_usable and _entry_finished, which Empty and Empty all apply (the
                            # Holding tab adds up the size of the entries Empty all would remove)
                            'emptiable': self._entry_finished(e) and not e.get('unsafe_holding'),
                            'held_at': held_at, 'root_id': e.get('root_id') or '',
                            # 0.17.0: the damaged file of a repair is never removed automatically
                            'expires_at': (held_at + days * DAY) if (held_at and days > 0
                                                                     and e.get('reason') != repairs.OP) else None,
                            'size': sum(int(f.get('size') or 0) for f in e['files'] if f.get('present')),
                            'files': [{'name': f['name'], 'orig_path': f['orig_path'], 'size': f.get('size') or 0,
                                       'present': bool(f.get('present'))} for f in e['files']],
                            'problem': e.get('problem') or '',
                            # 0.9.0: a Keep one copy hold whose kept copy was never confirmed after the move
                            'check_pending': bool(e.get('check_pending'))})
        out.sort(key=lambda x: -(x['held_at'] or 0))
        self._held_seen = seen
        self._held_problems = problems
        return out, unread

    def held_problems(self) -> list[str]:
        """The sides whose holding folders the last held() could not list, each with the reason: files deleted there are
        still held, although the list does not show them."""
        return list(self._held_problems)

    def _auto_empty(self) -> None:
        """Once per start, after the startup thread: held entries older than holding_days are removed for good.
        Entries with a problem (stuck in moving, files missing) are skipped. Each one is logged."""
        if not self._may_auto_empty:  # never started then; kept as a second guard
            return
        try:
            if not self._wait_startup():
                return
            init = self._init_thread
            if init is not None:
                init.join(AUTO_EMPTY_WAIT)
            days = self._settings.holding_days
            if days <= 0:
                return
            end = time.monotonic() + AUTO_EMPTY_WAIT
            while not self._take_slot('auto-empty', 'old held entries', allow_scan=True):
                if self._shutdown.is_set() or time.monotonic() > end:
                    log.warning('auto-empty skipped: a scan or file action kept running')
                    return
                time.sleep(0.5)
        except Exception:
            log.exception('auto-empty could not start')
            return
        try:
            now = time.time()
            cutoff = now - days * DAY
            for side in ('win', 'wsl'):
                if side == 'wsl' and not self._active:
                    continue
                try:
                    entries = self._list_held(side)
                except OpFailed as e:
                    log.warning('auto-empty: listing the %s holding folders failed: %s', side, e.message)
                    continue
                groups: dict[str, list] = {}
                for e in entries:
                    t = e.get('held_at')
                    if e.get('state') != 'held' or e.get('problem') or not isinstance(t, (int, float)) or t > now:
                        continue
                    if e.get('reason') == repairs.OP:  # 0.17.0: kept until the user empties it
                        continue
                    if e.get('check_pending') is not False:  # 0.9.0: from the journal; missing counts as pending
                        log.warning('auto-empty: %s is left alone, its kept copy was never confirmed after the move',
                                    e.get('id'))
                        continue
                    if t < cutoff:
                        groups.setdefault(e['holding'], []).append(e['id'])
                for holding, ids in groups.items():
                    for r in self._empty_ids(side, holding, ids, older_than=cutoff):
                        self._log_action({'event': 'auto-empty', 'side': side, 'holding': holding, 'id': r.get('id'),
                                          'ok': r.get('ok'), 'freed': r.get('freed'), 'error': r.get('error') or '',
                                          'warning': r.get('warning') or ''})
                        log.info('auto-empty %s %s: %s', side, r.get('id'),
                                 'removed' if r.get('ok') else r.get('error'))
        except Exception:
            log.exception('auto-empty failed')
        finally:
            with self._lock:
                self._act.update(running=False, phase='')
            self._files_changed()
            self._start_pickle_check()  # it does not start a file while this ran

    # ---- the action log

    def _log_action(self, rec: dict) -> None:
        rec = dict(rec, time=time.time())
        try:
            with self._log_lock:
                path = self._dir / ACTIONS_LOG
                self._rotate_actions_log(path)
                with open(path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, default=str) + '\n')
        except OSError:
            log.exception('could not write the action log')

    @staticmethod
    def _open_actions(path: Path) -> dict:
        """The actions of one log file that started and did not end: action id -> (raw line, record). Read line by
        line (a log of 5 MB is never held in memory), in file order."""
        open_: dict = {}
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                if rec.get('event') == 'start':
                    open_[rec.get('action')] = (line if line.endswith('\n') else line + '\n', rec)
                elif rec.get('event') == 'end':
                    open_.pop(rec.get('action'), None)
        return open_

    @staticmethod
    def _copy_for_history(path: Path, dst: Path) -> None:
        """dst becomes a copy of path, which is not moved: a hard link, else a copy of the bytes (flushed to disk).
        dst is the app's own temp name; one left by an earlier kill is removed first."""
        try:
            os.unlink(dst)
        except FileNotFoundError:
            pass
        try:
            os.link(path, dst)
            return
        except OSError as e:
            log.info('no hard link for the action log history (%s): copying it', e)
        with open(path, 'rb') as src, open(dst, 'wb') as out:
            shutil.copyfileobj(src, out, 1024 * 1024)
            out.flush()
            os.fsync(out.fileno())

    def _rotate_actions_log(self, path: Path) -> None:
        """(under _log_lock) When actions.log has passed ACTIONS_LOG_MAX, a new actions.log starts with the start
        lines of the actions that have not ended, and the old content is kept as actions.log.1 (one older generation;
        an earlier .1 is replaced). actions.log is never moved and never absent: actions.log.new is written with the
        carried lines first (flushed to disk), actions.log.1 is made a copy of the current file (a hard link to a temp
        name replaced onto .1, or a copy of the bytes), and one os.replace(new, actions.log) swaps last. A kill or a
        failure before that swap leaves actions.log as it was, holding everything; the start-up check reads it alone.
        A failure leaves the log as it is (.new is removed), and it is tried again after it has grown some more."""
        try:
            size = path.stat().st_size
        except OSError:
            return
        if size < max(ACTIONS_LOG_MAX, self._log_rotate_floor):
            return
        new = path.with_name(path.name + '.new')
        old = path.with_name(path.name + '.1')
        part = path.with_name(path.name + '.1.part')  # the copy that becomes .1
        try:
            carried = [raw for raw, _rec in self._open_actions(path).values()]
            with open(new, 'w', encoding='utf-8') as f:
                f.write(''.join(carried))
                f.flush()
                os.fsync(f.fileno())
            self._copy_for_history(path, part)
            os.replace(part, old)
            os.replace(new, path)  # the one swap: before it actions.log holds everything, after it the carried lines
            # a log that opens with many unfinished actions is not rotated again at once
            self._log_rotate_floor = (path.stat().st_size if carried else 0) + ACTIONS_LOG_MAX
            log.info('%s was rotated: %d bytes kept as %s.1, %d unfinished action(s) carried over', path.name, size,
                     path.name, len(carried))
        except OSError:
            log.exception('could not rotate the action log')
            self._log_rotate_floor = size + max(1, ACTIONS_LOG_MAX // 10)
            try:
                new.unlink()
            except OSError:
                pass
        finally:
            # left over when the replace onto .1 failed, or did nothing (.1 was already a link to the same file)
            try:
                part.unlink()
            except OSError:
                pass

    def _note_unfinished_actions(self) -> None:
        """Log (never delete) actions that started and never ended, with the partial copies they may have left.
        Reads actions.log alone, as a stream: a rotation never moves it, and it holds every action that has not
        ended (actions.log.1 is an older copy, history only)."""
        path = self._dir / ACTIONS_LOG
        try:
            open_ = {k: rec for k, (_raw, rec) in self._open_actions(path).items()}
        except OSError:
            return
        for rec in open_.values():
            if rec.get('op') == 'batch-check':
                held = rec.get('held') if isinstance(rec.get('held'), dict) else {}
                log.warning('a batch moved %s to Holding (entry %s in %s) but did not finish checking that the kept '
                            'copy is still there: check it, then Restore or Empty that entry (it is not removed '
                            'automatically)', rec.get('paths'), held.get('id'), held.get('holding'))
                continue
            if rec.get('op') in backups.BATCH_OPS:  # 0.16.0
                log.warning('a backup or a check of the backups did not finish (%s); what it had finished stays '
                            'recorded, and nothing on the backup drive was removed', rec.get('paths'))
                continue
            if rec.get('op') == repairs.OP:
                log.warning('a repair of %s did not finish; what it made next to the file (if it is still there): %s',
                            rec.get('paths'), rec.get('partials'))
                continue
            if rec.get('op') == inbox.OP:
                log.warning('a Downloads inbox move did not finish (%s); the files it had moved stay moved, the '
                            'others are still in Downloads', rec.get('paths'))
                continue
            log.warning('a file action did not finish (%s %s); partial copies it may have left: %s',
                        rec.get('op'), rec.get('paths'), rec.get('partials') or 'none')

    # ---- history of file actions (F10, read-only)

    HISTORY_LABELS = {'rename': 'Rename', 'move': 'Move', 'delete': 'Delete', 'restore': 'Restore', 'empty': 'Empty',
                      'auto-empty': 'Removed automatically', 'batch': 'Delete (batch)',
                      'batch-check': 'Check after move (batch)', inbox.OP: 'Move from Downloads (batch)',
                      'backup': 'Back up', backups.OP: 'Back up (batch)', backups.CHECK: 'Check backups',
                      backups.COPY_BACK: 'Copy back from backup', repairs.OP: 'Repair from a healthy copy'}

    def action_history(self, limit: int = HISTORY_MAX) -> list[dict]:
        """The past file actions, newest first, at most `limit` (never more than HISTORY_MAX), read from actions.log.1
        and actions.log (one action = its start line and its end line). Each row: time, ended (None while there is no
        end line), op, label, name (the first file), from, to, files (how many), result ('done', 'failed', 'running'
        for the action the worker is on now, 'unfinished' for one that started and never ended, 'not checked' for a
        batch's after-move check whose kept copy could not be confirmed), reason (the message
        or error), auto (True for an entry the automatic emptying removed), unchanged (True for a repair that found the
        file good and changed nothing, 0.17.0). Delete: from = the folder file, to = the
        holding folder; Restore: to = where the file went back; Empty: from = the file in the holding folder. A line
        that cannot be read is skipped. Never changes a file. Blocks for the read: call it off the UI loop."""
        try:
            limit = max(1, min(int(limit), HISTORY_MAX))
        except (TypeError, ValueError):
            limit = HISTORY_MAX
        # Only light facts and the raw lines are kept: rows are made (their lines parsed again) for the newest only.
        actions: dict[str, list] = {}  # id -> [time, start line, end line, batch-check, ended well]
        autos: list[tuple] = []  # (time, line, None) of the auto-empty lines
        with self._log_lock:  # a rotation cannot swap the files while they are read
            for name in (ACTIONS_LOG + '.1', ACTIONS_LOG):
                try:
                    f = open(self._dir / name, 'r', encoding='utf-8', errors='replace')
                except OSError:
                    continue
                with f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(rec, dict):
                            continue
                        t = rec.get('time')
                        if not isinstance(t, (int, float)) or isinstance(t, bool):
                            continue
                        ev, aid = rec.get('event'), rec.get('action')
                        if ev == 'start' and isinstance(aid, str):
                            if aid not in actions:  # the same start line is in .1 and, carried over, in the log
                                actions[aid] = [t, line, None, rec.get('op') == 'batch-check', False]
                        elif ev == 'end' and isinstance(aid, str):
                            if aid in actions:
                                actions[aid][2], actions[aid][4] = line, bool(rec.get('ok'))
                        elif ev == 'auto-empty':
                            autos.append((t, line, None))
        running = {self._current_aid, self._current_batch, self._current_check} - {None}

        def row_of(item: tuple) -> dict | None:
            _t, start, key = item
            if key is None:
                return self._history_auto_row(json.loads(start))
            end = actions[key][2]
            try:
                return self._history_row(json.loads(start), None if end is None else json.loads(end), key in running)
            except (TypeError, AttributeError, ValueError):
                return None

        # 0.9.0: a batch's after-move check is a row only when it failed or never finished
        items = autos + [(a[0], a[1], aid) for aid, a in actions.items() if not (a[3] and a[4])]
        if any(i[0] != i[0] for i in items):  # a time of NaN has no order: sort exactly the rows there are
            items = [i for i in items if row_of(i) is not None]
        items.sort(key=lambda i: i[0])
        rows: list[dict] = []
        for item in reversed(items):
            row = row_of(item)
            if row is not None:
                rows.append(row)
                if len(rows) == limit:
                    break
        return rows

    @staticmethod
    def _history_base(path: str) -> str:
        return re.split(r'[\\/]', path.rstrip('\\/'))[-1] if path else ''

    @classmethod
    def _history_row(cls, start: dict, end: dict | None, running: bool) -> dict:
        op = str(start.get('op') or '')
        raw = start.get('paths')
        paths = [p for p in raw if isinstance(p, str)] if isinstance(raw, list) else []
        target = start.get('target') if isinstance(start.get('target'), str) else ''
        first = paths[0] if paths else ''
        count = len(paths)
        if op == 'restore':
            frm, to = '', first or target
        elif op == 'empty':
            frm, to = first, ''
            if not paths:  # Empty logs entries, not paths (and older logs nothing): the names it removed
                names, holding = [], ''
                for e in start.get('entries') if isinstance(start.get('entries'), list) else []:
                    if isinstance(e, dict):
                        names += [n for n in e.get('names') or [] if isinstance(n, str)]
                        holding = holding or (e['holding'] if isinstance(e.get('holding'), str) else '')
                res = (end or {}).get('result')
                for r in res.get('results') if isinstance(res, dict) and isinstance(res.get('results'), list) else []:
                    if isinstance(r, dict):
                        if not start.get('entries'):
                            names += [n for n in r.get('removed') or [] if isinstance(n, str)]
                        holding = holding or (r['holding'] if isinstance(r.get('holding'), str) else '')
                first, count, frm = (names[0] if names else ''), len(names), holding
        elif op == 'batch-check':  # 0.9.0: to = the Holding entry folder the file is in
            held = start.get('held') if isinstance(start.get('held'), dict) else {}
            h, i = held.get('holding'), held.get('id')
            sep = '\\' if start.get('side') != 'wsl' and fsops.IS_WINDOWS else '/'
            frm, to = first, (h.rstrip('/\\') + sep + i if isinstance(h, str) and isinstance(i, str) else '')
        elif op == repairs.OP:  # 0.17.0: from = the healthy copy, to = the repaired file (its message names Holding)
            frm, to = (start['donor'] if isinstance(start.get('donor'), str) else ''), first
        else:  # rename, move, delete
            frm, to = first, target
        if end is not None:
            ok = bool(end.get('ok'))
            reason = str(end.get('message') or '') or ('' if ok else str(end.get('code') or ''))
            result = 'done' if ok else 'failed'
            if op == 'batch-check' and end.get('code') == 'unchecked':
                result = 'not checked'  # 0.9.0 round 4: the file stays in Holding, its kept copy not confirmed
            ended = end.get('time')
        else:
            result, reason, ended = ('running' if running else 'unfinished'), '', None
            if op == 'batch-check' and not running:
                reason = ('The check that the kept copy is still there did not finish. The file is in Holding '
                          '(%s); it is not removed automatically: check the kept copy, then Restore or Empty that '
                          'entry.' % (to or 'entry unknown'))
        return {'time': start['time'], 'ended': ended, 'op': op, 'label': cls.HISTORY_LABELS.get(op, op.capitalize()),
                'name': cls._history_base(first), 'from': frm, 'to': to, 'files': count, 'result': result,
                'reason': reason, 'auto': False,
                'unchanged': op == repairs.OP and result == 'done' and isinstance(end.get('result'), dict)
                and end['result'].get('state') == 'healthy',
                # 0.9.0: a file moved in a batch names the batch's id; the batch's own row has its id here too
                'batch': start['action']
                if op in ('batch', inbox.OP) + backups.BATCH_OPS and isinstance(start.get('action'), str)
                else (start['batch'] if isinstance(start.get('batch'), str) else '')}

    @classmethod
    def _history_auto_row(cls, rec: dict) -> dict:
        ok = bool(rec.get('ok'))
        return {'time': rec['time'], 'ended': rec['time'], 'op': 'auto-empty', 'label': cls.HISTORY_LABELS['auto-empty'],
                'name': str(rec.get('id') or ''), 'from': str(rec.get('holding') or ''), 'to': '', 'files': 1,
                'result': 'done' if ok else 'failed', 'reason': '' if ok else str(rec.get('error') or ''),
                'auto': True, 'batch': ''}

    # ---- CSV export of the library list (F10)

    @staticmethod
    def _csv_text(value) -> str:
        """A text cell: a value that a spreadsheet would read as a formula (= + - @, also a leading tab or carriage
        return) gets a leading apostrophe."""
        s = '' if value is None else str(value)
        return "'" + s if s[:1] in ('=', '+', '-', '@', '\t', '\r') else s

    @classmethod
    def records_csv(cls, records: list[dict]) -> bytes:
        """The records as CSV: UTF-8 with a byte order mark (Excel), every field quoted, CRLF line ends, the header
        first (CSV_COLUMNS)."""
        # encoded as it is written, so the text is not held three times (text, bytes, bytes with the mark)
        data = io.BytesIO()
        data.write(codecs.BOM_UTF8)
        try:
            out = io.TextIOWrapper(data, encoding='utf-8', newline='')
            cls._write_csv(out, records)
            out.flush()
            return data.getvalue()
        except UnicodeEncodeError:  # a lone surrogate: encoded in one piece, so the error says what it always said
            out = io.StringIO(newline='')
            cls._write_csv(out, records)
            return codecs.BOM_UTF8 + out.getvalue().encode('utf-8')

    @classmethod
    def _write_csv(cls, out, records: list[dict]) -> None:
        w = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator='\r\n')
        w.writerow(CSV_COLUMNS)
        text = cls._csv_text
        for r in records:
            try:
                modified = datetime.fromtimestamp(float(r['mtime']), timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ') \
                    if r.get('mtime') else ''
            except (OSError, OverflowError, ValueError, TypeError):
                modified = ''
            civ = r.get('civitai') or {}
            run = r.get('run') or {}
            w.writerow([text(r.get('name')), text(r.get('kind')), text(r.get('base_model')),
                        int(r.get('size') or 0), modified, text(r.get('root_label')), text(r.get('side')),
                        text(r.get('path')), text(r.get('sha256')), text(r.get('hash_state')),
                        text(civ.get('model')), text(civ.get('version')), text(run.get('job')),
                        'yes' if r.get('favourite') else '', text('; '.join(r.get('tags') or [])),
                        text(r.get('note')), '' if r.get('used_by') is None else len(r['used_by']),
                        text((r.get('update') or {}).get('version'))])

    def export_csv(self, search: str = '', root_id: str = '', kind: str = '', base_model: str = '',
                   flag: str = '', linked_only: bool = False, favourites_only: bool = False,
                   tag: str = '', never_used: bool = False, update: bool = False) -> bytes:
        """files(...) with the same filters as CSV bytes (records_csv). Writes no file."""
        return self.records_csv(self.files(search, root_id, kind, base_model, flag, linked_only, favourites_only,
                                           tag, never_used, update))

    # ------------------------------------------------------------------ Check a workflow (0.7.0)

    def check_workflow(self, data: bytes, name: str = '') -> dict:
        """Which of the models a workflow file names are in the library and which are missing. `data` is the file's
        bytes (a .json or a ComfyUI .png), read in memory only: nothing is stored or sent. Parses the file, so call it off
        the UI loop. Answer: {'ok', 'name', 'kind', 'error', 'items': workflows.check_refs(...), 'have', 'missing'}."""
        records, _ = self._assemble()
        parsed = workflows.parse(data, name)
        items = workflows.check_refs(parsed['refs'], records, self._comfy_sides())
        return {'ok': not parsed['error'], 'name': name, 'kind': parsed['kind'], 'error': parsed['error'],
                'items': items, 'have': sum(1 for i in items if i['status'] != 'missing'),
                'missing': sum(1 for i in items if i['status'] == 'missing')}

    # ------------------------------------------------------------------ missing models (0.14.0)

    def _comfy_sides(self) -> tuple:
        """The sides ('win', 'wsl') with a ComfyUI folder turned on."""
        return tuple(sorted({r.side for r in self._settings.roots if r.kind == 'comfyui' and r.enabled}))

    @staticmethod
    def _file_ref(rec: dict) -> dict:
        return {k: rec[k] for k in ('key', 'name', 'side', 'path', 'root_label')}

    def _files_changed(self) -> None:
        with self._lock:
            self._files_rev += 1

    def _forget_restored(self, side: str = '', path: str = '', root_id: str = '') -> None:
        """Stop counting a restored file (side and path), or all of one source (root_id), as present."""
        with self._lock:
            for key, rid in list(self._restored.items()):
                if key == (side, path) or (root_id and rid == root_id):
                    del self._restored[key]

    def _restored_records(self) -> list[dict]:
        """The restored files no scan has listed yet, as small records. A Windows file that is gone again is
        forgotten (a WSL one is not looked at: the next scan of its source settles it)."""
        with self._lock:
            restored = sorted(self._restored.items())
        out = []
        for (side, path), root_id in restored:
            if side == 'win' and not os.path.exists(path):
                self._forget_restored(side, path)
                continue
            root = self._root_by_id(root_id)
            if root is not None and root.enabled:
                pm = posixpath if side == 'wsl' else ntpath
                out.append({'key': '%s:%s' % (side, path), 'name': pm.basename(path), 'side': side, 'path': path,
                            'root_id': root_id, 'root_label': root.label, 'restored': True})
        return out

    def _unmet(self) -> list[dict]:
        """workflows.unmet_refs over the turned-on workflow folders and the library without the Downloads inbox and the
        links whose target is gone, the files as small dicts (the records themselves are not kept: one library view at a
        time). A restored file counts as present before a scan lists it. Cached until the index, the sources, the
        workflow folders or the restored files change: inbox_list asks every few seconds. Shared: read only."""
        return self._unmet_state()[0]

    def _unmet_state(self) -> tuple[list[dict], int]:
        """(_unmet(), how many restored files change that answer)."""
        restored = self._restored_records()
        sig = (self._index.revision, self._enabled_ids(), self._active,
               tuple(sorted((r.id, r.kind) for r in self._roots_all())), self._workflow_ids(), self._comfy_sides(),
               tuple((r['key'], r['root_id']) for r in restored))
        cached = self._unmet_cache
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2]
        wf_on = set(sig[4])
        rows = [w for w in self._index.workflow_rows() if w['folder_id'] in wf_on] if wf_on else []
        out: list[dict] = []
        used = 0
        if rows:
            records = [r for r in self._assemble()[0] if r['root_id'] != inbox.ROOT_ID and not _broken_link(r)]
            comfy = {r.id for r in self._settings.roots if r.kind == 'comfyui' and r.enabled}
            listed = {r['key'] for r in records}
            restored = [r for r in restored if r['key'] not in listed]
            out = workflows.unmet_refs(rows, records + restored, sig[5], comfy)
            if restored:  # one matters when it meets a model, or is a file the list shows for one
                left = {(g['name'], g['directory']) for g in out}
                index = workflows.RecordIndex(restored)
                met: set = set()
                for g in workflows.unmet_refs(rows, records, sig[5], comfy):
                    if (g['name'], g['directory']) not in left:
                        exact, loose = index.find(g)
                        met.update(r['key'] for r in exact + loose + index.under(g, comfy))
                met.update(r['key'] for g in out for r in g['exact'] + g['loose'] if r.get('restored'))
                used = len(met)
            small: dict = {}  # one dict per file, shared: many models can have the same many files of one name
            for group in out:
                for how in ('exact', 'loose'):
                    group[how + '_total'] = len(group[how])
                    group[how] = group[how][:MISSING_FILES]
                    for i, r in enumerate(group[how]):
                        if r['key'] not in small:
                            small[r['key']] = dict(self._file_ref(r), **({'restored': True} if r.get('restored') else {}))
                        group[how][i] = small[r['key']]
        self._unmet_cache = (sig, out, used)
        return out, used

    def missing_version(self) -> tuple:
        """Cheap: changes whenever missing_models() may answer differently because of the sources, the workflow folders,
        the WSL distro, a scan, a finished file action, or the backups and whether their drive is there.
        Hashing does not change it."""
        return (self._files_rev, self._backups.revision, self._backup_known, self._settings.backup_id,
                self._active, self._ready.is_set(), self._scan['running'], self._scan['finished_at'],
                tuple((r.id, r.side, r.kind, r.path, r.label, r.enabled) for r in self._roots_all()),
                tuple((f.id, f.side, f.path, f.label, f.enabled) for f in self._settings.workflow_folders))

    def missing_models(self) -> dict:
        """The models the workflows of the turned-on workflow folders name and ComfyUI cannot load, each with one reason
        (the first that fits of 'other_side', 'holding', 'inbox', 'elsewhere', 'backup', 'holding_elsewhere',
        'not_found'; 'backup' (0.16.0) names it: {'sha256', 'name', 'size', 'state', 'copied_at', 'checked_at',
        'connected'}, for copy_back_plan), and 'notes' saying what makes the list incomplete. Blocks (lists the
        holding folders, one WSL agent run): call it off the UI loop. Changes nothing."""
        self._wsl_distro()  # waits for the startup: until then WSL reads as not there
        groups, restored = self._unmet_state()
        comfy = self._comfy_sides()
        held, unread_holding = self._held_listing() if groups else ([], [])
        stored = []  # the held files, as records at the places they came from
        for e in held:
            if e['restorable'] and e['state'] in ('held', 'moving'):
                stored.extend({'side': e['side'], 'path': f['orig_path'], 'root_id': e['root_id'], 'entry': e}
                              for f in e['files'] if f['present'])
        holding = workflows.RecordIndex(stored)
        comfy_roots = {r.id for r in self._settings.roots if r.kind == 'comfyui' and r.enabled}
        downloads: dict[str, list] = {}
        poller = self._inbox_poller
        if poller is not None and groups:
            ready = [r for r in inbox._rows(self)
                     if r['header_ok'] and poller.is_ready(r['path'], r['size'], r['mtime'])]
            have = {r['sha256'] for r in self._assemble()[0] if r['root_id'] != inbox.ROOT_ID
                    and r['sha256'] and r['hash_state'] == 'done'} if ready else set()
            for r in ready:
                if not (self._hash_ok(r) and r['sha256'] in have):  # a copy of a library file is not what is missing
                    downloads.setdefault(r['name'].lower(), []).append(self._file_ref(r))
        backed = backups.by_name(self) if groups else {}
        drive_there = bool(backed) and backups.connection(self) in backups.USABLE
        folders = self._settings.workflow_folders
        labels = {f.id: f.label for f in folders}
        items = []
        for g in groups:
            base = workflows.clean_name(g['name']).rsplit('/', 1)[-1]
            exact, loose = holding.find(g)
            exact = exact + holding.under(g, comfy_roots)
            files, total, entry, links = [], 0, None, []
            kept = backups.for_missing(backed, base, g['directory']) if backed else None
            if g['exact']:
                reason, files, total = 'other_side', g['exact'], g['exact_total']
            elif exact:
                reason = 'holding'
            elif base.lower() in downloads:
                reason, files = 'inbox', downloads[base.lower()]
                total = len(files)
            elif g['loose']:
                reason, files, total = 'elsewhere', g['loose'], g['loose_total']
            elif kept:
                reason = 'backup'
            elif loose:
                reason = 'holding_elsewhere'
            else:
                reason, links = 'not_found', workflows.missing_links(g)
            if reason in ('holding', 'holding_elsewhere'):
                # one Restore can put back now, then one from the side ComfyUI is on, then the one held last
                entry = min(exact or loose, key=lambda s: (bool(s['entry']['note']),
                                                           len(comfy) == 1 and s['side'] not in comfy,
                                                           -(s['entry']['held_at'] or 0)))['entry']
            items.append({'name': g['name'], 'directory': g['directory'], 'reason': reason,
                          'workflows': [dict(w, folder_label=labels.get(w['folder_id'], '')) for w in g['workflows']],
                          'files': [dict(f) for f in files], 'files_total': total, 'entry': entry, 'links': links,
                          'backup': dict(kept, connected=drive_there) if reason == 'backup' else None})
        items.sort(key=lambda i: (i['name'].lower(), i['name'], i['directory']))
        on = {f.id: f.label for f in folders if f.enabled}
        rows = [w for w in self._index.workflow_rows() if w['folder_id'] in on] if on else []
        notes_ = self._missing_notes(on, rows, unread_holding)
        listed = {workflows.clean_name(i['name']).rsplit('/', 1)[-1].lower() for i in items}
        unusable = [e for e in held if not e['restorable'] and any(f['name'].lower() in listed for f in e['files'])]
        if unusable:
            notes_.append('%d Holding entr%s could not be used.'
                          % (len(unusable), 'y' if len(unusable) == 1 else 'ies'))
        if restored:
            notes_.append('%d restored file%s present: rescan to list %s.'
                          % (restored, ' counts as' if restored == 1 else 's count as',
                             'it' if restored == 1 else 'them'))
        return {'items': items, 'workflow_folders': len(on),
                'workflows_read': sum(1 for w in rows if not w['error']),
                'notes': notes_}

    def _missing_notes(self, on: dict, rows: list[dict], unread_holding: list[str]) -> list[str]:
        """The sentences of missing_models()['notes']. on: {id: label} of the turned-on workflow folders, rows: their
        stored files."""
        notes_ = []
        if not on:
            notes_.append('No workflow folder is turned on: add or turn on one in Settings.')
        scanned = self._index.workflow_scanned_ids()
        partial = [label for fid, label in on.items() if fid not in scanned]
        if partial:
            notes_.append('Not completely read: %s.' % ', '.join(partial))
        bad = sum(1 for w in rows if w['error'] and w['error'] != workflows.NOT_A_WORKFLOW)
        if bad:
            notes_.append('%d workflow file%s could not be read.' % (bad, '' if bad == 1 else 's'))
        scan_now = self.scan_status()
        if scan_now['running']:
            notes_.append('A scan is running: the list may change when it ends.')
        else:
            unread = [r.label for r in self._settings.roots
                      if r.enabled and not self._index.root_read(r.id, r.side, r.path)]
            if unread:
                notes_.append('Model folders not completely read: %s. Rescan them.' % ', '.join(unread))
        off = sum(1 for r in self._settings.roots if not r.enabled)
        if off:
            notes_.append('%d model folder%s turned off: the files there are not counted.'
                          % (off, ' is' if off == 1 else 's are'))
        wsl_used = any(r.side == 'wsl' for r in self._settings.roots) or bool(self._known_holdings().get('wsl'))
        for side in unread_holding:
            if side == 'win' or wsl_used:  # a PC without WSL has nothing held there
                notes_.append('Holding could not be read on %s.' % ('Windows' if side == 'win' else 'WSL'))
        listed = [x for x in list(self._settings.roots) + list(self._settings.workflow_folders) if x.enabled]
        if not self._active and any(x.side == 'wsl' for x in listed):
            notes_.append('%s, so what is in the WSL folders may be out of date.'
                          % ('WSL did not answer' if self._unanswered else 'WSL is not available'))
        return notes_

    # ------------------------------------------------------------------ helpers for the UI

    def windows_path(self, key: str) -> str:
        rec = self.file(key)
        if rec is None:
            raise ValueError('That file is not in the library any more.')
        if rec['side'] == 'wsl':
            # never block the UI for long: when the startup is not done within a second, use the stored distro
            ready = self._ready.wait(1.0) and not self._shutdown.is_set()
            if ready:
                rec = self.file(key)  # the startup may have dropped the row
                if rec is None:
                    raise ValueError('That file is not in the library any more.')
            distro = (self._active if ready else '') or self._index.get_meta('wsl_distro') or ''
            return wsl.unc_path(distro, rec['path']) if distro else rec['path']
        return rec['path']

    def open_folder(self, key: str) -> None:
        """Explorer with the file selected. Does not change anything."""
        path = self.windows_path(key)
        try:
            if sys.platform.startswith('win'):
                subprocess.Popen(['explorer.exe', '/select,' + path])
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', '-R', path])
            else:
                subprocess.Popen(['xdg-open', os.path.dirname(path)])
        except OSError:
            log.exception('could not open the folder of %s', path)

    def close(self) -> None:
        keep_index_open = False  # 0.9.0: never closed under a batch worker that is still running
        with self._pv_save_lock:
            self._pv_gen += 1  # a picture download still running is dropped, not saved after the close
            self._closed = True
        self._shutdown.set()  # waiters give up, startup does not sync
        self._startup_cancel.set()
        self._scan_cancel.set()
        self._act_cancel.set()  # a copy stops (its partial is removed); a hold or restore runs to its end
        # 0.10.0: the inbox poller writes rows: it ends before the index closes, else the index is left open
        if not inbox.stop_thread(self):
            keep_index_open = True
            log.error('the Downloads inbox check did not end: the index is left open')
        act = self._act_thread
        if act is not None and act is not threading.current_thread():
            # a batch finishes its current file, with its keeper check and put-back (batch.py), before the index closes
            is_batch = self._act.get('op') in ('batch', inbox.OP, repairs.OP) + backups.BATCH_OPS
            act.join(BATCH_CLOSE_WAIT if is_batch else 10)
            if is_batch and act.is_alive():
                keep_index_open = True
                log.error('the batch did not finish its current file in %.0f s: the index is left open; its '
                          'unfinished check is in actions.log and is shown at the next start', BATCH_CLOSE_WAIT)
        self._hash.close()
        with self._lock:  # _closed is set: no new pickle thread starts after this list is taken
            pickle_ts = [t for t in self._pickle_threads if t is not threading.current_thread()]
        deadline = time.monotonic() + 10
        for pickle_t in pickle_ts:  # it writes to the index: let it end (connection closed too) before the index closes
            pickle_t.join(max(0.0, deadline - time.monotonic()))
        upd_t = self._upd_thread
        if upd_t is not None and upd_t is not threading.current_thread() and upd_t.ident is not None:
            upd_t.join(5)  # it writes to the index: its wait ends at once, a request in flight at most after its timeout
        pv_t = self._pv_thread
        if pv_t is not None and pv_t is not threading.current_thread() and pv_t.ident is not None:
            pv_t.join(2)  # a picture download in flight is not waited for long
        scan_t = self._scan_thread
        if scan_t is not None and scan_t is not threading.current_thread():
            scan_t.join(10)  # the scan thread writes to the index: let it end before the index closes
        wf_t = self._wf_thread
        if wf_t is not None and wf_t is not threading.current_thread():
            wf_t.join(5)  # the workflow folder detection writes settings and meta
        if self._startup_thread is not threading.current_thread():
            self._startup_thread.join(5)
        if keep_index_open:
            return
        self._index.close()
        if self._scratch_dir:  # the empty stand-in index of a settings-problem run
            shutil.rmtree(self._scratch_dir, ignore_errors=True)
            self._scratch_dir = None
