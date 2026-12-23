"""The background hash queue: one worker thread, one file at a time, smallest first.

Windows files are hashed here (8 MiB reads, a big file read ahead: blocks.read_blocks); WSL files through the agent's `hash` command. A file that is a link to
another indexed file is hashed once: the hash is stored for every row with the same real path. The size and mtime are
read before hashing and again after; the hash is stored with the ones it was made at, so a later change shows as
'stale'. Queued and hashing are states of this object, not of the index (a crash cannot leave them stuck)."""
from __future__ import annotations

import contextlib
import hashlib
import heapq
import logging
import os
import sqlite3
import threading
import time
from typing import Callable

from . import blocks, fsops, verify, wsl

log = logging.getLogger(__name__)

MAX_ERRORS = 30
WSL_IDLE_TIMEOUT = 120.0  # the agent prints a heartbeat every 0.5 s: silence this long means it is gone
QUEUE_FIELDS = ('key', 'side', 'real_path', 'size', 'is_link', 'error')  # what start() reads of a row
LOCK_RETRIES = 5  # a finished hash is written again this many times when the index is locked or busy
LOCK_RETRY_PAUSE = 2.0  # seconds between those tries
WSL_STALL_TIMEOUT = 300.0  # the heartbeat comes even when read() is stuck: the bytes read must keep growing


def _identity(f):
    """(st_dev, st_ino) of the file a reader has open: its own identity() (the Windows unbuffered reader has no
    descriptor), else os.fstat of its descriptor; None when it cannot be told."""
    ident = getattr(f, 'identity', None)
    if callable(ident):
        return ident()
    fd = f.fileno()
    if fd >= 0:
        st = os.fstat(fd)
        return (st.st_dev, st.st_ino)
    return None


def same_identity(got, want) -> bool:
    """got (from _identity) names the file want (st_dev, st_ino) names. The older Windows call gives a 32-bit volume
    serial, so the volume is compared on its low 32 bits and the file index on its low 64 bits."""
    if got == want:
        return True
    return ((int(got[0]) & 0xFFFFFFFF) == (int(want[0]) & 0xFFFFFFFF)
            and (int(got[1]) & 0xFFFFFFFFFFFFFFFF) == (int(want[1]) & 0xFFFFFFFFFFFFFFFF))


class HashQueue:
    def __init__(self, index, distro: Callable[[], str],
                 on_idle: Callable[[], None] | None = None,
                 on_verify_done: Callable[[dict], None] | None = None) -> None:
        self.index = index
        self._distro = distro
        self._on_idle = on_idle
        self._on_verify_done = on_verify_done
        self._lock = threading.Lock()
        self._pending: dict[str, int] = {}  # key -> size
        # (size, order queued, key) of the queued keys, smallest first. _next_key skips an entry that is not in
        # _pending any more.
        self._heap: list[tuple[int, int, str]] = []
        self._queued_n = 0
        self._pending_real: dict[tuple, str] = {}  # (side, real_path) -> key
        self._rows_real: dict[str, tuple] = {}  # queued key -> (side, real_path)
        self._current: str | None = None
        self._current_real: tuple | None = None
        self._blocked: dict[tuple, int] = {}  # (side, real_path) -> holders: a file action owns these files
        self._current_done = 0
        self._done_bytes = 0
        self._total_bytes = 0
        self._errors: list[str] = []
        self._worker: threading.Thread | None = None
        # Every worker thread until it has really ended. _worker is cleared when the queue runs dry, but the thread
        # then still runs the on_idle hook (which uses the index) and closes its index connection: wait_idle() and
        # close() wait for these, so nothing of a run is still going after they return.
        self._threads: list[threading.Thread] = []
        self._gate = threading.Event()
        self._gate.set()
        self._cancel = threading.Event()
        self._closed = False
        # held while a re-check result is stored or announced, and by close(): nothing of a re-check touches the index
        # once close() has returned
        self._store_guard = threading.Lock()
        self._version = 0  # bumped whenever the queued keys or the current key change (the page redraws on it)
        # disk health re-check jobs (0.6.0): a second kind of job, run only when no hash job is queued. They share the
        # worker, Pause and cancel with hashing and never write a hash.
        self._vpending: list[dict] = []  # jobs in the order they run (index 0 first)
        self._vcurrent: dict | None = None
        self._vrun: dict | None = None  # the counters of the run in progress (None: none)
        self._vtotal = 0
        self._vdone = 0
        self._vbytes_total = 0
        self._vbytes_done = 0
        self._verrors: list[str] = []
        self._vlast: dict | None = None  # the counters of the last finished re-check run

    @property
    def version(self) -> int:
        """Changes whenever queued_keys() or current_key() may have changed."""
        return self._version

    # ---- control

    def start(self, keys: list[str] | None = None, root_ids: set[str] | None = None) -> int:
        """Queue files (None: every file without a current hash) and resume if paused. Returns how many were added.
        root_ids limits the "every file" case to the rows of those sources (the ones that are turned on); explicit
        keys are queued as given."""
        self._gate.set()
        # only the fields used below are kept: a whole row carries the file's metadata, for every queued file
        if keys is None:
            rows = [r for r in self.index.unhashed_for_queue() if root_ids is None or r['root_id'] in root_ids]
        else:
            rows = [{f: r[f] for f in QUEUE_FIELDS if f in r} for r in (self.index.get(k) for k in keys) if r]
        # a broken link has no bytes to hash (its error says so already)
        rows = [r for r in rows if not (r.get('is_link') and not r.get('size') and r.get('error'))]
        added = 0
        with self._lock:
            if self._worker is None and not self._pending:
                self._done_bytes = self._total_bytes = 0
                self._errors = []
            for r in rows:
                real = (r['side'], r['real_path'])
                if r['key'] in self._pending or real in self._pending_real or real == self._current_real:
                    continue
                if real in self._blocked:
                    continue
                self._pending[r['key']] = int(r['size'] or 0)
                self._queued_n += 1
                heapq.heappush(self._heap, (int(r['size'] or 0), self._queued_n, r['key']))
                self._pending_real[real] = r['key']
                self._rows_real[r['key']] = real
                self._total_bytes += int(r['size'] or 0)
                added += 1
            if added:
                self._version += 1
            if self._pending and self._worker is None and not self._closed:
                self._cancel.clear()
                self._worker = threading.Thread(target=self._run, name='hash-queue', daemon=True)
                self._worker.start()  # listed only once started: a thread that never ran cannot be joined
                self._threads = [t for t in self._threads if t.is_alive()] + [self._worker]
        return added

    def start_verify(self, jobs: list[dict], front: bool = False) -> int:
        """Queue re-check jobs (verify.job_from_row) and resume if paused. front=True puts them before the other
        re-check jobs (a file asked for by name). A file a file action has blocked, or that is already queued or being
        checked, is not added again (front moves a queued one to the front). Returns how many were added."""
        self._gate.set()
        added = 0
        with self._lock:
            if self._closed:
                return 0
            if not self._vpending and self._vcurrent is None:  # a new run
                self._vrun = {'started': time.time(), 'files': 0, 'bytes': 0, 'changed': 0, 'errors': 0, 'skipped': 0}
                self._vtotal = self._vdone = self._vbytes_total = self._vbytes_done = 0
                self._verrors = []
            at = 0
            waiting = {(j['side'], j['real_path']): j for j in self._vpending}
            for job in jobs:
                real = (job['side'], job['real_path'])
                if real in self._blocked or real == self._current_real:
                    continue
                queued = waiting.get(real)
                if queued is not None:
                    if front:
                        self._vpending.remove(queued)
                        self._vpending.insert(at, queued)
                        at += 1
                    continue
                if front:
                    self._vpending.insert(at, job)
                    at += 1
                else:
                    self._vpending.append(job)
                waiting[real] = job
                self._vtotal += 1
                self._vbytes_total += int(job.get('size') or 0)
                added += 1
            if added or front:
                self._version += 1
            if self._vpending and self._worker is None:
                self._cancel.clear()
                self._worker = threading.Thread(target=self._run, name='hash-queue', daemon=True)
                self._worker.start()
                self._threads = [t for t in self._threads if t.is_alive()] + [self._worker]
        return added

    def verify_state(self) -> dict:
        """The re-check run in progress or just over: running, files done and queued, bytes, and the counters."""
        with self._lock:
            run = dict(self._vrun) if self._vrun else {}
            running = bool(self._vpending) or self._vcurrent is not None
            return {'running': running, 'done': self._vdone, 'total': self._vtotal,
                    'bytes_done': self._vbytes_done + (self._current_done if self._vcurrent is not None else 0),
                    'bytes_total': self._vbytes_total, 'files': run.get('files', 0), 'bytes': run.get('bytes', 0),
                    'changed': run.get('changed', 0), 'errors': run.get('errors', 0),
                    'skipped': run.get('skipped', 0), 'started': run.get('started'),
                    'current': self._vcurrent['key'] if self._vcurrent else None}

    def pause(self) -> None:
        self._gate.clear()

    def resume(self) -> None:
        self._gate.set()

    def cancel(self) -> None:
        """Drop the queue and stop the file being hashed."""
        with self._lock:
            self._pending.clear()
            self._heap.clear()
            self._pending_real.clear()
            self._rows_real.clear()
            self._vpending.clear()
            self._version += 1
        self._cancel.set()
        self._gate.set()

    def release(self, side: str, real_path: str, timeout: float = 120.0) -> bool:
        """Let go of one real file before a file action touches it: drop its queued keys, keep it from being
        queued again until unblock(), and if it is being hashed cancel that job and wait until the worker has left
        the file (an open handle blocks a Windows rename). False when the worker did not leave it in time."""
        real = (side, real_path)
        with self._lock:
            self._blocked[real] = self._blocked.get(real, 0) + 1
            for key in [k for k, r in self._rows_real.items() if r == real]:
                self._rows_real.pop(key, None)
                if self._pending.pop(key, None) is not None:
                    self._heap = [e for e in self._heap if e[2] != key]  # queued again, it goes behind its equals
                    heapq.heapify(self._heap)
                    self._version += 1
            self._pending_real.pop(real, None)
            self._vpending = [j for j in self._vpending if (j['side'], j['real_path']) != real]
        end = time.monotonic() + timeout
        while True:
            with self._lock:
                if self._current_real != real:
                    return True
                self._cancel.set()  # the worker clears it when it takes the next file, under this lock
            if time.monotonic() > end:
                return False
            time.sleep(0.02)

    def unblock(self, side: str, real_path: str) -> None:
        real = (side, real_path)
        with self._lock:
            n = self._blocked.get(real, 0) - 1
            if n > 0:
                self._blocked[real] = n
            else:
                self._blocked.pop(real, None)

    def _next_key(self) -> str:
        """The smallest queued file, the first queued one of equal sizes (caller holds the lock; _pending is not
        empty)."""
        while self._heap:
            size, _n, key = heapq.heappop(self._heap)
            if self._pending.get(key) == size:
                return key
        return min(self._pending, key=self._pending.get)  # _pending was filled without start()

    def wait_idle(self, timeout: float) -> bool:
        """Wait for the worker thread to end (after cancel()). False when it is still running after timeout."""
        return self._join_threads(timeout)

    def _join_threads(self, timeout: float) -> bool:
        """Wait until every worker thread has ended, its on_idle hook and connection release included (not only until
        the queue ran dry). True when none is left after timeout. The calling thread itself is never waited for."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._lock:
                self._threads = [t for t in self._threads if t.is_alive()]
                left = [t for t in self._threads if t is not threading.current_thread()]
            if not left:  # looked again after each join: a worker started meanwhile is waited for too
                return True
            if time.monotonic() >= deadline:
                return False
            for t in left:
                t.join(max(0.0, deadline - time.monotonic()))

    def close(self) -> None:
        with self._store_guard:  # waits for a re-check result being stored; later ones store nothing
            self._closed = True
        self.cancel()
        self._join_threads(5)

    def status(self) -> dict:
        with self._lock:
            running = self._worker is not None
            if self._vcurrent is not None or (not self._pending and self._vpending):  # re-checking, not hashing
                return {'running': running, 'paused': not self._gate.is_set(), 'mode': 'verify',
                        'hash_queue': len(self._pending),  # hash jobs queued meanwhile: they go first
                        'current': self._vcurrent['key'] if self._vcurrent else None,
                        'done_bytes': self._vbytes_done + (self._current_done if self._vcurrent else 0),
                        'total_bytes': self._vbytes_total, 'queue': len(self._vpending),
                        'errors': list(self._verrors)}
            return {'running': running, 'paused': not self._gate.is_set(), 'current': self._current, 'mode': 'hash',
                    'done_bytes': self._done_bytes + (self._current_done if self._current else 0),
                    'total_bytes': self._total_bytes, 'queue': len(self._pending), 'errors': list(self._errors)}

    def queued_keys(self) -> set[str]:
        with self._lock:
            return set(self._pending)

    def current_key(self) -> str | None:
        return self._current

    # ---- worker

    def _error(self, text: str) -> None:
        log.warning('hashing: %s', text)
        with self._lock:
            if len(self._errors) < MAX_ERRORS:
                self._errors.append(text)

    def _run(self) -> None:
        """The worker thread. Its database connection is closed when it ends (after the on_idle hook, which uses
        the index too): a new thread is started for each run."""
        try:
            self._run_jobs()
        finally:
            release = getattr(self.index, 'release_thread', None)
            if release is not None:
                try:
                    release()
                except Exception:
                    log.exception('could not close the hash worker index connection')

    def _run_jobs(self) -> None:
        ran_hash = ran_verify = False  # an on_idle hook is for a run that hashed (or was cut short), not a re-check
        try:
            while True:
                while not self._gate.wait(0.3):
                    # _cancel alone is not enough: release() sets it to free one file, and the rest stays paused
                    if self._closed or (self._cancel.is_set() and not self._pending and not self._vpending):
                        break
                with self._lock:
                    if self._closed or (not self._pending and not self._vpending):
                        self._worker = None
                        self._heap.clear()
                        if self._current is not None:
                            self._version += 1
                        self._current = None
                        break
                    if not self._pending:  # no hash job is queued: the next re-check job
                        vjob = self._vpending.pop(0)
                        self._vcurrent = vjob
                        self._current_done = 0
                        self._cancel.clear()
                        vreal = (vjob['side'], vjob['real_path'])
                        if vreal not in self._blocked:  # a file action owns it now: not read
                            self._current_real = vreal
                        else:
                            vjob = dict(vjob, blocked=True)
                        self._version += 1
                    else:
                        vjob = None
                        key = self._next_key()
                        size = self._pending.pop(key)
                        queued_real = self._rows_real.pop(key, None)  # released in the finally, whatever the job does
                        self._version += 1
                        self._current = key
                        self._current_done = 0
                        self._cancel.clear()
                if vjob is not None:
                    ran_verify = True
                    self._run_verify_job(vjob)
                    continue
                ran_hash = True
                row = None
                distro = None
                try:
                    if key.startswith('wsl:'):
                        # asked once per job; waits for the startup (distro resolved, rows synced) before the row
                        # is read. '' = no distro, cancelled or the startup did not finish: the row is skipped,
                        # nothing is written to it (it may not be synced to the distro yet).
                        distro = self._distro()
                        if not distro:
                            if not self._cancel.is_set() and not self._closed:
                                self._error('%s: skipped, WSL is not available' % key)
                            continue
                    if not self._closed:
                        row = self.index.get(key)  # None when the row is gone: skipped
                    if row is not None:
                        real = (row['side'], row['real_path'])
                        with self._lock:
                            self._pending_real.pop(real, None)
                            if real in self._blocked:  # a file action owns it now: not hashed
                                row = None
                            else:
                                self._current_real = real
                    if row is not None:
                        self._hash_one(row, distro)
                except Exception as e:  # one bad file must not stop the queue
                    log.exception('hashing %s failed', key)
                    self._error('%s: %s' % (key, e))
                    if row is not None and not self._closed:
                        # closed: the hash was fine, only the write was cut short; the row stays as it is and the
                        # file is hashed at the next start
                        try:
                            self.index.set_hash_error(row['side'], row['real_path'], str(e), row['size'], row['mtime'])
                        except Exception:  # the index is still locked: go on with the next file
                            log.exception('could not store the hash error of %s', key)
                finally:
                    with self._lock:
                        # every way out of a job (skipped, error, cancel, done) frees the path it was queued under
                        if queued_real is not None and self._pending_real.get(queued_real) == key:
                            self._pending_real.pop(queued_real, None)
                        self._done_bytes += size
                        self._version += 1
                        self._current = None
                        self._current_real = None
                        self._current_done = 0
        finally:
            with self._lock:
                if self._worker is threading.current_thread():
                    self._worker = None
            self._finish_verify_run()
        if self._on_idle and not self._closed and not (ran_verify and not ran_hash):
            try:
                self._on_idle()
            except Exception:
                log.exception('after-hashing hook failed')

    # ---- disk health re-check jobs (0.6.0)

    def _verify_note(self, text: str) -> None:
        log.warning('re-check: %s', text)
        with self._lock:
            if len(self._verrors) < MAX_ERRORS:
                self._verrors.append(text)

    def _run_verify_job(self, job: dict) -> None:
        """One re-check job (the caller took it under the lock: _vcurrent is set, and _current_real unless a file
        action owns the file). Reads the file from the disk, compares with the stored hash and stores the verdict. It
        never calls set_hash: the file's hash, hash_state, sha_size and sha_mtime stay as they are."""
        size = int(job.get('size') or 0)
        outcome = 'skipped'
        try:
            if job.get('blocked') or self._closed:
                return
            distro = None
            if job['side'] == 'wsl':
                distro = self._distro()
                if not distro:
                    if not self._cancel.is_set() and not self._closed:
                        self._verify_note('%s: skipped, WSL is not available' % job['name'])
                    return
            row = self.index.get(job['key'])
            # the row must still be what the job was made from: the same hash, made at the same size and mtime
            if (row is None or row.get('sha256') != job['expected'] or not verify.hash_is_current(row)
                    or int(row.get('size') or 0) != size or row.get('mtime') is None
                    or abs(float(row['mtime']) - float(job['mtime'])) >= 0.002):
                return
            result = self._verify_windows(job) if job['side'] == 'win' else \
                self._hash_wsl(job['path'], distro, nocache=True)
            if result is None:  # cancelled
                return
            if result.get('stale'):  # the file is not what the index row says (a rescan will see it)
                return
            judged = verify.judge(job, result)
            if judged is None:
                return
            if judged[0] == 'error':
                self._verify_note('%s: %s' % (job['name'], judged[2]))
            with self._store_guard:
                if self._closed:
                    return  # closing: the index may be closed any moment
                verify.store(self.index, job, judged)
            outcome = judged[0]
        except Exception as e:  # one bad file must not stop the run
            log.exception('re-checking %s failed', job.get('key'))
            self._verify_note('%s: %s' % (job.get('name') or job.get('key'), e))
            outcome = 'error'
        finally:
            with self._lock:
                run = self._vrun
                if run is not None:
                    if outcome in ('ok', 'changed'):
                        run['files'] += 1
                        run['bytes'] += size
                        if outcome == 'changed':
                            run['changed'] += 1
                    elif outcome == 'error':
                        run['errors'] += 1
                    else:
                        run['skipped'] += 1
                self._vdone += 1
                self._vbytes_done += size
                self._vcurrent = None
                self._current_real = None
                self._current_done = 0
                self._version += 1
            if not self._vpending:
                self._finish_verify_run()

    def _finish_verify_run(self) -> None:
        """The re-check jobs are all over (done, cancelled or the worker ended): tell the owner once."""
        with self._lock:
            if self._vrun is None or self._vpending or self._vcurrent is not None:
                return
            run, self._vrun = self._vrun, None
            self._vlast = dict(run, finished=time.time())
        if self._on_verify_done is not None:
            with self._store_guard:
                if self._closed:
                    return
                try:
                    self._on_verify_done(dict(self._vlast))
                except Exception:
                    log.exception('after-re-check hook failed')

    def _may_read(self) -> bool:
        """Waits while the queue is paused. False: this job was cancelled."""
        while not self._gate.wait(0.3):
            if self._cancel.is_set():
                return False
        return not self._cancel.is_set()

    def _verify_windows(self, job: dict) -> dict | None:
        """Read a Windows file again from the disk (not the file cache): fsops._UncachedReader (a normal read only
        when the drive refuses unbuffered reads). Same stability checks as hashing: the path names the same file
        before and after, and size and mtime did not change. None when cancelled."""
        path = job['path']
        try:
            st0 = os.stat(path)
            if int(st0.st_size) != int(job['size']) or abs(st0.st_mtime - float(job['mtime'])) >= 0.002:
                return {'stale': True}
            h = hashlib.sha256()
            total = 0
            f = fsops._open_verify(path)
            want = (st0.st_dev, st0.st_ino)
            try:
                got = _identity(f)
                if got is not None and not same_identity(got, want):  # the opened file is not the path's file
                    return {'error': 'the file changed while it was read'}
                with contextlib.closing(blocks.read_blocks(f, st0.st_size)) as data:
                    while self._may_read():
                        block = next(data, None)
                        if block is None:
                            break
                        h.update(block)
                        total += len(block)
                        self._current_done += len(block)
                    else:
                        return None
                got = _identity(f)  # again after the loop: a fallback to a normal read may have happened meanwhile
                if got is not None and not same_identity(got, want):
                    return {'error': 'the file changed while it was read'}
                fd = f.fileno()
                st2 = os.fstat(fd) if fd >= 0 else None
            finally:
                f.close()
            st3 = os.stat(path)
        except OSError as e:
            return {'error': 'could not be read: %s' % e}
        if (total != st0.st_size or (st2 is not None and (st2.st_size != st0.st_size or st2.st_mtime != st0.st_mtime))
                or not os.path.samestat(st0, st3) or st3.st_size != st0.st_size or st3.st_mtime != st0.st_mtime):
            return {'error': 'the file changed while it was read'}
        return {'sha256': h.hexdigest(), 'size': st0.st_size, 'mtime': st0.st_mtime}

    def _hash_one(self, row: dict, distro: str | None = None) -> None:
        side, path, real = row['side'], row['path'], row['real_path']
        log.info('hashing %s', row['key'])
        started = time.monotonic()
        if side == 'win':
            result = self._hash_windows(path)
        else:
            result = self._hash_wsl(path, distro if distro is not None else self._distro())
        if result is None:  # cancelled
            return
        if 'error' in result:
            self._error('%s: %s' % (row['name'], result['error']))
            self.index.set_hash_error(side, real, result['error'], row['size'], row['mtime'])
            return
        keys = self._store_hash(side, real, result)
        log.info('hashed %s in %.1f s', row['key'], time.monotonic() - started)
        for k in keys:
            r = self.index.get(k)
            exp = ((r or {}).get('hf') or {}).get('expected_sha256')
            if exp and exp != result['sha256']:
                log.warning('hash mismatch: %s is %s, the cache says %s', k, result['sha256'], exp)

    def _store_hash(self, side: str, real: str, result: dict) -> list[str]:
        """Write a finished hash. A locked or busy index is tried again (hours of hashing must not be thrown away
        for a lock that lasts seconds); the retries stop when the queue is closed."""
        tries = 0
        while True:
            try:
                return self.index.set_hash(side, real, result['sha256'], result['size'], result['mtime'])
            except sqlite3.OperationalError as e:
                text = str(e).lower()
                if ('locked' not in text and 'busy' not in text) or tries >= LOCK_RETRIES or self._closed:
                    raise
                tries += 1
                log.warning('index is locked, storing the hash of %s again (try %d of %d)', real, tries, LOCK_RETRIES)
                end = time.monotonic() + LOCK_RETRY_PAUSE
                while time.monotonic() < end and not self._closed:
                    time.sleep(min(0.1, max(0.0, end - time.monotonic())))
                if self._closed:  # closed during the pause: no new write (it could wait 30 s at shutdown)
                    raise

    def _hash_windows(self, path: str) -> dict | None:
        try:
            h = hashlib.sha256()
            with open(path, 'rb', buffering=0) as f:
                # checks use the OPENED file (fstat of the handle), and the path must still name that very file
                # (device + file index): a rename over the path during the read must not keep the old bytes' hash
                st = os.fstat(f.fileno())
                if not os.path.samestat(st, os.stat(path)):
                    return {'error': 'the file changed while it was hashed'}
                with contextlib.closing(blocks.read_blocks(f, st.st_size)) as data:
                    while self._may_read():
                        block = next(data, None)
                        if block is None:
                            break
                        h.update(block)
                        self._current_done += len(block)
                    else:
                        return None
                st2 = os.fstat(f.fileno())
                st3 = os.stat(path)
        except OSError as e:
            return {'error': str(e)}
        if (st2.st_size != st.st_size or st2.st_mtime != st.st_mtime or not os.path.samestat(st, st3)
                or st3.st_size != st.st_size or st3.st_mtime != st.st_mtime):
            return {'error': 'the file changed while it was hashed'}
        return {'sha256': h.hexdigest(), 'size': st.st_size, 'mtime': st.st_mtime}

    def _hash_wsl(self, path: str, distro: str, nocache: bool = False) -> dict | None:
        if not distro:
            return {'error': 'WSL is not available'}
        why = ''
        for attempt in range(2):  # one retry: a busy or just-restarted WSL can drop a run
            result: dict = {}
            notes: list[str] = []

            def on_line(line: dict) -> None:
                t = line.get('type')
                if t == 'progress':
                    self._current_done = int(line.get('done') or 0)
                elif t == 'hash':
                    result.update(sha256=line['sha256'], size=int(line['size']), mtime=float(line['mtime']))
                elif t == 'error':
                    result['error'] = line.get('message') or 'error'
                elif t == 'stderr':
                    notes.append('exit %s: %s' % (line.get('code'), line.get('message') or ''))

            args = ['hash', '--nocache', path] if nocache else ['hash', path]  # --nocache: re-read from the disk
            rc = wsl.run_agent(distro, args, on_line, self._cancel, idle_timeout=WSL_IDLE_TIMEOUT,
                               stall_timeout=WSL_STALL_TIMEOUT)
            if self._cancel.is_set():
                return None
            if result:
                return result
            why = notes[-1] if notes else 'exit %s' % rc
            log.warning('WSL hash of %s gave no result (attempt %d, %s)', path, attempt + 1, why)
            self._current_done = 0
        return {'error': 'the WSL helper gave no result (%s)' % why}
