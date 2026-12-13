"""The background hash queue: one worker thread, one file at a time, smallest first.

Windows files are hashed here (8 MiB reads); WSL files through the agent's `hash` command. A file that is a link to
another indexed file is hashed once: the hash is stored for every row with the same real path. The size and mtime are
read before hashing and again after; the hash is stored with the ones it was made at, so a later change shows as
'stale'. Queued and hashing are states of this object, not of the index (a crash cannot leave them stuck)."""
from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import threading
import time
from typing import Callable

from . import wsl

log = logging.getLogger(__name__)

CHUNK = 8 * 1024 * 1024
MAX_ERRORS = 30
WSL_IDLE_TIMEOUT = 120.0  # the agent prints a heartbeat every 0.5 s: silence this long means it is gone
LOCK_RETRIES = 5  # a finished hash is written again this many times when the index is locked or busy
LOCK_RETRY_PAUSE = 2.0  # seconds between those tries
WSL_STALL_TIMEOUT = 300.0  # the heartbeat comes even when read() is stuck: the bytes read must keep growing


class HashQueue:
    def __init__(self, index, distro: Callable[[], str], on_done: Callable[[list[str]], None] | None = None,
                 on_idle: Callable[[], None] | None = None) -> None:
        self.index = index
        self._distro = distro
        self._on_done = on_done
        self._on_idle = on_idle
        self._lock = threading.Lock()
        self._pending: dict[str, int] = {}  # key -> size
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
        self._version = 0  # bumped whenever the queued keys or the current key change (the page redraws on it)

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
        if keys is None:
            rows = [r for r in self.index.all_files()
                    if (not r['sha256'] or r['hash_state'] in ('stale', 'error'))
                    and (root_ids is None or r['root_id'] in root_ids)]
        else:
            rows = [r for r in (self.index.get(k) for k in keys) if r]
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

    def pause(self) -> None:
        self._gate.clear()

    def resume(self) -> None:
        self._gate.set()

    def cancel(self) -> None:
        """Drop the queue and stop the file being hashed."""
        with self._lock:
            self._pending.clear()
            self._pending_real.clear()
            self._rows_real.clear()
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
            for key in [k for k, r in self._pending_keys_real() if r == real]:
                self._pending.pop(key, None)
                self._version += 1
            self._pending_real.pop(real, None)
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

    def _pending_keys_real(self) -> list:
        """(key, (side, real_path)) of the queued keys (caller holds the lock)."""
        out = []
        for key in self._pending:
            row = self._rows_real.get(key)
            out.append((key, row))
        return out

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
        self._closed = True
        self.cancel()
        self._join_threads(5)

    def status(self) -> dict:
        with self._lock:
            running = self._worker is not None
            return {'running': running, 'paused': not self._gate.is_set(), 'current': self._current,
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
        try:
            while True:
                while not self._gate.wait(0.3):
                    if self._cancel.is_set():
                        break
                with self._lock:
                    if not self._pending or self._closed:
                        self._worker = None
                        if self._current is not None:
                            self._version += 1
                        self._current = None
                        break
                    key = min(self._pending, key=self._pending.get)
                    size = self._pending.pop(key)
                    queued_real = self._rows_real.pop(key, None)  # released in the finally, whatever the job does
                    self._version += 1
                    self._current = key
                    self._current_done = 0
                    self._cancel.clear()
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
        if self._on_idle and not self._closed:
            try:
                self._on_idle()
            except Exception:
                log.exception('after-hashing hook failed')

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
        if self._on_done:
            try:
                self._on_done(keys)
            except Exception:
                log.exception('after-hash hook failed')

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
            buf = bytearray(CHUNK)
            view = memoryview(buf)
            with open(path, 'rb', buffering=0) as f:
                # checks use the OPENED file (fstat of the handle), and the path must still name that very file
                # (device + file index): a rename over the path during the read must not keep the old bytes' hash
                st = os.fstat(f.fileno())
                if not os.path.samestat(st, os.stat(path)):
                    return {'error': 'the file changed while it was hashed'}
                while True:
                    while not self._gate.wait(0.3):
                        if self._cancel.is_set():
                            return None
                    if self._cancel.is_set():
                        return None
                    n = f.readinto(buf)
                    if not n:
                        break
                    h.update(view[:n])
                    self._current_done += n
                st2 = os.fstat(f.fileno())
                st3 = os.stat(path)
        except OSError as e:
            return {'error': str(e)}
        if (st2.st_size != st.st_size or st2.st_mtime != st.st_mtime or not os.path.samestat(st, st3)
                or st3.st_size != st.st_size or st3.st_mtime != st.st_mtime):
            return {'error': 'the file changed while it was hashed'}
        return {'sha256': h.hexdigest(), 'size': st.st_size, 'mtime': st.st_mtime}

    def _hash_wsl(self, path: str, distro: str) -> dict | None:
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

            rc = wsl.run_agent(distro, ['hash', path], on_line, self._cancel, idle_timeout=WSL_IDLE_TIMEOUT,
                               stall_timeout=WSL_STALL_TIMEOUT)
            if self._cancel.is_set():
                return None
            if result:
                return result
            why = notes[-1] if notes else 'exit %s' % rc
            log.warning('WSL hash of %s gave no result (attempt %d, %s)', path, attempt + 1, why)
            self._current_done = 0
        return {'error': 'the WSL helper gave no result (%s)' % why}
