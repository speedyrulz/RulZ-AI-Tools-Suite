"""The background hash queue: one worker thread, one file at a time, smallest first.

Windows files are hashed here (8 MiB reads); WSL files through the agent's `hash` command. A file that is a link to
another indexed file is hashed once: the hash is stored for every row with the same real path. The size and mtime are
read before hashing and again after; the hash is stored with the ones it was made at, so a later change shows as
'stale'. Queued and hashing are states of this object, not of the index (a crash cannot leave them stuck)."""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from typing import Callable

from . import wsl

log = logging.getLogger(__name__)

CHUNK = 8 * 1024 * 1024
MAX_ERRORS = 30
WSL_IDLE_TIMEOUT = 120.0  # the agent prints a heartbeat every 0.5 s: silence this long means it is gone
WSL_STALL_TIMEOUT = 300.0  # the heartbeat comes even when read() is stuck: the bytes read must keep growing


class HashQueue:
    def __init__(self, index, distro: Callable[[], str], on_done: Callable[[list[str]], None] | None = None,
                 on_idle: Callable[[], None] | None = None, gen: Callable[[], int] | None = None) -> None:
        self.index = index
        self._distro = distro
        self._gen = gen or (lambda: 0)  # changes whenever the WSL rows are dropped (a distro change)
        self._on_done = on_done
        self._on_idle = on_idle
        self._lock = threading.Lock()
        self._pending: dict[str, int] = {}  # key -> size
        self._pending_real: dict[tuple, str] = {}  # (side, real_path) -> key
        self._current: str | None = None
        self._current_real: tuple | None = None
        self._current_done = 0
        self._done_bytes = 0
        self._total_bytes = 0
        self._errors: list[str] = []
        self._worker: threading.Thread | None = None
        self._gate = threading.Event()
        self._gate.set()
        self._cancel = threading.Event()
        self._closed = False

    # ---- control

    def start(self, keys: list[str] | None = None) -> int:
        """Queue files (None: every file without a current hash) and resume if paused. Returns how many were added."""
        self._gate.set()
        if keys is None:
            rows = [r for r in self.index.all_files() if not r['sha256'] or r['hash_state'] in ('stale', 'error')]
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
                self._pending[r['key']] = int(r['size'] or 0)
                self._pending_real[real] = r['key']
                self._total_bytes += int(r['size'] or 0)
                added += 1
            if self._pending and self._worker is None and not self._closed:
                self._cancel.clear()
                self._worker = threading.Thread(target=self._run, name='hash-queue', daemon=True)
                self._worker.start()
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
        self._cancel.set()
        self._gate.set()

    def wait_idle(self, timeout: float) -> bool:
        """Wait for the worker thread to end (after cancel()). False when it is still running after timeout."""
        worker = self._worker
        if worker is None or worker is threading.current_thread():
            return True
        worker.join(max(0.0, timeout))
        return not worker.is_alive()

    def close(self) -> None:
        self._closed = True
        self.cancel()
        worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(5)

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
        try:
            while True:
                while not self._gate.wait(0.3):
                    if self._cancel.is_set():
                        break
                with self._lock:
                    if not self._pending or self._closed:
                        self._worker = None
                        self._current = None
                        break
                    key = min(self._pending, key=self._pending.get)
                    size = self._pending.pop(key)
                    self._current = key
                    self._current_done = 0
                    self._cancel.clear()
                gen = self._gen()  # before the row is read: a later change of distro makes the job's result void
                row = self.index.get(key)
                try:
                    if row is not None:
                        with self._lock:
                            self._current_real = (row['side'], row['real_path'])
                            self._pending_real.pop(self._current_real, None)
                        self._hash_one(row, gen)
                except Exception as e:  # one bad file must not stop the queue
                    log.exception('hashing %s failed', key)
                    self._error('%s: %s' % (key, e))
                    if row is not None and (row['side'] != 'wsl' or self._gen() == gen):
                        self.index.set_hash_error(row['side'], row['real_path'], str(e))
                finally:
                    with self._lock:
                        self._done_bytes += size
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

    def _hash_one(self, row: dict, gen: int | None = None) -> None:
        side, path, real = row['side'], row['path'], row['real_path']
        log.info('hashing %s', row['key'])
        started = time.monotonic()
        distro = ''
        if side == 'win':
            result = self._hash_windows(path)
        else:
            distro = self._distro()  # once per job: a settings change mid-hash must not mix distros
            result = self._hash_wsl(path, distro)
        if result is None:  # cancelled
            return
        if side == 'wsl' and (self._distro() != distro or (gen is not None and self._gen() != gen)):
            # the rows of the distro this was hashed in are gone (A -> B -> A counts as a change too)
            log.info('the WSL distro changed while %s was hashed: result dropped', row['key'])
            return
        if 'error' in result:
            self._error('%s: %s' % (row['name'], result['error']))
            self.index.set_hash_error(side, real, result['error'])
            return
        keys = self.index.set_hash(side, real, result['sha256'], result['size'], result['mtime'])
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

    def _hash_windows(self, path: str) -> dict | None:
        try:
            st = os.stat(path)
            h = hashlib.sha256()
            buf = bytearray(CHUNK)
            view = memoryview(buf)
            with open(path, 'rb', buffering=0) as f:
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
            st2 = os.stat(path)
        except OSError as e:
            return {'error': str(e)}
        if st2.st_size != st.st_size or st2.st_mtime != st.st_mtime:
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
