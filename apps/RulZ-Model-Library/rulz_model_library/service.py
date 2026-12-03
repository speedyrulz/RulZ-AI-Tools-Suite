"""The Library facade: the only thing the UI calls. Read only for model files: 0.1.0 changes nothing on disk except
its own data folder (settings.json, index.sqlite, app.log)."""
from __future__ import annotations

import dataclasses
import logging
import ntpath
import os
import posixpath
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import civitai, config, runs, scan, sources, wsl
from .config import Root, RootKind, Settings, Side
from .hashing import HashQueue
from .index import Index

log = logging.getLogger(__name__)

__all__ = ['Library', 'Root', 'Settings', 'Side', 'RootKind']

FLAG_ORDER = ('damaged?', 'copies differ', 'hash mismatch', 'duplicate')
COMMIT_EVERY = 200
DISCOVERY_TIMEOUT = 30.0  # the whole distro search at start; after it no distro is resolved
STARTUP_WAIT_MAX = 90.0  # no job waits for the startup longer than this
DISTROS_MAX_AGE = 300.0  # seconds before the cached distro list is refreshed in the background


def _norm_path(side: str, path: str) -> str:
    if side == 'win':
        return ntpath.normcase(ntpath.normpath(path))
    return posixpath.normpath(path.replace('\\', '/'))


def _is_inside(side: str, child: str, parent: str) -> bool:
    """child is the same folder as parent or below it (both already normalized)."""
    sep = '\\' if side == 'win' else '/'
    return child == parent or child.startswith(parent.rstrip(sep) + sep)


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


class Library:
    def __init__(self, settings: Settings | None = None, data_dir: Path | None = None) -> None:
        self._dir = Path(data_dir) if data_dir else config.data_dir()
        self._dir.mkdir(parents=True, exist_ok=True)
        config.setup_logging(self._dir)
        self._settings = settings if settings is not None else config.load_settings(self._dir)
        self._index = Index(config.index_path(self._dir))
        # _lock guards the small in-memory state and is never held while waiting for SQLite (the scan thread holds
        # SQLite's write lock while it takes _lock in emit).
        self._lock = threading.RLock()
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
        self._unanswered = False  # the distro search timed out: WSL did not answer
        self._hash = HashQueue(self._index, self._wsl_distro, on_done=None, on_idle=self._after_hashing)
        self._scan_cancel = threading.Event()
        self._scan = {'running': False, 'root': '', 'files': 0, 'errors': [], 'finished_at': self._index.last_finished()}
        self._cache: tuple | None = None
        self._cache_lock = threading.Lock()
        self._civ = {'running': False, 'done': 0, 'total': 0, 'errors': 0}
        self._closed = False
        self._init_thread: threading.Thread | None = None
        self._startup_thread = threading.Thread(target=self._startup, name='ml-startup', daemon=True)
        self._startup_thread.start()
        self._refresh_distros()  # fills the cache in the background; wsl.exe -l can take seconds
        if not self._settings.roots:
            self._init_thread = threading.Thread(target=self._first_start, name='ml-first-start', daemon=True)
            self._init_thread.start()

    # ------------------------------------------------------------------ settings and roots

    def settings(self) -> Settings:
        return self._settings

    def save_settings(self, s: Settings) -> None:
        """Save the settings: written first, then published (a failed write leaves the old settings in place). A
        different wsl_distro is stored in settings.json only: the distro in use never changes while the app runs
        (see active_distro / distro_restart_needed)."""
        with self._lock:
            config.save_settings(s, self._dir)
            self._settings = s

    def update_settings(self, **changes) -> None:
        """Change single settings fields on the current settings, under the lock (so nothing saved in between is
        overwritten). Raises ValueError for an unknown field."""
        names = {f.name for f in dataclasses.fields(Settings)}
        bad = [k for k in changes if k not in names]
        if bad:
            raise ValueError('Unknown setting: %s' % ', '.join(bad))
        with self._lock:
            new = dataclasses.replace(self._settings, **changes)
            config.save_settings(new, self._dir)
            self._settings = new

    def set_wsl_distro(self, name: str) -> None:
        """Save the WSL distro to use from the next start ('' = auto-detect). The distro in use does not change."""
        self.update_settings(wsl_distro=name or '')

    def set_root_enabled(self, root_id: str, enabled: bool) -> None:
        with self._lock:
            roots = [dataclasses.replace(r, enabled=bool(enabled)) if r.id == root_id else r
                     for r in self._settings.roots]
            new = dataclasses.replace(self._settings, roots=roots)
            config.save_settings(new, self._dir)
            self._settings = new

    def add_detected_roots(self, found: list[Root]) -> int:
        """Add detected folders that are not listed and do not overlap a listed one. Returns how many were added."""
        with self._lock:
            roots = list(self._settings.roots)
            added = 0
            for r in found:
                if find_overlap(r.side, r.path, roots) is None:
                    roots.append(r)
                    added += 1
            if added:
                new = dataclasses.replace(self._settings, roots=roots)
                config.save_settings(new, self._dir)
                self._settings = new
            return added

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
            distro = self._started_with or self._auto_distro(self._boot_settings, self._startup_cancel)
            if self._shutdown.is_set():
                return
            if not distro and self._startup_cancel.is_set():
                self._unanswered = True
                log.warning('the WSL distro search timed out: no distro in use')
            if distro:
                self._sync_wsl_rows(distro)
            self._active = distro or ''
            log.info('WSL distro in use: %s', self._active or '(none)')
        except Exception:
            log.exception('resolving the WSL distro failed')
        finally:
            timer.cancel()
            self._ready.set()

    def _sync_wsl_rows(self, distro: str) -> None:
        """The WSL rows (and their hashes) belong to the distro they were scanned in. When the distro in use is
        another one, drop all WSL rows (rows only, never files) so the next scan rebuilds them."""
        stored = self._index.get_meta('wsl_distro')
        if stored != distro:
            if stored is not None or self._index.count_side('wsl'):
                removed = self._index.delete_side('wsl')
                log.info('WSL distro is now %s (was %s): dropped %d WSL rows', distro, stored, removed)
            self._index.set_meta('wsl_distro', distro)

    def _wait_startup(self) -> bool:
        """Wait (bounded) for the startup thread. False on shutdown or when it takes too long."""
        end = time.monotonic() + STARTUP_WAIT_MAX
        while not self._ready.wait(0.2):
            if self._shutdown.is_set() or time.monotonic() > end:
                return False
        return not self._shutdown.is_set()

    def _wsl_distro(self) -> str:
        """The distro in use ('' = none, or the app is closing). Waits for the startup thread: every WSL job calls
        this first."""
        return self._active if self._wait_startup() else ''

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
        kept: list[Root] = []
        distro = self._wsl_distro()  # waits for the startup thread: WSL detection must use the distro in use
        if distro:
            found = sources.detect_roots(dataclasses.replace(self._settings, wsl_distro=distro))
        else:
            found = sources.detect_roots(self._settings, wsl=False)  # no distro: Windows folders only
        for r in found:

            if find_overlap(r.side, r.path, list(self._settings.roots) + kept) is None:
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
        path = (path or '').strip()
        if side not in ('win', 'wsl') or not path:
            raise ValueError('Choose a folder.')
        if side == 'win':
            path = os.path.normpath(path)
            if not os.path.isdir(path):
                raise ValueError('That folder does not exist: %s' % path)
        else:
            path = posixpath.normpath(path.replace('\\', '/'))
            distro = self._wsl_distro()
            if not distro:
                raise ValueError('WSL did not answer.' if self._unanswered else 'WSL is not available.')
            if not path.startswith('/'):
                raise ValueError('Give the folder as a path inside WSL, like /home/me/models.')
            if not os.path.isdir(wsl.unc_path(distro, path)):
                raise ValueError('That folder does not exist in %s: %s' % (distro, path))
        with self._lock:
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
            self._settings.roots.append(root)
            config.save_settings(self._settings, self._dir)
        return root

    def remove_root(self, root_id: str) -> None:
        """Forgets the root and its index rows. Nothing on disk is touched."""
        with self._lock:
            self._settings.roots = [r for r in self._settings.roots if r.id != root_id]
            config.save_settings(self._settings, self._dir)
        self._index.delete_root(root_id)

    def _first_start(self) -> None:
        try:
            roots = self.detect_roots()
        except Exception:
            log.exception('first-start detection failed')
            return
        if self._closed or not roots:
            return
        with self._lock:
            if self._settings.roots:
                return
            self._settings.roots = roots
            try:
                config.save_settings(self._settings, self._dir)
            except OSError:
                log.exception('could not save the detected folders')
        self.rescan()

    # ------------------------------------------------------------------ scanning

    def cancel_scan(self) -> None:
        """Stop a running scan. The root being scanned counts as incomplete, so its rows are kept."""
        with self._lock:
            if self._scan['running']:
                self._scan_cancel.set()

    def rescan(self, root_ids: list[str] | None = None) -> None:
        with self._lock:
            if self._scan['running'] or self._closed:
                return
            self._scan.update(running=True, root='', files=0, errors=[])
            self._scan_cancel.clear()
        threading.Thread(target=self._scan_worker, args=(root_ids,), name='ml-scan', daemon=True).start()

    def scan_status(self) -> dict:
        with self._lock:
            s = dict(self._scan)
            s['errors'] = list(s['errors'])
            return s

    def _scan_worker(self, root_ids: list[str] | None) -> None:
        try:
            roots = [r for r in self._settings.roots if r.enabled and (not root_ids or r.id in root_ids)]
            distro: str | None = None  # looked up when the first WSL root comes: Windows roots do not wait
            scan_id = self._index.begin_scan([r.id for r in roots])
            errors: list[str] = self._scan['errors']
            for root in roots:
                if self._scan_cancel.is_set():
                    break
                with self._lock:
                    self._scan['root'] = root.id
                count = {'n': 0}

                if root.side == 'wsl' and distro is None:
                    distro = self._wsl_distro()

                def emit(rec: dict, root=root) -> None:
                    self._index.upsert_file(rec, scan_id, commit=False)
                    count['n'] += 1
                    if count['n'] % COMMIT_EVERY == 0:
                        self._index.commit()
                    with self._lock:
                        self._scan['files'] += 1

                try:
                    if root.side == 'wsl' and not distro and self._unanswered:
                        errors.append('%s: WSL did not answer' % root.label)
                        complete = False
                    else:
                        complete = scan.scan_root(root, (distro or '') if root.side == 'wsl' else '', emit, errors,
                                                  self._scan_cancel, known=self._index.get)
                except Exception as e:
                    log.exception('scanning %s failed', root.id)
                    errors.append('%s: %s' % (root.label, e))
                    complete = False
                self._index.commit()
                if complete:
                    gone = self._index.finish_root(root.id, scan_id)
                    log.info('scanned %s: %d files, %d no longer there', root.id, count['n'], gone)
                else:
                    log.warning('scan of %s was not complete; rows kept', root.id)
            self._index.finish_scan(scan_id)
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
            with self._lock:
                self._scan.update(running=False, root='', finished_at=time.time())

    # ------------------------------------------------------------------ reading

    def _enabled_ids(self) -> tuple:
        return tuple(sorted(r.id for r in self._settings.roots if r.enabled))

    def _assemble(self) -> tuple[list[dict], dict[str, dict]]:
        sig = (self._index.revision, self._enabled_ids())
        with self._cache_lock:
            if self._cache and self._cache[0] == sig:
                return self._cache[1], self._cache[2]
        enabled = set(sig[1])
        rows = [r for r in self._index.all_files() if r['root_id'] in enabled]
        civ = self._index.civitai_map()
        done = [r for r in rows if r['sha256'] and r['hash_state'] == 'done']

        by_sha: dict[str, set] = {}
        for r in done:
            by_sha.setdefault(r['sha256'], set()).add((r['side'], r['real_path']))
        dup_shas = {s for s, real in by_sha.items() if len(real) > 1}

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
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    if a['sha256'] != b['sha256'] and (a['root_id'] != b['root_id'] or parent(a) == parent(b)):
                        differ_keys.update((a['key'], b['key']))

        records = []
        for r in rows:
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
            if is_done and sha in dup_shas:
                flags.append('duplicate')
            records.append({
                'key': r['key'], 'side': r['side'], 'path': r['path'], 'name': r['name'], 'folder': r['folder'],
                'root_id': r['root_id'], 'root_label': r['root_label'], 'rel': r['rel'], 'size': r['size'],
                'mtime': r['mtime'], 'format': r['format'], 'kind': r['kind'], 'base_model': r['base_model'] or '',
                'meta': r['meta'], 'tensors': r['tensors'], 'header_ok': r['header_ok'], 'error': r['error'] or '',
                'is_link': r['is_link'], 'real_path': r['real_path'], 'sha256': sha,
                'hash_state': r['hash_state'] or 'none', 'hash_error': r.get('hash_error') or '',
                'hf': hf, 'civitai': civ.get(sha) if is_done else None, 'run': r.get('run'),
                'flags': [f for f in FLAG_ORDER if f in flags], 'actions_allowed': False,
            })
        records.sort(key=lambda x: (x['root_label'].lower(), x['rel'].lower()))
        by_key = {x['key']: x for x in records}
        with self._cache_lock:
            self._cache = (sig, records, by_key)
        return records, by_key

    def _overlay(self, rec: dict, queued: set, current: str | None) -> dict:
        out = dict(rec)
        if out['key'] == current:
            out['hash_state'] = 'hashing'
        elif out['key'] in queued:
            out['hash_state'] = 'queued'
        return out

    def files(self, search: str = '', root_id: str = '', kind: str = '', base_model: str = '',
              flag: str = '', linked_only: bool = False) -> list[dict]:
        records, _ = self._assemble()
        words = [w for w in (search or '').lower().split() if w]
        queued, current = self._hash.queued_keys(), self._hash.current_key()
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
            if words:
                hay = self._haystack(r)
                if not all(w in hay for w in words):
                    continue
            out.append(self._overlay(r, queued, current))
        return out

    @staticmethod
    def _haystack(r: dict) -> str:
        parts = [r['name'], r['rel'], r['path'], r['kind'], r['base_model'], r['format'], r['root_label']]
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
        out = {'kinds': {}, 'base_models': {}, 'roots': {}, 'flags': {}}
        for r in records:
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
            real = (r['side'], r['real_path'])
            if real not in seen:
                seen.add(real)
                total += int(r['size'] or 0)
        hashed = sum(1 for r in records if r['sha256'] and r['hash_state'] == 'done')
        return {'files': len(records), 'bytes': total, 'hashed': hashed,
                'duplicate_bytes': sum(g['wasted'] for g in self.duplicates())}

    def duplicates(self) -> list[dict]:
        records, _ = self._assemble()
        groups: dict[str, list[dict]] = {}
        for r in records:
            if r['sha256'] and r['hash_state'] == 'done':
                groups.setdefault(r['sha256'], []).append(r)
        out = []
        for sha, members in groups.items():
            real = {(m['side'], m['real_path']) for m in members}
            if len(real) < 2:
                continue
            size = int(members[0]['size'] or 0)
            out.append({'sha256': sha, 'size': size, 'count': len(real), 'wasted': size * (len(real) - 1),
                        'files': [dict(m) for m in members]})
        out.sort(key=lambda g: (-g['wasted'], g['sha256']))
        return out

    def problems(self) -> list[dict]:
        records, _ = self._assemble()
        return [dict(r) for r in records if any(f != 'duplicate' for f in r['flags'])]

    # ------------------------------------------------------------------ hashing

    def start_hashing(self, keys: list[str] | None = None) -> None:
        self._start_hash(keys)

    def _start_hash(self, keys: list[str] | None) -> None:
        with self._lock:
            if self._closed:
                return
        self._hash.start(keys)

    def pause_hashing(self) -> None:
        self._hash.pause()

    def hash_status(self) -> dict:
        return self._hash.status()

    def _after_hashing(self) -> None:
        self._relink()
        if self._settings.civitai_auto and not self._closed:
            self.civitai_lookup_all()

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
            all_runs = runs.load_runs(runs.history_dirs(self._trainer_outputs()))
            rows = self._index.all_files()
            files = [{'key': r['key'], 'side': r['side'], 'path': r['path'], 'mtime': r['mtime'],
                      'sha256': r['sha256'] if r['hash_state'] == 'done' else None} for r in rows]
            linked = runs.link(files, all_runs)
            changed = {r['key']: linked.get(r['key']) for r in rows if (r.get('run') or None) != linked.get(r['key'])}
            if changed:
                self._index.set_runs(changed)
        except Exception:
            log.exception('linking runs failed')

    # ------------------------------------------------------------------ Civitai

    def civitai_lookup(self, key: str) -> dict:
        """Look one file up now (blocks for the request: call it off the UI loop). Raises ValueError when the file
        is not hashed yet, civitai.CivitaiError when Civitai cannot be reached."""
        rec = self.file(key)
        if rec is None:
            raise ValueError('That file is not in the library any more.')
        if not rec['sha256']:
            raise ValueError('Hash this file first: Civitai is asked by SHA-256.')
        if rec['hash_state'] == 'stale':
            raise ValueError('The file changed since it was hashed: hash it again first.')
        civitai.lookup(rec['sha256'], self._index, force=True)
        return self.file(key) or rec

    def civitai_lookup_all(self) -> None:
        with self._lock:
            if self._civ['running'] or self._closed:
                return
            self._civ.update(running=True, done=0, total=0, errors=0)
        threading.Thread(target=self._civitai_worker, name='ml-civitai', daemon=True).start()

    def civitai_status(self) -> dict:
        with self._lock:
            return dict(self._civ)

    def _civitai_worker(self) -> None:
        try:
            records, _ = self._assemble()
            shas = []
            seen = set()
            for r in records:
                sha = r['sha256']
                if sha and r['hash_state'] == 'done' and sha not in seen:
                    seen.add(sha)
                    if not civitai.fresh(self._index.get_civitai(sha)):
                        shas.append(sha)
            with self._lock:
                self._civ['total'] = len(shas)
            streak = 0
            for sha in shas:
                if self._closed:
                    break
                try:
                    civitai.lookup(sha, self._index)
                    streak = 0
                except civitai.CivitaiError as e:
                    streak += 1
                    with self._lock:
                        self._civ['errors'] += 1
                    log.warning('civitai: %s', e)
                    if streak >= 5:
                        log.warning('civitai: five failures in a row, stopping')
                        break
                with self._lock:
                    self._civ['done'] += 1
        except Exception:
            log.exception('civitai lookup failed')
        finally:
            with self._lock:
                self._civ['running'] = False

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
        self._closed = True
        self._shutdown.set()  # waiters give up, startup does not sync
        self._startup_cancel.set()
        self._scan_cancel.set()
        self._hash.close()
        if self._startup_thread is not threading.current_thread():
            self._startup_thread.join(5)
        self._index.close()
