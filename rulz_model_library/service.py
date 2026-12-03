"""The Library facade: the only thing the UI calls. Read only for model files: 0.1.0 changes nothing on disk except
its own data folder (settings.json, index.sqlite, app.log)."""
from __future__ import annotations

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


class Library:
    def __init__(self, settings: Settings | None = None, data_dir: Path | None = None) -> None:
        self._dir = Path(data_dir) if data_dir else config.data_dir()
        self._dir.mkdir(parents=True, exist_ok=True)
        config.setup_logging(self._dir)
        self._settings = settings if settings is not None else config.load_settings(self._dir)
        self._index = Index(config.index_path(self._dir))
        self._lock = threading.RLock()
        self._distro_cache: str | None = None
        self._distros_cache: tuple[float, list[str]] = (0.0, [])
        self._hash = HashQueue(self._index, self._distro, on_done=None, on_idle=self._after_hashing)
        self._scan_cancel = threading.Event()
        self._scan = {'running': False, 'root': '', 'files': 0, 'errors': [], 'finished_at': self._index.last_finished()}
        self._cache: tuple | None = None
        self._cache_lock = threading.Lock()
        self._civ = {'running': False, 'done': 0, 'total': 0, 'errors': 0}
        self._closed = False
        self._init_thread: threading.Thread | None = None
        if not self._settings.roots:
            self._init_thread = threading.Thread(target=self._first_start, name='ml-first-start', daemon=True)
            self._init_thread.start()

    # ------------------------------------------------------------------ settings and roots

    def settings(self) -> Settings:
        return self._settings

    def save_settings(self, s: Settings) -> None:
        with self._lock:
            if s.wsl_distro != self._settings.wsl_distro:
                self._distro_cache = None
            self._settings = s
            config.save_settings(s, self._dir)

    def roots(self) -> list[Root]:
        return list(self._settings.roots)

    def detect_roots(self) -> list[Root]:
        return sources.detect_roots(self._settings)

    def wsl_distros(self) -> list[str]:
        at, names = self._distros_cache
        if time.monotonic() - at > 10:
            names = wsl.distros()
            self._distros_cache = (time.monotonic(), names)
        return list(names)

    def add_root(self, side: Side, path: str, label: str = '') -> Root:
        path = (path or '').strip()
        if side not in ('win', 'wsl') or not path:
            raise ValueError('Choose a folder.')
        if side == 'win':
            path = os.path.normpath(path)
            if not os.path.isdir(path):
                raise ValueError('That folder does not exist: %s' % path)
            same = lambda r: r.side == 'win' and ntpath.normcase(ntpath.normpath(r.path)) == ntpath.normcase(path)
        else:
            path = posixpath.normpath(path.replace('\\', '/'))
            distro = self._distro()
            if not distro:
                raise ValueError('WSL is not available.')
            if not path.startswith('/'):
                raise ValueError('Give the folder as a path inside WSL, like /home/me/models.')
            if not os.path.isdir(wsl.unc_path(distro, path)):
                raise ValueError('That folder does not exist in %s: %s' % (distro, path))
            same = lambda r: r.side == 'wsl' and posixpath.normpath(r.path) == path
        with self._lock:
            if any(same(r) for r in self._settings.roots):
                raise ValueError('That folder is already in the list.')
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

    def _distro(self) -> str:
        if self._settings.wsl_distro:
            return self._settings.wsl_distro
        with self._lock:
            cached = self._distro_cache
        if cached is None:
            cached = sources.pick_distro(self._settings)
            with self._lock:
                self._distro_cache = cached
        return cached

    # ------------------------------------------------------------------ scanning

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
        started_hash = False
        try:
            roots = [r for r in self._settings.roots if r.enabled and (not root_ids or r.id in root_ids)]
            scan_id = self._index.begin_scan([r.id for r in roots])
            errors: list[str] = self._scan['errors']
            for root in roots:
                if self._scan_cancel.is_set():
                    break
                with self._lock:
                    self._scan['root'] = root.id
                count = {'n': 0}

                def emit(rec: dict) -> None:
                    self._index.upsert_file(rec, scan_id, commit=False)
                    count['n'] += 1
                    if count['n'] % COMMIT_EVERY == 0:
                        self._index.commit()
                    with self._lock:
                        self._scan['files'] += 1

                try:
                    distro = self._distro() if root.side == 'wsl' else ''
                    complete = scan.scan_root(root, distro, emit, errors, self._scan_cancel, known=self._index.get)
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
            started_hash = self._settings.hash_auto and not self._scan_cancel.is_set()
        except Exception as e:
            log.exception('scan failed')
            self._scan['errors'].append('scan failed: %s' % e)
        finally:
            with self._lock:
                self._scan.update(running=False, root='', finished_at=time.time())
        if started_hash:
            try:
                self._hash.start(None)
            except Exception:
                log.exception('could not start hashing')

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
            distro = self._distro()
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
        self._scan_cancel.set()
        self._hash.close()
        self._index.close()
