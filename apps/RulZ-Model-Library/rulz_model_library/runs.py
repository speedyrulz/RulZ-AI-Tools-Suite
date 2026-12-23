"""RulZ AI Trainer run records, and which model files each one made.

A record is a *.json file in <trainer output>/_history/ (and in the history folder the trainer's own settings name,
~/.rulz_trainer/storage.json, when that is another one). Read only. A file under a run's job_dir links to the run
with how='folder'; any other file with the same SHA-256 as a linked file links with how='hash'."""
from __future__ import annotations

import json
import logging
import ntpath
import os
from pathlib import Path

from . import wsl

log = logging.getLogger(__name__)


def _trainer_home() -> Path:
    return Path(os.environ.get('RULZ_TRAINER_HOME') or Path.home() / '.rulz_trainer')


def history_dirs(trainer_output_dirs: list[str]) -> list[Path]:
    """The folders that can hold run records: output/_history of each trainer output folder, plus the folder the
    trainer's settings chose."""
    dirs: list[Path] = []
    for out in trainer_output_dirs:
        if out:
            dirs.append(Path(out) / '_history')
    try:
        data = json.loads((_trainer_home() / 'storage.json').read_text(encoding='utf-8-sig'))
        chosen = data.get('history_dir') if isinstance(data, dict) else None
        if isinstance(chosen, str) and chosen:
            dirs.append(Path(chosen))
    except (OSError, ValueError):
        pass
    out: list[Path] = []
    seen = set()
    for d in dirs:
        k = os.path.normcase(os.path.abspath(d))
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def load_runs(dirs: list[Path]) -> list[dict]:
    """Normalized run records: run_id, job, job_dir, started, arch, trigger_word. Unreadable files are skipped."""
    runs: dict[str, dict] = {}
    for d in dirs:
        try:
            files = sorted(Path(d).glob('*.json'))
        except OSError:
            continue
        for f in files:
            try:
                data = json.loads(f.read_text(encoding='utf-8-sig'))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            run_id = data.get('id') or f.stem
            job_dir = data.get('job_dir')
            if not isinstance(run_id, str) or not isinstance(job_dir, str) or not job_dir:
                continue
            cfg = data.get('config_all') if isinstance(data.get('config_all'), dict) else {}
            trigger = cfg.get('trigger_word')
            started = data.get('started')
            runs[run_id] = {
                'run_id': run_id,
                'job': str(data.get('job') or cfg.get('job_name') or ''),
                'job_dir': job_dir,
                'started': float(started) if isinstance(started, (int, float)) else 0.0,
                'arch': str(data.get('arch') or ''),
                'trigger_word': trigger if isinstance(trigger, str) else '',
            }
    return list(runs.values())


def _norm(side: str, path: str) -> str:
    if side == 'wsl':
        return path.replace('\\', '/').rstrip('/')  # WSL paths are case-sensitive
    return ntpath.normcase(ntpath.normpath(path)).rstrip('\\')


def _nearest(side: str, path: str, folders: dict) -> str:
    """The deepest of `folders` (normalized paths) that path lies inside, or ''."""
    sep = '/' if side == 'wsl' else '\\'
    i = path.rfind(sep)
    while i > 0:
        if path[:i] in folders:
            return path[:i]
        i = path.rfind(sep, 0, i)
    return ''


def link(files: list[dict], runs: list[dict]) -> dict[str, dict | None]:
    """key -> {'run_id','job','started','trigger_word','arch','how'} or None, for every file given.

    files: dicts with key, side, path, sha256 (or None) and mtime."""
    by_dir: dict[str, dict[str, list[dict]]] = {'win': {}, 'wsl': {}}
    for r in runs:
        jd = r.get('job_dir') or ''
        if not jd:
            continue
        # the Trainer writes the path as it sees it: run from WSL, C:\\x is /mnt/c/x (which stays /mnt/c/x for this app
        # on Linux, where the 'win' side is that machine itself)
        for d in {_norm('win', jd), _norm('win', wsl.mnt_to_win(jd) or jd)}:
            by_dir['win'].setdefault(d, []).append(r)
        by_dir['wsl'].setdefault(_norm('wsl', wsl.to_wsl_path(jd)), []).append(r)
    result: dict[str, dict | None] = {f['key']: None for f in files}
    by_sha: dict[str, dict] = {}
    for f in files:
        side = f['side']
        best = _nearest(side, _norm(side, f['path']), by_dir.get(side, {}))
        if not best:
            continue
        candidates = sorted(by_dir[side][best], key=lambda r: r['started'])
        mtime = f.get('mtime') or 0
        earlier = [r for r in candidates if r['started'] <= mtime]
        run = earlier[-1] if earlier else candidates[0]
        info = _info(run, 'folder')
        result[f['key']] = info
        if f.get('sha256') and f['sha256'] not in by_sha:
            by_sha[f['sha256']] = run
    for f in files:
        sha = f.get('sha256')
        if result[f['key']] is None and sha and sha in by_sha:
            result[f['key']] = _info(by_sha[sha], 'hash')
    return result


def _info(run: dict, how: str) -> dict:
    return {'run_id': run['run_id'], 'job': run['job'], 'started': run['started'],
            'trigger_word': run['trigger_word'], 'arch': run['arch'], 'how': how}
