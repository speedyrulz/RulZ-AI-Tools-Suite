"""Which run a next config came from, and a before/after comparison of the two runs ("Did the fix work?")."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import re
import yaml
from .knowledge import load_yaml
from .runs import ProbePoint, Run, best_points, main_probes, run_error
from . import settings

# The export log, in settings.config_dir() beside settings.json: one JSON line per exported next config.
EXPORTS_NAME = 'exports.jsonl'
# A change in combined likeness below this is probe noise: too close to call.
CLOSE_POINTS = 4.0
# Settings left out of the before/after settings list (the job name always differs).
DIFF_IGNORE = ('job_name',)
# find_parent reads at most this many bytes from the end of the log, so a long log never slows opening a run.
TAIL_BYTES = 5 * 1024 * 1024
_FIELDS = ('job', 'parent_path', 'parent_job', 'fixes', 'config_path', 'time')
# A record this much newer than a run's config.yaml can still be that run's (seconds).
TIME_SLACK = 60.0


@dataclass
class ExportRecord:
    job: str  # the exported job name (the child run's job_name)
    parent_path: str  # folder of the run the fixes were proposed for
    parent_job: str
    fixes: list[dict]  # [{'symptom': str, 'set': {key: 'op value' text}}] of the ticked proposals
    config_path: str  # the YAML written
    time: str  # ISO 8601 local time with seconds
    arch: str = ''  # model_arch of the written config ('' unknown, and in older lines)
    values: dict = field(default_factory=dict)  # {setting the fixes changed: its value in the written config}
    differs: bool = False  # set by find_parent, not logged: the run's settings are not these values


@dataclass
class Side:
    face: float | None
    body: float | None
    combined: float | None
    best_step: int | None  # step of the best combined point
    scale: str  # 'norm' or 'raw' (or '' with no probes)


@dataclass
class Comparison:
    parent: Side
    child: Side
    deltas: dict  # {'face': x|None, 'body': ..., 'combined': ...}  child minus parent, None when either is missing
    settings: list[tuple[str, object, object]]  # (key, parent value, child value), sorted by key, job_name ignored
    fixes: list[dict]  # from the record
    verdict: str  # one plain line
    finished: bool  # the child run finished


def exports_path() -> Path:
    return settings.config_dir() / EXPORTS_NAME


def _fix_text(op, value) -> str:
    return f'{op} {value}' if op else f'= {value}'


def record_export(job, parent: Run, proposals: list, chosen: list[int], config_path, now=None, path=None,
                  cfg=None) -> ExportRecord:
    """Append one line to the export log for a next config just written (cfg: that config). Raises OSError when the log
    cannot be written."""
    fixes, changed = [], []
    cfg = cfg if isinstance(cfg, dict) else {}
    for i in chosen:
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(proposals):
            continue
        proposal = proposals[i]
        changed += list(proposal.fix.set or {})
        fixes.append({'symptom': proposal.symptom,
                      'set': {key: _fix_text(getattr(s, 'op', None), getattr(s, 'value', None))
                              for key, s in (proposal.fix.set or {}).items()}})
    stamp = (now or datetime.now()).replace(microsecond=0).isoformat()
    values = {key: cfg[key] for key in changed if key in cfg and key not in DIFF_IGNORE}
    record = ExportRecord(str(job), str(parent.path), parent.job, fixes, str(config_path), stamp,
                          str(cfg.get('model_arch') or parent.arch or ''), values)
    target = Path(path) if path else exports_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    row = {name: getattr(record, name) for name in (*_FIELDS, 'arch', 'values')}
    line = json.dumps(row, ensure_ascii=False, default=str) + '\n'
    with target.open('a', encoding='utf-8', newline='') as handle:
        handle.write(line)
    return record


def _parse(line: str) -> ExportRecord | None:
    try:
        row = json.loads(line)
    except ValueError:
        return None
    if not isinstance(row, dict) or any(name not in row for name in _FIELDS):
        return None
    if not isinstance(row['fixes'], list) or not all(isinstance(row[n], str) for n in _FIELDS if n != 'fixes'):
        return None
    arch, values = row.get('arch'), row.get('values')
    return ExportRecord(row['job'], row['parent_path'], row['parent_job'],
                        [f for f in row['fixes'] if isinstance(f, dict)], row['config_path'], row['time'],
                        arch if isinstance(arch, str) else '', values if isinstance(values, dict) else {})


def _newer_than(record: ExportRecord, limit: float | None) -> bool:
    if limit is None:
        return False
    try:
        return datetime.fromisoformat(record.time).timestamp() > limit + TIME_SLACK
    except (ValueError, OverflowError, OSError):
        return False


def find_parent(job: str, path=None, run: Run | None = None) -> ExportRecord | None:
    """The newest export record for this job name, or None (missing file, no match). Damaged lines are skipped.

    With `run` (the run of that name) a job name used twice does not pick the wrong record: records written after the
    run started (its config.yaml time) or for another model are skipped. The newest whose values are the run's settings
    wins, then the newest that logged no values; when all others differ, the newest is returned with `differs` set."""
    target = Path(path) if path else exports_path()
    try:
        with target.open('rb') as handle:
            size = handle.seek(0, 2)
            start = max(0, size - TAIL_BYTES)
            if start > 0:  # read one byte before the tail: a newline there means the tail starts on a whole line
                start -= 1
            handle.seek(start)
            data = handle.read()
    except OSError:
        return None
    lines = data.decode('utf-8', errors='replace').split('\n')
    if start > 0 and lines:
        lines = lines[1:]  # the part before the first newline: a cut line, or empty when the tail starts on a line
    started = None
    if run is not None:
        try:
            started = (Path(run.path) / 'config.yaml').stat().st_mtime
        except OSError:
            pass
    other = plain = None
    for line in reversed(lines):
        if not line.strip():
            continue
        record = _parse(line)
        if record is None or record.job != job:
            continue
        if run is None:
            return record
        if _newer_than(record, started) or (record.arch and run.arch and record.arch != run.arch):
            continue
        if not record.values:  # nothing to tell it by: no fix was ticked, or an older line
            plain = plain or record
            continue
        config = run.config or {}
        if all(key not in config or _same(config[key], value) for key, value in record.values.items()):
            return record
        other = other or record
    if plain is not None:
        return plain
    if other is not None:
        other.differs = True
    return other


def _holds_run(folder: Path) -> bool:
    try:
        return (folder / 'config.yaml').is_file() or (folder / 'status.json').is_file()
    except OSError:
        return False


def _config_job(folder: Path, wanted=None):
    """The job_name in the folder's config.yaml. A plain `wanted` name (letters, digits, _ . -: written to YAML
    as it is, unless its line has a \\ escape) that the text does not contain is answered with None without parsing."""
    try:
        text = (folder / 'config.yaml').read_text(encoding='utf-8', errors='replace')
        if isinstance(wanted, str) and wanted not in text and re.fullmatch(r'[A-Za-z0-9_.-]+', wanted) \
                and not re.search(r'job_name.*\\', text):
            return None
        cfg = load_yaml(text)
    except (OSError, ValueError, yaml.YAMLError):
        return None
    return cfg.get('job_name') if isinstance(cfg, dict) else None


def _same_folder(a: Path, b) -> bool:
    if b is None:
        return False
    try:
        return a.resolve() == Path(b).resolve()
    except (OSError, ValueError, RuntimeError):
        return str(a) == str(b)


def locate_parent_run(record: ExportRecord, candidates: list[Path] = (), exclude=None) -> Path | None:
    """The parent run's folder: where the record says when it still holds a run, else the first candidate folder whose
    name or config job_name is the parent job. `exclude` (the child run's folder) is never returned, so a next config
    that kept its parent's job name is not compared with itself."""
    direct = Path(record.parent_path)
    if record.parent_path and not _same_folder(direct, exclude) and _holds_run(direct):
        return direct
    for candidate in candidates:
        folder = Path(candidate)
        try:
            matched = folder.name == record.parent_job or _config_job(folder, record.parent_job) == record.parent_job
        except OSError:
            continue
        if matched and not _same_folder(folder, exclude):
            return folder
    return None


# Mirrors configdiff.normalize / same in apps/RulzTrainer/rulztrainer/configdiff.py (a copy: the trainer is not
# importable from this app): 1e-4 == 0.0001, 2 == 2.0, True != 1, lists and tuples alike.
def _normalize(value):
    if isinstance(value, bool):
        return ('bool', value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return value


def _same(a, b) -> bool:
    return _normalize(a) == _normalize(b)


def _settings_diff(a: dict, b: dict) -> list[tuple[str, object, object]]:
    a, b = a or {}, b or {}
    return [(key, a.get(key), b.get(key)) for key in sorted((set(a) | set(b)) - set(DIFF_IGNORE))
            if not _same(a.get(key), b.get(key))]


def _side(run: Run):
    points = best_points(run)
    top = points['combined']
    main = main_probes(run)
    scale = top.scale if top else (main[0].scale if main else '')
    return Side(points['face'].face if points['face'] else None, points['body'].body if points['body'] else None,
                top.combined if top else None, top.step if top else None, scale), top


def _spread(point: ProbePoint | None) -> float:
    """The larger of the face seeds' range and the body seeds' range (face and body scores are never mixed: a steady
    face at 90 and a steady body at 50 have no spread)."""
    if point is None:
        return 0.0
    return max((max(s) - min(s) for s in (point.face_seeds, point.body_seeds) if len(s) >= 2), default=0.0)


def _delta(a, b):
    return None if a is None or b is None else b - a


def compare(parent: Run, child: Run, record: ExportRecord | None = None) -> Comparison:
    p_side, p_top = _side(parent)
    c_side, c_top = _side(child)
    deltas = {key: _delta(getattr(p_side, key), getattr(c_side, key)) for key in ('face', 'body', 'combined')}
    delta = deltas['combined']
    if delta is None:
        verdict = 'Not enough likeness probes to compare.'
    elif p_side.scale != c_side.scale or 'raw' in (p_side.scale, c_side.scale):
        verdict = 'Scores are on different scales, so they cannot be compared.'
    else:
        close = max(CLOSE_POINTS, max(_spread(p_top), _spread(c_top)) / 2)
        if abs(delta) < close:
            verdict = f'Too close to call: combined likeness moved {delta:+.1f}, inside the probe noise.'
        else:
            word = 'Better' if delta > 0 else 'Worse'
            verdict = f'{word}: combined likeness {delta:+.1f} (best step {p_side.best_step} -> {c_side.best_step}).'
    if not child.finished:
        verdict += ' The new run is still going.'
    elif run_error(child):
        verdict += ' The new run stopped with an error.'
    return Comparison(p_side, c_side, deltas, _settings_diff(parent.config, child.config),
                      list(record.fixes) if record else [], verdict, child.finished)
