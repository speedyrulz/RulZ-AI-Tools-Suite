"""Which run a next config came from, and a before/after comparison of the two runs ("Did the fix work?")."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import re
import yaml
from .knowledge import load_yaml
from .runs import (ProbePoint, Run, _owner_probes, best_points, main_probes, recorded_best_point, run_error,
                   stopped_early, sweep_rows)
from . import diagnose, flaws, heldout, settings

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


# ---------------------------------------------------------------------------------------------------------------------
# The flaws of the two runs: gone, still there, new ...
# ---------------------------------------------------------------------------------------------------------------------

GONE, STILL, NEW = 'gone', 'still there', 'new'
NOT_REVIEWED, CANNOT = 'not reviewed', 'cannot be judged'
SEEN, NUMBERS, BOTH_WAYS = 'seen by you', 'from the numbers', 'seen by you and from the numbers'
LIKENESS_SYMPTOMS = ('no_likeness', 'slow_likeness', 'peaked_early', 'likeness_unstable')
LIKENESS_PROBES = 3  # scored probes needed before the numbers can say a likeness flaw is not there
# the kinds of the flaws diagnose.detect finds, for when the knowledge base cannot be read
NUMBER_KINDS = {'no_likeness': 'both', 'slow_likeness': 'metric', 'peaked_early': 'metric',
                'likeness_unstable': 'metric', 'lost_framing': 'both', 'memorized': 'metric', 'lr_collapsed': 'metric',
                'nan_or_diverged': 'metric', 'out_of_memory': 'metric'}


@dataclass
class FlawResult:
    symptom: str
    status: str  # GONE, STILL, NEW, NOT_REVIEWED or CANNOT
    kind: str  # SEEN, NUMBERS or BOTH_WAYS
    reason: str = ''


def _has_log(run: Run) -> bool:
    if run.loss_series or run.errors:
        return True
    try:
        return (Path(run.path) / 'train.log').stat().st_size > 0
    except OSError:
        return False


# What a run lacks when it did not measure one of the signals a flaw was shown by (diagnose's evidence 'signals')
SIGNAL_LACKS = {
    'copy': 'has no copy scores after step 0', 'face_over': 'has no face overfit scores after step 0',
    'body_over': 'has no body overfit scores after step 0', 'bodies': 'has fewer than two body probes',
    'kept': 'has no kept share from a prompt check', 'drift': 'has no prompt drift check',
    'gap': 'has no held-out photo results that show a gap',
    'jumps': f'has fewer than {LIKENESS_PROBES} scored probes',
    'face_spread': 'has no face scores from several seeds', 'body_spread': 'has no body scores from several seeds',
    'loss': 'has no logged loss values', 'log': 'has no training log', 'status': 'has no run status'}


def _measured(run: Run, symptom: str) -> tuple[set, set, str]:
    """(the signals of this flaw the run holds, those that can clear it when no number showed it anywhere, what the
    run lacks when it holds none of these)."""
    probes = _owner_probes(run)[1]
    scored = [p for p in probes if p.scale == 'norm' and p.combined is not None]
    enough = len(scored) >= LIKENESS_PROBES
    few = f'has fewer than {LIKENESS_PROBES} scored probes'
    if symptom == 'likeness_unstable':
        have = {name for name, seeds in (('face_spread', 'face_seeds'), ('body_spread', 'body_seeds'))
                if enough and any(len(getattr(p, seeds)) > 1 for p in scored)}
        return have | ({'jumps'} if enough else set()), {'jumps'}, few
    if symptom in LIKENESS_SYMPTOMS:
        return {'likeness'} if enough else set(), {'likeness'}, few
    if symptom == 'memorized':
        names = ('copy', 'face_over', 'body_over')
        have = {name for name in names if any(p.step > 0 and getattr(p, name) is not None for p in probes)}
        if heldout.has_gap(sweep_rows(run)):
            have.add('gap')
        return have, {*names, 'gap'}, 'has no copy or overfit scores after step 0'
    if symptom == 'lost_framing':
        best = recorded_best_point(run)  # the only point whose prompt check detect reads
        have = {name for name, value in (('kept', best and best.kept_share), ('drift', best and best.drift_share))
                if value is not None}
        # detect needs a missing body in two probes, so one body probe cannot clear it. The trainer writes
        # body_missing 0 on every row, also without a body probe: body_probes says whether it ran
        if sum(p.step > 0 and (p.body_probes or 0) > 0 for p in probes) >= 2:
            have.add('bodies')
        return have, {'bodies', 'kept', 'drift'}, 'has no body probes or prompt check'
    if symptom == 'lr_collapsed':
        ok = str(run.config.get('optimizer', '')).lower().startswith(('automagic', 'keel')) and run.lr_series
        return {'lr'} if ok else set(), {'lr'}, 'has no logged learning rates of an Automagic or Keel run'
    if symptom in ('nan_or_diverged', 'out_of_memory'):
        have = {name for name, held in (('log', _has_log(run)), ('loss', run.loss_series), ('status', run.status))
                if held}
        return have, {'log'}, 'has no training log'
    return set(), set(), 'has no number that shows this flaw'


def _missing_signal(run: Run, symptom: str, shown: set) -> str:
    """'' when the run measured every signal in `shown` (those that showed the flaw in the other run; with none, any
    that can show it), else what it lacks."""
    have, general, lacks = _measured(run, symptom)
    if not shown:
        return '' if have & general else lacks
    return ' and '.join(SIGNAL_LACKS[name] for name in sorted(shown - have))


def _number_flaws(run: Run) -> dict[str, set]:
    """{flaw found from the run's numbers: the signals that showed it}."""
    found: dict[str, set] = {}
    for finding in diagnose.detect(run):
        if finding.severity != 'info':
            found.setdefault(finding.symptom, set()).update(finding.evidence.get('signals', ()))
    return found


def _ticks(entry, run: Run) -> tuple[set, bool]:
    """(the ticked ids, whether the run as it is now was looked at)."""
    entry = entry if isinstance(entry, dict) else {}
    return set(entry.get('ticked') or ()), flaws.looked_at(entry, run)


def flaw_results(parent: Run, child: Run, record: ExportRecord | None = None, parent_flaws: dict | None = None,
                 child_flaws: dict | None = None, kinds: dict | None = None) -> list[FlawResult]:
    """One result for every flaw that was fixed, found from the numbers or ticked in either run.

    parent_flaws / child_flaws: the runs' flaws.json entries. kinds: {symptom id: 'visual' | 'metric' | 'both'} of the
    knowledge base; ticked ids it does not have are left out. An unticked flaw counts as not there only in a run marked
    as looked at (and not finished or trained further since); a number-based one is judged only when the run holds the numbers for it."""
    kinds = {**NUMBER_KINDS, **(kinds or {})}
    fixed = [f.get('symptom') for f in (record.fixes if record else [])]
    fixed = [s for s in fixed if isinstance(s, str) and s]
    p_ticks, p_reviewed = _ticks(parent_flaws, parent)
    c_ticks, c_reviewed = _ticks(child_flaws, child)
    outdated = not c_reviewed and isinstance(child_flaws, dict) and child_flaws.get('reviewed') is True
    p_found, c_found = _number_flaws(parent), _number_flaws(child)
    listed = set(fixed) | set(p_found) | set(c_found) | ((p_ticks | c_ticks) & set(kinds))
    order = list(dict.fromkeys([*fixed, *(s for s in kinds if s in listed), *sorted(listed)]))
    # why the new run cannot show that a flaw is gone
    unfinished = 'The new run is not finished.' if not child.finished else \
        'The new run stopped with an error.' if run_error(child) else \
        'The new run was stopped early.' if stopped_early(child) else ''
    results = []
    for symptom in order:
        kind = kinds.get(symptom)
        if kind is None:
            results.append(FlawResult(symptom, CANNOT, SEEN, 'It is not in the current list of flaws.'))
            continue
        ticked = symptom in p_ticks or symptom in c_ticks
        by_eye = kind in ('visual', 'both') or ticked
        by_numbers = kind in ('metric', 'both')
        p_number, c_number = symptom in p_found, symptom in c_found
        # a run that did not show the flaw has to have measured what showed it in the other one
        p_lacks = '' if p_number or not by_numbers else _missing_signal(parent, symptom, c_found.get(symptom, set()))
        c_lacks = '' if c_number or not by_numbers else _missing_signal(child, symptom, p_found.get(symptom, set()))
        had = symptom in p_ticks or symptom in fixed or p_number
        has = symptom in c_ticks or c_number
        seen, counted = ticked, p_number or c_number
        source = BOTH_WAYS if seen and counted else SEEN if seen else NUMBERS if counted else \
            {'visual': SEEN, 'metric': NUMBERS}.get(kind, BOTH_WAYS)
        status, reason = GONE, ''
        if has and had:
            status = STILL
        elif has:
            # by eye, "new" needs the earlier run looked at; from the numbers, its numbers (and looked at when it
            # can be seen too)
            if (symptom in c_ticks and p_reviewed) or (c_number and not p_lacks and (p_reviewed or not by_eye)):
                status = NEW
            elif symptom in c_ticks or not p_lacks:
                status, reason = NOT_REVIEWED, 'In the new run; the earlier run was not reviewed.'
            else:
                status, reason = CANNOT, f'In the new run; the earlier run {p_lacks}.'
        elif by_numbers and not by_eye and (c_lacks or p_lacks):
            status = CANNOT
            reason = f'The new run {c_lacks}.' if c_lacks else f'The earlier run {p_lacks}.'
        elif p_number and c_lacks:  # the numbers showed it before and cannot be read now
            status, reason = CANNOT, f'The new run {c_lacks}.'
        elif by_eye and not c_reviewed:
            status, reason = NOT_REVIEWED, 'The new run has changed since you looked at it.' if outdated else \
                'You have not marked the new run as looked at.'
        elif unfinished:
            status, reason = CANNOT, unfinished
        elif symptom not in p_ticks and not p_number:  # only in the record's fixes
            reason = 'The fix was for this flaw. No tick or number showed it in the earlier run.'
        results.append(FlawResult(symptom, status, source, reason))
    return results
