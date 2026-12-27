"""Read incomplete or damaged trainer run folders without interrupting the UI."""
from dataclasses import dataclass, field
from pathlib import Path
import json
import math
import os
import re
import sys
import yaml
from . import heldout
from .knowledge import load_yaml


@dataclass
class ProbePoint:
    step: int
    face: float | None
    body: float | None
    combined: float | None
    face_seeds: list[float]
    body_seeds: list[float]
    best: float | None
    best_step: int | None
    body_missing: int | None
    drift_share: float | None
    kept_share: float | None
    copy: float | None
    face_over: float | None
    body_over: float | None
    scale: str = 'raw'
    racer: str = ''
    copy_baseline: float | None = None  # how closely the training photos match each other
    body_probes: int | None = None  # renders of the body probe (0: it did not run)
    face_clarity: float | None = None  # sharpness of the probe pictures, logged by the trainer as a note
    body_clarity: float | None = None
    copy_of: str = ''  # the training photo closest to the probe's most similar render, as the trainer wrote its path


@dataclass
class Checkpoint:
    path: Path
    step: int | None
    kind: str
    racer: str = ''  # the race row it belongs to; '' for the run's own file names
    expert: str | None = None  # 'high' | 'low': one file of a two-expert model's pair (Wan 2.2 A14B)


@dataclass
class Run:
    path: Path
    job: str
    arch: str | None
    config: dict
    status: dict
    probes: list[ProbePoint]
    checkpoints: list[Checkpoint]
    samples: list[Path]
    lr_series: list[tuple[int, float]]
    loss_series: list[tuple[int, float]]
    errors: list[str]
    finished: bool
    race: dict | None
    # The probe images of each racer: {(racer, step): images}; racer '' is a name without a prefix (no race, or the
    # winner training on after it).
    probe_images_by_racer: dict[tuple[str, int], list[Path]] = field(default_factory=dict)
    # loss_series and lr_series of each racer ('': logged without a racer's name)
    loss_by_racer: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    lr_by_racer: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    # held-out photo results (heldout.SweepRow) by race configuration, '' for a plain run
    sweeps: dict[str, list] = field(default_factory=dict)
    # the step of a user's Stop that the log ends on (None: none, or the run went on after it)
    stopped_at: int | None = None


# A CUDA or system out-of-memory line in train.log (a traceback line carries no WARNING or ERROR word). A new try's log
# opens with the trainer's note on the one that failed (webui.py recover_after_oom), often the only word of it.
OOM_LINE = re.compile(r'out of memory|outofmemoryerror|\[oom recovery\].* ran out of GPU memory', re.I)
# The earlier parts of a run's log: the trainer renames train.log when the run goes on in its own folder (webui.py
# keep_earlier_logs) and when it starts again by itself after running out of memory (oom_recovery.py keep_logs).
LOG_PART = re.compile(r'train_(?:segment|oom)(\d+)\.log', re.I)
SAMPLE_NAME = re.compile(r'(?:.+_)?step(\d{6})_(\d+)\.[A-Za-z]+$')


def sample_steps(run) -> dict[int, list[Path]]:
    """The sample images of a run grouped by the step they were rendered at; names without a step go to -1."""
    groups: dict[int, list[Path]] = {}
    for image in run.samples:
        match = SAMPLE_NAME.match(image.name)
        groups.setdefault(int(match.group(1)) if match else -1, []).append(image)
    return dict(sorted(groups.items()))


def _read(path, parser, default):
    try:
        value = parser(path.read_text(encoding='utf-8', errors='replace'))
        return value if isinstance(value, type(default)) else default
    except (OSError, ValueError, yaml.YAMLError, RecursionError):
        return default


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _point(row):
    step = _number(row.get('step'))
    if step is None:
        return None
    def score(name):
        for key in (name + '_norm_ema', name + '_norm', name + '_ema', name):
            value = _number(row.get(key))
            if value is not None:
                return value
        return None
    def seeds(name):
        values = row.get(name + '_norm_seeds') or row.get(name + '_seeds') or []
        return [n for v in values if (n := _number(v)) is not None] if isinstance(values, list) else []
    check = row.get('prompt_check') if isinstance(row.get('prompt_check'), dict) else {}
    best_step = _number(row.get('best_step'))
    missing = _number(row.get('body_missing'))
    # RulZ AI Trainer (likeness_normalize) writes face_norm / body_norm (+ _ema) and a "scale" dict, never combined_norm*,
    # and puts the normalised value into combined / combined_ema; older logs carry combined_norm*
    # With likeness_normalize off the *_norm keys are written too, holding the raw scores, and "scale" is empty: so a
    # "scale" dict decides when there is one.
    normalised = any(_number(row.get(k)) is not None for k in ('combined_norm_ema', 'combined_norm'))
    if isinstance(row.get('scale'), dict):
        normalised = normalised or bool(row['scale'])
    else:
        normalised = normalised or any(_number(row.get(k)) is not None
                                       for k in ('face_norm', 'body_norm', 'face_norm_ema', 'body_norm_ema'))
    scale = 'norm' if normalised else 'raw' if score('combined') is not None else 'missing'
    racer = str(row.get('racer') or '')
    if not racer:
        images = row.get('images')
        for image in images if isinstance(images, list) else []:  # a damaged row may hold null or a string here
            if not isinstance(image, str):
                continue
            match = re.match(r'(.+)_step\d{6}_(?:[A-Za-z0-9]+_)?(?:face|body|check-)', Path(image).name)
            if match:
                racer = match.group(1)
                break
    return ProbePoint(int(step), score('face'), score('body'), score('combined'), seeds('face'), seeds('body'),
                      _number(row.get('best')), int(best_step) if best_step is not None else None,
                      int(missing) if missing is not None else None, _number(check.get('drift_share')),
                      _number(check.get('kept_share')), _number(row.get('copy')),
                      _number(row.get('face_over')), _number(row.get('body_over')), scale, racer,
                      _number(row.get('copy_baseline')),
                      None if (bodies := _number(row.get('body_probes'))) is None else int(bodies),
                      _number(row.get('face_clarity')), _number(row.get('body_clarity')),
                      copy_of if isinstance(copy_of := row.get('copy_of'), str) else '')


def vast_home() -> Path:
    """The folder of the vast.ai tools: RULZ_VAST_HOME, else ~/.rulz_vast."""
    return Path(os.environ.get('RULZ_VAST_HOME') or Path.home() / '.rulz_vast')


def pull_folders() -> list[Path]:
    """The download folders themselves: the Fleet page's choice (settings.pulls_dir in ~/.rulz_vast/fleet/state.json),
    older ones it still lists (pulls_roots) and the built-in ~/.rulz_vast/runs."""
    home = vast_home()
    try:
        settings = json.loads((home / 'fleet' / 'state.json').read_text(encoding='utf-8')).get('settings') or {}
    except (OSError, ValueError, AttributeError):
        settings = {}
    settings = settings if isinstance(settings, dict) else {}
    chosen, extra = settings.get('pulls_dir'), settings.get('pulls_roots')
    folders = [Path(v) for v in [chosen, *(extra if isinstance(extra, list) else [])] if isinstance(v, str) and v.strip()]
    folders.append(home / 'runs')
    return list(dict.fromkeys(folders))


def pulled_roots() -> list[Path]:
    """Where RulZ AI Trainer's vast.ai tools put downloaded runs: the folder chosen on the WebUI's Fleet page
    (settings.pulls_dir in ~/.rulz_vast/fleet/state.json), older download folders it still lists (pulls_roots), and the
    built-in ~/.rulz_vast/runs. A run lies in <folder>/<instance>/<job>, so each instance folder is returned too
    (find_runs looks one level down)."""
    out: list[Path] = []
    for folder in pull_folders():
        try:
            instances = sorted(p for p in folder.iterdir() if p.is_dir())
        except OSError:
            instances = []
        for root in (folder, *instances):
            if root not in out:
                out.append(root)
    return out


def default_roots(trainer_dir: Path | None) -> list[Path]:
    roots = [Path(trainer_dir) / 'output'] if trainer_dir else []
    return roots + pulled_roots() + [vast_home() / 'fleet' / 'runs']


def _is_run(folder: str) -> bool:
    return os.path.isfile(os.path.join(folder, 'config.yaml')) and (
        os.path.isfile(os.path.join(folder, 'status.json')) or os.path.isfile(os.path.join(folder, 'likeness.jsonl')))


def _is_folder(entry: os.DirEntry) -> bool:
    try:
        return entry.is_dir()
    except OSError:  # a link that cannot be followed: the other folders still count
        return False


def find_runs(roots: list[Path]) -> list[Path]:
    found: dict[Path, None] = {}  # a dict for the order and the quick look-up; plain strings until a run is found
    for root in map(Path, roots):
        try:
            with os.scandir(root) as entries:
                folders = [entry.path for entry in entries if _is_folder(entry)]
        except OSError:
            continue
        for folder in (root, *folders):
            if _is_run(str(folder)):
                found.setdefault(Path(folder))
    return list(found)


def _drop_replaced(rows: list, key, same_step: bool) -> list:
    """rows without those a resume went back over: the files are only appended to, so a run resumed from an earlier
    state holds both stretches, and the later one is what the checkpoints are from. key(row) -> (racer, step); racers
    share step numbers, so each is looked at alone. same_step: a row also replaces an earlier one of its own step."""
    kept: dict[str, list[int]] = {}
    gone = set()
    for i, row in enumerate(rows):
        racer, step = key(row)
        mine = kept.setdefault(racer, [])
        while mine and (key(rows[mine[-1]])[1] > step or (same_step and key(rows[mine[-1]])[1] == step)):
            gone.add(mine.pop())
        mine.append(i)
    return [row for i, row in enumerate(rows) if i not in gone]


def _drop_abandoned(probes: list, resumed: list[int], last: int | None, margin: int) -> list:
    """probes without those of a stretch the run did not go on from. resumed: the steps its training states were resumed
    at (from train.log), last: the newest logged step. A resume that has not come back to a probed step yet, or that
    probes at other steps, leaves the abandoned ones in after _drop_replaced."""
    if not resumed:
        return probes
    kept: list = []
    for p in probes:
        previous = next((q.step for q in reversed(kept) if not q.racer), None)
        if not p.racer and previous is not None and p.step <= previous:  # a new stretch starts here
            at = max((n for n in resumed if n < p.step), default=None)
            if at is not None:
                kept = [q for q in kept if q.racer or q.step <= at]
        kept.append(p)
    newest = max(resumed[-1], last or 0) + margin
    return [p for p in kept if p.racer or p.step <= newest]


def _saved_step(path: Path) -> int | None:
    """The step a best LoRA is from: its name does not say, the trainer writes it into the file (ss_steps). None when
    the file cannot be read or does not say."""
    try:
        with path.open('rb') as file:
            size = int.from_bytes(file.read(8), 'little')  # safetensors: the header's length, then the header as JSON
            if not 0 < size <= 32 * 1024 * 1024:
                return None
            step = _number(json.loads(file.read(size))['__metadata__']['ss_steps'])
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    return None if step is None else int(step)


def _checkpoint(path: Path, job: str, racers: list[str]) -> Checkpoint | None:
    """What a .safetensors file of a run is, by the trainer's names (rulztrainer/ckptnames.py), or None."""
    if path.stem != job and not path.stem.startswith(job + '_'):
        return None
    rest, expert = path.stem[len(job):], None
    match = re.search(r'_(high|low)_noise$', rest)
    if match:
        rest, expert = rest[:match.start()], match.group(1)
    def made(step, kind, racer=''):
        return Checkpoint(path, step, kind, racer, expert)
    if not rest:
        return made(None, 'final')
    match = re.fullmatch(r'_(\d+)(?:_r\d+)?', rest)
    if match:
        return made(int(match.group(1)), 'periodic')
    if rest in ('_best', '_best_face', '_best_body', '_holdout_best', '_soup'):
        return made(None if rest == '_soup' else _saved_step(path), rest[1:])
    for name in racers:
        match = re.fullmatch('_' + re.escape(name) + r'_(\d{6})', rest)
        if match:
            return made(int(match.group(1)), 'racer', name)
    if rest.endswith(('_best', '_final', '_dropped')):
        return made(_saved_step(path) if rest.endswith('_best') else None, 'racer', rest[1:].rsplit('_', 1)[0])
    if re.fullmatch(r'_best_(?:(?:face|body)_)?[A-Za-z0-9]+', rest):  # one person of a run with several
        return made(None, rest[1:])
    return None


def run_error(run) -> str:
    """Why the run stopped when it crashed: the trainer then writes done: true too, with stage "error" and the text."""
    status = run.status if isinstance(run.status, dict) else {}
    if not status.get('error') and status.get('stage') != 'error':
        return ''
    return str(status.get('error') or 'no reason was recorded')


def stopped_early(run) -> bool:
    """The user stopped the run before its last step. The trainer then writes done: true and stage "finished", as for a
    finished run, and only train.log says so (rulztrainer/jobs_train.stop_seen). Its own early stops do not count."""
    if not run.finished or run.stopped_at is None:
        return False
    status = run.status if isinstance(run.status, dict) else {}
    step, total = _number(status.get('step')), _number(status.get('total'))
    return step is None or not total or step < total


def _name_order(path: Path) -> str:
    """Sorts the files of one folder as sorting the paths does (letter case folded on Windows), without comparing whole
    paths."""
    return os.path.normcase(path.name)


def _likeness_points(path: Path) -> list[ProbePoint] | None:
    """The points of a likeness.jsonl, read row by row (a row holds several times what is kept of it); None when it has
    no usable row or cannot be read."""
    points, any_row = [], False
    try:
        with path.open(encoding='utf-8', errors='replace') as rows:
            for chunk in rows:
                for line in chunk.splitlines():  # it also breaks at a few characters that reading by line does not
                    try:
                        row = json.loads(line)
                    except (ValueError, RecursionError):
                        continue
                    if isinstance(row, dict):
                        any_row = True
                        if (point := _point(row)) is not None:
                            points.append(point)
    except OSError:
        return None
    return points if any_row else None


def _starts_over(log: Path) -> bool:
    """Whether a log begins with a run of its own: it trains without a word of a resume or of the trainer's retry."""
    try:
        with log.open(encoding='utf-8', errors='replace') as lines:
            for line in lines:
                if 'Resumed training state from ' in line or line.startswith('[oom recovery] try '):
                    return False
                if ' loss ' in line and re.search(r'\bstep \d+/\d+ loss ', line):
                    return True
    except OSError:
        pass
    return False


def _log_parts(path: Path) -> list[Path]:
    """The run's logs, oldest first: the parts the trainer moved aside, then train.log. By the time each was last
    written; the two kinds of names are counted apart, so their numbers only decide between equal times. Parts left by
    an earlier run (its LoRAs were deleted and the name was used again) are left out."""
    parts = []
    try:
        for part in path.glob('train_*.log'):
            if match := LOG_PART.fullmatch(part.name):
                try:
                    parts.append((part.stat().st_mtime, int(match.group(1)), part))
                except OSError:
                    continue
    except OSError:
        pass
    parts = [part for _, _, part in sorted(parts)] + [path / 'train.log']
    first = next((i for i in range(len(parts) - 1, 0, -1) if _starts_over(parts[i])), 0)
    return parts[first:]


def load_run(path: Path) -> Run:
    path = Path(path)
    cfg = _read(path / 'config.yaml', load_yaml, {})
    if not isinstance(cfg.get('model_arch', ''), str):  # a damaged or hand-edited file: no known model
        cfg = {k: v for k, v in cfg.items() if k != 'model_arch'}
    status = _read(path / 'status.json', json.loads, {})
    probes = _likeness_points(path / 'likeness.jsonl')
    if probes is None:
        rows = status['probes'] if isinstance(status.get('probes'), list) else []
        probes = [p for r in rows if isinstance(r, dict) and (p := _point(r)) is not None]
    race = status.get('race') if isinstance(status.get('race'), dict) else _read(path / 'race.json', json.loads, {})
    race = {k: v for k, v in race.items() if k not in ('winner', 'last') or v is None or isinstance(v, str)}
    names = race.get('names') if isinstance(race.get('names'), list) else []
    racers = sorted({str(n) for n in names if n} | {p.racer for p in probes if p.racer})
    job = str(cfg.get('job_name') or path.name)
    checkpoints, samples, logged, errors = [], [], [], []
    images_by_racer: dict[tuple[str, int], list[Path]] = {}
    try:
        checkpoints = [c for p in sorted(path.glob('*.safetensors'), key=_name_order) if (c := _checkpoint(p, job, racers)) is not None]
        # <racer>_step<N>_<person>_<face, body or check-name>_<K>: racer and person only where the run has them
        pattern = re.compile(r'^(?:(.+)_)?step(\d{6})_(?:[A-Za-z0-9]+_)?(?:face|body|check-.+)_\d+\.(?:png|jpg|jpeg|webp)$', re.I)
        # the page shows the first few: faces and bodies before the prompt checks
        for p in sorted((path / 'probes').glob('*'), key=lambda p: ('_check-' in p.name, p.name)):
            match = pattern.match(p.name)
            if match:
                images_by_racer.setdefault((match.group(1) or '', int(match.group(2))), []).append(p)
        samples = sorted((p for p in (path / 'samples').glob('*')
                          if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp', '.bmp')), key=_name_order)
    except OSError:
        pass
    pattern = re.compile(r'(?:\[([^\]]+)\] )?step (\d+)/\d+ loss (\S+) avg \S+ lr (\S+)')
    seen_errors = set()
    resumed: list[int] = []
    swept: set[int] = set()  # the steps of the region sweeps the log names
    thrown: set[int] = set()  # those of them a later resume went back over, not swept again since
    stopped_at = None
    def back_to(step: int) -> None:
        """The run goes on from here: what it warned about in the steps after it is not part of it any more."""
        for line in [e for e in errors if (m := re.search(r'\bStep (\d+)\b', e)) and int(m.group(1)) > step]:
            errors.remove(line)
            seen_errors.discard(line)
    def read_log(part: Path) -> None:
        nonlocal logged, stopped_at
        stopped_at = None  # a new part: the run was started again after what the one before ends on
        with part.open(encoding='utf-8', errors='replace') as log:
            for line in log:  # a long run has 100,000 lines and more: a plain text test comes before each pattern
                line = line.rstrip('\r\n')
                match = pattern.search(line) if ' loss ' in line else None
                again = (re.search(r'Resumed training state from .* at step (\d+)', line)
                         if match is None and 'Resumed training state from ' in line else None)
                if again:
                    stopped_at = None
                    resumed.append(int(again.group(1)))
                    thrown.update(s for s in swept if s > resumed[-1])
                    if not racers:
                        logged = [row for row in logged if row[1] <= resumed[-1]]
                        back_to(resumed[-1])
                elif match is None and 'Region sweep at step ' in line:
                    if sweep := re.search(r'Region sweep at step (\d+)', line):
                        swept.add(int(sweep.group(1)))
                        thrown.discard(int(sweep.group(1)))
                if match is None and 'Stop requested at step ' in line:
                    if asked := re.search(r'Stop requested at step (\d+)', line):
                        stopped_at = int(asked.group(1))
                if match:
                    if stopped_at is not None and int(match.group(2)) > stopped_at:
                        stopped_at = None
                    if not racers and logged and int(match.group(2)) < logged[-1][1]:
                        back_to(int(match.group(2)))
                    try:
                        loss_value = float(match.group(3))  # nan and inf are kept: they are a finding
                    except ValueError:
                        loss_value = None
                    logged.append((sys.intern(match.group(1) or ''), int(match.group(2)), loss_value, _number(match.group(4))))
                elif ((('WARNING' in line or 'ERROR' in line) and re.search(r'\b(?:WARNING|ERROR)\b', line))
                      or ('memory' in line.lower() and OOM_LINE.search(line))) and line not in seen_errors:
                    errors.append(line)
                    seen_errors.add(line)
    for part in _log_parts(path):
        try:
            read_log(part)
        except OSError:
            pass
    logged = _drop_replaced(logged, lambda row: row[:2], False)
    margin = cfg.get('log_every')
    margin = margin if isinstance(margin, int) and margin > 0 else 10
    probes = _drop_abandoned(probes, resumed, logged[-1][1] if logged else None, margin)
    probes = _drop_replaced(probes, lambda p: (p.racer, p.step), True)
    sweeps = {}
    for name, rows in heldout.read(path, cfg, bool(race or racers)).items():
        rows = _drop_abandoned(rows, resumed, logged[-1][1] if logged else None, margin)
        # a resumed sweep goes on after the last step swept before, so the thrown away rows are only known from the log
        rows = [row for row in rows if row.racer or row.step not in thrown]
        sweeps[name] = _drop_replaced(rows, lambda r: (r.racer, r.step), True)
    loss, lr = [], []
    loss_by_racer: dict[str, list] = {}
    lr_by_racer: dict[str, list] = {}
    for i, (racer, step, loss_value, lr_value) in enumerate(logged):
        logged[i] = None  # the row is not needed any more: the lists below take its place
        # one tuple for both lists: a run of 100,000 logged steps would hold 11 MB of equal ones
        if loss_value is not None:
            loss.append(point := (step, loss_value))
            loss_by_racer.setdefault(racer, []).append(point)
        if lr_value is not None:
            lr.append(point := (step, lr_value))
            lr_by_racer.setdefault(racer, []).append(point)
    return Run(path, job, cfg.get('model_arch'), cfg, status, probes, checkpoints, samples, lr, loss,
               errors, bool(status.get('done')), race or None, images_by_racer, loss_by_racer, lr_by_racer, sweeps,
               stopped_at)


# The files a running trainer keeps writing.
LIVE_FILES = ('status.json', 'likeness.jsonl', 'train.log')


def data_time(run: Run) -> float | None:
    """The newest modification time (epoch seconds) of the run's live files, None when there is none. Never raises."""
    newest = None
    for name in LIVE_FILES:
        try:
            mtime = (Path(run.path) / name).stat().st_mtime
        except (OSError, ValueError, TypeError):
            continue
        if newest is None or mtime > newest:
            newest = mtime
    return newest


def data_age_text(seconds: float) -> str:
    """How old data is in plain words: just now, 3 min ago, 2 h 5 min ago, 3 days ago."""
    seconds = max(0, seconds)
    if seconds < 60:
        return 'just now'
    minutes = int(seconds // 60)
    if minutes < 60:
        return f'{minutes} min ago'
    hours = minutes // 60
    if hours < 24:
        return f'{hours} h {minutes % 60} min ago'
    days = hours // 24
    return f'{days} day{"s" if days != 1 else ""} ago'


def _owner_probes(run: Run) -> tuple[str | None, list[ProbePoint]]:
    """(the racer that owns the run's result, its probes). Outside a race: (None, all probes). In a race the winner
    the trainer recorded, else the last one racing, else the racer of the last probe; that racer's probes after the race (the one that trained
    on, racer '') count too when it is the race's 'last'."""
    race = run.race or {}
    winner = race.get('winner')
    if not winner and any(p.racer for p in run.probes):
        winner = race.get('last') or run.probes[-1].racer
    if not any(p.racer for p in run.probes):
        winner = None
    owners = {winner, ''} if winner and race.get('last') == winner else {winner} if winner else {''}
    return winner, [p for p in run.probes if p.racer in owners]


def main_probes(run: Run) -> list[ProbePoint]:
    """The probes of the racer(s) that own the run's result, in file order. Racers of a race share step numbers and
    one likeness.jsonl, so a best over run.probes could name another racer's step. When any of them carry normalised
    scores only those are returned (raw and normalised scores are not comparable)."""
    candidates = _owner_probes(run)[1]
    norm = [p for p in candidates if p.scale == 'norm']
    return norm or candidates


def sweep_rows(run: Run) -> list:
    """The held-out results of whoever owns the run's result (in a race the winner, as main_probes)."""
    race = run.race or {}
    owner = _owner_probes(run)[0] or race.get('winner') or race.get('last')
    return run.sweeps.get(owner if isinstance(owner, str) else '', [])


def probe_images_of(run: Run, racer: str = '') -> dict[int, list[Path]]:
    """The probe images of one racer grouped by step (racer '': names without a prefix, as in a run with no race).
    Use it with ProbePoint.racer: probe_images_of(run, point.racer)."""
    return {step: images for (name, step), images in sorted(run.probe_images_by_racer.items()) if name == racer}


def best_points(run: Run) -> dict[str, ProbePoint | None]:
    probes = main_probes(run)
    return {key: max((p for p in probes if getattr(p, key) is not None),
                     key=lambda p: getattr(p, key), default=None) for key in ('face', 'body', 'combined')}


def recorded_best_point(run: Run) -> ProbePoint | None:
    """Resolve the trainer's recorded best checkpoint, falling back to observed scores."""
    race = run.race or {}
    winner, candidates = _owner_probes(run)
    race_steps = race.get('best_step') if isinstance(race.get('best_step'), dict) else {}
    likeness = run.status.get('likeness') if isinstance(run.status.get('likeness'), dict) else {}
    step = race_steps.get(winner) if winner else None
    if step is None and candidates:
        step = candidates[-1].best_step
    if step is None:
        step = likeness.get('best_step')
    if step is not None:
        for point in reversed(candidates):
            if point.step == step:
                return point
    norm = [p for p in candidates if p.scale == 'norm' and p.combined is not None]
    return max(norm, key=lambda p: p.combined, default=None)
