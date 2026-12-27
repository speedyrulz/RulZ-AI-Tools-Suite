"""Time and cost estimate before queueing: how long a run will train, from the user's own earlier runs of the same model.

Nothing here is ever made up: with no earlier run of the model there is no estimate. The speed of a run is read from the
training clock in its status.json (RulZ AI Trainer 4.10.0+, see rulztrainer/trainclock.py).
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field, replace
from pathlib import Path
import json

from . import marks, runs
from .export import load_trainer_config
from .trainer_keys import DEFAULTS

# str(status.json path) -> ((status mtime_ns, size, config mtime_ns and size), per-run speed or None): one entry per run,
# so an unchanged run is not read again and a changed one replaces its old entry
SPEED_CACHE: dict = {}
# The only clock layout read (trainclock.VERSION)
CLOCK_VERSION = 1
NOTE_NOT_COUNTED = 'Model download and loading are not counted.'
NOTE_ON_RENTED = 'Measured on rented GPUs; your own GPU may be slower or faster.'
NOTE_ON_OWN = 'Measured on your own GPU; a rented GPU may be slower or faster.'
NOTE_ROUGH = 'Earlier runs used a different resolution or batch size, so this is rough.'
NOTE_NO_PRICE = 'No vast.ai instance with a known price; add one to the fleet to see a cost.'
AUTO_ARCH = 'auto'  # model_arch auto: the trainer picks the family from the model, so the config does not say it
SPEED_KEYS = ('race', 'model_arch', 'resolution', 'resolutions', 'datasets', 'batch_size')  # what _read_speed uses


@dataclass
class RunSpeed:
    path: Path
    arch: str
    seconds_per_step: float
    resolution: int | None
    batch_size: int | None
    vast: bool
    run_id: str | None = None  # status.json run_id (the history record id), used to resolve an auto arch


@dataclass
class Estimate:
    seconds: float | None  # None: no estimate
    runs_used: int
    matched: bool  # True when the runs used share resolution and batch size with the new config
    cost_low: float | None  # dollars, cheapest usable instance; None for local or no prices
    cost_high: float | None  # dollars, dearest usable instance
    text: str  # the one line for the UI
    notes: list[str] = field(default_factory=list)


def _num(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _int_or_default(config: dict, key: str):
    value = config.get(key)
    if value is None or value == '':
        value = DEFAULTS.get(key)
    number = _num(value)
    return int(number) if number is not None else None


def _clock_speed(status: dict) -> float | None:
    """Seconds per step from a usable clock, else None (partial, shared, other version, too few or bad rows)."""
    clock = status.get('clock')
    if not isinstance(clock, dict) or clock.get('v') != CLOCK_VERSION or clock.get('partial') or clock.get('shared'):
        return None
    rows = clock.get('rows')
    if not isinstance(rows, list) or len(rows) < 2:
        return None
    steps, walls = [], []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            return None
        step, wall = _num(row[0]), _num(row[2])
        if step is None or wall is None:
            return None
        if steps and (step <= steps[-1] or wall < walls[-1]):
            return None
        steps.append(step)
        walls.append(wall)
    speed = (walls[-1] - walls[0]) / (steps[-1] - steps[0])
    return speed if speed > 0 and math.isfinite(speed) else None


def _vast_roots() -> list[Path]:
    """The folders whose runs came from vast.ai: ~/.rulz_vast and the download folders chosen on the Fleet page."""
    found = []
    for root in [runs.vast_home(), *runs.pull_folders()]:
        try:
            found.append(Path(root).resolve())
        except (ValueError, OSError, RuntimeError):
            continue
    return found


def _is_vast(path: Path, roots: list[Path] | None = None) -> bool:
    """A run downloaded from vast.ai: under one of the vast roots (looked up here when `roots` is not given)."""
    if roots is None:
        roots = _vast_roots()
    try:
        target = Path(path).resolve()
    except (ValueError, OSError):
        return False
    for root in roots:
        try:
            target.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def training_sizes(config: dict) -> int | tuple[int, ...] | None:
    """The sizes a run trains at, as square side lengths: `resolutions` (megapixels) when it lists any, else
    `resolution`; a dataset with resolutions of its own trains at those (the trainer's training_sides). One size is a
    plain int."""
    def sides_of(values) -> set[int]:
        numbers = [_num(v) for v in values if not isinstance(v, bool)] if isinstance(values, (list, tuple)) else []
        return {int(round(math.sqrt(v * 1024 * 1024))) for v in numbers if v is not None and math.isfinite(v) and v > 0}
    own = sides_of(config.get('resolutions'))
    datasets = config.get('datasets')
    datasets = datasets if isinstance(datasets, list) and datasets else [{}]
    sides: set = set()
    for dataset in datasets:
        its = sides_of(dataset.get('resolutions')) if isinstance(dataset, dict) else set()
        sides |= its or own or {_int_or_default(config, 'resolution')}
    found = tuple(sorted(s for s in sides if s is not None))
    return found[0] if len(found) == 1 else found or None


def _read_speed(folder: Path, status_path: Path) -> RunSpeed | None:
    status = runs._read(status_path, json.loads, {})
    if status.get('clock_racers'):
        return None
    speed = _clock_speed(status)
    if speed is None:
        return None
    config = load_trainer_config(folder / 'config.yaml', SPEED_KEYS)
    if not config or config.get('race'):
        return None
    arch = str(config.get('model_arch') or '').strip()
    if arch.lower() == AUTO_ARCH:
        arch = ''
    # arch '' = the trainer picked the family itself (model_arch auto or none): resolved per call from arch_of, by the
    # run_id kept here (the cached part does not depend on the mapping)
    return RunSpeed(folder, arch, speed, training_sizes(config), _int_or_default(config, 'batch_size'),
                    False, marks.status_run_id(status))


def run_speeds(roots: list[Path], arch_of: dict | None = None) -> list[RunSpeed]:
    """The measured speed of every usable earlier run under the roots; never raises on bad data. A run whose config
    says model_arch auto (or none) counts as arch_of[its status.json run_id] (the trainer's history knows the family
    it resolved, see yourruns.arch_map) and is left out without one."""
    result: list[RunSpeed] = []
    try:
        folders = runs.find_runs([Path(r) for r in roots])
        vast_roots = _vast_roots()
    except Exception:  # noqa: BLE001
        return result
    for folder in folders:
        try:
            status_path = Path(folder) / 'status.json'
            try:
                info = status_path.stat()
            except OSError:
                continue
            try:  # the speed also depends on config.yaml (arch, resolution, batch), so its change re-reads too
                cfg_info = (Path(folder) / 'config.yaml').stat()
                cfg_key = (cfg_info.st_mtime_ns, cfg_info.st_size)
            except OSError:
                cfg_key = None
            signature = (info.st_mtime_ns, info.st_size, cfg_key)
            entry = SPEED_CACHE.get(str(status_path))
            if entry is not None and entry[0] == signature:
                cached = entry[1]
            else:
                cached = _read_speed(Path(folder), status_path)
                SPEED_CACHE[str(status_path)] = (signature, cached)
            if cached is None:
                continue
            arch = cached.arch
            if not arch:
                arch = str((arch_of or {}).get(cached.run_id) or '') if cached.run_id else ''
                if not arch or arch.lower() == AUTO_ARCH:
                    continue
            result.append(replace(cached, arch=arch, vast=_is_vast(Path(folder), vast_roots)))
        except Exception:  # noqa: BLE001
            continue
    return result


def format_duration(seconds: float) -> str:
    """'about 45 min', 'about 2 h 10 min', 'about 1 min' (never 0 min)."""
    minutes = max(1, int(round(max(0.0, _num(seconds) or 0.0) / 60)))
    hours, rest = divmod(minutes, 60)
    if not hours:
        return f'about {minutes} min'
    return f'about {hours} h' + (f' {rest} min' if rest else '')


def _prices(instances: list[dict] | None) -> list[float]:
    prices = []
    for inst in instances or []:
        if not isinstance(inst, dict) or not inst.get('enabled', True) or inst.get('gone'):
            continue
        dph = inst.get('dph')
        number = None if isinstance(dph, bool) else _num(dph)
        if number is not None and number > 0:
            prices.append(number)
    return prices


def _dollars(value: float) -> str:
    return f'${value:.2f}'


def estimate(arch: str, steps: int, resolution: int | tuple[int, ...] | None, batch_size: int | None, target: str,
             speeds: list[RunSpeed], instances: list[dict] | None = None, model_name: str | None = None) -> Estimate:
    """The training time (and, on vast.ai, the cost range) of a run from the earlier runs of the same model."""
    vast_target = target == 'vast'
    same = [s for s in speeds if s.arch == arch]
    local = [s for s in same if not s.vast]
    rented = [s for s in same if s.vast]
    first, second = (rented, local) if vast_target else (local, rented)
    notes: list[str] = []
    chosen = first
    if not chosen:
        chosen = second
        if chosen:
            notes.append(NOTE_ON_OWN if vast_target else NOTE_ON_RENTED)
    if not chosen:
        return Estimate(None, 0, False, None, None,
                        f'No estimate yet: no earlier run of {model_name or arch} found.', [])
    wanted_resolution = resolution if resolution is not None else _int_or_default({}, 'resolution')
    wanted_batch = batch_size if batch_size is not None else _int_or_default({}, 'batch_size')
    same_setup = [s for s in chosen if s.resolution == wanted_resolution and s.batch_size == wanted_batch]
    matched = bool(same_setup)
    if matched:
        chosen = same_setup
    else:
        notes.append(NOTE_ROUGH)
    seconds = statistics.median(s.seconds_per_step for s in chosen) * max(0, int(steps))
    notes.append(NOTE_NOT_COUNTED)
    count = len(chosen)
    text = f'{format_duration(seconds)} of training'
    low = high = None
    if vast_target:
        prices = _prices(instances)
        if prices:
            low, high = seconds / 3600 * min(prices), seconds / 3600 * max(prices)
            text += ', about ' + (_dollars(low) if _dollars(low) == _dollars(high) else f'{_dollars(low)}-{_dollars(high)}')
        else:
            notes.append(NOTE_NO_PRICE)
    text += f' (from {count} earlier run{"s" if count != 1 else ""})'
    return Estimate(seconds, count, matched, low, high, text, notes)
