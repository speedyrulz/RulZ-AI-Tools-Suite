"""Held-out photo results: RulZ AI Trainer's region sweeps (region_sweep.jsonl, or in a race each configuration's
region_sweep.race<i>.jsonl). A value is the share of a region's first-sweep loss that training has removed."""
from dataclasses import dataclass
from pathlib import Path
import json
import math

REGIONS = ('face', 'hair', 'skin', 'clothes', 'background', 'subject')
# The trainer's rule (runreport.growing_gap): the training / held-out gap grew by this many points and ends at this many.
GAP_RISE = 15.0
GAP_END = 15.0


@dataclass
class SweepRow:
    step: int
    train: dict[str, float]
    held: dict[str, float]
    first: bool = False  # the start every later row is measured from
    late: bool = False  # measured from an already trained model (a resume without the saved state)
    racer: str = ''  # the race configuration it belongs to


def _shares(value) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    return {k: float(v) for k, v in value.items() if k in REGIONS and isinstance(v, (int, float))
            and not isinstance(v, bool) and math.isfinite(v) and v <= 1}


def _row(line: str) -> tuple[SweepRow, str] | None:
    """(the row, its race configuration's name) of one line, or None for a damaged one."""
    try:
        data = json.loads(line)
        step = data['step']
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            return None
        if not isinstance(data.get('train'), dict) and not isinstance(data.get('held'), dict):
            return None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return (SweepRow(step, _shares(data.get('train')), _shares(data.get('held')), data.get('first') is True,
                     data.get('late') is True), str(data.get('config') or ''))


def _rows(path: Path) -> list[tuple[SweepRow, str]]:
    try:
        with path.open(encoding='utf-8', errors='replace') as lines:
            return [row for line in lines if (row := _row(line)) is not None]
    except OSError:
        return []


def holds_out(config: dict) -> bool:
    for key in ('holdout_images', 'holdout_percent'):
        value = config.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return True
    return False


def read(folder: Path, config: dict, race: bool) -> dict[str, list[SweepRow]]:
    """The sweep rows in file order, by race configuration ('' for a plain run). {} without the files. A race writes no
    plain file. A plain run whose config has sweeps off leaves an earlier run's file in the folder: it is not read."""
    folder = Path(folder)
    out: dict[str, list[SweepRow]] = {}
    if race:
        for path in sorted(folder.glob('region_sweep.race*.jsonl')):
            for row, name in _rows(path):
                if name:
                    row.racer = name
                    out.setdefault(name, []).append(row)
        return out
    every = config.get('region_sweep_every')
    if every == 0 and not holds_out(config):
        return out
    if rows := [row for row, _ in _rows(folder / 'region_sweep.jsonl')]:
        out[''] = rows
    return out


def measured(rows: list[SweepRow]) -> list[SweepRow]:
    """The rows that can be judged: neither the start itself nor measured from an already trained start."""
    return [r for r in rows if not r.first and not r.late]


def _gaps(rows: list[SweepRow], region: str) -> list[tuple[int, float]]:
    """(step, training minus held-out in points) of the rows that can be judged."""
    return [(r.step, 100 * (r.train[region] - r.held[region])) for r in measured(rows)
            if region in r.train and region in r.held]


def has_gap(rows: list[SweepRow]) -> bool:
    """Whether the rows can show how a gap grew: two that hold the same region of both photo groups."""
    return any(len(_gaps(rows, region)) >= 2 for region in REGIONS)


def growing_gap(rows: list[SweepRow]) -> dict | None:
    """The region whose training / held-out gap grew most, when it grew by GAP_RISE points or more and ends at GAP_END
    or more: {region, rise, gap, step}, in points. As the trainer's report, only the region that grew most is looked
    at: None when that one ends below GAP_END, whatever the others do."""
    found = []
    for region in REGIONS:
        points = _gaps(rows, region)
        if len(points) >= 2:
            found.append((points[-1][1] - points[0][1], region, points[-1]))
    if not found:
        return None
    rise, region, (step, gap) = max(found)
    if rise < GAP_RISE - 1e-9 or gap < GAP_END - 1e-9:
        return None
    return {'region': region, 'rise': rise, 'gap': gap, 'step': step}


def grew_after(rows: list[SweepRow], region: str, step: int) -> bool:
    """Whether the region's gap grew by GAP_RISE points or more from the first sweep at or after `step` to the last:
    growth that certainly came later than that step."""
    later = [gap for at, gap in _gaps(rows, region) if at >= step]
    return len(later) >= 2 and later[-1] - later[0] >= GAP_RISE - 1e-9


def peak(rows: list[SweepRow]) -> tuple[int, float] | None:
    """(step, share) where the held-out photos' subject (face, hair and skin) was learned best."""
    points = [(r.step, r.held['subject']) for r in measured(rows) if 'subject' in r.held]
    return max(points, key=lambda p: p[1], default=None)
