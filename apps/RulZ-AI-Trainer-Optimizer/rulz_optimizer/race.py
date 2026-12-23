"""Race a disputed setting: the recommendation against the alternatives its knowledge entry lists (race_sides).

A RulZ AI Trainer race (rulztrainer/race.py) trains several rows of one run in turn on the same images, noise and
probe seeds. The Optimizer builds the rows, the race config and the cost, and reads a finished (or running) race
back as a verdict. It follows the owner's measured race practice rather than the trainer's defaults: every row trains
all the steps (race_drop_lowest false, no drop confidence, no patience drops), because identical "twin" rows split by
up to 7 smoothed points mid-run and ended 1.3-2.1 points apart, and the trainer's drop rules dropped an identical row.
A row counts only when it is at least about 4 points from the current row on mean combined score over the second half
of the run, in the same direction on two seeds (42 and 1234); a twin row (identical to current) is the noise ruler.

Nothing here writes a file; race_config returns the config for the caller to save or queue.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field, replace

from .knowledge import RACE_REFUSED, Knowledge, RaceSide
from .diagnose import REMOVED_OPTIMIZERS
from .race_keys import ALLOWED, NAME_PATTERN
from .recommend import Recommendation, recommend
from .trainer_keys import DEFAULTS

CURRENT = 'current'  # the row with the page's own settings (the recommendation)
TWIN = 'twin'  # a second row identical to current: the noise ruler
SEEDS = (42, 1234)  # the owner's two race seeds
RULER = 4.0  # points of mean combined score a row must be from current to count (at least)
# What race_config sets: every row trains all the steps, nobody is dropped
RACE_SETTINGS = {'race': True, 'race_drop_lowest': False, 'race_warmup_probes': 0, 'race_patience_drop': False,
                 'race_drop_drift': 0.0}  # no row leaves early: every row trains all the steps (the cost said)

# The trainer's self-tuning optimizers (rulztrainer/config.py AUTOMAGIC): with isolation on (and dop_weight > 0) it
# trains them as AdamW (config.effective_optimizer), unless isolation_keep_optimizer is on
SELF_TUNING = ('automagic3', 'automagic5', 'keel5', 'keel5_fb', 'keel3', 'keel3_fb')

AHEAD, BEHIND, CLOSE = 'ahead', 'behind', 'too close to call'
NOT_ENOUGH = 'not enough probes yet'
LEFT = 'left the race'
NO_VERDICT = 'no verdict'  # the reference left the race: nothing trained over the same steps to compare with
REFERENCE, NOISE_RULER = 'reference', 'noise ruler'


def sides_of(k: Knowledge, model_id: str, setting_key: str) -> list[RaceSide]:
    """The race sides of a model's base setting ([] when it has none)."""
    model = k.models.get(model_id)
    setting = model.base.get(setting_key) if model else None
    return list(setting.race_sides) if setting else []


def raceable(k: Knowledge, model_id: str) -> dict[str, list[RaceSide]]:
    """Every base setting of the model that lists race sides: {setting key: its sides}."""
    model = k.models.get(model_id)
    return {key: list(s.race_sides) for key, s in (model.base.items() if model else []) if s.race_sides}


def _effective(cfg: dict, key: str):
    """A setting as the trainer would use it: the config's value, else the trainer's default (a row cannot remove a
    key, so a setting the recommender leaves out runs at the default)."""
    return cfg[key] if key in cfg else DEFAULTS.get(key)


def _swapped_optimizer(cfg: dict, row: dict) -> str | None:
    """Why the trainer would not train this row with its own optimizer, else None: isolation (shared by the race) with
    a self-tuning optimizer trains it as AdamW, so the row would not test what it names."""
    optimizer = str(row.get('optimizer', _effective(cfg, 'optimizer'))).lower()
    dop = row.get('dop_weight', _effective(cfg, 'dop_weight'))
    if REMOVED_OPTIMIZERS.get(optimizer, optimizer) in SELF_TUNING and _effective(cfg, 'isolation') and float(dop or 0) > 0 \
            and not _effective(cfg, 'isolation_keep_optimizer'):
        return (f"With LoRA Isolation on, the trainer trains {optimizer} as AdamW, so row {row.get('name')} would "
                f"not test {optimizer}: turn isolation off for the race (every row shares it), or race it as a "
                f"separate run.")
    return None


def _side_row(k: Knowledge, rec: Recommendation, setting_key: str, side: RaceSide) -> dict:
    """The race row of one side: what the recommender gives with the side chosen, as the keys that differ from the
    current recommendation. Raises ValueError when choosing the side changes a setting a race shares."""
    plain = recommend(k, rec.model_id, rec.scan, rec.goals).config()
    chosen = recommend(k, rec.model_id, rec.scan, rec.goals, pins=side.set).config()
    # what choosing the side changes, by the recommender's own rules (compared with a fresh recommendation, so a
    # setting the user changed on the page is not mistaken for one the side changes)
    changed = {key for key in set(plain) | set(chosen) if _effective(plain, key) != _effective(chosen, key)}
    shared = sorted(key for key in changed if key not in ALLOWED)
    if shared:
        raise ValueError(f"Choosing {side.name} for {setting_key} also changes {', '.join(shared)}, which every row "
                         f"of a race shares: race these as two separate runs instead.")
    current = rec.config()
    row = {'name': side.name}
    for key in sorted(changed | set(side.set)):
        value = _effective(chosen, key)
        if value != _effective(current, key):
            row[key] = value
    reason = _swapped_optimizer(current, row)
    if reason:
        raise ValueError(reason)
    return row


def race_rows(k: Knowledge, rec: Recommendation, setting_key: str, side_names: list[str] | None = None,
              twin: bool = True) -> list[dict]:
    """The race_configs rows for racing a disputed setting: {'name': 'current'} (the page's own settings), one row
    per side (only the keys that differ from the current recommendation), then {'name': 'twin'} when twin is true.

    side_names: the sides to race (default: all of them; a side that gives the current settings anyway, for example
    because an adjust rule already chose it, is then left out). Raises ValueError when the setting has no race sides,
    a named side does not exist or gives the current settings, choosing a side changes a setting a race shares (race
    those as two separate runs), or fewer than two rows are left."""
    sides = sides_of(k, rec.model_id, setting_key)
    if not sides:
        raise ValueError(f'{setting_key} has no race sides for this model.')
    if side_names is None:
        picked, explicit = sides, False
    else:
        by_name = {s.name: s for s in sides}
        unknown = [n for n in side_names if n not in by_name]
        if unknown:
            raise ValueError(f"No race side named {', '.join(unknown)} for {setting_key} "
                             f"(the sides: {', '.join(by_name)}).")
        picked, explicit = [by_name[n] for n in side_names], True
    rows = [{'name': CURRENT}]
    for side in picked:
        row = _side_row(k, rec, setting_key, side)
        if len(row) == 1:
            if explicit:
                raise ValueError(f'The {side.name} side gives the current settings already: nothing to race.')
            continue
        rows.append(row)
    if twin:
        rows.append({'name': TWIN})
    if len(rows) < 2 or (len(rows) == 2 and twin):
        raise ValueError(f'Every side of {setting_key} gives the current settings already: nothing to race.')
    return rows


def _refused(where: str, cfg: dict) -> str | None:
    for key, values in RACE_REFUSED.items():
        if str(cfg.get(key, '')).lower() in values:
            return f'{where} uses {key} {cfg[key]}, which cannot be raced: train it as a run of its own.'
    return None


def _has_refs(value) -> bool:
    return bool(value) and (not isinstance(value, list) or any(str(v).strip() for v in value))


def race_config(cfg: dict, rows: list[dict], seed: int | None = None) -> tuple[dict, list[str]]:
    """A copy of the exported config (what Save writes) set up as a race of rows: race on, race_configs = rows, no
    dropping (race_drop_lowest false, race_warmup_probes 0, race_patience_drop false), steps raised to a multiple of
    probe_every (said in a note), and seed when given. Returns (config, notes). Raises ValueError with a plain reason
    when the config cannot race: no probes (probe_every 0 or missing), no face_refs and no body_refs, resume_state or
    resume_from set, resolution_step_up on, prodigyplus / delora / psoft in the base or a row, a self-tuning optimizer
    (automagic, keel) in a row while isolation is on (the trainer would train it as AdamW), or bad rows (fewer than
    two, a bad or repeated name, a shared setting)."""
    probe_every = cfg.get('probe_every')
    if isinstance(probe_every, bool) or not isinstance(probe_every, (int, float)) or probe_every <= 0:
        raise ValueError('A race needs likeness probes: set probe_every above 0.')
    if not (_has_refs(cfg.get('face_refs')) or _has_refs(cfg.get('body_refs'))):
        raise ValueError('A race needs likeness probes: give face references and/or body references.')
    if cfg.get('resume_state') or cfg.get('resume_from'):
        raise ValueError('A race starts fresh: clear resume_state and resume_from.')
    if cfg.get('resolution_step_up'):
        raise ValueError('A race cannot step up the resolution: turn resolution_step_up off.')
    reason = _refused('The run', cfg)
    if reason:
        raise ValueError(reason)
    if len(rows) < 2:
        raise ValueError('A race needs at least two rows.')
    names = []
    for i, row in enumerate(rows):
        name = str(row.get('name') or f'c{i + 1}')
        if not re.fullmatch(NAME_PATTERN, name):
            raise ValueError(f'Race row name {name!r} must be 1-40 letters, digits or _ . + -.')
        if name in names:
            raise ValueError(f'Race row name {name} is used twice.')
        names.append(name)
        shared = sorted(key for key in row if key != 'name' and key not in ALLOWED)
        if shared:
            raise ValueError(f"Race row {name} changes {', '.join(shared)}, which every row of a race shares.")
        reason = _refused(f'Race row {name}', row) or _swapped_optimizer(cfg, {**row, 'name': name})
        if reason:
            raise ValueError(reason)
    out = copy.deepcopy(cfg)
    notes = []
    probe_every = int(probe_every)
    steps = out.get('steps', DEFAULTS.get('steps'))
    steps = int(steps) if isinstance(steps, (int, float)) and not isinstance(steps, bool) and steps > 0 else probe_every
    rounded = math.ceil(steps / probe_every) * probe_every
    if rounded != steps:
        notes.append(f'Steps raised from {steps} to {rounded}, a multiple of the probe interval ({probe_every}): '
                     f'every row trains all the steps and is probed at the last one.')
    out['steps'] = rounded
    out.update(RACE_SETTINGS)
    out['race_configs'] = copy.deepcopy(list(rows))
    for key in ('race_follow', 'race_pick'):
        if out.get(key):
            out[key] = False
            notes.append(f'{key} turned off: in this race every row trains on its own.')
    if seed is not None:
        out['seed'] = int(seed)
    used = out.get('seed', DEFAULTS.get('seed'))
    notes.append(f'{len(rows)} rows x {rounded} steps = {race_cost(rows, rounded)} training steps.')
    notes.append(f'One seed is not enough: race again on seed {second_seed(used)} before trusting the result.')
    return out, notes


def second_seed(seed) -> int:
    """The seed of the repeat race: 1234 after 42, else 42."""
    return SEEDS[1] if seed == SEEDS[0] else SEEDS[0]


def race_cost(rows: list[dict], steps: int) -> int:
    """Total training steps of a race in which every row trains all the steps (rows x steps)."""
    return len(rows) * max(0, int(steps))


@dataclass
class RacerResult:
    name: str
    mean: float | None  # mean combined score over its probes in the second half (None: none yet)
    probes: int  # how many probes that mean is over
    gap: float | None  # mean minus the reference row's mean
    verdict: str  # reference, noise ruler, ahead, behind, too close to call, not enough probes yet


@dataclass
class RaceVerdict:
    reference: str  # the row the others are compared with: current, else the first row
    ruler: float  # points a row must be from the reference to count
    ruler_from_twin: bool  # the twin row's gap set the ruler (it was above 4 points)
    from_step: float  # the second half starts here (half the run's steps)
    steps: int
    seed: int | None
    next_seed: int
    finished: bool
    racers: list[RacerResult] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return ' '.join(self.lines)


def _race_names(run) -> list[str]:
    rows = run.config.get('race_configs')
    if isinstance(rows, list) and rows:
        return [str((r.get('name') if isinstance(r, dict) else None) or f'c{i + 1}') for i, r in enumerate(rows)]
    names = (run.race or {}).get('names')
    if isinstance(names, list) and names:
        return [str(n) for n in names]
    seen = []
    for p in run.probes:
        if p.racer and p.racer not in seen:
            seen.append(p.racer)
    return seen


def _fmt(points: float) -> str:
    return f'{points:.1f}'


def race_verdict(run) -> RaceVerdict | None:
    """Read a race run (runs.load_run) as the owner reads races: per row, the mean combined probe score over the
    second half of the steps (each row's own steps); the reference is the current row (else the first); the ruler is
    the larger of 4 points and the twin row's gap from the reference; a row is ahead, behind or too close to call by
    that ruler. None when the run is not a race. One seed only, always said; a close race names no winner."""
    if not (run.config.get('race') or run.race or any(p.racer for p in run.probes)):
        return None
    names = _race_names(run)
    if len(names) < 2:  # no rows to compare (a race record without its configurations)
        return None
    race_state = run.race or {}
    # The trainer's `dropped` also holds every row that trained all its steps while others still raced (it lists them
    # in `finished` too, rulztrainer/race.py RaceSchedule): only the others left early.
    done_rows = race_state.get('finished') if isinstance(race_state.get('finished'), list) else []
    dropped = (set(race_state.get('dropped') or {}) - set(done_rows)) | set(race_state.get('drifted') or [])
    steps = run.config.get('steps')
    if isinstance(steps, bool) or not isinstance(steps, (int, float)) or steps <= 0:
        steps = max((p.step for p in run.probes), default=0)
    steps = int(steps)
    half = steps / 2
    probes = [p for p in run.probes if p.racer in names and p.combined is not None]
    # When one row is left, the trainer trains it on under the run's own file names (rulztrainer/race.py: "the last
    # one racing ... with the run's own file names"), so its later probes carry no racer: they are that row's.
    alive = [n for n in (race_state.get('alive') or []) if n in names] if isinstance(race_state.get('alive'), list) else []
    if len(alive) == 1:
        lone = alive[0]
        labelled = max((p.step for p in probes if p.racer == lone), default=None)
        if labelled is not None:
            probes += [replace(p, racer=lone) for p in run.probes
                       if not p.racer and p.combined is not None and p.step > labelled]
    if any(p.scale == 'norm' for p in probes):  # raw and normalised scores are not comparable
        probes = [p for p in probes if p.scale == 'norm']
    # Rows probe in turn: compare only the steps every row still racing has reached, so a row that just took its next
    # turn is not measured over a longer window than the others. Also for a finished race: the trainer marks a stopped
    # or crashed one done too, and in one that ran to the end every row reached the last step.
    last = {n: max((p.step for p in probes if p.racer == n), default=None) for n in names if n not in dropped}
    reached = [s for s in last.values() if s is not None and s >= half]  # (a row with none yet: not enough probes)
    upto = min(reached) if reached else None
    means = {}
    for name in names:
        values = [p.combined for p in probes if p.racer == name and p.step >= half
                  and (upto is None or p.step <= upto)]
        means[name] = (sum(values) / len(values), len(values)) if values else (None, 0)
    reference = CURRENT if CURRENT in names else (names[0] if names else CURRENT)
    # A row that left trained fewer steps: it is no baseline for the others, and a twin that left is no ruler.
    ref_mean = means.get(reference, (None, 0))[0] if reference not in dropped else None
    twin_mean = means.get(TWIN, (None, 0))[0] if TWIN in names and TWIN not in dropped else None
    ruler, from_twin = RULER, False
    if ref_mean is not None and twin_mean is not None and abs(twin_mean - ref_mean) > RULER:
        ruler, from_twin = abs(twin_mean - ref_mean), True
    seed = run.config.get('seed', DEFAULTS.get('seed'))
    seed = seed if isinstance(seed, int) and not isinstance(seed, bool) else None
    verdict = RaceVerdict(reference, ruler, from_twin, half, steps, seed, second_seed(seed), bool(run.finished))
    for name in names:
        mean, count = means[name]
        gap = mean - ref_mean if mean is not None and ref_mean is not None else None
        # no probe in the second half of a finished race, or dropped by the trainer: it left before the end
        # (a row the trainer dropped did not train the same interval: never ahead or behind)
        left = name in dropped or (mean is None and verdict.finished)
        if name == reference:
            label = LEFT if left else REFERENCE if mean is not None else NOT_ENOUGH
        elif left:
            label = LEFT
        elif mean is not None and reference in dropped:
            label = NO_VERDICT
        elif mean is None or ref_mean is None:
            label = NOT_ENOUGH
        elif name == TWIN:
            label = NOISE_RULER
        else:
            label = AHEAD if gap >= ruler else BEHIND if gap <= -ruler else CLOSE
        verdict.racers.append(RacerResult(name, mean, count, gap, label))
    lines = verdict.lines
    if not verdict.finished:
        lines.append('The race is still running: this reads the probes so far.')
    others = [r for r in verdict.racers if r.name not in (reference, TWIN)]
    if ref_mean is None:
        if verdict.racers and verdict.racers[names.index(reference)].verdict == LEFT:
            when = (f'before the second half of the run (from step {half:g})' if means[reference][0] is None
                    else 'before the end')
            lines.append(f'No verdict: {reference} left the race {when}, so there is nothing to compare with.')
        else:
            lines.append(f'Not enough probes yet: {reference} has no probe in the second half of the run '
                         f'(from step {half:g}).')
    else:
        if TWIN in dropped:
            lines.append(f'The twin row left the race before the end, so the ruler is {_fmt(RULER)} points.')
        elif TWIN in names and twin_mean is None:
            lines.append(f'The twin row has no probe in the second half yet, so the ruler is {_fmt(RULER)} points.')
        elif TWIN in names:
            lines.append(f'The twin row (identical to {reference}) ended {_fmt(abs(twin_mean - ref_mean))} points '
                         f'from it: the ruler is {_fmt(ruler)} points.')
        else:
            lines.append(f'No twin row: the ruler is {_fmt(RULER)} points.')
        ahead = sorted((r for r in others if r.verdict == AHEAD), key=lambda r: -r.gap)
        for r in ahead:
            lines.append(f'{r.name} is ahead of {reference} by {_fmt(r.gap)} points on this seed.')
        for r in others:
            if r.verdict == BEHIND:
                lines.append(f'{r.name} is behind {reference} by {_fmt(-r.gap)} points on this seed.')
        close = [r for r in others if r.verdict == CLOSE]
        if close:
            lines.append(f"Too close to call: {', '.join(r.name for r in close)} "
                         f"{'is' if len(close) == 1 else 'are'} within {_fmt(ruler)} points of {reference}.")
        waiting = [r.name for r in others if r.verdict == NOT_ENOUGH]
        if waiting:
            lines.append(f"Not enough probes yet for {', '.join(waiting)} in the second half (from step {half:g}).")
        left = [r for r in others if r.verdict == LEFT]
        for gone, when in (([r.name for r in left if r.mean is None], f'the second half (from step {half:g})'),
                           ([r.name for r in left if r.mean is not None], 'the end')):
            if gone:
                lines.append(f"{', '.join(gone)} left the race before {when}: no "
                             f"verdict for {'it' if len(gone) == 1 else 'them'}.")
    seed_text = f'seed {seed}' if seed is not None else 'one seed'
    lines.append(f'This is one race on {seed_text}: race again on seed {verdict.next_seed} and trust a row only if it '
                 f'is ahead (or behind) on both seeds.')
    return verdict
