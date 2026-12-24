"""races.json: what each saved or queued race compared, and what its two seeds said (the outcome).

The setting of a race cannot be told reliably from a run folder alone, so the Optimizer keeps it here. An entry:
{"model", "subject", "key" (the raced setting), "current" (its value on the page), "sides": {row: {setting: value}},
"rows": [the race_configs], "steps", "folders": [dataset folders], "seeds": {"42": {"job", "queued", "unclear"}},
"time", "outcome": {...} or absent}. A queued race also has "race_job" (the name asked for), "queue" (local / vast),
"config2" (the second seed's saved config), "config2_sha" (what that file has to hold) and "dismissed".
Nothing here goes to Ask AI, and past results never change a recommendation without a click.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from . import export, jsonstore, race, settings
from .knowledge import load_yaml
from .lineage import _same
from .race_keys import ALLOWED
from .recommend import Choice, Recommendation, coerce
from .trainer_keys import DEFAULTS, KEYS
from .yourruns import GUESS_WARNING, clean_subject, fmt_value, same_value, subject_of

RACES_NAME = 'races.json'
RACE_SIDE = 'race_side'  # Choice.origin (recommend()'s pins use it too; RaceChoice tells the two apart)
WORDS = ('ahead', 'behind', 'close', 'disagree')
PENDING_DAYS = 14  # an unqueued second seed older than this is not offered again
CLOCK_SLACK = 3600.0  # seconds a run's file time may be before the entry that names it


@dataclass
class RaceChoice(Choice):
    """A setting the user took from a race of their own (confidence None, no sources)."""


def races_path() -> Path:
    return settings.config_dir() / RACES_NAME


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _plain(value) -> bool:
    """A value a setting can have: a word, a finite number, on / off, nothing, or a list / mapping of those."""
    if value is None or isinstance(value, (str, bool)):
        return True
    if isinstance(value, list):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _plain(v) for k, v in value.items())
    return _number(value)


def _outcome(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    gaps = value.get('gaps') if isinstance(value.get('gaps'), dict) else {}
    gaps = {k: [float(g) for g in v] for k, v in gaps.items()
            if isinstance(k, str) and isinstance(v, list) and len(v) == 2 and all(_number(g) for g in v)}
    out = {}
    for word in WORDS:
        names = value.get(word) if isinstance(value.get(word), list) else []
        out[word] = [n for n in names if isinstance(n, str) and n in gaps]
    out['gaps'] = gaps
    out['subject'] = clean_subject(value.get('subject') if isinstance(value.get('subject'), str) else '')
    return out


def _parse_entry(entry) -> dict | None:
    if not isinstance(entry, dict):
        return None
    model, key, rows, sides, seeds = (entry.get(n) for n in ('model', 'key', 'rows', 'sides', 'seeds'))
    if not (isinstance(model, str) and model and isinstance(key, str) and key in KEYS):
        return None
    if not (isinstance(rows, list) and rows and all(isinstance(r, dict) and isinstance(r.get('name'), str)
                                                    and _plain(r) for r in rows)):
        return None
    if not (isinstance(sides, dict) and isinstance(seeds, dict) and _plain(entry.get('current'))):
        return None
    sides = {n: dict(v) for n, v in sides.items() if isinstance(v, dict) and _plain(v)}
    seeds = {s: {'job': str(v.get('job') or ''), 'queued': v.get('queued') is True,
                 **({'unclear': True} if v.get('unclear') is True else {})}
             for s, v in seeds.items() if str(s).lstrip('-').isdigit() and isinstance(v, dict)}
    out = {'model': model, 'subject': clean_subject(entry.get('subject') if isinstance(entry.get('subject'), str)
                                                    else ''),
           'key': key, 'current': entry.get('current'), 'sides': sides, 'rows': rows,
           'steps': int(entry['steps']) if _number(entry.get('steps')) else 0, 'seeds': seeds,
           'time': float(entry['time']) if _number(entry.get('time')) else 0.0}
    folders = entry.get('folders') if isinstance(entry.get('folders'), list) else []
    out['folders'] = [f for f in folders if isinstance(f, str) and f.strip()]
    for name in ('race_job', 'queue', 'config2', 'config2_sha'):
        if isinstance(entry.get(name), str) and entry[name]:
            out[name] = entry[name]
    if entry.get('dismissed') is True:
        out['dismissed'] = True
    outcome = _outcome(entry.get('outcome'))
    if outcome is not None:
        out['outcome'] = outcome
    return out


store = jsonstore.Store(races_path, _parse_entry)


def load() -> dict:
    return store.load()


def record(entry: dict) -> str:
    """Add an entry under a new id, which is returned. Raises OSError when the file cannot be written."""
    key = uuid.uuid4().hex
    store.change(lambda data: data.__setitem__(key, {**entry, 'time': time.time()}))
    return key


def set_seed(key: str, seed: int, job: str, queued: bool, unclear: bool = False) -> None:
    def edit(data):
        if key in data:
            data[key]['seeds'][str(seed)] = {'job': job, 'queued': queued, **({'unclear': True} if unclear else {})}

    store.change(edit)


def dismiss(key: str) -> None:
    """Never offer the second seed of this entry again."""
    def edit(data):
        if key in data:
            data[key]['dismissed'] = True

    store.change(edit)


def same_race(job: str, folders: list, other_job: str, other_folders: list) -> bool:
    """The same job name on the same datasets. Two people with one trigger word get the same job name."""
    return job == other_job and race.same_folders(folders, other_folders)


def dismiss_job(race_job: str, folders: list) -> None:
    """A race of this name and these datasets was queued anew: older unqueued second seeds of it are not offered
    again."""
    def edit(data):
        for e in data.values():
            if same_race(race_job, folders, e.get('race_job'), e['folders']) \
                    and not all(s['queued'] for s in e['seeds'].values()):
                e['dismissed'] = True

    store.change(edit)


def fingerprint(cfg: dict) -> str:
    """Every setting of a config as one short value, the same before and after it is written to a file."""
    plain = load_yaml(export.to_yaml(cfg, ''))
    return hashlib.sha256(json.dumps(plain, sort_keys=True, default=str).encode('utf-8')).hexdigest()


def seed_config(path: Path, model: str, rows: list, seed: int, folders: list, sha: str | None = None) -> dict | None:
    """The saved config of a race's seed, or None when the file is gone or holds another race by now. sha: the
    fingerprint of the config that was saved; any changed setting then counts as another race."""
    try:
        cfg = load_yaml(path.read_text(encoding='utf-8'))
        if (isinstance(cfg, dict) and cfg.get('model_arch') == model and _same(cfg.get('race_configs'), rows)
                and cfg.get('seed') == seed and race.same_folders(race.dataset_folders(cfg), folders)
                and isinstance(cfg.get('job_name'), str) and (sha is None or fingerprint(cfg) == sha)):
            return cfg
    except Exception:  # noqa: BLE001 - an unreadable file is no config
        pass
    return None


def pending_seconds() -> dict:
    """The second seeds still to queue, read back: {entry key: (entry, seed 1, seed 2, the saved config of seed 2)},
    the newest per race name and datasets. Reads files."""
    found: dict[str, tuple] = {}
    for key, e in sorted(load().items(), key=lambda item: -item[1]['time']):
        job = e.get('race_job')
        if not job or e.get('queue') not in ('local', 'vast') or not e.get('config2') or len(e['seeds']) != 2 \
                or time.time() - e['time'] > PENDING_DAYS * 86400:
            continue
        done = [s for s, v in e['seeds'].items() if v['queued']]
        waiting = [s for s, v in e['seeds'].items() if not v['queued']]
        if e.get('dismissed') or len(done) != 1 or len(waiting) != 1 or any(
                same_race(job, e['folders'], f[0]['race_job'], f[0]['folders']) for f in found.values()):
            continue
        cfg = seed_config(Path(e['config2']), e['model'], e['rows'], int(waiting[0]), e['folders'],
                          e.get('config2_sha', ''))
        if cfg is not None:
            found[key] = (e, int(done[0]), int(waiting[0]), cfg)
    return found


def side_values(cfg: dict, row: dict, set_keys) -> dict:
    """What one side trains: the keys its row changes, and every key the side names (also one that equals the current
    value, which the row leaves out)."""
    values = {k: (row[k] if k in row else race._effective(cfg, k)) for k in set_keys}
    values.update({k: v for k, v in row.items() if k != 'name'})
    return values


def subject_of_config(cfg: dict) -> str:
    """The subject of a run's config, as Your runs has it: the trigger word, else the first dataset folder's name."""
    return subject_of(cfg.get('trigger_word'), [race.folder_name(p) for p in race.dataset_folders(cfg)])


def run_time(run) -> float | None:
    """When the run was made: the time of its config.yaml, which the trainer writes at the start."""
    try:
        return (Path(run.path) / 'config.yaml').stat().st_mtime
    except OSError:
        return None


def _seed(run) -> str:
    return str(run.config.get('seed', DEFAULTS.get('seed')))


def _fits(e: dict, cfg: dict) -> bool:
    """Is this entry about a race like this run's: model, rows, person, datasets and the value compared with."""
    return (e['model'] == cfg.get('model_arch') and _same(e['rows'], cfg.get('race_configs'))
            and e['subject'] == subject_of_config(cfg)
            and race.same_folders(e['folders'], race.dataset_folders(cfg))
            and same_value(race._effective(cfg, e['key']), e['current']))


def _away(e: dict, when: float | None) -> tuple:
    """For sorting: entries made before the run first, then the nearest in time."""
    return (False, -e['time']) if when is None else (e['time'] > when + CLOCK_SLACK, abs(when - e['time']))


def _entries_of(data: dict, run) -> list[dict]:
    """The entries that name this very run, the likeliest first."""
    seed = _seed(run)
    found = [e for e in data.values() if (e['seeds'].get(seed) or {}).get('job') == run.job and _fits(e, run.config)]
    return sorted(found, key=lambda e: _away(e, run_time(run)))


def other_seed(data: dict, run) -> tuple[int, str, float] | None:
    """When an entry names the other seed of this run: (seed, job, the earliest file time its run can have)."""
    for e in _entries_of(data, run):
        for seed, known in e['seeds'].items():
            if seed != _seed(run) and known['job']:
                # a seed that was never queued has only a planned name: an older run of that name is not it
                return int(seed), known['job'], 0.0 if known['queued'] else e['time'] - CLOCK_SLACK
    return None


def linked(data: dict, run, other) -> bool:
    """Does an entry list the job names of both runs?"""
    return any((e['seeds'].get(_seed(other)) or {}).get('job') == other.job and _seed(other) != _seed(run)
               for e in _entries_of(data, run))


def _find(data: dict, runs: list) -> str | None:
    """The entry of these two runs of one race: it fits their config and names at least one of their jobs; the one that
    names more, then the nearest in time."""
    cfg = runs[0].config
    when = run_time(runs[0])
    best = None
    for key, e in data.items():
        if not _fits(e, cfg):
            continue
        jobs = sum((e['seeds'].get(_seed(run)) or {}).get('job') == run.job for run in runs)
        rank = (-jobs, *_away(e, when))
        if jobs and (best is None or rank < best[0]):
            best = (rank, key)
    return best[1] if best else None


def derive(knowledge, runs: list) -> dict | None:
    """An entry for two runs nobody recorded: only when the row names are the sides of exactly one disputed setting of
    the model's knowledge (and a current row is there)."""
    cfg = runs[0].config
    model, rows = cfg.get('model_arch'), cfg.get('race_configs')
    if knowledge is None or not isinstance(model, str):
        return None
    names = [r.get('name') for r in rows]
    others = [n for n in names if n not in (race.CURRENT, race.TWIN)]
    if race.CURRENT not in names or not others:
        return None
    found = [(key, sides) for key, sides in race.raceable(knowledge, model).items()
             if set(others) <= {s.name for s in sides}]
    if len(found) != 1 or found[0][0] not in KEYS:
        return None
    key, sides = found[0]
    set_keys = {s.name: list(s.set) for s in sides}
    return {'model': model, 'subject': subject_of_config(cfg), 'key': key, 'current': race._effective(cfg, key),
            'sides': {r['name']: side_values(cfg, r, set_keys[r['name']]) for r in rows if r['name'] in others},
            'rows': rows, 'steps': cfg.get('steps') or 0, 'folders': race.dataset_folders(cfg),
            'seeds': {str(r.config.get('seed', DEFAULTS.get('seed'))): {'job': r.job, 'queued': False} for r in runs}}


def outcome_of(joint, subject: str) -> dict:
    out = {word: [] for word in WORDS}
    out.update(gaps={}, subject=subject)
    words = {race.AHEAD: 'ahead', race.BEHIND: 'behind', race.CLOSE: 'close', race.DISAGREE: 'disagree'}
    for row in joint.rows:
        if row.word in words and row.gap_a is not None and row.gap_b is not None:
            out[words[row.word]].append(row.name)
            out['gaps'][row.name] = [row.gap_a, row.gap_b]
    return out


def save_outcome(knowledge, runs: list, joint) -> bool:
    """Keep the joint verdict of these two runs in their entry (made from the knowledge when there is none). False when
    the raced setting cannot be told or no row has a verdict. Raises OSError when the file cannot be written."""
    result = outcome_of(joint, subject_of_config(runs[0].config))
    if not any(result[w] for w in WORDS):
        return False
    saved = []

    def edit(data):
        key = _find(data, runs)
        if key is None:
            entry = derive(knowledge, runs)
            if entry is None:
                return
            key = uuid.uuid4().hex
            made = [t for t in map(run_time, runs) if t is not None]
            data[key] = {**entry, 'time': min(made) if made else 0.0}
        old = data[key].get('outcome')
        if old == result:
            saved.append(True)  # opening the run again changes nothing
            return
        data[key]['outcome'] = result
        saved.append(True)

    store.change(edit)
    return bool(saved)


# ---------------------------------------------------------------------------------------------------------------------
# what the Recommend page shows
# ---------------------------------------------------------------------------------------------------------------------

def latest(data: dict, model_id: str, key: str, subject: str, folders: list) -> tuple[dict, bool | None] | None:
    """(the newest race with an outcome of this setting, is it the same person): this person's when there is one. The
    same person means the same subject and the same dataset folders. folders: as the exported config has them. None:
    cannot be told, the entry only holds the folders of a rented machine and their names are these."""
    found = [e for e in data.values() if e['model'] == model_id and e['key'] == key and e.get('outcome')
             and any(e['outcome'][w] for w in WORDS)]
    if not found:
        return None
    wanted = sorted(map(race.norm_path, folders))
    mine, maybe = [], []
    for e in found:
        if not (subject and e['outcome']['subject'] == subject and wanted):
            continue
        if sorted(map(race.norm_path, e['folders'])) == wanted:
            mine.append(e)
        elif race.on_vast(e['folders']) and race.same_folders(e['folders'], folders):
            maybe.append(e)
    same = True if mine else None if maybe else False
    return max(mine or maybe or found, key=lambda e: e['time']), same


def _points(gaps: list) -> str:
    return f'{abs(gaps[0]):.1f} and {abs(gaps[1]):.1f} points'


def line(entry: dict, same_person: bool | None) -> str:
    o = entry['outcome']
    value = fmt_value(entry['current'])
    parts = [f'{n} ahead of {value} by {_points(o["gaps"][n])}' for n in o['ahead']]
    parts += [f'{n} behind {value} by {_points(o["gaps"][n])}' for n in o['behind']]
    parts += [f'{n} too close to call against {value}' for n in o['close']]
    parts += [f'the seeds disagree about {n}' for n in o['disagree']]
    said = '; '.join(parts)
    if same_person is None:
        return f'Your race on vast.ai (2 seeds): {said}. The app cannot tell if it was this person.'
    who = 'this person' if same_person else 'another person'
    return f'Your race on {who} (2 seeds): {said}.'


def winner(entry: dict) -> str | None:
    """The side that was ahead on both seeds (the one whose smaller lead is largest)."""
    o = entry['outcome']
    names = [n for n in o['ahead'] if entry['sides'].get(n)]
    return max(names, key=lambda n: min(o['gaps'][n]), default=None)


def changes(rec: Recommendation, values: dict) -> dict:
    """The settings of a side that the recommendation does not have already, each as its TrainConfig type. Only settings
    a race row may change are taken (the file can be edited by hand). {} when there is nothing to change or a value
    cannot be used."""
    current = rec.config()
    out = {}
    for key, value in values.items():
        if key not in ALLOWED or key not in KEYS or value is None:
            continue
        try:
            typed = coerce(key, value)
        except (ValueError, TypeError, OverflowError):
            return {}
        if not same_value(race._effective(current, key), typed):
            out[key] = typed
    return out


def apply_side(rec: Recommendation, new: dict, key: str, side: str) -> Recommendation:
    """A NEW Recommendation with the side's settings; rec itself is not changed."""
    why = f'From your race of {key} on this person (2 seeds): {side} was ahead on both.'
    choices = dict(rec.choices)
    for name, value in new.items():
        choices[name] = RaceChoice(name, value, why, None, [], RACE_SIDE)
    warnings = list(rec.warnings)
    if GUESS_WARNING in warnings and not any(c.confidence == 'GUESS' for c in choices.values()):
        warnings.remove(GUESS_WARNING)
    return replace(rec, choices=choices, warnings=warnings, notes=list(rec.notes),
                   facts=list(rec.facts), open_questions=list(rec.open_questions))
