"""Your own runs as evidence: which earlier run of a model and subject did best, what it used, and its recipe.

Reads the answer of bridge.history_runs (the trainer's run history and blind votes) and the user's marks (marks.py).
Advice only: recommend() is never changed; apply_recipe() makes a NEW Recommendation with the best run's training
settings, which the UI calls when the user asks for it.

Ranking inside one group (same model, same subject), as one sort key, best first:
  1. the mark: Good, OK, none, Bad (MARK_ORDER);
  2. the blind win share against runs of the same group ((wins + ties / 2) / comparisons), counted only with at least
     MIN_VOTES comparisons; a run with fewer is ranked at NEUTRAL_SHARE;
  3. the best combined likeness on the common scale, only for runs of the primary scoring sub-group (same face model,
     body score and probe kind - face only or face + body - as the best-marked run, else the run with the best win
     share over at least MIN_VOTES comparisons, else the largest sub-group; only runs not marked Bad choose, and only
     a sub-group holding a scored run not marked Bad is chosen); other runs come after the scored ones;
  4. the newer run first.
A run with nothing to rank it by (no mark, no comparison, no score: e.g. from a trainer too old to rescore) is still
listed and counted, after every other run (newest first), and is never `best`.
`best` is the first run in that order that is not marked Bad and has a reason to be there: a Good / OK mark, at least
MIN_VOTES comparisons with a share of at least a half, or a score in the primary sub-group. Scores are never compared
or shown across subjects or scoring sub-groups.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

from . import marks as marks_mod
from .recommend import Choice, Recommendation, coerce
from .trainer_keys import DEFAULTS, KEYS

# the training settings a run's recipe copies, always together (one learning rate is meaningless without its
# optimizer, rank and alpha); keep equal to _trainer_helper.COPYABLE
COPYABLE = ('optimizer', 'learning_rate', 'lr_scheduler', 'lr_min_factor', 'warmup_steps', 'adam_beta2',
            'network_type', 'lora_rank', 'lora_alpha', 'lokr_factor', 'oft_block_size', 'boft_stages', 'dora',
            'lora_plus_ratio', 'automagic_lr_reset', 'automagic_lr_reset_to', 'lora_ema', 'max_grad_norm')
MARK_ORDER = {'good': 0, 'ok': 1, None: 2, 'bad': 3}
MARK_WORD = {'good': 'Good', 'ok': 'OK', 'bad': 'Bad'}  # the mark as the UI says it
MIN_VOTES = 2  # in-group blind comparisons before a run's win share counts
NEUTRAL_SHARE = 0.5  # the win share a run with fewer comparisons is ranked at (neither won nor lost)
YOUR_RUN = 'your_run'  # Choice.origin of a setting copied from one of your runs
OTHER_RUN = 'other_run'  # the same, from your run of another person than the one on the page
# a run scored without these keys was scored with the trainer's defaults
DEFAULT_FACE_MODEL = str(DEFAULTS.get('face_model', 'buffalo_l'))
DEFAULT_BODY_SCORE = str(DEFAULTS.get('body_score', 'appearance'))
GUESS_WARNING = 'Some settings are reasoned defaults without direct evidence.'  # recommend()'s warning
# seconds: a folder mark (kept with its folder's config.yaml time) belongs to the folder's record started this close to
# it; the trainer saves config.yaml as a run starts, and an imported record's start IS that file's time
FOLDER_MARK_WINDOW = 15 * 60
_NOT_SUBJECT = re.compile(r'[^a-z0-9_]+')  # what a subject loses, as recommend() / the dataset scan clean a trigger


@dataclass
class YourRun:
    id: str
    job: str
    started: float | None
    mark: str | None
    best: dict | None  # {"face", "body", "combined", "step"} on the common scale, or None
    wins: int = 0  # blind comparisons against runs of the same group
    losses: int = 0  # Both bad counts as a loss, as in the trainer's tally
    ties: int = 0
    config: dict = field(default_factory=dict)  # the COPYABLE keys (+ trigger_word, face_model, body_score) it has
    subject: str = ''
    scoring: tuple = ()  # (face_model, body_score, 'face' | 'face+body' | ''): compared by score only inside one
    reason: str = ''  # set on Evidence.best: why it is the best

    @property
    def comparisons(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def share(self) -> float | None:
        """The win share with at least MIN_VOTES comparisons, else None."""
        n = self.comparisons
        return (self.wins + self.ties / 2) / n if n >= MIN_VOTES else None


@dataclass
class Evidence:
    model_id: str
    subject: str  # the subject the group was built for ('' = none known)
    runs: list[YourRun]  # same model AND same subject, ranked best first
    other_subject: int  # how many runs of this model are of other subjects (marks only, never compared by score)
    best: YourRun | None
    reason: str  # plain words why best is best ('' without one)


@dataclass
class RunChoice(Choice):
    """A Choice copied from one of your runs (origin YOUR_RUN, confidence None): run_job names the run."""
    run_job: str = ''


def clean_subject(text) -> str:
    """Lower-case, then only a-z, 0-9 and _ kept: "Elena Smith" and "elenasmith" are one subject, "O'Brien" is obrien."""
    return _NOT_SUBJECT.sub('', str(text or '').lower())


def subject_of(trigger: str | None, dataset_names: list[str]) -> str:
    """The subject of a run or a recommendation: the trigger word, else the first dataset folder's name, each cleaned
    by clean_subject (one that is empty after cleaning is skipped); '' without one."""
    for candidate in [trigger, *(dataset_names or [])]:
        subject = clean_subject(candidate)
        if subject:
            return subject
    return ''


def _mark_value(value) -> str | None:
    mark = value.get('mark') if isinstance(value, dict) else value
    return mark if mark in MARK_ORDER and mark is not None else None


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _folder_records(entries: list[dict]) -> dict[str, list[tuple[float | None, str]]]:
    """{folder key: [(started, id)] of every record trained in that folder} (all models and states)."""
    out: dict[str, list[tuple[float | None, str]]] = {}
    for e in entries:
        try:
            if e.get('job_dir'):
                out.setdefault(marks_mod.folder_key(e['job_dir']), []).append((_number(e.get('started')), str(e['id'])))
        except Exception:  # noqa: BLE001 - an odd entry has no folder
            continue
    return out


def _folder_mark_owner(value, records: list[tuple[float | None, str]]) -> str | None:
    """The id of the record a folder mark belongs to: the one started closest to the mark's time (its folder's
    config.yaml time) within FOLDER_MARK_WINDOW, none when no record is that close (a later re-run of the job name
    keeps the same folder and must not inherit the mark). A mark without a time (saved before that time was kept)
    belongs to the folder's only record, and to none when the folder holds several."""
    given = _number(value.get('started')) if isinstance(value, dict) else None
    if given is None:
        return records[0][1] if len(records) == 1 else None
    near = [(abs(started - given), rid) for started, rid in records
            if started is not None and abs(started - given) <= FOLDER_MARK_WINDOW]
    return min(near)[1] if near else None


def _run_marks(marks: dict) -> dict[str, list[tuple[float, str]]]:
    """{folder key: [(the time in the key, mark)]} of the per-run folder marks (marks.folder_run_key)."""
    out: dict[str, list[tuple[float, str]]] = {}
    for key, value in marks.items():
        head, when = marks_mod.split_run_key(key)
        mark = _mark_value(value)
        # a per-run mark is saved with the same time it is keyed by; an older per-folder mark of a folder whose own
        # name ends in "@<digits>" is not (no time, or its config time), so it is not read as another folder's run
        given = _number(value.get('started')) if isinstance(value, dict) else None
        if when is not None and mark and given is not None and int(given) == when:
            out.setdefault(head, []).append((float(when), mark))
    return out


def _mark_of(entry: dict, marks: dict, folders: dict, run_marks: dict | None = None) -> str | None:
    """marks[id] (or [alias]: the run id its folder's status.json names), else a per-run folder mark whose time
    belongs to this record (_folder_mark_owner; of several, the closest to its start), else the older per-folder mark
    when it belongs to this record."""
    for key in (entry.get('id'), entry.get('alias')):
        if key and _mark_value(marks.get(str(key))):
            return _mark_value(marks.get(str(key)))
    job_dir = entry.get('job_dir')
    if not job_dir:
        return None
    fkey = marks_mod.folder_key(job_dir)
    records = folders.get(fkey) or []
    rid, started = str(entry.get('id')), _number(entry.get('started'))
    near = [(abs(when - started), mark) for when, mark in (run_marks or {}).get(fkey) or []
            if started is not None and _folder_mark_owner({'started': when}, records) == rid]
    if near:
        return min(near)[1]
    value = marks.get(fkey)
    mark = _mark_value(value)
    if not mark:
        return None
    return mark if _folder_mark_owner(value, folders.get(fkey) or []) == str(entry.get('id')) else None


def _scoring(config: dict, best: dict | None) -> tuple:
    """(face model, body score, what the combined is made of): a run probed for the face only has the face score as
    its combined, which is not comparable with a face + body combined. The last part is '' without a best point."""
    kind = '' if best is None else ('face+body' if _number(best.get('body')) is not None else 'face')
    return (str(config.get('face_model') or DEFAULT_FACE_MODEL), str(config.get('body_score') or DEFAULT_BODY_SCORE),
            kind)


def _resolve_scoring(scoring: tuple, runs: list[YourRun]) -> tuple:
    """A sub-group taken from a run without a best point: its face model and body score with the kind most of the
    scored runs of those have (the newest run's on a tie)."""
    if scoring[2]:
        return scoring
    same = [r for r in runs if r.scoring[:2] == scoring[:2] and r.scoring[2] and _combined(r) is not None]
    if not same:
        return scoring
    counts: dict[tuple, int] = {}
    for r in same:
        counts[r.scoring] = counts.get(r.scoring, 0) + 1
    return max(same, key=lambda r: (counts[r.scoring], _number(r.started) or 0)).scoring


def _combined(run: YourRun) -> float | None:
    return _number((run.best or {}).get('combined'))


def _primary_scoring(runs: list[YourRun]) -> tuple | None:
    """The scoring sub-group runs are ranked by score in. Only runs not marked Bad choose, in this order: the marked
    (Good / OK) runs as the ranking orders them (mark, then win share, then more comparisons, then newer), then the
    runs with a win share (at least MIN_VOTES comparisons; higher share, more comparisons, newer first); the first of
    those whose sub-group holds a scored run not marked Bad gives it. Else the sub-group holding the most scored runs
    not marked Bad (ties: the newest run's); None without one."""
    usable = [r for r in runs if r.mark != 'bad']
    scored = [r for r in usable if _combined(r) is not None]
    if not scored:
        return None

    def newer(r: YourRun) -> float:
        return _number(r.started) or 0.0

    marked = sorted((r for r in usable if r.mark in ('good', 'ok')),
                    key=lambda r: (MARK_ORDER[r.mark], -_effective_share(r), -r.comparisons, -newer(r)))
    voted = sorted((r for r in usable if r.mark not in ('good', 'ok') and r.share is not None),
                   key=lambda r: (-r.share, -r.comparisons, -newer(r)))
    for run in (*marked, *voted):
        scoring = _resolve_scoring(run.scoring, usable)
        if any(r.scoring == scoring for r in scored):
            return scoring
    counts: dict[tuple, int] = {}
    for r in scored:
        counts[r.scoring] = counts.get(r.scoring, 0) + 1
    return max(scored, key=lambda r: (counts[r.scoring], newer(r))).scoring


def _unranked(run: YourRun) -> bool:
    """Nothing to rank the run by: no mark, no comparison, no score (e.g. a trainer too old to rescore)."""
    return run.mark is None and not run.comparisons and _combined(run) is None


def _sort_key(run: YourRun, primary: tuple | None) -> tuple:
    share = run.share
    combined = _combined(run) if run.scoring == primary else None
    return (1 if _unranked(run) else 0, MARK_ORDER.get(run.mark, 2), -(share if share is not None else NEUTRAL_SHARE),
            0 if combined is not None else 1, -(combined or 0.0), -(_number(run.started) or 0.0), run.id)


def _qualifies(run: YourRun, primary: tuple | None) -> bool:
    if run.mark == 'bad':
        return False
    if run.mark in ('good', 'ok'):
        return True
    if run.share is not None and run.share >= 0.5:
        return True
    return run.scoring == primary and _combined(run) is not None


def _votes_text(run: YourRun) -> str:
    text = f'won {run.wins} of {run.comparisons} blind comparisons'
    return text + (f' ({run.ties} tied)' if run.ties else '')


def _effective_share(run: YourRun) -> float:
    return run.share if run.share is not None else NEUTRAL_SHARE


def _reason(best: YourRun, ranked: list[YourRun], primary: tuple | None) -> str:
    others = [r for r in ranked if r is not best and r.mark != 'bad']
    runner = others[0] if others else None
    parts = []
    if best.mark in ('good', 'ok'):
        parts.append(f'marked {MARK_WORD[best.mark]}')
    same_mark = runner is not None and runner.mark == best.mark
    if parts and not same_mark:
        return parts[0]
    share = _effective_share(best)
    if best.share is not None and share > NEUTRAL_SHARE:  # votes are named only when they lifted the run
        parts.append(_votes_text(best))
        if runner is None or _effective_share(runner) != share:
            return ', '.join(parts)
    combined = _combined(best) if best.scoring == primary else None
    if combined is not None:
        tied = [r for r in ranked if r.mark == best.mark and _effective_share(r) == share and r.scoring == primary
                and _combined(r) is not None]
        where = f' marked {MARK_WORD[best.mark]}' if best.mark in ('good', 'ok') else ' of this subject'
        if any(r.scoring != primary and _combined(r) is not None for r in ranked):
            where += ' scored the same way'
        if len(tied) > 1:
            parts.append(f'highest combined likeness ({combined:.0f}) among {len(tied)} runs{where}')
        else:
            parts.append(f'combined likeness {combined:.0f}')
    return ', '.join(parts) or (_votes_text(best) if best.share is not None else 'your only run of this subject')


def evidence(history: dict, marks: dict, model_id: str, subject: str, others: set[str] = frozenset()) -> Evidence:
    """Your runs of `model_id` on `subject`, ranked (see the module text). history: bridge.history_runs' answer;
    marks: marks.load_marks(). others: ids of runs known to be of other people though they may share the trigger word
    (otherpeople.Pool.others). Never raises on odd entries (they are skipped)."""
    subject = clean_subject(subject)
    entries = [e for e in ((history or {}).get('runs') or []) if isinstance(e, dict) and e.get('id')]
    marks = marks if isinstance(marks, dict) else {}
    folders = _folder_records(entries)
    run_marks = _run_marks(marks)
    candidates: list[tuple[YourRun, list]] = []
    for e in entries:
        try:
            if str(e.get('arch') or '') != model_id or e.get('state') == 'running' or e.get('race'):
                continue
            config = e.get('config') if isinstance(e.get('config'), dict) else {}
            best = e.get('best') if isinstance(e.get('best'), dict) and _number(e['best'].get('combined')) is not None \
                else None
            votes = [v for v in (e.get('votes') or []) if isinstance(v, dict)]
            mark = _mark_of(e, marks, folders, run_marks)
            trigger = e.get('trigger') or config.get('trigger_word')
            run = YourRun(str(e['id']), str(e.get('job') or ''), _number(e.get('started')), mark, best,
                          config=dict(config), subject=subject_of(trigger, list(e.get('datasets') or [])),
                          scoring=_scoring(config, best))
            candidates.append((run, votes))
        except Exception:  # noqa: BLE001 - an odd entry is skipped
            continue
    group = [(r, v) for r, v in candidates if subject and r.subject == subject and r.id not in others]
    # runs of another KNOWN subject (a record without its whole config has no subject: counted nowhere)
    other = sum(1 for r, _ in candidates if r.subject and (r.subject != subject or r.id in others))
    ids = {r.id for r, _ in group}
    runs = []
    for run, votes in group:
        for v in votes:
            if str(v.get('opponent')) not in ids:
                continue  # only comparisons with runs of the same subject count
            result = v.get('result')
            if result == 'won':
                run.wins += 1
            elif result in ('lost', 'bad'):
                run.losses += 1
            elif result == 'tie':
                run.ties += 1
        runs.append(run)  # one with nothing to rank by is listed too, last (_sort_key), and never best by itself
    primary = _primary_scoring(runs)
    ranked = sorted(runs, key=lambda r: _sort_key(r, primary))
    best = next((r for r in ranked if _qualifies(r, primary)), None)
    reason = _reason(best, ranked, primary) if best else ''
    if best:
        best.reason = reason
    return Evidence(model_id, subject, ranked, other, best, reason)


def arch_map(history: dict) -> dict[str, str]:
    """{run id: arch} for estimate.run_speeds(arch_of=...): each record's id and its alias (the run id its folder's
    status.json carries, given only to the newest record of that folder)."""
    out: dict[str, str] = {}
    for e in (history or {}).get('runs') or []:
        if isinstance(e, dict) and e.get('id') and e.get('arch') and e.get('arch') != 'auto':
            out[str(e['id'])] = str(e['arch'])
            if e.get('alias'):
                out.setdefault(str(e['alias']), str(e['arch']))
    return out


def fmt_value(value) -> str:
    if isinstance(value, bool):
        return 'on' if value else 'off'
    if isinstance(value, float):
        return f'{value:g}'
    return str(value)


def same_value(a, b) -> bool:
    """16 and 16.0, True and 1, '1e-4' and 0.0001, 'AdamW' and 'adamw' are the same value."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=0.0)


def _describe(run: YourRun) -> str:
    parts = []
    if run.mark in ('good', 'ok'):
        parts.append(MARK_WORD[run.mark])
    elif run.share is not None:
        parts.append(f'won {run.wins} of {run.comparisons}')
    combined = _combined(run)
    if combined is not None:
        parts.append(f'combined {combined:.0f}')
    return ', '.join(parts)


def setting_line(ev: Evidence, key: str, current) -> str | None:
    """One line for the settings table, e.g. "Your runs on this model: 3 runs; best (Good, combined 78) used 16." or
    "... used the same value."; None when no run of the group has the key."""
    if not any(key in r.config for r in ev.runs):
        return None
    n = len(ev.runs)
    head = f'Your runs on this model: {n} run{"s" if n != 1 else ""}'
    best = ev.best
    if best is None:
        return f'{head}; none stands out yet.'
    desc = _describe(best)
    name = f'best ({desc})' if desc else 'best'
    if key not in best.config:
        return f'{head}; {name} did not record it.'
    value = best.config[key]
    if same_value(value, current):
        return f'{head}; {name} used the same value.'
    return f'{head}; {name} used {fmt_value(value)}.'


def _coerced(values: dict) -> dict:
    """The COPYABLE keys of values that RulZ AI Trainer has, each as its TrainConfig type; ValueError naming the first
    key that cannot be (an infinite or NaN number included)."""
    out = {}
    for key in COPYABLE:
        if key not in values or key not in KEYS:
            continue
        try:
            value = coerce(key, values[key])
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(key)
            out[key] = value
        except (ValueError, TypeError, KeyError, OverflowError):  # OverflowError: int(float('inf'))
            raise ValueError(f'The value {values[key]!r} of {key} in your run cannot be used.') from None
    return out


def _own_recipe_keys(run: YourRun) -> dict:
    """The COPYABLE keys the run's config holds (None values left out)."""
    return {k: v for k, v in (run.config or {}).items() if k in COPYABLE and v is not None}


def recipe(ev: Evidence | None, run: YourRun | None = None) -> dict:
    """The best run's (or `run`'s) WHOLE coupled set of training settings, typed: every COPYABLE key RulZ AI Trainer has, the run's
    value, else (the run's trainer did not have the key, or kept None) the trainer default (trainer_keys.DEFAULTS), so
    nothing of the recommendation's coupled choices survives next to the run's. {} without a best run, when the run
    holds none of the keys (a record without its whole config), or when one of its values cannot be used (the keys
    are copied together or not at all)."""
    run = run or (ev.best if ev is not None else None)
    if run is None:
        return {}
    own = _own_recipe_keys(run)
    if not own:
        return {}
    values = {k: own[k] if k in own else DEFAULTS[k] for k in COPYABLE if k in KEYS and (k in own or k in DEFAULTS)}
    try:
        return _coerced(values)
    except ValueError:
        return {}


def recipe_defaults(ev: Evidence | None, run: YourRun | None = None) -> set[str]:
    """The keys of recipe(ev, run) that come from the trainer defaults, not from the run (shown as "default")."""
    values = recipe(ev, run)
    if not values:
        return set()
    own = _own_recipe_keys(run or ev.best)
    return {k for k in values if k not in own}


def why_text(run: YourRun) -> str:
    """The why of a copied setting: "From your run <job> (<reason>)."."""
    job = run.job or run.id
    return f'From your run {job} ({run.reason}).' if run.reason else f'From your run {job}.'


def apply_recipe(rec: Recommendation, values: dict, run: YourRun, label: str = '') -> Recommendation:
    """A NEW Recommendation with each of the run's COPYABLE values (keys RulZ AI Trainer lacks are ignored) set as a
    RunChoice (confidence None, sources [], origin YOUR_RUN), added when the recommendation had no such key (it drops
    learning_rate under automagic, rank and alpha under OFT). Steps, cadence, datasets and every other choice stay as
    they were; rec itself is not changed. ValueError (nothing applied) when a value cannot be used.
    label: the run is of another person (origin OTHER_RUN, and the why says `label`, never the run's job name)."""
    typed = _coerced(values or {})
    choices = dict(rec.choices)
    why = f'From {label} that you marked Good.' if label else why_text(run)
    origin = OTHER_RUN if label else YOUR_RUN
    for key, value in typed.items():
        choices[key] = RunChoice(key, value, why, None, [], origin, run_job=run.job or run.id)
    warnings = list(rec.warnings)
    if GUESS_WARNING in warnings and not any(c.confidence == 'GUESS' for c in choices.values()):
        warnings.remove(GUESS_WARNING)
    return replace(rec, choices=choices, warnings=warnings, notes=list(rec.notes),
                   facts=list(rec.facts), open_questions=list(rec.open_questions))
