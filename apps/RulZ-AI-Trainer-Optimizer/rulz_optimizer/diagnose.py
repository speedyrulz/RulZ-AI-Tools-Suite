"""Detect measurable symptoms and apply explicitly selected fixes."""
from dataclasses import dataclass
from statistics import median
from dataclasses import replace
import json
import math
import re
from .knowledge import Fix, Knowledge
from .recommend import Goals, apply_operation, recommend
from .trainer_keys import DEFAULTS
from .runs import OOM_LINE, ProbePoint, Run, _number, recorded_best_point

# Normalized scores below 20 indicate little likeness.
NO_LIKENESS = 20.0
# A peak before 70% of the run followed by an 8-point drop is early.
EARLY_FRACTION = 0.7
PEAK_DROP = 8.0
# A peak within the last 15% of probes can indicate ongoing improvement.
RECENT_FRACTION = 0.15
# Normal seed swings can reach 20 points; over 35 is concerning.
UNSTABLE_SPREAD = 35.0
# Median jumps above 15 normalized points indicate instability.
UNSTABLE_JUMP = 15.0
# Fewer than 60% of checks keeping framing indicates a problem.
KEPT_SHARE = 0.6
# Prompt drift affecting at least 30% of checks is substantial.
DRIFT_SHARE = 0.3
# Overfit ratios above 1 signal memorization.
MEMORIZED_LIMIT = 1.0
# Copy scores of 0.6–0.7 marked memorized rows in our runs.
COPY_LIMIT = 0.6
# Photos of one person already match each other: a copy must be this much closer (as RulZ AI Trainer's copycheck.py).
COPY_MARGIN = 0.1
# An automagic rate below 1e-5 for a majority of recorded steps is collapsed.
COLLAPSED_LR = 1e-5
# Losses above 100 are treated as divergent.
DIVERGED_LOSS = 100.0
# A learning rate at alpha = rank more than 3x above or below the recommendation draws a warning.
ALPHA_LR_WARN_FACTOR = 3.0
# What the trainer logs about a loss, gradient or weight that is no number, as words ("nan" is also in names and in
# "maintenance"); its start-up notice about finetune_step_in_backward describes the case without having met it.
DIVERGED_LINE = re.compile(r'\bnan\b|\bdiverg(?:e|es|ed|ing|ent|ence)\b|non-finite|not finite', re.I)
DIVERGED_NOTICE = 'finetune_step_in_backward:'
# Settings the trainer refuses for a model (config.py validate): a general fix that turns one on is not offered.
REFUSED = {'block_swap': ('sdxl', 'wan22_14b', 'wan22_14b_i2v'),
           'isolation': ('wan22_14b', 'wan22_14b_i2v', 'ostris_mgit')}
# The optimizers isolation (DOP) trains with AdamW instead, and all whose learning_rate field is not the rate the
# weights get. Mirrors config.py in RulZ AI Trainer. A copy, because the trainer is not importable from this app.
AUTOMAGIC = ('automagic3', 'automagic5', 'keel5', 'keel5_fb', 'keel3', 'keel3_fb')
SELF_SETTING_RATE = AUTOMAGIC + ('hull', 'prodigyplus')
# Optimizers RulZ AI Trainer removed in 4.159.0, and what it trains a config that names one with (REMOVED_OPTIMIZERS
# in its config.py). Older runs and configs still name them.
REMOVED_OPTIMIZERS = {'automagic4': 'automagic5', 'keel': 'keel5', 'keel_fb': 'keel5_fb'}


@dataclass
class Finding:
    symptom: str
    detail: str
    evidence: dict
    severity: str


@dataclass
class Proposal:
    symptom: str
    fix: Fix
    alternative_of: int | None = None
    step_round_to: int | float | None = None


def _racer_tag(line: str, racers: set[str]) -> str:
    """The racer whose name a log line carries ("[name] ..."), else ''."""
    return next((name for name in re.findall(r'\[([^\]]+)\]', line) if name in racers), '')


def _racer_run(run: Run, racer: str, racers: set[str]) -> Run:
    """One racer of a race as a run of its own: its probes, its part of the log and its settings. What the run logged
    without a name after the race is the last one racing's."""
    mine = {racer, ''} if (run.race or {}).get('last') == racer else {racer}
    def series(by_racer, everything):
        if not set(by_racer) - {''}:  # no name in the log at all
            return everything if '' in mine else []
        return [row for name, rows in by_racer.items() if name in mine for row in rows]
    rows = run.config.get('race_configs')
    # a row without a name is c1, c2, ... by its place (the trainer's variant_configs)
    row = next((r for i, r in enumerate(rows, 1) if isinstance(r, dict) and str(r.get('name') or f'c{i}') == racer),
               {}) if isinstance(rows, list) else {}
    return replace(run, probes=[replace(p, racer='') for p in run.probes if p.racer in mine], race=None,
                   loss_series=series(run.loss_by_racer, run.loss_series), lr_series=series(run.lr_by_racer, run.lr_series),
                   errors=[e for e in run.errors if _racer_tag(e, racers) == racer],
                   status={k: v for k, v in run.status.items() if k == 'likeness'},
                   config={**run.config, **{k: v for k, v in row.items() if k != 'name'}})


def _shared_run(run: Run, racers: set[str]) -> Run:
    """What a race logged for no racer in particular: reported once, without a name."""
    owned = racers | ({''} if (run.race or {}).get('last') in racers else set())
    def series(by_racer, everything):
        if not set(by_racer) - {''}:
            return [] if '' in owned else everything
        return [row for name, rows in by_racer.items() if name not in owned for row in rows]
    return replace(run, probes=[], race=None, loss_series=series(run.loss_by_racer, run.loss_series),
                   lr_series=series(run.lr_by_racer, run.lr_series),
                   errors=[e for e in run.errors if not _racer_tag(e, racers)])


def _race_findings(run: Run, racers: set[str], single) -> list[Finding]:
    """single (detect or _live_single) of every racer, or of the winner once there is one, and of the shared part."""
    winner = (run.race or {}).get('winner')
    findings = []
    for racer in [winner] if winner in racers else sorted(racers):
        for finding in single(_racer_run(run, racer, racers)):
            finding.detail = f'{racer}: {finding.detail}'
            findings.append(finding)
    return findings + [f for f in single(_shared_run(run, racers)) if f.symptom != 'no_likeness_probes']


def copy_limit(run: Run, point: ProbePoint) -> float:
    """The copy score above which a probe copies a training photo: the highest of COPY_LIMIT, the run's copy_max and
    the photos' own best match (copy_baseline) + COPY_MARGIN."""
    limits = [COPY_LIMIT]
    copy_max = _float(run.config.get('copy_max'))
    if copy_max is not None and 0 < copy_max <= 1:
        limits.append(copy_max)
    if point.copy_baseline is not None:
        limits.append(point.copy_baseline + COPY_MARGIN)
    return max(limits)


def is_copying(run: Run, point: ProbePoint) -> bool:
    """Step 0 is the base model without the LoRA, so it cannot copy. At the fixed floor itself a score equal to the
    limit counts; a limit raised by the run has to be exceeded, as in the trainer."""
    if point.step <= 0 or point.copy is None:
        return False
    limit = copy_limit(run, point)
    return point.copy >= limit if limit == COPY_LIMIT else point.copy > limit


def _memorized(run: Run) -> Finding | None:
    """The finding's evidence 'signals' names every score that is past its limit."""
    signals = ['copy'] if any(is_copying(run, p) for p in run.probes) else []
    signals += [name for name in ('face_over', 'body_over') if any(
        p.step > 0 and (getattr(p, name) or 0) > MEMORIZED_LIMIT for p in run.probes)]
    copies = [p for p in run.probes if is_copying(run, p)]
    if copies:
        worst = max(copies, key=lambda p: p.copy - copy_limit(run, p))
        limit = copy_limit(run, worst)
        verb = 'reached' if worst.copy == limit else 'is above'
        return Finding('memorized', f'Copy score {worst.copy:.2f} at step {worst.step} {verb} the limit {limit:.2f}.',
                       {'step': worst.step, 'copy': worst.copy, 'limit': limit, 'signals': signals}, 'warn')
    over = [(v, p.step) for p in run.probes if p.step > 0 for v in (p.face_over, p.body_over)
            if v is not None and v > MEMORIZED_LIMIT]
    if over:
        value, step = max(over)
        return Finding('memorized', f'Overfit score {value:.2f} at step {step} is above the limit {MEMORIZED_LIMIT:.2f}.',
                       {'step': step, 'over': value, 'limit': MEMORIZED_LIMIT, 'signals': signals}, 'warn')
    return None


def detect(run: Run) -> list[Finding]:
    racers = {p.racer for p in run.probes if p.racer}
    if racers:
        return _race_findings(run, racers, detect)
    findings = []
    def add(symptom, detail, evidence, severity='warn'):
        findings.append(Finding(symptom, detail, evidence, severity))
    if not run.probes:
        add('no_likeness_probes', 'no likeness probes; turn on probe_every with face_refs/body_refs', {}, 'info')
    points = [p for p in run.probes if p.scale == 'norm' and p.combined is not None]
    if any(p.scale == 'raw' for p in run.probes):
        add('raw_score_scale', 'Raw likeness scores: normalized score thresholds were skipped.', {}, 'info')
    best = recorded_best_point(run)
    if points and best and best.scale == 'norm' and best.combined is not None:
        last = points[-1]
        if best.combined < NO_LIKENESS:
            add('no_likeness', 'Likeness remained low.', {'best': best.combined})
        if len(points) >= 3 and best in points and points.index(best) >= (len(points) - 1) * (1 - RECENT_FRACTION) and last.combined > points[-3].combined:
            add('slow_likeness', 'Likeness was still rising at the last probe.', {'last': last.combined})
        if best.step < run.probes[-1].step * EARLY_FRACTION and last.combined <= best.combined - PEAK_DROP:
            add('peaked_early', 'Likeness peaked well before the final probe.', {'best_step': best.step, 'last_step': last.step})
    jumps = [abs(a.combined - b.combined) for a, b in zip(points, points[1:])]
    # ('signals' names which numbers showed a flaw: lineage only calls it gone when another run measured the same)
    signals = [name for name, seeds in (('face_spread', 'face_seeds'), ('body_spread', 'body_seeds')) if any(
        len(s := getattr(p, seeds)) > 1 and max(s) - min(s) > UNSTABLE_SPREAD for p in points)]
    signals += ['jumps'] if jumps and median(jumps) > UNSTABLE_JUMP else []
    if signals:
        add('likeness_unstable', 'Probe scores vary sharply.', {'signals': signals})
    # (step 0 is the base model without the LoRA)
    signals = ['bodies'] if sum(p.step > 0 and (p.body_missing or 0) > 0 for p in run.probes) >= 2 else []
    if best and best.kept_share is not None and best.kept_share < KEPT_SHARE:
        signals.append('kept')
    if best and best.drift_share is not None and best.drift_share >= DRIFT_SHARE:
        signals.append('drift')
    if signals:
        add('lost_framing', 'Body probes were missing or prompt checks drifted.', {'signals': signals})
    if memorized := _memorized(run):
        findings.append(memorized)
    optimizer = str(run.config.get('optimizer', '')).lower()
    if optimizer.startswith(('automagic', 'keel')) and run.lr_series and sum(v < COLLAPSED_LR for _, v in run.lr_series) > len(run.lr_series) / 2:
        add('lr_collapsed', 'Automagic learning rate was below 1e-5 for most logged steps.', {})
    signals = ['loss'] if any(not math.isfinite(v) or v > DIVERGED_LOSS for _, v in run.loss_series) else []
    if any(DIVERGED_LINE.search(line) and DIVERGED_NOTICE not in line for line in run.errors):
        signals.append('log')
    if (_number(run.status.get('skipped_steps')) or 0) > 0:
        signals.append('status')
    if signals:
        add('nan_or_diverged', 'The log indicates a non-finite or divergent loss.', {'signals': signals}, 'bad')
    signals = ['log'] if any(OOM_LINE.search(line) for line in run.errors) else []
    if OOM_LINE.search(json.dumps(run.status, default=str)):
        signals.append('status')
    if signals:
        add('out_of_memory', 'The log or the run status reports an out-of-memory error.', {'signals': signals}, 'bad')
    return findings

# Findings that make sense on a run that is still going (the full diagnosis covers a finished run).
LIVE_SYMPTOMS = ('peaked_early', 'nan_or_diverged', 'out_of_memory', 'lr_collapsed')
# Probes after the best before "peaked and falling" is said on a running run.
LIVE_MIN_PROBES_AFTER_PEAK = 2
# Logged learning rates needed before lr_collapsed is reported on a running run (too early otherwise).
LIVE_MIN_LR_VALUES = 20


def _live_single(run: Run) -> list[Finding]:
    findings = [f for f in detect(run) if f.symptom in LIVE_SYMPTOMS and f.symptom != 'peaked_early'
                and not (f.symptom == 'lr_collapsed' and len(run.lr_series) < LIVE_MIN_LR_VALUES)]
    points = [p for p in run.probes if p.scale == 'norm' and p.combined is not None]
    best = recorded_best_point(run)
    if points and best and best.scale == 'norm' and best.combined is not None and best in points:
        after = points[points.index(best) + 1:]
        drop = best.combined - points[-1].combined
        if len(after) >= LIVE_MIN_PROBES_AFTER_PEAK and drop >= PEAK_DROP:
            findings.append(Finding('peaked_early', f'Likeness peaked at step {best.step} and has dropped {drop:.0f} points since.',
                                    {'best_step': best.step, 'last_step': points[-1].step, 'drop': drop}, 'warn'))
    return findings


def live_findings(run: Run) -> list[Finding]:
    """Warnings from the data of a run that is still going; [] for a finished run. Same racer handling as detect."""
    if run.finished:
        return []
    racers = {p.racer for p in run.probes if p.racer}
    if not racers:
        return _live_single(run)
    return _race_findings(run, racers, _live_single)


def _float(value):
    try:
        return None if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        return None


def _reader(config: dict):
    """get(key): the run config's value, else the trainer's default."""
    return lambda key: config[key] if config.get(key) is not None else DEFAULTS.get(key)


def lr_at_alpha_rank(config: dict) -> float | None:
    """The learning rate a run config acts like at alpha = rank (RulZ AI Trainer's convention, scale 1):
    learning_rate x alpha / rank. Mirrors lr_at_alpha_rank in the trainer's config.py. With lr_alpha_scale on (and
    alpha differing from rank) the run trained at learning_rate x rank / alpha, so the entered rate is the one. None
    where it does not apply: a fine-tune, LoKr / OFT, a missing rank, and an optimizer that sets its own rate."""
    get = _reader(config)
    rank, alpha, lr = _float(get('lora_rank')), _float(get('lora_alpha')), _float(get('learning_rate'))
    if str(get('network_type')).lower() != 'lora' or get('finetune') or not rank or rank <= 0 or alpha is None or lr is None:
        return None
    name, lr = _trained_rate(config)
    if name in SELF_SETTING_RATE or lr is None:
        return None
    if alpha_scale_factor(config) != 1.0:
        return lr  # lr_alpha_scale: the entered rate is the alpha = rank rate
    return lr * alpha / rank


def alpha_scale_factor(config: dict) -> float:
    """rank / alpha when the run had lr_alpha_scale on and it applied (a plain LoRA with alpha not equal to rank, trained
    by an optimizer that takes the rate as set), else 1. Mirrors alpha_lr_factor in the trainer's config.py. The
    Optimizer never turns it on itself."""
    get = _reader(config)
    rank, alpha = _float(get('lora_rank')), _float(get('lora_alpha'))
    if not get('lr_alpha_scale') or str(get('network_type')).lower() != 'lora' or get('finetune'):
        return 1.0
    if not rank or rank <= 0 or not alpha or alpha <= 0 or abs(alpha - rank) <= 1e-9:
        return 1.0
    return 1.0 if _trained_rate(config)[0] in SELF_SETTING_RATE else rank / alpha


def _trained_rate(config: dict) -> tuple[str, float | None]:
    """The optimizer and learning rate a run trains with, as the trainer's effective_optimizer: isolation (DOP) trains
    an Automagic or Keel pick with AdamW (unless isolation_keep_optimizer is on), at the learning rate when it is AdamW-sized (above 1e-6, at most 1e-3),
    else 2e-4."""
    get = _reader(config)
    name, lr = str(get('optimizer')).lower(), _float(get('learning_rate'))
    name = REMOVED_OPTIMIZERS.get(name, name)
    if get('isolation') and (_float(get('dop_weight')) or 0) > 0 and name in AUTOMAGIC \
            and not get('isolation_keep_optimizer'):
        name, lr = 'adamw', (lr if lr is not None and 1e-6 < lr <= 1e-3 else 2e-4)
    return name, lr


def alpha_findings(run: Run, k: Knowledge | None) -> list[Finding]:
    """When a LoRA run's alpha differs from its rank, show the learning rate at alpha = rank, and warn when it is more
    than 3x above or below this model's recommendation. Empty when alpha equals rank or the rate does not apply."""
    config = run.config
    equivalent = lr_at_alpha_rank(config)
    rank = _float(config.get('lora_rank', DEFAULTS['lora_rank']))
    alpha = _float(config.get('lora_alpha', DEFAULTS['lora_alpha']))
    if equivalent is None or not rank or alpha is None or abs(alpha - rank) <= 1e-9:
        return []
    name, rate = _trained_rate(config)  # (isolation trains an Automagic / Keel pick with AdamW at its own rate)
    swapped = name != str(config.get('optimizer', DEFAULTS.get('optimizer'))).lower()
    factor = alpha_scale_factor(config)
    text = (f'alpha {alpha:g} at rank {rank:g} scales each update by {alpha / rank:.3g}: '
            + ("AdamW's learning rate under isolation " if swapped else 'learning rate ')
            + (f'{rate:.1e} acts like {equivalent:.1e} at alpha = rank.' if factor == 1.0 else
               f'{rate:.1e} was scaled by x{factor:g} (Scale LR to alpha = rank) and trained at {rate * factor:.1e}, '
               f'so it acts like {equivalent:.1e} at alpha = rank.'))
    evidence = {'lr_at_alpha_rank': equivalent, 'alpha': alpha, 'rank': rank}
    model = run.arch or config.get('model_arch')
    recommended = None
    if k is not None and model in k.models:
        try:
            choice = recommend(k, model, None, Goals()).choices.get('learning_rate')
            recommended = _float(choice.value) if choice else None
        except Exception:  # noqa: BLE001  a knowledge problem must not hide the run's findings
            recommended = None
    if recommended and recommended > 0 and equivalent > 0:
        evidence['recommended'] = recommended
        ratio = equivalent / recommended
        if ratio > ALPHA_LR_WARN_FACTOR:
            return [Finding('alpha_lr_off', f'{text} That is {ratio:.1f}x above the recommended {recommended:.1e}.', evidence, 'warn')]
        if ratio < 1 / ALPHA_LR_WARN_FACTOR:
            return [Finding('alpha_lr_off', f'{text} That is {1 / ratio:.1f}x below the recommended {recommended:.1e}.', evidence, 'warn')]
        text += f' Recommended {recommended:.1e}: within 3x.'
    return [Finding('alpha_lr', text, evidence, 'info')]


def _refused(fix: Fix, model_id: str, config: dict) -> bool:
    """Whether the fix turns on a setting the trainer refuses for this model, or isolation on a run with clips."""
    for key, setting in fix.set.items():
        if setting.value and (model_id in REFUSED.get(key, ()) or
                              (key == 'isolation' and (_float(config.get('train_frames')) or 0) > 1)):
            return True
    return False


def propose(k: Knowledge, model_id: str, symptoms: list[str], config: dict | None = None) -> list[Proposal]:
    """The fixes for the symptoms, the model's own first. config: the run's (some fixes do not fit every run)."""
    result = []
    first = {}
    for flaws in (k.models[model_id].flaws, k.general_flaws):
        for flaw in flaws:
            if flaw.symptom in symptoms:
                for fix in flaw.fixes:
                    if _refused(fix, model_id, config or {}):
                        continue
                    overlap = next((first[key] for key in fix.set if key in first), None)
                    result.append(Proposal(flaw.symptom, fix, overlap,
                                           k.models[model_id].steps.get('round_to')))
                    for key in fix.set:
                        first.setdefault(key, len(result) - 1)
    return result


def next_config(run: Run, proposals: list[Proposal], chosen: list[int]) -> dict:
    config = dict(run.config)
    for key in ('resume_state', 'resume_force', 'finetune_resume'):  # a next config starts fresh, not from this run's state
        config.pop(key, None)
    applied = set()
    for index in chosen:
        if not 0 <= index < len(proposals):
            continue
        for key, setting in proposals[index].fix.set.items():
            if key not in applied:
                old = config.get(key)
                config[key] = apply_operation(old, setting.value, setting.op, key)
                quantum = proposals[index].step_round_to
                if key == 'steps' and setting.op and isinstance(quantum, (int, float)) and quantum > 0:
                    config[key] = int(math.floor(config[key] / quantum + 0.5) * quantum)
                applied.add(key)
    name = str(config.get('job_name') or run.job)
    match = re.search(r'_v(\d+)$', name)
    config['job_name'] = name[:match.start()] + f'_v{int(match.group(1)) + 1}' if match else name + '_v2'
    return config
