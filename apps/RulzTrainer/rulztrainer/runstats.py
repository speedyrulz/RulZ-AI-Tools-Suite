"""Statistics for comparing finished training runs (the Experiments panel).

The run is the statistical unit, never the probe seed: the probe seeds of one run share that run's weights, so
pooling them overstates how sure a comparison is. Each run is reduced to one score, the runs of an arm (one
configuration, several training seeds) are summarised, and two arms are compared with Welch's t-test.

    run_series(record, job_dir, metric)   one value per probe step on the 0-100 scale, not smoothed
    run_score(record, job_dir, ...)       one number per run (mean / best / final from a start step on) plus checks
    arm_summary(scores)                   n, mean, sd and a 95% t-interval
    compare(a_scores, b_scores, ...)      Welch difference b - a, interval, paired-by-seed result, runs needed
    runs_needed(sd, gap)                  runs per arm that catch a gap
    config_hash / pool                    group runs that have the same settings
    verdict(cmp, a_name, b_name)          the comparison as one plain sentence

Pure Python (no scipy, no torch): the t distribution comes from likeness_stats.t_sf.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

from . import configdiff
from .likeness_stats import mean_sd, t_sf

# Settings that only change what is logged or saved, not the training, so runs differing in them still pool.
# Kept short and conservative: a key left out of this list only splits pools, which is safe; a key wrongly in it
# would mix runs that were trained differently.
IGNORE_KEYS = (
    "seed",  # the arms differ by configuration, the runs inside an arm by this
    "job_name",  # a label
    "experiment", "experiment_arm",  # which experiment and arm a run belongs to
    "output_dir",  # where the files go
    # resume_state / resume_from are NOT ignored: they set the starting weights (and optimizer state), so a resumed
    # run is not a repeat of a fresh one
    "save_every", "keep_checkpoints",  # when step checkpoints are written and how many stay
    "save_state", "save_state_every", "keep_states",  # the training-state saves (resume points)
    "sample_every", "sample_before_training",  # when pictures are rendered for the user
    "run_report",  # a summary picture after the run
)
# probe_every, probe_seeds and the other probe settings are NOT ignored: probe decisions (best, stop, lr control)
# can steer a run, and probe_seeds changes how noisy its score is.

GAPS = (3, 5, 8)  # points: the gaps compare() answers runs_needed for
_METRIC_KEYS = {"combined": "combined", "face": "face_norm", "body": "body_norm", "gold": "gold_norm"}
_COPY_MARGIN = 0.1  # copycheck.COPY_MARGIN (copycheck imports torch, so its formula is copied below)
_COPY_MAX_DEFAULT = 0.5  # TrainConfig.copy_max


# ----------------------------------------------------------------------------------------------- t distribution

def t_ppf(p: float, df: float) -> float:
    """The inverse of Student's t distribution: the t with P(T <= t) = p, found by bisection on t_sf."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be between 0 and 1")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    target = 1.0 - p  # find t > 0 with t_sf(t) == target
    lo, hi = 0.0, 1.0
    while t_sf(hi, df) > target:
        lo, hi = hi, hi * 2.0
        if hi > 1e12:
            break
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_sf(mid, df) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return (lo + hi) / 2.0


def _interval(mean: float, se: float, df: float, confidence: float = 0.95) -> tuple[float, float]:
    half = t_ppf(1.0 - (1.0 - confidence) / 2.0, df) * se
    return mean - half, mean + half


# -------------------------------------------------------------------------------------------- one run's numbers

def _likeness_rows(job_dir) -> list[dict]:
    """likeness.jsonl's rows by step, a step seen twice (the step-0 probe) keeping the later row; [] when the file
    is missing or unreadable."""
    if job_dir is None:
        return []
    path = Path(job_dir) / "likeness.jsonl"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    by_step: dict[int, dict] = {}
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("step"), (int, float)):
            by_step[int(row["step"])] = row
    return [by_step[s] for s in sorted(by_step)]


def _is_race(record: dict) -> bool:
    return bool((record.get("config") or {}).get("race") or (record.get("config_all") or {}).get("race"))


def _history_series(record: dict, metric: str) -> tuple[list[tuple[int, float]], str]:
    """The series from the history record: rebuilt unsmoothed from probe_raw with the run's own logged scale (the
    way history.rescore does, with probe_ema 0), else the record's smoothed probes[metric]."""
    cfg_all = record.get("config_all") or {}
    cfg = record.get("config") or {}

    def setting(key, default):
        for src in (cfg_all, cfg):
            if src.get(key) is not None:
                return float(src[key])
        return default

    raw = record.get("probe_raw") or {}
    rows = raw.get("records") or []
    # rebuilding needs the run's logged scale (its floors and reference levels); without one, rescore() would put
    # every probe at the bottom of the scale, so a record without it uses its smoothed series instead
    if rows and metric in ("combined", "face", "body") and any(r.get("scale") for r in rows):
        try:
            from .history import rescore
            from .likeness import BODY_CURVE_DEFAULT, BODY_SPAN_DEFAULT, FACE_CURVE_DEFAULT, FACE_SPAN_DEFAULT

            scale = next((r["scale"] for r in rows if r.get("scale")), None) or {}
            span, curve = scale.get("span") or {}, scale.get("curve") or {}
            plain = dict(record)
            plain["config"] = {**cfg, "probe_ema": 0.0}  # rescore reads the smoothing from here: none
            series = rescore(
                plain,
                float(span.get("face", setting("face_scale_span", FACE_SPAN_DEFAULT))),
                float(curve.get("face", setting("face_scale_curve", FACE_CURVE_DEFAULT))),
                float(span.get("body", setting("body_scale_span", BODY_SPAN_DEFAULT))),
                float(curve.get("body", setting("body_scale_curve", BODY_CURVE_DEFAULT))),
                setting("face_weight", 0.7), setting("body_weight", 0.3))
            pts = [(int(s), float(v)) for s, v in ((series or {}).get(metric) or [])]
            if pts:
                return pts, "history"
        except Exception:  # noqa: BLE001 - any trouble rebuilding: use the smoothed series
            pass
    smoothed = (record.get("probes") or {}).get(metric) or []
    pts = [(int(s), float(v)) for s, v in smoothed if v is not None]
    return (pts, "history-smoothed") if pts else ([], "none")


def run_series(record: dict, job_dir=None, metric: str = "combined") -> tuple[list[tuple[int, float]], str]:
    """One value per probe step on the 0-100 scale, not smoothed, and where it came from: "likeness" (the run's
    likeness.jsonl, the normalised per-probe value), "history" (rebuilt from the record's probe_raw with the run's
    own scale), "history-smoothed" (the record's smoothed series, when nothing better exists), "race" (a race run
    has no single configuration: no values) or "none". The gold face is only in likeness.jsonl."""
    if metric not in _METRIC_KEYS:
        raise ValueError(f"metric must be one of {sorted(_METRIC_KEYS)}")
    if _is_race(record):
        return [], "race"
    key = _METRIC_KEYS[metric]
    pts = [(int(r["step"]), float(r[key])) for r in _likeness_rows(job_dir) if r.get(key) is not None]
    if pts:
        return pts, "likeness"
    if metric == "gold":
        return [], "none"
    return _history_series(record, metric)


def copy_limit(copy_max: float, baseline: float | None) -> float:
    """The copy score above which a picture copies a photo (copycheck.copy_limit, copied here because copycheck
    imports torch): copy_max, raised to the photos' own typical best match plus 0.1 when they match that closely."""
    return copy_max if baseline is None else max(copy_max, baseline + _COPY_MARGIN)


def _total_steps(record: dict, points) -> float:
    cfg = record.get("config_all") or {}
    total = record.get("total") or cfg.get("steps") or (record.get("config") or {}).get("steps")
    if total:
        return float(total)
    return float(max((s for s, _ in points), default=0))


def run_score(record: dict, job_dir=None, metric: str = "combined", start="half", how: str = "mean") -> dict | None:
    """One run's score: the mean ("mean"), highest ("best") or last ("final") of its probe values from step `start`
    on ("half": steps at or past half the run's total steps, or an int step). Returns {"score", "n_probes",
    "source", "copy_over" (likeness rows from start on whose copy score is above the run's copy limit), "kept_share"
    (the last row's prompt-check kept share, or None)}; None when there are no values from start on."""
    if how not in ("mean", "best", "final"):
        raise ValueError("how must be mean, best or final")
    points, source = run_series(record, job_dir, metric)
    if not points:
        return None
    first = _total_steps(record, points) / 2.0 if start == "half" else float(start)
    values = [v for s, v in points if s >= first]
    if not values:
        return None
    score = sum(values) / len(values) if how == "mean" else max(values) if how == "best" else values[-1]
    copy_over, kept_share = 0, None
    if source == "likeness":
        rows = [r for r in _likeness_rows(job_dir) if r["step"] >= first]
        cfg = {**(record.get("config") or {}), **(record.get("config_all") or {})}
        copy_max = float(cfg.get("copy_max") if cfg.get("copy_max") is not None else _COPY_MAX_DEFAULT)
        baselines = [r["copy_baseline"] for r in _likeness_rows(job_dir) if r.get("copy_baseline") is not None]
        limit = copy_limit(copy_max, baselines[-1] if baselines else None)
        copy_over = sum(1 for r in rows if r.get("copy") is not None and r["copy"] > limit)
        check = rows[-1].get("prompt_check") if rows else None
        if isinstance(check, dict) and check.get("kept_share") is not None:
            kept_share = float(check["kept_share"])
    return {"score": score, "n_probes": len(values), "source": source, "copy_over": copy_over,
            "kept_share": kept_share}


# ------------------------------------------------------------------------------------------ arms and comparison

def arm_summary(scores) -> dict:
    """An arm's run scores: {"n", "mean", "sd", "ci_low", "ci_high"}, the interval a 95% two-sided t-interval of the
    mean. With one run sd and the interval are None; with none the mean is too."""
    vals = [float(x) for x in scores or [] if x is not None]
    n = len(vals)
    mean, sd = mean_sd(vals)
    out = {"n": n, "mean": mean, "sd": sd, "ci_low": None, "ci_high": None}
    if n >= 2:
        out["ci_low"], out["ci_high"] = _interval(mean, sd / math.sqrt(n), n - 1)
    return out


def runs_needed(sd: float, gap: float, confidence: float = 0.95, power: float = 0.8) -> int:
    """Runs per arm that a two-sided test at `confidence` needs to catch a true gap of `gap` points with probability
    `power`: ceil(2 ((z_{1-a/2} + z_power) sd / gap)^2), at least 2."""
    if sd is None or gap is None or gap <= 0:
        return 2
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0) + NormalDist().inv_cdf(power)
    return max(2, math.ceil(2.0 * (z * sd / gap) ** 2 - 1e-12))


def _paired(a_scores, b_scores, a_seeds, b_seeds) -> dict | None:
    """Runs of the two arms that share a training seed, compared seed by seed (b - a); None below 2 shared seeds."""
    if not a_seeds or not b_seeds:
        return None
    a_by, b_by = {}, {}
    for seed, score in zip(a_seeds, a_scores):
        if seed is not None and score is not None:  # an unknown seed or score pairs with nothing
            a_by.setdefault(seed, score)
    for seed, score in zip(b_seeds, b_scores):
        if seed is not None and score is not None:
            b_by.setdefault(seed, score)
    shared = [s for s in a_by if s in b_by]
    if len(shared) < 2:
        return None
    diffs = [float(b_by[s]) - float(a_by[s]) for s in shared]
    n = len(diffs)
    mean, sd = mean_sd(diffs)
    se = sd / math.sqrt(n)
    low, high = _interval(mean, se, n - 1) if se > 0 else (mean, mean)
    return {"n": n, "diff": mean, "ci_low": low, "ci_high": high}


def compare(a_scores, b_scores, a_seeds=None, b_seeds=None) -> dict:
    """Arm B against arm A, by run: the Welch difference b - a ("diff"), its 95% interval ("ci_low", "ci_high"),
    the Welch-Satterthwaite "df", "pooled_sd" (the within-arm spread), "paired" (by shared training seeds, when both
    seed lists are given and share at least 2; else None), "settled" (the interval excludes 0) and "runs_needed"
    ({gap: runs per arm} for 3, 5 and 8 points). With fewer than 2 runs in an arm the interval, df and pooled_sd are
    None and settled is False."""
    a = arm_summary(a_scores)
    b = arm_summary(b_scores)
    out = {"a": a, "b": b, "n_a": a["n"], "n_b": b["n"], "diff": None, "ci_low": None, "ci_high": None, "df": None,
           "se": None, "pooled_sd": None, "paired": None, "settled": False, "runs_needed": {}}
    if a["n"] and b["n"]:
        out["diff"] = b["mean"] - a["mean"]
    if a["n"] >= 2 and b["n"] >= 2:
        va, vb = a["sd"] ** 2 / a["n"], b["sd"] ** 2 / b["n"]
        se = math.sqrt(va + vb)
        out["se"] = se
        out["pooled_sd"] = math.sqrt(((a["n"] - 1) * a["sd"] ** 2 + (b["n"] - 1) * b["sd"] ** 2)
                                     / (a["n"] + b["n"] - 2))
        if se > 0:
            df = (va + vb) ** 2 / (va * va / (a["n"] - 1) + vb * vb / (b["n"] - 1))
            out["df"] = df
            out["ci_low"], out["ci_high"] = _interval(out["diff"], se, df)
        else:  # no spread in either arm: the difference is exact
            out["df"] = a["n"] + b["n"] - 2
            out["ci_low"] = out["ci_high"] = out["diff"]
        out["settled"] = out["ci_low"] > 0 or out["ci_high"] < 0
        out["runs_needed"] = {g: runs_needed(out["pooled_sd"], g) for g in GAPS}
    out["paired"] = _paired(list(a_scores or []), list(b_scores or []), a_seeds, b_seeds)
    return out


# ---------------------------------------------------------------------------------------------- pooling by config

def config_hash(config_all: dict, ignore=IGNORE_KEYS) -> str:
    """A stable sha1 of a full config for pooling runs with the same settings: the ignored keys dropped, numbers
    normalised (1e-4 == 0.0001, 2 == 2.0, configdiff.normalize), keys sorted."""
    kept = {k: configdiff.normalize(v) for k, v in (config_all or {}).items() if k not in set(ignore)}
    text = json.dumps(kept, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def pool(records, target_hash: str) -> list[dict]:
    """The history records whose config_all hashes to target_hash; records without a config_all are skipped."""
    out = []
    for rec in records or []:
        cfg = rec.get("config_all")
        if isinstance(cfg, dict) and cfg and config_hash(cfg) == target_hash:
            out.append(rec)
    return out


# --------------------------------------------------------------------------------------------------- the verdict

def _pts(x: float) -> str:
    text = f"{x:.1f}"
    return "0.0" if text == "-0.0" else text


def verdict(cmp: dict, a_name: str, b_name: str, gap=None) -> str:
    """The comparison as one plain sentence: who is ahead by how many points, the 95% interval, whether it is
    settled and, when not, how many more runs per arm would settle `gap` points (default: the observed gap, rounded
    to a whole point, at least 1)."""
    if cmp.get("ci_low") is None or cmp.get("diff") is None:
        return "Not enough runs: each arm needs at least 2."
    diff = cmp["diff"]
    if round(diff, 1) == 0:
        lead = f"{a_name} and {b_name} are level"
    elif diff > 0:
        lead = f"{b_name} is ahead of {a_name} by {_pts(diff)} points"
    else:
        lead = f"{a_name} is ahead of {b_name} by {_pts(-diff)} points"
    interval = f"(95% interval {_pts(cmp['ci_low'])} to {_pts(cmp['ci_high'])})"
    if cmp.get("settled"):
        return f"{lead} {interval}: settled, the interval excludes 0."
    gap = gap if gap is not None else max(1, round(abs(diff)))
    need = runs_needed(cmp.get("pooled_sd"), gap)
    more = need - min(cmp.get("n_a") or 0, cmp.get("n_b") or 0)
    label = f"{gap:g}-point"
    if more > 0:
        return (f"{lead} {interval}: not settled. About {more} more runs per arm would give a good chance (80%) "
                f"of settling a {label} gap, if the gap is real.")
    return (f"{lead} {interval}: not settled. There are already enough runs for a good chance (80%) of settling "
            f"a {label} gap, so the true gap may well be smaller than that.")
