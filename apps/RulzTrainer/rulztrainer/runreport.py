"""Run report: one summary picture and a longer PDF of a training run, from what its job folder holds.

    python -m rulztrainer.runreport output/<job>          # both files into output/<job>/report/
    python -m rulztrainer.runreport output/<job> --pdf    # the PDF alone

`run_report: true` writes both when a training ends; the Previous Runs tab writes them for an earlier run whose job
folder is still there. Everything is read from files the run already wrote (config.yaml, status.json, likeness.jsonl,
probes/, training_maps/, region_sweep.jsonl, block_audit.jsonl, the dataset folders), so a report can be made long after the run and
nothing here touches a model or a GPU. A part whose files are missing is left out; the report never fails a run.

The summary picture (<job>_report.png) shows the settings, the scores over the run, the probe renders at a handful of
points with the best checkpoint's row marked and the top-scoring render of every row outlined, a race's outcome,
examples of the dataset and the training maps. The PDF (<job>_report.pdf) has the same and more: every changed
setting, every probe step's renders with their scores, the loss, the region sweeps, the block audit, the dataset and its
captions, the maps at three points of the run, the saved files and the log's warnings.

Needs matplotlib (requirements.txt). The pictures in a report are the run's own: dataset photos and probe renders. It
is written next to the run and sent nowhere.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import clarity as CL
from . import combined as CB
from .caption_text import read_caption_text
from .history import kept_probes
from .history import probe_racer as _probe_racer
from .pictures import IMAGE_EXTS, on_threads, skipped, to_rgb, without_originals
from .runstats import copy_limit
from . import atomic, regionsweep, regionwatch

INK, MUTED, FAINT, GRID, SURFACE, CARD = "#1a1a19", "#6b6a63", "#9b9a92", "#e4e3dd", "#f4f3ef", "#ffffff"
BAND, BAND_INK, BAND_MUTED = "#1f2937", "#ffffff", "#b6c0cf"
BLUE, ORANGE, AQUA, YELLOW, GOLD, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#c98500", "#c9413f"
SWEEP_COLORS = {"face": "#FF3B30", "hair": "#b87400", "skin": "#d64570", "clothes": "#357ac2",
                "background": "#16865d", "subject": INK}
PROBE_RE = re.compile(r"^(?:(?P<racer>.+)_)?step(?P<step>\d{6})_(?:(?P<person>[A-Za-z0-9]+)_)?(?P<kind>face|body|check-[^_]+)_(?P<seed>\d+)\.(?:png|jpg|jpeg|webp)$")
# the settings the summary lists, in this order: (label, config key or a function of the config)
SUMMARY_KEYS = (
    ("Network", lambda c: _network(c)), ("Optimizer", "optimizer"), ("Learning rate", lambda c: _learning_rate(c)),
    ("Steps", "steps"), ("Batch size", "batch_size"), ("Resolution", lambda c: _resolution(c)),
    ("Trigger word", "trigger_word"), ("Seed", "seed"), ("Noise levels", "timestep_sampling"),
    ("Caption dropout", "caption_dropout"), ("Weight average (EMA)", "lora_ema"),
    ("Probes", lambda c: f"every {c.get('probe_every')} {c.get('probe_every_unit') or c.get('every_unit') or 'steps'}, {c.get('probe_seeds')} seeds" if c.get("probe_every") else "off"),
)
SWITCHES = (  # settings worth naming on the summary when they are on
    ("race", "configuration race"), ("region_watch", "region watch"), ("region_steer", "region steering"),
    ("region_class_weights", "region class weights"), ("holdout_images", "held-out photos"), ("holdout_percent", "held-out photos (percent)"),
    ("training_maps", "training maps"), ("likeness_curriculum", "face / body curriculum"),
    ("likeness_lr_control", "likeness lr control"), ("likeness_track_best", "best checkpoint kept"),
    ("region_weights", "region-weighted loss"), ("element_boost", "element boost"), ("loss_watch", "loss watch"), ("per_image_lr", "per-image lr"),
    ("isolation", "LoRA Isolation"), ("finetune", "full fine-tune"), ("dora", "DoRA"),
    ("block_audit_every", "block audit"), ("resolution_shift", "resolution shift"),
    ("weight_noise", "weight noise"), ("cep_gamma", "caption embedding noise"), ("module_dropout", "module dropout"), ("automagic_lr_reset", "LR reset at Max lr"),
    ("automagic_taper", "late lr taper"),
)


class ReportError(RuntimeError):
    """The report cannot be made at all (no such folder, no matplotlib)."""


@dataclass
class Run:
    job_dir: Path
    root: Path
    cfg: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    probes: list = field(default_factory=list)  # likeness.jsonl's records, oldest first
    images: dict = field(default_factory=dict)  # (racer, step, kind) -> {seed: Path}
    person_images: dict = field(default_factory=dict)  # per-person likeness: (person, step, kind) -> {seed: Path}
    sweeps: list = field(default_factory=list)
    race_sweeps: list = field(default_factory=list)
    watch: dict = field(default_factory=dict)
    audits: list = field(default_factory=list)  # block_audit.jsonl's rows, oldest first (blockaudit.py)
    maps: dict = field(default_factory=dict)  # {"pictures": [...], "rows": [...], "dir": Path}
    dataset: list = field(default_factory=list)  # image paths
    lr: list = field(default_factory=list)  # [(step, lr)] from the log
    notes: list = field(default_factory=list)  # the log's warnings and errors
    started: str = ""
    racer_of: dict = field(default_factory=dict, repr=False)  # id(probe record) -> its racer (probe_racer)

    @property
    def job(self) -> str:
        return str(self.cfg.get("job_name") or self.job_dir.name)


# ---------------------------------------------------------------- reading a run


def _json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _jsonl(path: Path) -> list:
    out = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def _log_lines(job_dir: Path):
    """The lines of the run's logs, oldest log first: train.log holds only what came after the last start; a run
    carried on in its folder has the ones before as train_segment<N>.log and train_oom<N>.log (webui.keep_earlier_logs,
    oom_recovery.keep_logs)."""
    earlier = []
    for path in job_dir.glob("train_*.log"):
        m = re.fullmatch(r"train_(?:segment|oom)(\d+)\.log", path.name)
        if m:
            try:
                earlier.append((path.stat().st_mtime, int(m[1]), path))
            except OSError:
                pass
    for path in [p for *_, p in sorted(earlier)] + [job_dir / "train.log"]:
        try:
            yield from path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            pass


def _resolve(root: Path, value) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else root / p


def dataset_rows(cfg: dict) -> list[dict]:
    """The run's datasets as TrainConfig.dataset_specs reads them: the datasets entries, else dataset_dir alone."""
    rows = cfg.get("datasets") or [str(cfg.get("dataset_dir") or "").strip()]
    return [d for d in (r if isinstance(r, dict) else {"path": r} for r in rows) if d.get("path")]


def dataset_images(root: Path, cfg: dict, limit: int = 4000) -> list[Path]:
    """The pictures that train: sub-folders included, without the folders and control pictures the trainer leaves out
    (dataset.scan_dataset)."""
    out = []
    for row in dataset_rows(cfg):
        folder = _resolve(root, row["path"])
        control = folder / str(row["control_dir"]).strip() if str(row.get("control_dir") or "").strip() else None
        try:
            out += without_originals(sorted(
                p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and not skipped(p, folder)
                and (control is None or control not in p.parents)))[:limit]
        except OSError:
            pass
    return out


def probe_images(folder: Path, per_person: bool = False) -> dict:
    """The probe renders of a folder: {(racer, step, kind): {seed: path}}; with per_person the renders of a per-person
    run instead, {(person, step, kind): {seed: path}} (the ordinary ones leave those out, so a report of an old run
    reads exactly as before)."""
    out: dict = {}
    try:
        names = sorted(p.name for p in folder.iterdir())
    except OSError:
        return out
    for name in names:
        m = PROBE_RE.match(name)
        if m and bool(m["person"]) == per_person:
            out.setdefault(((m["person"] if per_person else m["racer"]) or "", int(m["step"]), m["kind"]),
                           {})[int(m["seed"])] = folder / name
    return out


def load(job_dir, root=None) -> Run:
    """Everything a report shows, read from a job folder. root: the folder the config's relative paths start from
    (the install; by default two levels above the job folder, where output/<job> sits)."""
    job_dir = Path(job_dir)
    if not job_dir.is_dir():
        raise ReportError(f"No job folder at {job_dir}")
    root = Path(root) if root else job_dir.resolve().parent.parent
    run = Run(job_dir, root)
    try:
        import yaml

        run.cfg = yaml.safe_load((job_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001  (no config, or no PyYAML: the report goes on without the settings)
        run.cfg = {}
    run.status = _json(job_dir / "status.json", {})
    run.probes = _jsonl(job_dir / "likeness.jsonl") or list(run.status.get("probes") or [])
    run.probes = CL.merged_records(job_dir, run.probes)  # (a finished run measured later: clarity.jsonl)
    run.images = probe_images(job_dir / "probes")
    run.person_images = probe_images(job_dir / "probes", per_person=True)
    run.sweeps = [r for r in _jsonl(job_dir / "region_sweep.jsonl") if isinstance(r, dict) and not r.get("first")]
    configs = (run.status.get("region_sweep_race") or {}).get("configs") or []
    races = []
    for path in job_dir.glob("region_sweep.race*.jsonl"):
        match = re.fullmatch(r"region_sweep\.race(\d+)\.jsonl", path.name)
        if match:
            races.append((int(match.group(1)), path))
    for index, path in sorted(races):  # by the integer index: race10 after race2
        info = next((c for c in configs if c.get("index") == index), {})
        rows = [r for r in _jsonl(path) if isinstance(r, dict) and not r.get("first")]
        if rows:
            run.race_sweeps.append({"index": index, "config": info.get("config") or rows[-1].get("config") or
                                    f"Configuration {index}", "dropped": info.get("dropped", False),
                                    "failed": info.get("failed", False),
                                    "finished": info.get("finished", False), "rows": rows})
    if run.race_sweeps:
        eligible = [c for c in run.race_sweeps if not c["dropped"] and not c["failed"]] or run.race_sweeps
        run.sweeps = max(eligible, key=lambda c: max((r.get("step", 0) for r in c["rows"]), default=0))["rows"]
    run.watch = watch_data(job_dir)
    run.audits = [r for r in _jsonl(job_dir / "block_audit.jsonl") if isinstance(r, dict) and r.get("groups")]
    maps_dir = job_dir / "training_maps"
    meta = _json(maps_dir / "probes.json", {}) or {}
    pictures = meta.get("probes") or []
    rows = _jsonl(maps_dir / "maps.jsonl")
    if pictures and rows:
        run.maps = {"pictures": pictures, "rows": rows, "dir": maps_dir, "labels": meta.get("sigma_labels")}
    run.dataset = dataset_images(root, run.cfg)
    seen = set()
    for line in _log_lines(job_dir):
        m = re.search(r"step (\d+)/\d+ loss [\d.eE+-]+ avg [\d.eE+-]+ lr ([\d.eE+-]+)", line)
        if m:
            run.lr.append((int(m[1]), float(m[2])))
            continue
        m = re.match(r"^\S+ (WARNING|ERROR) (.*)$", line)
        if m and m[2][:60] not in seen:
            seen.add(m[2][:60])
            run.notes.append((m[1], m[2].strip()))
    rid = str(run.status.get("run_id") or "")
    m = re.search(r"(\d{8})-(\d{6})$", rid)
    if m:
        run.started = f"{m[1][:4]}-{m[1][4:6]}-{m[1][6:]} {m[2][:2]}:{m[2][2:4]}"
    else:
        try:
            run.started = time.strftime("%Y-%m-%d %H:%M", time.localtime((job_dir / "config.yaml").stat().st_mtime))
        except OSError:
            run.started = ""
    return run


# ---------------------------------------------------------------- what the run did, in words and numbers


def _num(v, digits: int = 1) -> str:
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def _short(text, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:max(1, n - 1)].rstrip() + "…"


def _value(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_value(x) for x in v) if v else "none"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_value(x)}" for k, x in v.items())
    return "(empty)" if v == "" else str(v)


def _network(c: dict) -> str:
    kind = str(c.get("network_type") or "lora")
    if c.get("finetune"):
        return "full fine-tune"
    if kind == "oft":
        return f"OFT, block {c.get('oft_block_size')}"
    if kind == "boft":
        return f"BOFT, block {c.get('oft_block_size')}, {c.get('boft_stages', 2)} stages"
    if CB.is_combined(kind):  # "OFT + LoRA, block 32, rank 16, alpha 16, rotation lr x0.5", "LoRA + LoKr, rank 16, alpha 16, LoKr factor 8"
        words = []
        if CB.has_part(kind, "oft"):
            words.append(f"block {c.get('oft_block_size')}")
        if CB.has_part(kind, "lora"):
            words += [f"rank {c.get('lora_rank')}", f"alpha {_value(c.get('lora_alpha'))}"]
        if CB.has_part(kind, "lokr"):
            words.append(f"LoKr factor {c.get('lokr_factor')}")
        ratio, lokr_ratio = c.get("oftlora_oft_lr_ratio", 1.0), c.get("combined_lokr_lr_ratio", 1.0)
        if CB.has_part(kind, "oft") and ratio not in (None, 1, 1.0):
            words.append(f"rotation lr x{_value(ratio)}")
        if CB.has_part(kind, "lokr") and lokr_ratio not in (None, 1, 1.0):
            words.append(f"LoKr lr x{_value(lokr_ratio)}")
        return f"{CB.display_name(kind)}, " + ", ".join(words)
    if kind == "psoft":
        return f"PSOFT, rank {c.get('lora_rank')}"
    if kind == "hra":
        return f"HRA, {c.get('lora_rank')} reflections (saved as a plain LoRA of rank {c.get('lora_rank')})"
    if kind == "lokr":
        return f"LoKr, factor {c.get('lokr_factor')}"
    if kind == "delora":
        return f"DeLoRA, rank {c.get('lora_rank')} (lambda {_value(c.get('delora_lambda', 15.0))}; saved as a plain LoRA)"
    from .config import alpha_equivalent_text

    equal = alpha_equivalent_text(c)
    label = {"loha": "LoHa", "glora": "GLoRA"}.get(kind, "LoRA")
    if c.get("dora"):
        label = "DoRA" if label == "LoRA" else f"{label} + DoRA"
    return (f"{label}, rank {c.get('lora_rank')} "
            f"(alpha {_value(c.get('lora_alpha'))}{'; ' + equal if equal else ''})")


def _learning_rate(c: dict) -> str:
    """The entered rate, and the rate it trained at when Scale LR to alpha = rank scaled it."""
    from .config import alpha_trained_text

    trained = alpha_trained_text(c)
    return f"{_value(c.get('learning_rate'))}{'; ' + trained if trained else ''}"


def _resolution(c: dict) -> str:
    res = c.get("resolutions") or []
    return ", ".join(f"{_value(r)} MP" for r in res) if res else f"{c.get('resolution')} px"


def model_name(run: Run) -> str:
    c = run.cfg
    for key in ("transformer_file",):
        if c.get(key):
            return Path(str(c[key])).stem
    return str(c.get("model_path") or c.get("model_arch") or "model")


def duration(seconds) -> str:
    try:
        s = int(float(seconds))
    except (TypeError, ValueError):
        return "n/a"
    h, m = divmod(s // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s % 60:02d} s"


def race_names(run: Run) -> list[str]:
    return [str(n) for n in ((run.status.get("race") or {}).get("names") or [])]


def race_winner(run: Run) -> str:
    """The race's winner as the trainer records it (status.json's race "winner", RaceSchedule.state), "" while none
    is decided and for a run without a race."""
    return str((run.status.get("race") or {}).get("winner") or "")


def probe_racer(run: Run, rec: dict) -> str:
    """The race configuration a probe record is from, named as run.images names it: "" outside a race and for the
    probes after it (the one that trained on to the end, whose renders carry no name)."""
    names = race_names(run)
    if not names:
        return ""
    key = id(rec)  # the records live in run.probes for as long as the run does; each page asks again
    if key not in run.racer_of:
        run.racer_of[key] = _probe_racer(rec, names)
    return run.racer_of[key]


def best_racers(run: Run) -> set[str]:
    """The racers (run.images' naming) whose probe records hold the run's best checkpoint: everyone outside a race;
    in a race the winner, with the probes after the race when it is the one that trained on (the race's "last"),
    and while no winner is decided the configuration of the latest probe. In a race the latest probe can be any
    configuration's, so its best is not the run's."""
    names = race_names(run)
    if not names:
        return {""}
    race = run.status.get("race") or {}
    win = race_winner(run)
    if win:
        return {win, ""} if win == race.get("last") else {win}
    return {probe_racer(run, run.probes[-1])} if run.probes else {""}


def best(run: Run) -> tuple:
    """(score, step) of the best checkpoint as the run recorded it: the latest probe record of the racers that hold
    it (best_racers), in a race the winner's own step count."""
    owners = best_racers(run)
    recs = [r for r in run.probes if probe_racer(run, r) in owners]
    if recs:
        return recs[-1].get("best"), recs[-1].get("best_step")
    race = run.status.get("race") or {}
    win = race_winner(run)
    if win and (race.get("best") or {}).get(win) is not None:  # its records fell out of status.json's last 500
        return race["best"][win], (race.get("best_step") or {}).get(win)
    like = run.status.get("likeness") or {}
    return like.get("best"), like.get("best_step")


def is_best(run: Run, racer: str, step) -> bool:
    """Is this racer's probe at `step` the best checkpoint's? (Racers share step numbers: each counts its own.)"""
    return step is not None and step == best(run)[1] and racer in best_racers(run)


def steps_shown(run: Run, n: int, racer: str = "") -> list[int]:
    """Up to n probe steps to show: the first, the last, the best checkpoint's, and the rest spread evenly."""
    have = sorted({s for (r, s, _k) in run.images if r == racer})
    if len(have) <= n:
        return have
    keep = {have[0], have[-1]}
    b = best(run)[1] if racer in best_racers(run) else None
    if b in have:
        keep.add(b)
    spread = [have[round(i * (len(have) - 1) / (n - 1))] for i in range(n)]
    for s in spread + have:
        if len(keep) >= n:
            break
        keep.add(s)
    return sorted(keep)


def record_at(run: Run, step: int, racer: str = "") -> dict:
    """The probe record of `racer` (run.images' naming) at `step`: in a race every configuration is probed at the
    same own step counts, so the step alone names one of several."""
    for r in reversed(run.probes):  # a step probed again after a resume: the later one, whose pictures these are
        if r.get("step") == step and probe_racer(run, r) == racer:
            return r
    return {}


def seed_scores(rec: dict, kind: str) -> list:
    if kind == "face":
        gold = rec.get("gold_norm_seeds") if rec.get("gold_select") else None  # (only logged otherwise)
        return list(gold or rec.get("face_norm_seeds") or rec.get("face_seeds") or [])
    if kind == "body":
        return list(rec.get("body_norm_seeds") or rec.get("body_seeds") or [])
    return []


def racers(run: Run) -> list[str]:
    return sorted({r for (r, _s, _k) in run.images if r})


def people(run: Run) -> list[str]:
    """The people of a per-person likeness run (LoRA Isolation with two or more people), in the order its latest probe
    lists them; [] for every other run (its records carry no `people`)."""
    keys: dict[str, None] = {}
    for rec in run.probes:  # every key any row held (a round can lack a person with no usable score), first seen first
        if isinstance(rec.get("people"), dict):
            keys.update((str(k), None) for k in rec["people"])
    if keys:
        keys.update((str(k), None) for k in (((run.status.get("likeness") or {}).get("people")) or {}))
    return list(keys)


def person_record(run: Run, step: int, person: str) -> dict:
    """One person's own probe record at `step` (its scores and seed lists), {} when it has none."""
    for r in reversed(run.probes):
        if r.get("step") == step and isinstance(r.get("people"), dict):
            return r["people"].get(person) or {}
    return {}


def person_best(run: Run, person: str) -> tuple:
    """(score, step) of one person's best smoothed combined score: from the status's per-person state, else the latest
    probe's own record of them."""
    state = ((run.status.get("likeness") or {}).get("people") or {}).get(person) or {}
    if state.get("best") is not None:
        return state.get("best"), state.get("best_step")
    for rec in reversed(run.probes):
        own = (rec.get("people") or {}).get(person) if isinstance(rec.get("people"), dict) else None
        if own and own.get("best") is not None:
            return own.get("best"), own.get("best_step")
    return None, None


def bleed_lines(run: Run) -> list[tuple[str, str, str]]:
    """[(pair "A > B", the latest raw percent, change since step 0 in points)] of the latest probe that has a bleed
    reading: one person's face renders scored against another's face references. Report only."""
    rec = next((r for r in reversed(run.probes) if r.get("bleed")), None)
    out = []
    for pair, v in ((rec or {}).get("bleed") or {}).items():
        v = v if isinstance(v, dict) else {"raw": v}
        raw, step0 = v.get("raw"), v.get("step0")
        a, _, b = str(pair).partition(">")
        out.append((f"{a} > {b}", "n/a" if raw is None else f"{raw:.1f}%",
                    "-" if raw is None or step0 is None else f"{raw - step0:+.1f}"))
    return out


def person_steps(run: Run, person: str, n: int) -> list[int]:
    """Up to n probe steps with this person's renders: the first, the last, their best checkpoint's, then spread."""
    have = sorted({s for (p, s, _k) in run.person_images if p == person})
    if len(have) <= n:
        return have
    if n <= 1:
        return have[-1:]
    keep = {have[0], have[-1]}
    b = person_best(run, person)[1]
    if b in have:
        keep.add(b)
    for s in [have[round(i * (len(have) - 1) / max(1, n - 1))] for i in range(n)] + have:
        if len(keep) >= n:
            break
        keep.add(s)
    return sorted(keep)


def sweep_series(rows: list, region: str, key: str) -> list[tuple[int, float]]:
    """Sweep points in percent; omit missing or invalid readings."""
    points = []
    for row in rows:
        try:
            part = row.get(key)
            value = part.get(region) if isinstance(part, dict) else None
            step = int(row["step"])
            if value is not None and math.isfinite(float(value)):
                points.append((step, 100 * float(value)))
        except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
            continue
    return points


def since_baseline(rows: list) -> list:
    """The rows measured against one baseline. After a resume without a saved state the sweep took its baseline from
    an already trained model and marks its rows "late"; the rows before that block count against the old baseline."""
    start = len(rows)
    while start > 0 and isinstance(rows[start - 1], dict) and rows[start - 1].get("late"):
        start -= 1
    return rows[start:] if 0 < start < len(rows) else rows


def sweep_gaps(rows: list) -> dict:
    rows = since_baseline(rows)
    result = {}
    for region in SWEEP_COLORS:
        points = []
        for row in rows:
            train = sweep_series([row], region, "train")
            held = sweep_series([row], region, "held")
            if train and held:
                points.append((train[0][0], train[0][1] - held[0][1]))
        if points:
            result[region] = points
    return result


def growing_gap(rows: list) -> tuple | None:
    """Largest growing gap of at least 15 points, the Monitor's example holdout threshold."""
    candidates = [(points[-1][1] - points[0][1], region, points[-1][1])
                  for region, points in sweep_gaps(rows).items() if len(points) >= 2]
    if not candidates:
        return None
    rise, region, gap = max(candidates)
    return (region, rise, gap) if rise >= 15 and gap >= 15 else None


def watch_data(job_dir: Path) -> dict:
    """Read the watch summary and per-picture contrasts from the saved states. {} (no page) when there is nothing
    to show or the files are odd: a report must never fail on them."""
    try:
        state = regionwatch.read(job_dir)
        if not isinstance(state, dict):
            return {}
        history = state.get("history")
        history = history if isinstance(history, list) else []
        last = history[-1] if history and isinstance(history[-1], dict) else {}
        summary = {**last, "epoch": state.get("epoch"), "frozen": state.get("frozen"), "late": state.get("late")}
        sweep = regionsweep.read(job_dir)
        latest = sweep.get("latest") if isinstance(sweep, dict) else None
        latest = latest if isinstance(latest, dict) else {}
        pictures = state.get("pictures")
        pictures = pictures if isinstance(pictures, dict) else {}
        rows = []
        for key, rec in pictures.items():
            if not isinstance(rec, dict) or not rec.get("seen"):
                continue
            logs = rec.get("contrast_log")
            logs = logs if isinstance(logs, dict) else {}
            entry = latest.get(key)
            swept = entry.get("contrast") if isinstance(entry, dict) else None
            swept = swept if isinstance(swept, dict) else {}
            row = {"image": Path(str(key)).name}
            for region in regionwatch.PROTECTED:
                try:
                    row[region] = math.exp(float(logs[region])) if region in logs else None
                except (ValueError, TypeError, OverflowError):
                    row[region] = None
                row["sweep_" + region] = swept.get(region)
            rows.append(row)
        if not rows and not last:
            return {}
        rows.sort(key=lambda r: (r["background"] is None, r["background"] or 0))
        return {"summary": summary, "rows": rows}
    except Exception:  # noqa: BLE001 - odd saved files must not stop the report
        return {}


def sweep_notes(run: Run) -> list[tuple[str, str]]:
    """The region sweeps' plain findings (kind, text): shown in the summary and on the sweeps page."""
    out = []
    if not run.sweeps:
        return out
    points = sweep_series(run.sweeps, "subject", "held")
    if points:
        step, value = max(points, key=lambda p: p[1])
        out.append(("note", f"Held-out photos peaked at step {step} ({value:.1f}% of the subject learned)."))
    gap = growing_gap(run.sweeps)
    if gap:
        region, rise, value = gap
        out.append(("warn", f"{region.capitalize()} may be memorised: the training / held-out gap grew "
                            f"{rise:.1f} points to {value:.1f} points."))
    return out


def sweeps_text(run: Run, width: int = 120, lines: int = 5) -> str:
    """The sweeps page's heading text: the findings first (so the memorising warning is never cut), then the latest
    sweep's line."""
    try:
        line = regionsweep.describe(run.sweeps[-1])
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        line = ""
    out = []
    for _, note in sweep_notes(run):
        out += _wrap(note, width)
    if line:
        out += _wrap(f"Sweep at step {run.sweeps[-1].get('step')}: {line}", width)
    return "\n".join(out[:lines])


def verdict(run: Run) -> list[tuple[str, str]]:
    """Short plain findings for the summary: (kind, text), kind good / note / warn."""
    out = []
    b, bs = best(run)
    total = run.status.get("total") or run.cfg.get("steps")
    if b is not None and bs is not None:
        out.append(("good", f"Best checkpoint at step {bs} of {total}, smoothed score {_num(b)}."))
    if people(run):
        weak = next((r.get("weakest") for r in reversed(run.probes) if r.get("weakest")), "")
        parts = [f"{n} {_num(person_best(run, n)[0])}" + (f" @ {person_best(run, n)[1]}" if person_best(run, n)[1]
                                                          is not None else "") for n in people(run)]
        out.append(("note", "Per-person likeness: each person is scored against their own references; the run follows "
                            "the weakest" + (f" ({weak})" if weak else "") + ". Best per person: " + ", ".join(parts)
                            + "."))
    lost = [(r.get("step"), r.get("body_missing"), r.get("body_probes")) for r in run.probes if r.get("body_missing")]
    if lost:
        first = lost[0]
        worst = max(lost, key=lambda t: (t[1] or 0) / max(1, t[2] or 1))
        out.append(("warn", f"Body probe lost its framing: {first[1]} of {first[2]} renders without a body from step "
                            f"{first[0]}, {worst[1]} of {worst[2]} at step {worst[0]}."))
    copies = [(r.get("copy"), r.get("step")) for r in run.probes if r.get("copy") is not None]
    copy_max = run.cfg.get("copy_max")
    baselines = [r["copy_baseline"] for r in run.probes if r.get("copy_baseline") is not None]
    # (the limit the run itself went by: raised when its photos already match each other)
    limit = copy_limit(0.5 if copy_max is None else float(copy_max), baselines[-1] if baselines else None)
    if copies:
        peak = max(copies)
        base = copies[0][0]
        if peak[0] > limit and peak[0] > (base or 0) + 0.05:
            out.append(("warn", f"Copy score rose to {peak[0]:.2f} at step {peak[1]} (start {base:.2f}, limit "
                                f"{limit:.2f}): renders may copy a training photo."))
    dup = (run.status.get("near_duplicates") or {}).get("count")
    if dup:
        out.append(("note", f"{dup} near-duplicate pair(s) of training photos."))
    out += sweep_notes(run)
    if race_winner(run):
        out.append(("good", f"Race won by {race_winner(run)}."))
    if run.status.get("error"):
        out.append(("warn", f"The run ended with an error: {_short(run.status['error'], 140)}"))
    elif not run.status.get("done"):
        out.append(("note", "The run had not finished when this report was made."))
    return out


def changed_settings(cfg: dict) -> list[tuple[str, str]]:
    """The settings that differ from the trainer's defaults, as (key, value) text."""
    try:
        import dataclasses

        from .config import TrainConfig

        defaults = dataclasses.asdict(TrainConfig())
    except Exception:  # noqa: BLE001
        defaults = {}
    out = []
    for key, value in cfg.items():
        if key in defaults and defaults[key] == value:
            continue
        out.append((key, _value(value)))
    return out


# ---------------------------------------------------------------- drawing


def _mpl():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ReportError("The run report needs matplotlib: pip install matplotlib") from e
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                         "text.parse_math": False})  # a $ in a caption, a name or a log line is a $
    return plt


@contextlib.contextmanager
def _report_file(plt, path: Path):
    """(temporary file, list for its pages): the file takes `path`'s place when the block ends, so a report that fails
    half-way leaves the earlier one as it was. The pages are closed either way (pyplot keeps every open figure)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pages: list = []
    try:
        with atomic.writing(path) as tmp:
            yield tmp, pages
    finally:
        for page in pages:
            plt.close(page.fig)


def _thumb(path, max_px: int):
    """A picture file shrunk to max_px, upright and in the colours training sees; None when it cannot be read."""
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as im:
            im = to_rgb(ImageOps.exif_transpose(im))
            im.thumbnail((max_px, max_px))
            return im.copy()
    except Exception:  # noqa: BLE001
        return None


class Page:
    """A figure laid out in inches from its top left corner."""

    def __init__(self, plt, width: float, height: float, dpi: int = 150):
        self.plt, self.w, self.h = plt, width, height
        self.fig = plt.figure(figsize=(width, height), dpi=dpi, facecolor=SURFACE)
        self.bg = self.fig.add_axes([0, 0, 1, 1])
        self.bg.set_xlim(0, width)
        self.bg.set_ylim(height, 0)
        self.bg.axis("off")
        self._thumbs: dict = {}

    def rect(self, x, y, w, h):
        return [x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h]

    def box(self, x, y, w, h, color=CARD, edge=GRID, lw=0.8, radius=0.08, z=1):
        from matplotlib.patches import FancyBboxPatch

        self.bg.add_patch(FancyBboxPatch((x + radius, y + radius), w - 2 * radius, h - 2 * radius,
                                         boxstyle=f"round,pad={radius}", fc=color, ec=edge, lw=lw, zorder=z))

    def text(self, x, y, s, size=9, color=INK, weight="normal", ha="left", va="top", **kw):
        return self.bg.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=5, **kw)

    def card(self, x, y, w, h, title=""):
        self.box(x, y, w, h)
        if title:
            self.text(x + 0.18, y + 0.14, title.upper(), size=7.5, color=MUTED, weight="bold")
        return x + 0.18, y + (0.5 if title else 0.18), w - 0.36, h - (0.68 if title else 0.36)

    def axes(self, x, y, w, h):
        ax = self.fig.add_axes(self.rect(x, y, w, h))
        ax.set_facecolor(CARD)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0, labelsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        return ax

    def read(self, paths, max_px=420):
        """Read the pictures the page is about to draw, several at once: decoding 1024 px renders one by one was nearly
        half the time of a long run's PDF. picture() reads one that was not named here itself."""
        todo = {(str(p), max_px): p for p in paths if p is not None and (str(p), max_px) not in self._thumbs}
        self._thumbs.update(zip(todo, on_threads(lambda p: _thumb(p, max_px), todo.values())))

    def picture(self, x, y, w, h, path, edge=None, lw=2.2, max_px=420):
        """An image file fitted into the box (centred, its shape kept), upright and in the colours training sees: the
        dataset's own photos are drawn as well. Returns the box it drew in (x, y, w, h), None when the file cannot be
        read."""
        self.read([path], max_px)
        im = self._thumbs.get((str(path), max_px))
        if im is None:
            return None
        iw, ih = im.size
        scale = min(w / iw, h / ih)
        dw, dh = iw * scale, ih * scale
        ax = self.fig.add_axes(self.rect(x + (w - dw) / 2, y + (h - dh) / 2, dw, dh))
        ax.imshow(im, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(bool(edge))
            if edge:
                s.set_edgecolor(edge)
                s.set_linewidth(lw)
        return (x + (w - dw) / 2, y + (h - dh) / 2, dw, dh)

    def heat(self, x, y, w, h, grid: dict, cmap="magma"):
        try:
            gw, gh, values = int(grid["w"]), int(grid["h"]), list(grid["v"])
            rows = [values[i * gw:(i + 1) * gw] for i in range(gh)]
        except Exception:  # noqa: BLE001
            return None
        scale = min(w / gw, h / gh)
        dw, dh = gw * scale, gh * scale
        ax = self.fig.add_axes(self.rect(x + (w - dw) / 2, y + (h - dh) / 2, dw, dh))
        ax.imshow(rows, cmap=cmap, interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        return (x + (w - dw) / 2, y + (h - dh) / 2, dw, dh)

    def rows(self, x, y, pairs, key_w, size=8.5, pitch=0.235, value_chars=60):
        """Key / value lines; a long value runs on to a second line. Returns the y below the last one."""
        for k, v in pairs:
            lines = _wrap(v, value_chars)[:2]
            if len(_wrap(v, value_chars)) > 2:
                lines[1] = _short(lines[1] + " …", value_chars)
            self.text(x, y, k, size=size, color=MUTED)
            self.text(x + key_w, y, "\n".join(lines), size=size, linespacing=1.25)
            y += self.row_height(v, pitch, value_chars)
        return y

    @staticmethod
    def row_height(value, pitch=0.235, value_chars=60) -> float:
        """The height of one of rows' lines: a value that runs on to a second line takes more."""
        return pitch * (1.78 if len(_wrap(value, value_chars)) > 1 else 1)


def likeness_chart(ax, run: Run, legend=True):
    pr = kept_probes(clarity_rows(run))  # in a race the winner's own line, not every configuration's in one zigzag
    if not pr:
        ax.text(0.5, 0.5, "no likeness probes", ha="center", va="center", color=MUTED, transform=ax.transAxes)
        return
    steps = [r["step"] for r in pr]
    gold = any(r.get("gold_select") for r in pr)
    gold_name = "AdaFace" if any(r.get("gold_name") == "adaface" for r in pr) else "FaceNet"
    series = [("Face" + (f" ({gold_name})" if gold else ""), "gold_norm_ema" if gold else "face_norm_ema", BLUE, "o"),
              ("Body", "body_norm_ema", ORANGE, "s"), ("Combined", "combined_ema", AQUA, "D")]
    names = people(run)
    if names:  # per-person likeness: the run's line is the weakest person's; one smoothed combined line per person
        series = [("Run (weakest)", "combined_ema", AQUA, "D")]
        for key_i, name in enumerate(names):
            pts = [(r["step"], v) for r in pr
                   if (v := ((r.get("people") or {}).get(name) or {}).get("combined_ema")) is not None]
            if pts:
                ax.plot(*zip(*pts), color=(BLUE, ORANGE, YELLOW, RED, INK, FAINT)[key_i % 6], lw=1.4, marker="o",
                        ms=3, label=name)
    for label, key, color, marker in series:
        ys = [r.get(key) if r.get(key) is not None else (r.get(key.replace("_norm", "")) if "_norm" in key else None)
              for r in pr]
        pts = [(s, v) for s, v in zip(steps, ys) if v is not None]
        if pts:
            ax.plot(*zip(*pts), color=color, lw=2 if label == "Combined" else 1.4, marker=marker, ms=3.5, label=label)
    b, bs = best(run)
    if b is not None and bs is not None:
        ax.axvline(bs, color=GOLD, lw=1, ls=(0, (4, 3)))
        ax.plot([bs], [b], marker="*", ms=13, color=GOLD, mec=CARD, mew=0.8, zorder=6)
        ax.annotate(f"best {_num(b)} @ {bs}", (bs, b), xytext=(6, 8), textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xlabel("training step", fontsize=7.5)
    ax.set_ylabel("smoothed score", fontsize=7.5)
    ax.set_ylim(bottom=0)
    if legend:
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3, handlelength=1.6)


def clarity_rows(run: Run) -> list[dict]:
    """The probe records the Clarity chart and table follow: the run's own line (everyone outside a race, the winner's
    in one)."""
    owners = best_racers(run)
    return [r for r in run.probes if r.get("step") is not None and probe_racer(run, r) in owners]


def clarity_softer(run: Run, kind: str) -> dict:
    """{step: percent below the crispest} of the run's checkpoints that are softer than the crispest at the same area
    (clarity.SOFT_RATIO); step 0 (no LoRA) is not a checkpoint (clarity.run_softer)."""
    return CL.run_softer(clarity_rows(run))[kind]


def has_clarity(run: Run) -> bool:
    """Is there anything for the Clarity page? The same rows as its chart and table (the run's own line)."""
    return any(r.get("face_clarity") is not None or r.get("body_clarity") is not None for r in clarity_rows(run))


def clarity_notes(rows: list[dict]) -> list[dict]:
    """Per row {kind: percent below the crispest} for the checkpoints (step above 0) that are softer than the crispest
    of the rows measured at the same size, from each row's own numbers (a step logged twice, as a resumed run does,
    labels each of its rows by its own value; the chart and run_softer use the later row of a step)."""
    out: list[dict] = [{} for _ in rows]
    for kind in CL.KINDS:
        values, areas = {}, {}
        for i, r in enumerate(rows):
            got = CL.kind_points([r], kind).get(r.get("step"))
            if got is not None and r["step"] > 0:
                values[i], areas[i] = got
        for i, pct in CL.soft_below(values, areas).items():
            out[i][kind] = pct
    return out


def clarity_chart(ax, run: Run):
    """Clarity (sharpness, clarity.py) of the face and body probe pictures per step, the step-0 (no LoRA) value dashed as
    the reference, a softer checkpoint (30% below the crispest) ringed in amber. Logged only: no decision reads it."""
    drawn = False
    for label, kind, color, marker in (("Face", "face", BLUE, "o"), ("Body", "body", ORANGE, "s")):
        pts = sorted((s, v) for s, (v, _a) in CL.kind_points(clarity_rows(run), kind).items())
        if not pts:
            continue
        drawn = True
        ax.plot(*zip(*pts), color=color, lw=1.4, marker=marker, ms=3.5, label=label)
        if pts[0][0] == 0:
            ax.axhline(pts[0][1], color=color, lw=0.9, ls=(0, (4, 3)), alpha=0.7)
        soft = clarity_softer(run, kind)
        ring = [(s, v) for s, v in pts if s in soft]
        if ring:
            ax.plot(*zip(*ring), ls="none", marker="o", ms=9, mfc="none", mec=YELLOW, mew=1.6,
                    label=f"{label} softer (30% or more below the crispest)")
    if not drawn:
        ax.text(0.5, 0.5, "no clarity measured (Measure clarity in the app)", ha="center", va="center", color=MUTED,
                transform=ax.transAxes)
        return
    ax.set_xlabel("training step (dashed: no LoRA, step 0)", fontsize=7.5)
    ax.set_ylabel("clarity (index)", fontsize=7.5)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2, handlelength=1.6)


def loss_chart(ax, run: Run):
    kept = run.status.get("losses") or []
    race = bool(race_names(run))
    # one loss per step up to the last, and only the latest 2000 or those since a resume: numbered from the end. A race's
    # status step counts every configuration's steps; the losses are those of the one that trained last
    last = run.status.get("race_step") if race else run.status.get("step")
    if not race and run.status.get("rewards"):  # the reward stage went on from the last of them: it has no loss
        last = (run.status.get("total") or 0) - int(run.cfg.get("reward_steps") or 0)
    last = last if last and last > 0 else len(kept)
    points = [(int(last) - len(kept) + 1 + i, v) for i, v in enumerate(kept)
              if isinstance(v, (int, float)) and math.isfinite(v)]
    xs, losses = [x for x, _ in points], [v for _, v in points]
    if not losses:
        ax.text(0.5, 0.5, "no loss history", ha="center", va="center", color=MUTED, transform=ax.transAxes)
        return
    ax.plot(xs, losses, color=GRID, lw=0.6)
    win = max(5, len(losses) // 40)
    smooth, acc = [], 0.0
    for i, v in enumerate(losses):
        acc += v - (losses[i - win] if i >= win else 0.0)
        smooth.append(acc / min(i + 1, win))
    ax.plot(xs, smooth, color=BLUE, lw=1.6)
    lo, hi = min(smooth[win:] or smooth), max(smooth[win:] or smooth)
    pad = (hi - lo) * 0.6 or 0.05
    ax.set_ylim(max(0, lo - pad), hi + pad)
    ax.set_xlabel("configuration step" if race else "training step", fontsize=7.5)
    ax.set_ylabel("loss (smoothed)", fontsize=7.5)


def sweep_chart(ax, run: Run):
    if run.race_sweeps:
        race_sweep_chart(ax, run, "gap")
        return
    gaps = sweep_gaps(run.sweeps)
    for region, color in SWEEP_COLORS.items():
        pts = gaps.get(region) or ([] if gaps else sweep_series(run.sweeps, region, "train"))
        if pts:
            ax.plot(*zip(*pts), color=color, lw=2.2 if region == "subject" else 1.2, marker="o", ms=3, label=region)
    if gaps:
        ax.axhline(0, color=FAINT, lw=0.7)
    ax.set_xlabel("training step", fontsize=7.5)
    ax.set_ylabel("train - held (points)" if gaps else "training error removed (%)", fontsize=7.5)
    if ax.lines:
        ax.legend(frameon=False, fontsize=7, loc="best", ncol=3)


def race_sweep_chart(ax, run: Run, metric: str):
    colors = list(SWEEP_COLORS.values())
    for i, config in enumerate(run.race_sweeps):
        points = (sweep_gaps(config["rows"]).get("subject", []) if metric == "gap" else
                  sweep_series(config["rows"], "subject", "held"))
        if points:
            flags = [w for w in ("dropped", "finished", "failed") if config.get(w)]
            label = str(config["config"]) + (f" ({', '.join(flags)})" if flags else "")
            ax.plot(*zip(*points), color=FAINT if config["dropped"] else colors[i % len(colors)],
                    marker="o", ms=3, lw=1.5, label=label)
    ax.set_xlabel("configuration step", fontsize=7.5)
    ax.set_ylabel("train - held (points)" if metric == "gap" else "held-out error removed (%)", fontsize=7.5)
    if ax.lines:
        ax.legend(frameon=False, fontsize=7, loc="best", ncol=3)


def sweep_region_chart(ax, run: Run, region: str):
    for key, label, color, style in (("train", "training", SWEEP_COLORS[region], "-"),
                                      ("held", "held-out", FAINT, "--")):
        points = sweep_series(run.sweeps, region, key)
        if points:
            ax.plot(*zip(*points), color=color, ls=style, lw=1.4, marker="o", ms=2.5, label=label)
    ax.set_title(region, fontsize=8, color=INK)
    ax.tick_params(labelsize=6)


def audit_credits(rows: list, kind: str):
    """(group names with their blocks, the steps, credits[group][step] as a number or None) of the block audit's rows
    for one kind of score (the probe's score less the group off, raw points). Groups in the order they first show."""
    names, spans = [], {}
    for r in rows:
        for g in r.get("groups") or []:
            if g["name"] not in spans:
                names.append(g["name"])
            spans[g["name"]] = g.get("span") or ""
    grid = []
    for name in names:
        line = []
        for r in rows:
            g = next((g for g in r.get("groups") or [] if g["name"] == name), None)
            c = ((g or {}).get("credit") or {}).get(kind)
            line.append(None if not c else c.get("mean"))
        grid.append(line)
    return [(n, spans[n]) for n in names], [r.get("step") for r in rows], grid


def audit_heat(ax, rows: list, kind: str) -> bool:
    """The block audit as a table of colours: a row per block group, a column per audit, each cell the credit in points
    (the score less the score with that group off). False when no audit read this kind."""
    groups, steps, grid = audit_credits(rows, kind)
    if not groups or not any(v is not None for line in grid for v in line):
        return False
    top = max(1e-6, max(abs(v) for line in grid for v in line if v is not None))
    data = [[float("nan") if v is None else v for v in line] for line in grid]
    ax.imshow(data, cmap="RdYlGn", vmin=-top, vmax=top, aspect="auto")
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([str(s) for s in steps], fontsize=7)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{n}  {sp}" if sp else n for n, sp in groups], fontsize=7)
    ax.grid(False)
    for i, line in enumerate(grid):
        for j, v in enumerate(line):
            if v is not None:
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xlabel("training step of the audit", fontsize=7.5)
    return True


def audit_note(rows: list, kind: str = "face") -> str:
    """One line on whether the groups' order holds from audit to audit (Spearman rank correlation of the credits of
    consecutive audits)."""
    from .blockaudit import stability

    rhos = [(step, rho) for step, rho in stability(rows, kind) if rho is not None]
    if not rhos:
        return "Rank stability: needs two or more audits and three or more groups."
    mean = sum(r for _, r in rhos) / len(rhos)
    return (f"Rank stability of the {kind} credits between consecutive audits (Spearman): "
            + ", ".join(f"{step} {rho:+.2f}" for step, rho in rhos[-8:]) + f"; mean {mean:+.2f} "
            "(near 1 the groups keep their order, near 0 the order is noise).")


def grid_files(run: Run, steps, kinds, seeds: int, racer: str = "", person: str = "") -> list[Path]:
    """The probe renders probe_grid draws for these steps, kinds and seeds, those that exist."""
    images, who = (run.person_images, person) if person else (run.images, racer)
    return [files[k] for step in steps for kind in kinds for files in [images.get((who, step, kind)) or {}]
            for k in range(seeds) if k in files]


def probe_grid(page: Page, x, y, run: Run, steps, kind: str, seeds: int, cell_h: float, racer: str = "",
               gap: float = 0.06, scores: bool = True, person: str = ""):
    """Rows of probe renders, one row a step. The best checkpoint's row sits on a gold band and the top-scoring
    render of each row is outlined. Returns (width, height) used."""
    aspect = 1.0 if kind == "face" else 2 / 3
    cell_w = cell_h * aspect
    pitch = cell_h + (0.3 if scores else 0.08)
    page.read(grid_files(run, steps, (kind,), seeds, racer, person))
    for r, step in enumerate(steps):
        files = (run.person_images.get((person, step, kind)) if person else run.images.get((racer, step, kind))) or {}
        rec = person_record(run, step, person) if person else record_at(run, step, racer)
        sc = seed_scores(rec, kind)
        # a render without a body reads "no body", also where likeness_framing counted it as the scale's zero
        lost = [v is None for v in rec.get("body_seeds") or []] if kind == "body" else []
        valid = [(v, i) for i, v in enumerate(sc[:seeds]) if v is not None and not (i < len(lost) and lost[i])]
        top = max(valid)[1] if len(valid) > 1 else None
        for k in range(seeds):
            cx, cy = x + k * (cell_w + gap), y + r * pitch
            path = files.get(k)
            edge = AQUA if (top == k) else None
            if path is None or page.picture(cx, cy, cell_w, cell_h, path, edge=edge) is None:
                page.box(cx, cy, cell_w, cell_h, color=SURFACE, edge=GRID, radius=0.02)
            if scores and k < len(sc):
                gone = kind == "body" and (sc[k] is None or (k < len(lost) and lost[k]))
                page.text(cx + cell_w / 2, cy + cell_h + 0.03, "no body" if gone else _num(sc[k], 0),
                          size=6.5, color=AQUA if top == k else MUTED, ha="center", weight="bold" if top == k else "normal")
        if (step == person_best(run, person)[1]) if person else is_best(run, racer, step):
            page.box(x - 0.07, y + r * pitch - 0.07, seeds * (cell_w + gap) - gap + 0.14,
                     cell_h + (0.3 if scores else 0.14), color="none",
                     edge=GOLD, lw=2.2, radius=0.03, z=4)
    return seeds * (cell_w + gap) - gap, len(steps) * pitch


def step_labels(page: Page, x, y, run: Run, steps, cell_h: float, pitch: float, width: float, racer: str = "",
                person: str = ""):
    for r, step in enumerate(steps):
        rec = person_record(run, step, person) if person else record_at(run, step, racer)
        cy = y + r * pitch
        if (step == person_best(run, person)[1]) if person else is_best(run, racer, step):
            page.box(x - 0.08, cy - 0.07, width, cell_h + 0.3, color="#fbf3dc", edge="none", radius=0.03)
            page.text(x, cy + cell_h - 0.24, "★ BEST CHECKPOINT", size=6.5, color=GOLD, weight="bold")
        page.text(x, cy + 0.02, f"Step {step}", size=10, weight="bold")
        face = rec.get("gold_norm") if rec.get("gold_select") else rec.get("face_norm", rec.get("face"))
        lines = [f"face {_num(face, 0)}   body {_num(rec.get('body_norm', rec.get('body')), 0)}",
                 f"score {_num(rec.get('combined'), 0)}   smoothed {_num(rec.get('combined_ema'), 0)}"]
        if rec.get("copy") is not None:
            lines.append(f"copy {rec['copy']:.2f}" + (f"   no body {rec['body_missing']}/{rec.get('body_probes')}"
                                                     if rec.get("body_missing") else ""))
        for i, line in enumerate(lines):
            page.text(x, cy + 0.27 + i * 0.17, line, size=7.2, color=MUTED)


def header(page: Page, run: Run, title_size=24, band_h=1.9, tiles=True):
    page.box(0, 0, page.w, band_h, color=BAND, edge="none", radius=0.0, z=0)
    page.text(0.6, 0.42, "TRAINING RUN REPORT", size=8.5, color=BAND_MUTED, weight="bold")
    page.text(0.6, 0.66, _short(run.job, 46), size=title_size, color=BAND_INK, weight="bold")
    sub = "  ·  ".join(x for x in (_short(model_name(run), 44), _network(run.cfg), run.started) if x)
    page.text(0.6, band_h - 0.5, sub, size=10, color=BAND_MUTED)
    if not tiles:
        return
    b, bs = best(run)
    st = run.status
    stats = [("STEPS", f"{st.get('step', '?')} / {st.get('total', run.cfg.get('steps', '?'))}"),
             ("TIME", duration(st.get("elapsed"))), ("BEST SCORE", f"{_num(b)}" if b is not None else "n/a"),
             ("AT STEP", str(bs) if bs is not None else "n/a")]
    tw = 1.75
    for i, (k, v) in enumerate(stats):
        tx = page.w - 0.6 - (len(stats) - i) * (tw + 0.12) + 0.12
        page.box(tx, 0.45, tw, 1.0, color="#2b3848", edge="none", radius=0.06, z=1)
        page.text(tx + 0.14, 0.56, k, size=7, color=BAND_MUTED, weight="bold")
        page.text(tx + 0.14, 0.82, v, size=15, color=BAND_INK, weight="bold")


def noise_chain(run: Run) -> str:
    """The run's noise levels as a chain when Keel's lookahead switched them at its pulls ("style -> logit_normal (from
    step 4200) -> identity (from step 7000)"), "" otherwise. The steps are the ones the trainer recorded in status.json
    (timestep_stage.starts), and a type that began because the one before it ran its step limit says so ("from step
    4200, after its step limit"; timestep_stage.whys, which an older status does not have); a switch that never
    happened is marked as such."""
    c = run.cfg
    if not c.get("keel_lookahead") or not str(c.get("optimizer") or "").lower().startswith("keel"):
        return ""
    first, second = str(c.get("keel_lookahead_switch1") or ""), str(c.get("keel_lookahead_switch2") or "")
    if not first:
        return ""
    names = [str(c.get("timestep_sampling") or ""), first] + ([second] if second else [])
    info = run.status.get("timestep_stage") or {}
    starts = info.get("starts") or []
    whys = info.get("whys") or []
    reached = int(info.get("stage") or 0)
    parts = [names[0]]
    for i, name in enumerate(names[1:], 1):
        if reached and i >= reached:
            parts.append(f"{name} (never reached)")
        elif i < len(starts):
            limit = i < len(whys) and whys[i] == "limit"
            parts.append(f"{name} (from step {starts[i]}{', after its step limit' if limit else ''})")
        else:
            parts.append(name)
    return " -> ".join(parts)


def settings_rows(run: Run) -> list[tuple[str, str]]:
    c = run.cfg
    rows = [("Model", model_name(run))]
    for label, key in SUMMARY_KEYS:
        try:
            value = key(c) if callable(key) else c.get(key)
        except Exception:  # noqa: BLE001
            value = None
        if value not in (None, ""):
            rows.append((label, _value(value) if not isinstance(value, str) else value))
    chain = noise_chain(run)
    if chain:
        rows = [(k, chain if k == "Noise levels" else v) for k, v in rows]
    n = len(run.dataset)
    names = ", ".join(Path(str(d["path"])).name for d in dataset_rows(c))
    rows.insert(1, ("Dataset", f"{names} ({n} images)" if n else names or "n/a"))
    on = [label for key, label in SWITCHES if c.get(key)]
    if on:
        rows.append(("Also on", ", ".join(on)))
    return rows


def maps_level(run: Run) -> str:
    """The name of the level map_views takes: a model whose levels are not noise names its own (probes.json)."""
    return str(((run.maps or {}).get("labels") or {}).get("0.5") or "middle noise level")


def map_views(run: Run, row: dict, pid: str) -> list[tuple[str, dict]]:
    """The map grids of one picture at one capture, at the middle level: [(label, grid)]."""
    levels = (row.get("maps") or {}).get(str(pid)) or {}
    if not levels:
        return []
    keys = sorted(levels, key=lambda s: abs(float(s) - 0.5))
    lv = levels[keys[0]]
    names = {"loss": "where it is wrong", "effect": "where the LoRA acts", "attn": "trigger word", "effect_off": "without trigger"}
    return [(names[k], lv[k]) for k in ("loss", "effect", "attn", "effect_off") if isinstance(lv.get(k), dict)]


# ---------------------------------------------------------------- the summary picture


SUMMARY_SIZE = (16.0, 24.0)  # inches


def summary(run: Run, path: Path, dpi: int = 150) -> Path:
    plt = _mpl()
    with _report_file(plt, path) as (tmp, pages):
        page = Page(plt, *SUMMARY_SIZE, dpi)
        pages.append(page)
        _draw_summary(page, run)
        page.fig.savefig(tmp, dpi=dpi, facecolor=SURFACE, format="png")
    return path


def _draw_summary(page: Page, run: Run) -> None:
    W, H = SUMMARY_SIZE
    header(page, run)
    # settings | likeness
    x, y, w, h = page.card(0.6, 2.2, 7.3, 4.9, "Settings")
    page.rows(x, y, settings_rows(run), key_w=2.05, value_chars=52, pitch=0.262)
    x, y, w, h = page.card(8.1, 2.2, 7.3, 4.9, "Likeness over the run")
    likeness_chart(page.axes(x + 0.45, y, w - 0.5, h - 0.4), run)
    # probes
    face_steps = steps_shown(run, 6)
    top = 7.4
    card_h = 9.5
    x, y, w, h = page.card(0.6, top, W - 1.2, card_h, "Probe renders through the run: the same seeds at each step")
    kinds = [k for k in ("face", "body") if any(kk == k for (_r, _s, kk) in run.images)]
    named = racers(run)
    racer = ""
    if named:
        # the winner's renders: those after the race when it trained on to the end (they carry no name), else its
        # own; with no winner decided yet the probes after the race, or the first configuration's
        win, plain = race_winner(run), any(r == "" for (r, _s, _k) in run.images)
        if not (plain and (not win or "" in best_racers(run))):
            racer = win if win in named else ("" if plain else named[0])
        face_steps = steps_shown(run, 6, racer)
    persons = [p for p in people(run) if any(pp == p for (pp, _s, _k) in run.person_images)]
    more = max(0, len(persons) - 5)  # the fixed-height card holds five people at one step each; the PDF has them all
    persons = persons[:5]
    if persons and not (face_steps and kinds):  # a per-person run: each person's renders, a few steps each
        per = max(1, 6 // len(persons))
        cell_h, pitch = 1.14, 1.44
        yy = y + 0.12
        for person in persons:
            steps = person_steps(run, person, per)
            page.text(x + 0.08, yy - 0.12, person, size=8, color=MUTED, weight="bold")
            step_labels(page, x + 0.08, yy, run, steps, cell_h, pitch, 2.35, person=person)
            gx = x + 2.5
            for kind, seeds in (("face", 5), ("body", 6)):
                if not any((person, s_, kind) in run.person_images for s_ in steps):
                    continue
                gw, _gh = probe_grid(page, gx, yy, run, steps, kind, seeds, cell_h, person=person)
                gx += gw + 0.45
            yy += len(steps) * pitch + 0.3
        page.text(x + w, top + 0.16, "gold frame: the person's best checkpoint   ·   green outline: the top-scoring "
                  "render of the row" + (f"   ·   {more} more in the PDF" if more else ""), size=7.2, color=MUTED,
                  ha="right")
    elif face_steps and kinds:
        cell_h, pitch = 1.14, 1.44
        step_labels(page, x + 0.08, y + 0.12, run, face_steps, cell_h, pitch, 2.35, racer)
        gx = x + 2.5
        for kind, seeds in (("face", 5), ("body", 6)):
            if kind not in kinds:
                continue
            gw, _gh = probe_grid(page, gx, y + 0.12, run, face_steps, kind, seeds, cell_h, racer)
            page.text(gx, y - 0.12, ("Face probe" if kind == "face" else "Body probe") + (f" ({racer})" if racer else ""),
                      size=8, color=MUTED, weight="bold")
            gx += gw + 0.45
        page.text(x + w, top + 0.16, "gold frame: the best checkpoint   ·   green outline: the top-scoring render of the row",
                  size=7.2, color=MUTED, ha="right")
    else:
        page.text(x + w / 2, y + h / 2, "This run saved no probe renders", color=MUTED, ha="center", va="center", size=11)
    # dataset | maps or sweeps
    y0 = top + card_h + 0.3
    x, y, w, h = page.card(0.6, y0, 7.3, 3.5, f"Dataset examples ({len(run.dataset)} images)")
    if run.dataset:
        n = min(12, len(run.dataset))
        picks = [run.dataset[round(i * (len(run.dataset) - 1) / max(1, n - 1))] for i in range(n)]
        cols = 6
        cw, ch = (w - (cols - 1) * 0.07) / cols, (h - 0.07) / 2
        page.read(picks, max_px=300)
        for i, pth in enumerate(picks):
            page.picture(x + (i % cols) * (cw + 0.07), y + (i // cols) * (ch + 0.07), cw, ch, pth, max_px=300)
    else:
        page.text(x + w / 2, y + h / 2, "The dataset folder is not on this computer", color=MUTED, ha="center", va="center")
    if run.maps:
        x, y, w, h = page.card(8.1, y0, 7.3, 3.5, f"Training maps at step {run.maps['rows'][-1].get('step')}")
        pics = run.maps["pictures"][:2]
        last = run.maps["rows"][-1]
        slot_w = (w - 0.2 * (len(pics) - 1)) / max(1, len(pics))
        for i, pic in enumerate(pics):
            views = map_views(run, last, pic.get("id"))[:2]
            n = 1 + len(views)
            cw = (slot_w - 0.06 * (n - 1)) / n
            sx = x + i * (slot_w + 0.2)
            drawn = page.picture(sx, y, cw, h - 0.25, run.maps["dir"] / str(pic.get("image")), max_px=320)
            if drawn:
                page.text(sx + cw / 2, drawn[1] + drawn[3] + 0.06, "training photo", size=6.8, color=MUTED, ha="center")
            for j, (label, grid) in enumerate(views):
                drawn = page.heat(sx + (j + 1) * (cw + 0.06), y, cw, h - 0.25, grid)
                if drawn:
                    page.text(sx + (j + 1) * (cw + 0.06) + cw / 2, drawn[1] + drawn[3] + 0.06, label, size=6.8,
                              color=MUTED, ha="center")
    elif run.sweeps:
        x, y, w, h = page.card(8.1, y0, 7.3, 3.5, "Race: subject gap by configuration (points)" if run.race_sweeps else ("What was learned: training minus held-out, per region (points)" if sweep_gaps(run.sweeps) else "What was learned: training photos, per region"))
        sweep_chart(page.axes(x + 0.45, y, w - 0.5, h - 0.4), run)
    else:
        x, y, w, h = page.card(8.1, y0, 7.3, 3.5, "Loss")
        loss_chart(page.axes(x + 0.5, y, w - 0.55, h - 0.4), run)
    # loss (or sweeps) | result
    y1 = y0 + 3.8
    if run.maps and run.sweeps:
        x, y, w, h = page.card(0.6, y1, 7.3, 2.6, "Race: subject gap by configuration (points)" if run.race_sweeps else ("What was learned: training minus held-out, per region (points)" if sweep_gaps(run.sweeps) else "What was learned: training photos, per region"))
        sweep_chart(page.axes(x + 0.45, y, w - 0.5, h - 0.38), run)
    else:
        x, y, w, h = page.card(0.6, y1, 7.3, 2.6, "Loss")
        loss_chart(page.axes(x + 0.5, y, w - 0.55, h - 0.38), run)
    x, y, w, h = page.card(8.1, y1, 7.3, 2.6, "Result")
    yy = y
    for kind, text in verdict(run)[:5]:
        mark, color = {"good": ("●", AQUA), "warn": ("▲", ORANGE), "note": ("●", FAINT)}[kind]
        page.text(x, yy, mark, size=8, color=color)
        wrapped = _wrap(text, 86)
        page.text(x + 0.2, yy, "\n".join(wrapped), size=8.2, linespacing=1.35)
        yy += 0.19 * len(wrapped) + 0.1
    saved = [Path(str(s)).name for s in run.status.get("saved") or []]
    if saved and yy < y + h - 0.3:
        page.text(x, y + h - 0.02, "Files: " + _short(", ".join(saved), 100), size=7.2, color=MUTED, va="bottom")
    page.text(0.6, H - 0.33, f"RulZ AI Trainer {_version()}   ·   made {time.strftime('%Y-%m-%d %H:%M')}   ·   {run.job_dir}",
              size=7, color=FAINT)


def _wrap(text: str, width: int) -> list[str]:
    import textwrap

    return textwrap.wrap(" ".join(str(text).split()), width) or [""]


def _version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------- the PDF

A4 = (8.27, 11.69)


def _pdf_page(plt, run: Run, title: str, number: int):
    page = Page(plt, *A4, dpi=150)
    page.box(0, 0, A4[0], 0.62, color=BAND, edge="none", radius=0.0, z=0)
    page.text(0.5, 0.2, _short(run.job, 40), size=10, color=BAND_INK, weight="bold")
    page.text(A4[0] - 0.5, 0.22, title, size=9, color=BAND_MUTED, ha="right")
    page.text(A4[0] / 2, A4[1] - 0.3, f"{number}", size=7.5, color=FAINT, ha="center")
    page.text(0.5, A4[1] - 0.3, f"RulZ AI Trainer {_version()}", size=7, color=FAINT)
    return page


def pdf(run: Run, path: Path) -> Path:
    plt = _mpl()
    from matplotlib.backends.backend_pdf import PdfPages

    n = [0]

    def new(title):
        n[0] += 1
        page = _pdf_page(plt, run, title, n[0])
        pages.append(page)
        return page

    def done(out, page):
        out.savefig(page.fig, facecolor=SURFACE)
        plt.close(page.fig)

    with _report_file(plt, path) as (tmp, pages), PdfPages(tmp) as out:
        W = A4[0]
        # 1: the cover
        n[0] += 1
        page = Page(plt, *A4, dpi=150)
        pages.append(page)
        header(page, run, title_size=20, band_h=2.05, tiles=False)
        b, bs = best(run)
        st = run.status
        tiles = [("Steps", f"{st.get('step', '?')} / {st.get('total', run.cfg.get('steps', '?'))}"),
                 ("Time", duration(st.get("elapsed"))), ("Best score", _num(b)), ("At step", str(bs) if bs is not None else "n/a"),
                 ("Final loss", _num(st.get("avg_loss"), 4)), ("Peak VRAM", ", ".join(f"{v} GB" for v in (st.get("peak_mem") or {}).values()) or "n/a")]
        tw = (W - 1.0 - 5 * 0.12) / 6
        for i, (k, v) in enumerate(tiles):
            tx = 0.5 + i * (tw + 0.12)
            page.box(tx, 2.3, tw, 0.82, radius=0.05)
            page.text(tx + 0.1, 2.38, k.upper(), size=6, color=MUTED, weight="bold")
            page.text(tx + 0.1, 2.6, _short(v, 16), size=10.5, weight="bold")
        x, y, w, h = page.card(0.5, 3.35, W - 1.0, 3.0, "Result")
        yy = y
        for kind, text in verdict(run):
            mark, color = {"good": ("●", AQUA), "warn": ("▲", ORANGE), "note": ("●", FAINT)}[kind]
            page.text(x, yy, mark, size=8, color=color)
            wrapped = _wrap(text, 104)
            page.text(x + 0.2, yy, "\n".join(wrapped), size=8.5, linespacing=1.35)
            yy += 0.19 * len(wrapped) + 0.1
        x, y, w, h = page.card(0.5, 6.55, W - 1.0, 4.4, "Likeness over the run")
        likeness_chart(page.axes(x + 0.45, y, w - 0.5, h - 0.4), run)
        done(out, page)

        # 2: settings
        rows = settings_rows(run)
        page = new("Settings")
        rows_h = sum(page.row_height(v, value_chars=84) for _, v in rows)
        x, y, w, h = page.card(0.5, 0.9, W - 1.0, 0.75 + rows_h, "The run in short")
        page.rows(x, y, rows, key_w=1.8, value_chars=84)
        changed = changed_settings(run.cfg)
        top = 1.9 + rows_h + 0.75

        def fill(top, rest):  # the settings that fit below top, above the footer, the height they take, and the others
            n, height, room = 0, 0.0, A4[1] - top - 0.75 - 0.55
            while n < len(rest):
                more = page.row_height(rest[n][1], 0.2, 82)
                if n and height + more > room:
                    break
                n, height = n + 1, height + more
            return rest[:n], height, rest[n:]

        chunk, height, rest = fill(top, changed)
        x, y, w, h = page.card(0.5, top, W - 1.0, 0.75 + max(0.2, height),
                               f"Every setting that differs from the defaults ({len(changed)})")
        page.rows(x, y, chunk or [("(none)", "")], key_w=2.6, size=7.6, pitch=0.2, value_chars=82)
        done(out, page)
        while rest:
            chunk, height, rest = fill(0.9, rest)
            page = new("Settings, continued")
            x, y, w, h = page.card(0.5, 0.9, W - 1.0, 0.75 + height, "Settings that differ from the defaults")
            page.rows(x, y, chunk, key_w=2.6, size=7.6, pitch=0.2, value_chars=82)
            done(out, page)

        # 3: the scores, probe by probe
        if run.probes:
            page = new("Scores")
            x, y, w, h = page.card(0.5, 0.9, W - 1.0, 2.9, "Loss")
            loss_chart(page.axes(x + 0.5, y, w - 0.55, h - 0.4), run)
            cols = [("step", 0.0), ("face", 0.75), ("body", 1.45), ("score", 2.15), ("smoothed", 2.9), ("best so far", 3.8),
                    ("copy", 4.75), ("no body", 5.25), ("clarity f", 5.75), ("clarity b", 6.4)]
            top, rest, title = 4.0, run.probes, "Every probe"
            while True:
                fit = int((A4[1] - 0.8 - top - 0.85) / 0.21)  # the rows between the heading and the footer
                chunk, rest = rest[:fit], rest[fit:]
                x, y, w, h = page.card(0.5, top, W - 1.0, 0.85 + 0.21 * len(chunk), title)
                for label, dx in cols:
                    page.text(x + dx, y, label, size=7.5, color=MUTED, weight="bold")
                for i, r in enumerate(chunk):
                    yy = y + 0.25 + i * 0.21
                    face = r.get("gold_norm") if r.get("gold_select") else r.get("face_norm", r.get("face"))
                    best_row = is_best(run, probe_racer(run, r), r.get("step"))
                    if best_row:
                        page.box(x - 0.06, yy - 0.035, w + 0.12, 0.2, color="#fbf3dc", edge="none", radius=0.02)
                    vals = [str(r.get("step")), _num(face), _num(r.get("body_norm", r.get("body"))), _num(r.get("combined")),
                            _num(r.get("combined_ema")), f"{_num(r.get('best'))} @ {r.get('best_step')}",
                            "" if r.get("copy") is None else f"{r['copy']:.2f}",
                            f"{r.get('body_missing')}/{r.get('body_probes')}" if r.get("body_probes") else "",
                            "-" if r.get("face_clarity") is None else _num(r["face_clarity"]),
                            "-" if r.get("body_clarity") is None else _num(r["body_clarity"])]
                    for (label, dx), v in zip(cols, vals):
                        page.text(x + dx, yy, v, size=7.8, weight="bold" if best_row else "normal")
                done(out, page)
                if not rest:
                    break
                page, top, title = new("Scores, continued"), 0.9, "Every probe (continued)"

            if has_clarity(run):  # Clarity (clarity.py): sharpness of the probe pictures, logged only
                rows_c = clarity_rows(run)
                notes_c = clarity_notes(rows_c)
                cols_c = (("step", 0.0), ("face", 0.9), ("body", 1.9), ("note", 3.0))
                floor_y = A4[1] - 0.8  # the footer's top
                page = new("Clarity")
                x, y, w, h = page.card(0.5, 0.9, W - 1.0, 4.0, "Clarity over the run (sharpness of the probe pictures)")
                clarity_chart(page.axes(x + 0.45, y, w - 0.5, h - 0.4), run)
                top, first, start = 5.1, True, 0
                while True:
                    fit = max(1, int((floor_y - top - 1.35) / 0.21))  # rows that fit under this card's heading lines
                    chunk = rows_c[start:start + fit]
                    x, y, w, h = page.card(0.5, top, W - 1.0, 1.35 + 0.21 * len(chunk),
                                           "Clarity per probe" + ("" if first else " (continued)"))
                    for j, line in enumerate(("Higher is crisper. Softer: 30% or more below the crispest checkpoint at the same",
                                              "picture size (step 0, no LoRA, is the reference). Identical runs differ up to "
                                              "about 20%; one real pair of runs stands behind the 30%.")):
                        page.text(x, y + 0.15 * j, line, size=7.2, color=MUTED)
                    for label, dx in cols_c:
                        page.text(x + dx, y + 0.45, label, size=7.5, color=MUTED, weight="bold")
                    for i, r in enumerate(chunk, start):
                        yy = y + 0.7 + (i - start) * 0.21
                        notes = [f"{k} softer: {notes_c[i][k]}% below the crispest" for k in CL.KINDS if k in notes_c[i]]
                        if notes:
                            page.box(x - 0.06, yy - 0.035, w + 0.12, 0.2, color="#fbeed0", edge="none", radius=0.02)
                        vals = [str(r["step"]), "-" if r.get("face_clarity") is None else _num(r["face_clarity"]),
                                "-" if r.get("body_clarity") is None else _num(r["body_clarity"]), "; ".join(notes)]
                        for (label, dx), v in zip(cols_c, vals):
                            page.text(x + dx, yy, v, size=7.8)
                    start += len(chunk)
                    done(out, page)
                    if start >= len(rows_c):
                        break
                    page, top, first = new("Clarity, continued"), 0.9, False

        # 3b: per person (LoRA Isolation with two or more people); both tables paginate by the height left
        if people(run):
            names = people(run)
            last = next(r for r in reversed(run.probes) if isinstance(r.get("people"), dict) and r["people"])
            cols = [("person", 0.0), ("best", 2.0), ("best step", 2.8), ("combined now", 3.8), ("face now", 5.0),
                    ("body now", 5.9)]
            floor_y = A4[1] - 0.8  # the footer's top
            top, rest, first, cont = 0.9, list(names), True, False
            while rest:
                page = new("Per person" + (", continued" if cont else ""))
                fit = max(1, int((floor_y - top - 0.85) / 0.42))
                chunk, rest = rest[:fit], rest[fit:]
                x, y, w, h = page.card(0.5, top, W - 1.0, 0.85 + 0.42 * len(chunk),
                                       "Each person's own check (the run follows the weakest)" + (" (continued)" if cont else ""))
                for label, dx in cols:
                    page.text(x + dx, y, label, size=7.5, color=MUTED, weight="bold")
                for i, name in enumerate(chunk):
                    yy = y + 0.27 + i * 0.42
                    rec = (last.get("people") or {}).get(name) or {}
                    score, step = person_best(run, name)
                    weakest = name == last.get("weakest")
                    face = rec.get("gold_norm_ema") if rec.get("gold_select") else rec.get("face_norm_ema", rec.get("face_ema"))
                    dash = lambda v: "-" if v is None else _num(v)  # noqa: E731  (no score from the latest probe)
                    vals = [_short(name, 16) + (" (weakest)" if weakest else ""), _num(score),
                            "-" if step is None else str(step), dash(rec.get("combined_ema")), dash(face),
                            dash(rec.get("body_norm_ema", rec.get("body_ema")))]
                    for (label, dx), v in zip(cols, vals):
                        page.text(x + dx, yy, v, size=7.8, weight="bold" if weakest else "normal")
                    if score is not None:
                        page.text(x, yy + 0.17, f"best file: {run.job}_best_{name}.safetensors (when the best "
                                  "checkpoint is kept)", size=6.8, color=MUTED)
                top = top + 0.85 + 0.42 * len(chunk) + 0.3
                cont = True
                if rest:
                    done(out, page)
                    top = 0.9
            bleed = bleed_lines(run) or [("none recorded", "", "")]
            first_b = True
            while bleed:
                if floor_y - top < 1.2 + 3 * 0.24:  # too little room left on this page: a fresh one
                    done(out, page)
                    page = new("Per person, bleed")
                    top = 0.9
                fit = max(1, int((floor_y - top - 1.2) / 0.24))
                chunk, bleed = bleed[:fit], bleed[fit:]
                x, y, w, h = page.card(0.5, top, W - 1.0, 1.2 + 0.24 * len(chunk),
                                       "Bleed: one person's face renders scored against another's face references"
                                       + ("" if first_b else " (continued)"))
                page.text(x, y, "Report only: it decides nothing. Change is in points since the step-0 probe.", size=7.5,
                          color=MUTED)
                for label, dx in (("renders of > references of", 0.0), ("face match now", 3.0), ("change", 4.4)):
                    page.text(x + dx, y + 0.28, label, size=7.5, color=MUTED, weight="bold")
                for i, (pair, raw, change) in enumerate(chunk):
                    for dx, v in ((0.0, pair), (3.0, raw), (4.4, change)):
                        page.text(x + dx, y + 0.55 + i * 0.24, v, size=7.8)
                first_b = False
                top = top + 1.2 + 0.24 * len(chunk) + 0.3
                if bleed:
                    done(out, page)
                    page = new("Per person, bleed, continued")
                    top = 0.9
            done(out, page)

        # 4: sweeps
        if run.sweeps:
            if run.race_sweeps:
                page = new("Race region sweeps")
                page.text(0.55, 0.85, "Subject = face, hair and skin. Each configuration uses its own steps.",
                          size=8, color=MUTED)
                for y0, metric, title in ((1.2, "gap", "Subject: training minus held-out (points)"),
                                          (5.5, "held", "Subject: held-out error removed (%)")):
                    x, y, w, h = page.card(0.5, y0, W - 1.0, 3.6, title)
                    race_sweep_chart(page.axes(x + 0.55, y + 0.05, w - 0.7, h - 0.48), run, metric)
                done(out, page)
            selected = next((c for c in run.race_sweeps if c["rows"] is run.sweeps), None)
            page = new("Region sweeps" + (f" - {selected['config']}" if selected else ""))
            page.text(0.55, 0.85, sweeps_text(run), size=7.5, color=MUTED)
            x, y, w, h = page.card(0.5, 1.75, W - 1.0, 3.1, "Subject gap by configuration (points)" if run.race_sweeps else ("Training minus held-out gap (points)" if sweep_gaps(run.sweeps) else "Training error removed (%)"))
            sweep_chart(page.axes(x + 0.55, y + 0.05, w - 0.7, h - 0.48), run)
            page.text(0.55, 5.05, "ERROR REMOVED (%): TRAINING SOLID, HELD-OUT DASHED", size=7.5, color=MUTED, weight="bold")
            for i, part in enumerate(SWEEP_COLORS):
                ax = page.axes(0.95 + (i % 2) * 3.65, 5.55 + (i // 2) * 1.78, 2.95, 1.18)
                sweep_region_chart(ax, run, part)
            done(out, page)

            parts = tuple(SWEEP_COLORS)
            for start in range(0, len(run.sweeps), 38):
                chunk = run.sweeps[start:start + 38]
                page = new("Region sweep table")
                x, y, w, h = page.card(0.5, 0.9, W - 1.0, 0.9 + 0.21 * len(chunk), "Error removed (%): training / held-out")
                page.text(x, y, "step", size=7.5, color=MUTED, weight="bold")
                for j, part in enumerate(parts):
                    page.text(x + 0.7 + j * 1.08, y, part, size=7.5, color=MUTED, weight="bold")
                for i, row in enumerate(chunk):
                    yy = y + 0.25 + i * 0.21
                    page.text(x, yy, str(row.get("step")), size=7.8)
                    for j, part in enumerate(parts):
                        a, b2 = sweep_series([row], part, "train"), sweep_series([row], part, "held")
                        value = (f"{a[0][1]:.0f}" if a else "-") + (f" / {b2[0][1]:.0f}" if b2 else "")
                        page.text(x + 0.7 + j * 1.08, yy, value, size=7.8)
                done(out, page)

        if run.watch:
            summary_w, rows_w = run.watch["summary"], run.watch["rows"]
            try:
                line = regionwatch.describe(summary_w)
            except (KeyError, TypeError, ValueError, AttributeError):
                line = ""
            for start in range(0, max(1, len(rows_w)), 35):
                chunk = rows_w[start:start + 35]
                page = new("Region watch contrast")
                page.text(0.55, 0.85, "\n".join(_wrap(f"Epoch {summary_w.get('epoch')} (step {summary_w.get('step')}): {line}", 110)[:3]), size=8, color=MUTED)
                x, y, w, h = page.card(0.5, 1.6, W - 1.0, 1.0 + 0.22 * len(chunk), "Per-image contrast (1 = starting contrast)")
                cols = (("image", 0), ("background", 2.7), ("clothes", 3.75), ("sweep bg", 4.75), ("sweep clothes", 5.75))
                for label, dx in cols:
                    page.text(x + dx, y, label, size=7, color=MUTED, weight="bold")
                for i, row in enumerate(chunk):
                    yy = y + 0.27 + i * 0.22
                    page.text(x, yy, _short(row["image"], 30), size=7)
                    for (label, dx), key in zip(cols[1:], ("background", "clothes", "sweep_background", "sweep_clothes")):
                        page.text(x + dx, yy, _num(row.get(key), 3), size=7)
                done(out, page)

        # 4b: the block audit
        if run.audits:
            page = new("Block audit")
            rows_a = run.audits[-14:]
            page.text(0.5, 0.85, "Each cell: the probe's score less the score with that block group switched off, in "
                      "points (green = the group adds to it). Report only: training did not use it.", size=8.5, color=MUTED)
            yy = 1.25
            for kind, label in (("face", "face"), ("body", "body")):
                if not any(((g.get("credit") or {}).get(kind)) for r in rows_a for g in r.get("groups") or []):
                    continue
                groups_n = len(audit_credits(rows_a, kind)[0])
                height = min(4.6, 1.1 + 0.4 * groups_n)
                x, y, w, h = page.card(0.5, yy, W - 1.0, height, f"What each block group adds to the {label} score")
                audit_heat(page.axes(x + 1.1, y, w - 1.2, h - 0.65), rows_a, kind)
                yy += height + 0.2
            x, y, w, h = page.card(0.5, yy, W - 1.0, 1.3, "How steady it is")
            page.text(x, y, "\n".join(_wrap(audit_note(run.audits, "face"), 118)[:4]), size=8, linespacing=1.35)
            frames = [g for r in run.audits[-1:] for g in r.get("groups") or [] if g.get("frame")]
            if frames:
                page.text(x, y + 0.75, "Frame (renders that left the frame their prompt asks for, last audit, points of "
                          "drift added by switching the group off): "
                          + ", ".join(f"{g['name']} {100 * g['frame']['credit']:+.0f}" for g in frames), size=8, color=MUTED)
            done(out, page)

        # 5: a race
        race = run.status.get("race") or {}
        if race.get("names"):
            page = new("The race")
            names = list(race["names"])
            x, y, w, h = page.card(0.5, 0.9, W - 1.0, 0.9 + 0.24 * len(names), "Configurations")
            for label, dx in (("name", 0.0), ("best score", 2.6), ("left the race", 3.8)):
                page.text(x + dx, y, label, size=7.5, color=MUTED, weight="bold")
            champ = race_winner(run)
            dropped, bests = race.get("dropped") or {}, race.get("best") or {}
            # why each one left, from the state's lists (a round's lowest score is in none of them)
            left = {n: why for key, why in (("finished", "finished"), ("stale", "patience"), ("drifted", "drift"),
                                            ("manual", "by hand")) for n in race.get(key) or []}
            for i, name in enumerate(names):
                yy = y + 0.27 + i * 0.24
                if name == champ:
                    page.box(x - 0.06, yy - 0.04, w + 0.12, 0.22, color="#fbf3dc", edge="none", radius=0.02)
                why = "winner" if name == champ else (f"round {dropped[name]}" + (f" ({left[name]})" if left.get(name) else "")
                                                     if name in dropped else "stayed in")
                for dx, v in ((0.0, _short(name, 34)), (2.6, _num(bests.get(name))), (3.8, why)):
                    page.text(x + dx, yy, v, size=8, weight="bold" if name == champ else "normal")
            done(out, page)

        # 6: every probe step's renders
        groups = racers(run) or [""]
        if "" in {r for (r, _s, _k) in run.images}:
            groups = [""] + [g for g in groups if g]
        for racer in groups:
            steps = sorted({s for (r, s, _k) in run.images if r == racer})
            per = 3
            for i in range(0, len(steps), per):
                page = new("Probe renders" + (f": {racer}" if racer else ""))
                page.read(grid_files(run, steps[i:i + per], ("face", "body"), 8, racer))  # (the whole page at once)
                yy = 0.9
                for step in steps[i:i + per]:
                    rec = record_at(run, step, racer)
                    best_row = is_best(run, racer, step)
                    x, y, w, h = page.card(0.5, yy, W - 1.0, 3.3, "")
                    if best_row:
                        page.box(0.5, yy, W - 1.0, 3.3, color="none", edge=GOLD, lw=2, z=3)
                    face = rec.get("gold_norm") if rec.get("gold_select") else rec.get("face_norm", rec.get("face"))
                    page.text(x, y - 0.02, f"Step {step}" + ("   ★ best checkpoint" if best_row else ""), size=10.5,
                              weight="bold", color=GOLD if best_row else INK)
                    page.text(x + w, y, f"face {_num(face)}   body {_num(rec.get('body_norm', rec.get('body')))}   "
                              f"score {_num(rec.get('combined'))}   smoothed {_num(rec.get('combined_ema'))}"
                              + ("" if rec.get("copy") is None else f"   copy {rec['copy']:.2f}"), size=8, color=MUTED, ha="right")
                    gy = y + 0.34
                    for kind, seeds, ch in (("face", 8, 0.8), ("body", 8, 1.2)):
                        if (racer, step, kind) in run.images:
                            probe_grid(page, x + 0.02, gy, run, [step], kind, seeds, ch, racer, gap=0.05)
                            gy += ch + 0.26
                    yy += 3.5
                done(out, page)

        # 6b: every probe step's renders, per person
        for person in people(run):
            steps = sorted({s_ for (p_, s_, _k) in run.person_images if p_ == person})
            for i in range(0, len(steps), 3):
                page = new(f"Probe renders: {person}")
                page.read(grid_files(run, steps[i:i + 3], ("face", "body"), 8, person=person))
                yy = 0.9
                for step in steps[i:i + 3]:
                    rec = person_record(run, step, person)
                    best_row = step == person_best(run, person)[1]
                    x, y, w, h = page.card(0.5, yy, W - 1.0, 3.3, "")
                    if best_row:
                        page.box(0.5, yy, W - 1.0, 3.3, color="none", edge=GOLD, lw=2, z=3)
                    face = rec.get("gold_norm") if rec.get("gold_select") else rec.get("face_norm", rec.get("face"))
                    page.text(x, y - 0.02, f"{person}, step {step}" + ("   ★ best checkpoint" if best_row else ""),
                              size=10.5, weight="bold", color=GOLD if best_row else INK)
                    page.text(x + w, y, f"face {_num(face)}   body {_num(rec.get('body_norm', rec.get('body')))}   "
                              f"score {_num(rec.get('combined'))}   smoothed {_num(rec.get('combined_ema'))}",
                              size=8, color=MUTED, ha="right")
                    gy = y + 0.34
                    for kind, seeds, ch in (("face", 8, 0.8), ("body", 8, 1.2)):
                        if (person, step, kind) in run.person_images:
                            probe_grid(page, x + 0.02, gy, run, [step], kind, seeds, ch, gap=0.05, person=person)
                            gy += ch + 0.26
                    yy += 3.5
                done(out, page)

        # 7: the dataset
        if run.dataset:
            page = new("Dataset")
            n_img = len(run.dataset)
            x, y, w, h = page.card(0.5, 0.9, W - 1.0, 6.0, f"{n_img} images: a spread through the set")
            count = min(24, n_img)
            picks = [run.dataset[round(i * (n_img - 1) / max(1, count - 1))] for i in range(count)]
            cols = 6
            cw, ch = (w - (cols - 1) * 0.06) / cols, (h - 3 * 0.06) / 4
            page.read(picks, max_px=300)
            for i, pth in enumerate(picks):
                page.picture(x + (i % cols) * (cw + 0.06), y + (i // cols) * (ch + 0.06), cw, ch, pth, max_px=300)
            x, y, w, h = page.card(0.5, 7.1, W - 1.0, 3.6, "Captions of three of them")
            yy = y
            for pth in picks[::max(1, count // 3)][:3]:
                try:
                    cap = read_caption_text(pth.with_suffix(".txt"))
                except OSError:
                    continue
                wrapped = _wrap(cap, 118)[:5]
                page.text(x, yy, pth.name, size=7.5, color=MUTED, weight="bold")
                page.text(x, yy + 0.18, "\n".join(wrapped), size=7.8, linespacing=1.35)
                yy += 0.3 + 0.17 * len(wrapped)
            done(out, page)

        # 8: the maps, at three points of the run
        if run.maps:
            rows_m = run.maps["rows"]
            picks = [rows_m[0], rows_m[len(rows_m) // 2], rows_m[-1]] if len(rows_m) >= 3 else rows_m
            for pic in run.maps["pictures"][:3]:
                page = new("Training maps")
                page.text(0.5, 0.85, "One training photo, and what the maps showed at three points of the run "
                          f"({maps_level(run)})", size=8.5, color=MUTED)
                yy = 1.15
                tile = 1.32
                for row in picks:
                    views = map_views(run, row, pic.get("id"))[:4]
                    if not views:
                        continue
                    x, y, w, h = page.card(0.5, yy, W - 1.0, 2.95, f"Step {row.get('step')}")
                    drawn = page.picture(x, y, tile, h - 0.2, run.maps["dir"] / str(pic.get("image")), max_px=360)
                    if drawn:
                        page.text(x + tile / 2, drawn[1] + drawn[3] + 0.05, "training photo", size=7, color=MUTED, ha="center")
                    for j, (label, grid) in enumerate(views):
                        tx = x + (j + 1) * (tile + 0.1)
                        drawn = page.heat(tx, y, tile, h - 0.2, grid)
                        if drawn:
                            page.text(tx + tile / 2, drawn[1] + drawn[3] + 0.05, label, size=7, color=MUTED, ha="center")
                    yy += 3.15
                done(out, page)

        # 9: files and the log's notes
        page = new("Files and notes")
        saved = [str(s) for s in st.get("saved") or []]
        x, y, w, h = page.card(0.5, 0.9, W - 1.0, 0.8 + 0.22 * max(1, len(saved)), "Saved files")
        for i, s in enumerate(saved or ["(none recorded)"]):
            page.text(x, y + i * 0.22, _short(s, 110), size=8)
        top = 1.95 + 0.22 * max(1, len(saved))
        notes = run.notes[:28]
        x, y, w, h = page.card(0.5, top, W - 1.0, min(A4[1] - top - 0.7, 0.8 + 0.34 * max(1, len(notes))),
                               f"Warnings and errors in the log ({len(run.notes)})")
        yy = y
        for level, text in notes:
            if yy > A4[1] - 1.1:
                break
            wrapped = _wrap(text, 112)[:2]
            page.text(x, yy, "▲" if level == "WARNING" else "■", size=7, color=ORANGE if level == "WARNING" else RED)
            page.text(x + 0.18, yy, "\n".join(wrapped), size=7.6, linespacing=1.3)
            yy += 0.17 * len(wrapped) + 0.08
        if not notes:
            page.text(x, y, "None.", size=8, color=MUTED)
        done(out, page)
        meta = out.infodict()
        meta["Title"] = f"Training run report: {run.job}"
        meta["Creator"] = f"RulZ AI Trainer {_version()}"
    return path


# ---------------------------------------------------------------- making the files


def generate(job_dir, out_dir=None, image: bool = True, pdf_file: bool = True, root=None) -> dict:
    """Write the run's report files. Returns {"image": Path, "pdf": Path} for the ones written. Raises ReportError
    when nothing can be made (no such folder, matplotlib missing)."""
    run = load(job_dir, root)
    out = Path(out_dir) if out_dir else run.job_dir / "report"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", run.job).strip("._") or "run"
    done = {}
    if image:
        done["image"] = summary(run, out / f"{name}_report.png")
    if pdf_file:
        done["pdf"] = pdf(run, out / f"{name}_report.pdf")
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write a training run's report: a summary picture and a PDF.")
    ap.add_argument("job_dir", help="the run's folder (output/<job>)")
    ap.add_argument("--out", help="where to write (default: <job folder>/report)")
    ap.add_argument("--image", action="store_true", help="the summary picture alone")
    ap.add_argument("--pdf", action="store_true", help="the PDF alone")
    ap.add_argument("--root", help="the folder the config's relative paths start from (default: the install)")
    args = ap.parse_args(argv)
    both = not (args.image or args.pdf)
    try:
        done = generate(args.job_dir, args.out, image=both or args.image, pdf_file=both or args.pdf, root=args.root)
    except ReportError as e:
        print(f"[no report] {e}", file=sys.stderr)
        return 1
    for path in done.values():
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
