"""Run history: what a training run's likeness scores looked like, kept after the job folder is reused.

Each run with likeness data writes one small JSON file in output/_history/ while it trains (so a crash keeps it) and
once more when it ends. The WebUI's Previous Runs tab lists them and overlays any number of them, like TensorBoard.
What is kept is what the Monitor's two likeness charts plot:

  * identity: the mean face and the mean body score of the sample images at each sampling step;
  * probes:   the smoothed face, body and combined score of the likeness probes at each probe step, and for a race
              each configuration's own (probes.racers, by name; "winner" for the probes after the race);

on the normalized scale (0 = a stranger, 100 = the references) where the run had one, else the raw percentages.
The probe images are kept too, as small JPEG copies in output/_history/<run id>/ (a later run with the same job name
overwrites the job folder's own), each with its step, kind, seed, configuration and that probe's scores
(probe_images), for the Previous Runs tab's side-by-side comparison. The region sweeps are kept in the record
(sweeps: per step the training and held-out shares per region) and the training maps as a copy of the job's
training_maps/ files in output/_history/<run id>/maps/ (record "maps": true; copied when the run ends). Runs from before the history existed are imported
from their job folders' status.json."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from . import clarity, storage, trainclock
from .train_queue import read_object

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
HISTORY_DIR = ROOT / "output" / "_history"  # the default; the user can choose another (history_dir())
SCAN_DIRS = ("_history", "_crops")  # folders under output/ that are not jobs
CONFIG_KEYS = ("job_name", "preset", "network_type", "lora_rank", "lokr_factor", "oft_block_size", "boft_stages",
               "oftlora_oft_lr_ratio", "combined_lokr_lr_ratio", "delora_lambda", "dora", "psoft_svd", "psoft_svd_niter", "psoft_scales", "psoft_orthogonal",
               "attn_localize", "id_align", "learning_rate", "optimizer", "lr_scheduler", "lr_min_factor",
               "adam_beta2", "steps", "batch_size", "lora_ema", "weight_noise", "weight_noise_mode",
               "weight_noise_bound_norm", "module_dropout", "cep_gamma", "automagic_lr_reset", "automagic_lr_reset_to",
               "automagic_taper", "automagic_taper_to", "automagic_depth_rates", "automagic_momentum",
               "face_weight", "body_weight", "face_loss_weight", "body_loss_weight", "crop_augment", "isolation",
               "finetune", "race", "timestep_sampling", "resolution_shift", "likeness_curriculum", "face_scale_span", "face_scale_curve",
               "body_scale_span", "body_scale_curve", "probe_face_prompt", "probe_body_prompt", "probe_seed",
               "probe_seeds", "probe_size", "probe_steps", "probe_cfg", "sample_downscale", "sample_sampler",
               "sample_lcm_noise", "sample_lcm_noise_end", "mgit_temperature", "mgit_temperature_end", "turbo_lora",
               "guidance_lora", "preview_recipe",
               "resolutions",
               "reward_steps", "body_align", "selftrain", "probe_ema", "body_score", "face_model", "lora_plus_ratio", "race_follow",
               "race_patience_rising", "race_pick", "seed", "experiment", "experiment_arm")


def history_dir() -> Path:
    """Where the history is kept now: the folder the user chose (storage.json), else HISTORY_DIR. Read at every call,
    so a change takes effect without a restart."""
    chosen = storage.history_dir_setting()
    return chosen if chosen is not None else HISTORY_DIR


def missing_root() -> Path | None:
    """The folder the user chose for the history when it is not there (an unplugged drive, an offline share), else
    None. It is never created again silently: the page shows a banner and saves are skipped."""
    chosen = storage.history_dir_setting()
    if chosen is not None and not chosen.is_dir():
        return chosen
    return None


def _can_write(root: Path) -> bool:
    """False (with a warning) when the history is being moved or its chosen folder is missing: the write waits."""
    if storage.history_move_active():
        log.info("Run history not saved: the save folder is being moved; the next save repeats it")
        return False
    chosen = storage.history_dir_setting()
    if chosen is not None and not chosen.is_dir():  # whichever root a caller names: a chosen one is never made up
        log.warning("Run history not saved: the save folder %s was not found (is the drive connected?). "
                    "Change it on the Previous Runs page.", chosen)
        return False
    return True


def new_run_id(job_name: str, now: float | None = None) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", job_name).strip("._") or "job"
    return f"{safe}-{datetime.fromtimestamp(now or time.time()):%Y%m%d-%H%M%S}"


def _mean_by_step(rows: list[tuple[int, float | None]]) -> list[list]:
    per: dict[int, list[float]] = {}
    for step, v in rows:
        if v is not None:
            per.setdefault(int(step), []).append(float(v))
    return [[s, round(sum(v) / len(v), 1)] for s, v in sorted(per.items())]


def identity_series(face_scores: list[dict]) -> dict:
    """The mean face and body score per sampling step (the Monitor's Identity similarity chart), normalized when any
    sample carries a normalized score, else the raw percentages."""
    normalized = any(sc.get("combined_norm") is not None for sc in face_scores)
    pick = (lambda sc, n, r: sc.get(n)) if normalized else (lambda sc, n, r: sc.get(r))  # noqa: E731
    return {"normalized": normalized,
            "face": _mean_by_step([(sc["step"], pick(sc, "face_norm", "percent")) for sc in face_scores]),
            "body": _mean_by_step([(sc["step"], pick(sc, "body_norm", "body_percent")) for sc in face_scores])}


_RACE_IMAGE = re.compile(r"^(?P<name>.+?)_step(?P<step>\d{6})_(?P<rest>.+)\.png$")


def probe_racer(rec: dict, names) -> str:
    """The race configuration a probe record belongs to (its images carry the name as a prefix); "" for a probe
    outside the race (the winner training on after it)."""
    for p in rec.get("images") or []:
        m = _RACE_IMAGE.match(Path(p).name)
        if m and m["name"] in names:
            return m["name"]
    return ""


def kept_probes(rows: list[dict], racer=lambda rec: "") -> list[dict]:
    """The probe records of the run as it went on: likeness.jsonl is only ever added to, so a run carried on from an
    earlier state in its own folder has the steps after that state twice. A record at or after the step of a later one
    is of the part that was thrown away. racer(record): the configuration it belongs to (each counts its own steps)."""
    lines: dict[str, list[dict]] = {}
    dropped = set()
    for rec in rows:
        step = rec.get("step")
        if not isinstance(step, (int, float)):
            continue
        line = lines.setdefault(racer(rec), [])
        while line and line[-1]["step"] >= step:
            dropped.add(id(line.pop()))
        line.append(rec)
    return [rec for rec in rows if id(rec) not in dropped]


def probe_series(probes: list[dict], names=()) -> dict:
    """The smoothed face, body and combined score per probe (the Likeness probes chart), all probes together; with a
    race's configuration names also each configuration's own under "racers" (the winner's after the race:
    "winner")."""
    def pts(key: str, fallback: str | None = None) -> list[list]:
        out = []
        for pr in probes:
            v = pr.get(key)
            if v is None and fallback:
                v = pr.get(fallback)
            if v is not None:
                out.append([pr["step"], round(v, 1)])
        return out

    out = {"face": pts("face_norm_ema", "face_ema"), "body": pts("body_norm_ema", "body_ema"),
           "combined": pts("combined_ema")}
    for key in ("face_clarity", "body_clarity"):  # clarity.py: the step means, only when the run measured any
        series = pts(key)
        if series:
            out[key] = series
    if names:
        by: dict[str, list[dict]] = {}
        for pr in probes:
            by.setdefault(probe_racer(pr, names), []).append(pr)
        out["racers"] = {(n or "winner"): probe_series(by[n]) for n in [*names, ""] if n in by}
    return out


# (per-person likeness: step<N>_<person>_<kind>_<K>.png, the person's key letters and digits only)
_PROBE_IMAGE = re.compile(r"step(?P<step>\d{6})_(?:(?P<person>[A-Za-z0-9]+)_)?(?P<kind>face|body)_(?P<seed>\d+)\.png$")
PROBE_THUMB_PX = 768  # the copies' longest side (probes render at probe_size, 512 by default)


def _source(path: str, base: Path | None = None) -> Path:
    """Where a probe image is: the trainer's folder for a local run; with base (a downloaded vast.ai run's folder)
    its probes/ folder, by file name, since the status.json paths are the instance's."""
    if base is not None:
        return base / "probes" / Path(path).name
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _keep_picture(src: Path, dest: Path) -> bool:
    """A probe picture copied as a JPEG of at most PROBE_THUMB_PX; False for a damaged or huge one."""
    from PIL import Image
    from .pictures import to_rgb

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = to_rgb(im)
            im.thumbnail((PROBE_THUMB_PX, PROBE_THUMB_PX))
            im.save(dest, quality=90)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False
    return True


def keep_probe_images(run_id: str, status: dict, root: Path | None = None, base: Path | None = None) -> list[dict]:
    """Copy the run's probe images into root/<run id>/ (JPEG, at most PROBE_THUMB_PX; already copied ones are kept)
    and return their entries: {"step", "kind", "seed", "racer", "file" (relative to root), "face", "body",
    "combined"} with that probe's scores (normalized where the run had them). base: the folder a vast.ai run was
    downloaded to (its images are looked for in base/probes/)."""
    root = history_dir() if root is None else root
    names = race_names(status)
    out = []
    found = []  # each picture with its record; src: the picture when its copy is still to be made
    todo: dict[Path, Path] = {}  # {copy: picture}
    for rec in status.get("probes") or []:
        racer = probe_racer(rec, names) if names else ""
        norm = rec.get("face_norm") is not None or rec.get("body_norm") is not None
        scores = {"face": rec.get("face_norm") if norm else rec.get("face"),
                  "body": rec.get("body_norm") if norm else rec.get("body"), "combined": rec.get("combined")}
        for img in rec.get("images") or []:
            m = _PROBE_IMAGE.search(Path(img).name)
            if not m:
                continue
            person = m["person"] or ""
            name = (f"{racer + '_' if racer else ''}step{int(m['step']):06d}_{person + '_' if person else ''}"
                    f"{m['kind']}_{m['seed']}.jpg")
            dest = root / run_id / name
            if not dest.is_file():
                src = _source(img, base)
                if not src.is_file() and dest not in todo:  # (the copy a picture before it makes is this one's too)
                    continue
                todo.setdefault(dest, src)
            else:
                src = None
            found.append((rec, racer, scores, img, m, person, name, dest, src))
    kept: dict[Path, bool] = {}
    if todo:  # several at once: a run downloaded from vast.ai brings hundreds of pictures
        from .pictures import on_threads

        kept = dict(zip(todo, on_threads(lambda dest: _keep_picture(todo[dest], dest), todo)))
    for rec, racer, scores, img, m, person, name, dest, src in found:
        if src is not None and not kept[dest]:
            if src == todo[dest] or not _keep_picture(src, dest):  # (else another picture under the same name)
                continue
            kept[dest] = True
        entry = {"step": int(rec.get("step", m["step"])), "kind": m["kind"], "seed": int(m["seed"]),
                 "racer": racer, "file": f"{run_id}/{name}", **scores}
        sharp = clarity.picture_named((rec.get("people") or {}).get(person) if person else rec, Path(img).name)
        if sharp is not None:  # clarity.py: this picture's index and the area it was measured at
            entry["clarity"], entry["clarity_area"] = sharp
        if person:  # per-person likeness: the render is that person's, with that person's scores
            own = (rec.get("people") or {}).get(person) or {}
            own_norm = own.get("face_norm") is not None or own.get("body_norm") is not None
            entry.update(person=person, face=own.get("face_norm") if own_norm else own.get("face"),
                         body=own.get("body_norm") if own_norm else own.get("body"),
                         combined=own.get("combined"))
        out.append(entry)
    return out


def probe_raw(status: dict) -> dict:
    """The raw probe scores, enough to rebuild the likeness spreadsheet with any scale after the job folder is gone:
    {"names": the race's configurations, "records": [{"step", "face", "body", "gold" (where the gold face judged the run),
    "racer" (a race), "scale" (the logged scale, where it changes)}]}. A probe logged twice (the step-0 probe) is kept once, the later copy."""
    names = race_names(status)
    out: list[dict] = []
    last_scale: dict[str, dict] = {}
    for rec in status.get("probes") or []:
        racer = probe_racer(rec, names) if names else ""
        e = {"step": rec.get("step"), "face": rec.get("face"), "body": rec.get("body")}
        for key in ("face_clarity", "body_clarity", "clarity_seeds", "clarity_detail"):  # clarity.py (when measured)
            if rec.get(key) is not None:
                e[key] = rec[key]
        if rec.get("gold_select") and rec.get("gold") is not None:  # the face the run judged by (face_gold_select)
            e.update(gold=rec["gold"], gold_select=True)
            if rec.get("gold_name"):
                e["gold_name"] = rec["gold_name"]
        if names:
            e["racer"] = racer
        scale = rec.get("scale")
        if out and out[-1]["step"] == e["step"] and out[-1].get("racer") == e.get("racer"):
            dropped = out.pop()
            if "scale" in dropped:
                last_scale.pop(racer, None)
        if scale and last_scale.get(racer) != scale:
            e["scale"] = scale
            last_scale[racer] = scale
        out.append(e)
    return {"names": names, "records": out}


def rescore(record: dict, face_span: float, face_curve: float, body_span: float, body_curve: float,
            face_weight: float, body_weight: float) -> dict | None:
    """The run's probe series (probe_series' shape) rebuilt from its raw scores on other scale settings: its own
    floors and references' levels, the given span / curve per kind and weights, its own smoothing. None for a run
    without raw scores (probe_raw)."""
    from .likeness import ANCHORED_BODY_SCALE, MIN_ROOM_SHARE, MIN_SPAN, combine, normalize
    from .likeness_export import _groups, _reference_levels

    raw = record.get("probe_raw") or {}
    records = raw.get("records") or []
    if not records:
        return None
    names = raw.get("names") or []
    a = float((record.get("config") or {}).get("probe_ema", 0.5))
    anchored = (record.get("config") or {}).get("body_score") == "anchored"
    if anchored:  # the anchored body score's scale is fixed: 0 to the references' mean, linear
        body_span = body_curve = 1.0
    shape = {"face": (face_span, face_curve), "body": (body_span, body_curve), "gold": (face_span, face_curve)}

    def tops(rows: list[dict]) -> dict:
        out = {}
        levels = _reference_levels(rows, None)
        if judged_by_gold(rows):
            levels["gold"] = _reference_levels(rows, None, "gold")["face"]
        for kind, (floor, ref) in levels.items():
            least = max(MIN_SPAN[kind], MIN_ROOM_SHARE[kind] * (100.0 - floor))
            out[kind] = (floor, floor + (max(ref, floor + least) - floor) * shape[kind][0])
        if anchored:
            out["body"] = ANCHORED_BODY_SCALE
        return out

    def judged_by_gold(rows: list[dict]) -> bool:
        return any(r.get("gold_select") and r.get("gold") is not None for r in rows)

    def points(rows: list[dict]) -> list[tuple]:
        """(step, face, body, combined) per probe, smoothed within these rows. Combined takes the face that judged the
        run: the gold recognizer's where the records keep it."""
        scale, ema, out = tops(rows), {"face": None, "body": None, "gold": None}, []
        judge = "gold" if judged_by_gold(rows) else "face"
        for r in rows:
            norm = {}
            for kind in {"face": 0, "body": 0, judge: 0}:
                v = r.get(kind)
                if v is not None:
                    ema[kind] = v if ema[kind] is None else a * ema[kind] + (1 - a) * v
                norm[kind] = normalize(ema[kind], *scale[kind], shape[kind][1])
            out.append((r["step"], norm["face"], norm["body"],
                        combine(norm[judge], norm["body"], face_weight, body_weight)))
        return out

    def series(pts: list[tuple]) -> dict:
        return {key: [[p[0], round(p[i], 1)] for p in pts if p[i] is not None]
                for i, key in ((1, "face"), (2, "body"), (3, "combined"))}

    if not names:
        return series(points(records))
    by_record: dict[int, tuple] = {}
    racers = {}
    for label, rows in _groups(records, names):
        pts = points(rows)  # each configuration smoothed on its own, as its controller did
        racers[label] = series(pts)
        by_record.update({id(r): p for r, p in zip(rows, pts)})
    out = series([by_record[id(r)] for r in records])  # all probes in order (the table's last / best)
    out["racers"] = racers
    return out


def race_names(status: dict) -> list[str]:
    return [str(n) for n in ((status.get("race") or {}).get("names") or [])]


def sweep_series(status: dict, folder=None) -> list[dict]:
    """The run's region sweeps, compact: [{"step", "train": {region: share}, "held": {region: share}}] oldest first,
    from the status's region_sweep history, else (a status written without one) the folder's region_sweep.jsonl. A step
    seen twice keeps the later row; the shares (of the starting error that is gone) are rounded to 5 decimals."""
    configs = list((status.get("region_sweep_race") or {}).get("configs") or [])
    if folder is not None:
        races = []
        for path in Path(folder).glob("region_sweep.race*.jsonl"):
            match = re.fullmatch(r"region_sweep\.race(\d+)\.jsonl", path.name)
            if match:
                races.append((int(match.group(1)), path))
        for index, path in sorted(races):  # by the integer index: race10 after race2
            try:
                entry = next((c for c in configs if c.get("index") == index), None)
                if entry is None:
                    entry = {"index": index}
                    configs.append(entry)
                if not entry.get("history"):
                    with path.open(encoding="utf-8") as f:
                        parsed = []
                        for line in f:
                            try:
                                parsed.append(json.loads(line))
                            except ValueError:
                                continue
                    entry = dict(entry, history=parsed)
                    configs = [entry if c.get("index") == index else c for c in configs]
            except (OSError, ValueError):
                continue
    if configs:
        configs.sort(key=lambda c: c.get("index") if isinstance(c.get("index"), int) else 0)
        eligible = [c for c in configs if not c.get("dropped") and not c.get("failed")] or configs
        def last_step(c):
            steps = [r.get("step", 0) for r in c.get("history") or [] if isinstance(r, dict)
                     and isinstance(r.get("step"), (int, float))]
            return max(steps, default=c.get("step") or 0)
        chosen = max(eligible, key=last_step)
        rows = list(chosen.get("history") or ([chosen] if "step" in chosen else []))
    else:
        rows = list(((status.get("region_sweep") or {}).get("history")) or [])
    if not rows and folder is not None:
        try:
            with open(Path(folder) / "region_sweep.jsonl", encoding="utf-8") as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue  # a line still being written
        except OSError:
            pass
    by: dict[int, dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            step = int(row["step"])
        except (KeyError, TypeError, ValueError):
            continue
        entry: dict = {"step": step}
        for key in ("train", "held"):
            vals = row.get(key)
            entry[key] = {str(r): round(float(v), 5) for r, v in (vals.items() if isinstance(vals, dict) else ())
                          if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if entry["train"] or entry["held"]:
            by[step] = entry
    return [by[s] for s in sorted(by)]


MAPS_SUBDIR = "maps"  # root/<run id>/maps/: the kept copy of the job's training_maps/ folder
MAPS_DIRNAME = "training_maps"  # trainmaps.DIRNAME (not imported here)


def keep_maps(run_id: str, job_dir, root: Path | None = None) -> bool:
    """Copy the job's training_maps/ files (probes.json, maps.jsonl, probe_*.jpg) into root/<run id>/maps/; a file
    already there with the same size and modification time is left alone. True when the kept copy has maps."""
    root = history_dir() if root is None else root
    import shutil

    src = Path(job_dir) / MAPS_DIRNAME if job_dir else None
    dest = root / run_id / MAPS_SUBDIR
    if src is not None and (src / "maps.jsonl").is_file():
        for p in [src / "probes.json", src / "maps.jsonl", *sorted(src.glob("probe_*.jpg"))]:
            try:
                if not p.is_file():
                    continue
                st, target = p.stat(), dest / p.name
                if target.is_file() and (target.stat().st_size, target.stat().st_mtime_ns) == (st.st_size,
                                                                                              st.st_mtime_ns):
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
            except OSError:
                continue
    return (dest / "maps.jsonl").is_file()


def _valid_clock(value) -> bool:
    try:
        return trainclock.Clock.from_dict(value) is not None
    except (TypeError, ValueError, OverflowError):
        return False


def build_record(cfg: dict, arch: str, run_id: str, started: float, status: dict, state: str,
                 updated: float | None = None, folder=...) -> dict:
    """folder: where the run's files are when that is not the config's output_dir/job_name (a vast.ai download), or None
    when they are not here; its region_sweep.jsonl stands in for a status without the sweep history."""
    job_dir = Path(cfg.get("output_dir") or "output") / cfg.get("job_name", "")
    record = {"version": 1, "id": run_id, "job": cfg.get("job_name", ""), "job_dir": str(job_dir.resolve()),
            "label": "", "arch": arch,
            "started": started, "updated": updated or time.time(), "state": state,
            "step": status.get("step") or 0, "total": status.get("total") or cfg.get("steps") or 0,
            "config": {k: cfg[k] for k in CONFIG_KEYS if k in cfg},
            "config_all": dict(cfg),  # the whole config, for Run again and Compare settings
            "identity": identity_series(status.get("face_scores") or []),
            "probes": probe_series(status.get("probes") or [], race_names(status)),
            "probe_raw": probe_raw(status),
            "sweeps": sweep_series(status, job_dir if folder is ... else folder)}
    clock = status.get("clock")
    if _valid_clock(clock):
        record["clock"] = clock
    racers = status.get("clock_racers")
    if isinstance(racers, dict) and all(isinstance(k, str) and _valid_clock(v)
                                       for k, v in racers.items()):
        record["clock_racers"] = racers
    if isinstance(status.get("clock_of"), str):
        record["clock_of"] = status["clock_of"]
    return record


def full_config(record: dict, job_dir=None, all_keys=None) -> tuple[dict, list[str]]:
    """The settings of a run: (config, keys not recorded). The record's config_all when it has one, else the
    config.yaml in job_dir (the caller passes it only while that folder still holds this run), else the subset
    CONFIG_KEYS kept ("config"), where the keys not recorded are those of all_keys (every TrainConfig key, from the
    caller) that the subset lacks. A full config has no missing keys."""
    full = record.get("config_all")
    if isinstance(full, dict) and full:
        return dict(full), []
    if job_dir is not None:
        path = Path(job_dir) / "config.yaml"
        try:
            from .config import quick_yaml

            loaded = quick_yaml(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - missing or unreadable: the subset
            loaded = None
        if isinstance(loaded, dict) and loaded:
            return loaded, []
    subset = dict(record.get("config") or {})
    return subset, sorted(k for k in (all_keys or ()) if k not in subset)


def has_data(record: dict) -> bool:
    return any(record["identity"].get(k) for k in ("face", "body")) or any(
        record["probes"].get(k) for k in ("face", "body", "combined"))


VAST_PREFIX = "vast-"


def cloud_of(rec) -> str:
    """The name of the cloud of a Fleet's run, or of a saved run's `source` (kind "vast": any rented machine): SaladCloud's
    machines are `salad:<name>`, vast.ai's a number."""
    return "SaladCloud" if str((rec or {}).get("instance") or "").startswith("salad:") else "vast.ai"


# What stays when a saved run of that cloud is removed from the list (the classic Previous Runs page).
STAYS = {"vast.ai": "Runs from vast.ai are removed from this list only: the Fleet tab's record of them and the files you "
                    "downloaded stay.",
         "SaladCloud": "Runs from SaladCloud are removed from this list only: what came from there stays on this PC, in the "
                       "folder .rulz_salad of your user. Import old runs does not bring them back."}


def _of_clouds(runs) -> dict[str, int]:
    names = [cloud_of(r["source"]) for r in runs if (r.get("source") or {}).get("kind") == "vast"]
    return {c: names.count(c) for c in STAYS if c in names}


def clouds_text(runs) -> str:
    """How many of these saved runs came from each cloud, to put after their count: ", 2 from vast.ai"."""
    return "".join(f", {n} from {c}" for c, n in _of_clouds(runs).items())


def stay_texts(runs) -> list[str]:
    """What stays when these saved runs are removed from the list, a text per cloud."""
    return [STAYS[c] for c in _of_clouds(runs)]


HIDDEN_VAST = "_hidden_vast.json"
FLEET_RUNS_DIR = Path(os.environ.get("RULZ_VAST_HOME") or Path.home() / ".rulz_vast") / "fleet" / "runs"
# the Fleet's run state -> the history's
VAST_STATES = {"done": "finished", "error": "error", "ended": "stopped", "running": "running"}
# the shape of an imported vast.ai record, kept in its stamp: raise it whenever import_fleet_runs starts keeping
# something new (2: sweeps and maps, 3.47.0; 4: the full config, config_all), so the runs imported before that are imported once more. Without it a
# finished run's stamp never changes and its record never gets the new fields (3.47.0 left the runs imported under
# 3.46.0 without region sweeps on Previous Runs).
VAST_IMPORT_VERSION = 4

REPLACE_TRIES = 6  # on Windows a reader (the Previous Runs poll, a scan) can briefly hold the target open


def _replace(tmp: Path, path: Path) -> None:
    """os.replace, tried again for a moment while Windows refuses it (as atomic._replace, which this module does not
    import: atomic loads PyTorch, and nothing else here needs it)."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _write(path: Path, record) -> None:
    """A history file written whole: into a temporary file beside it, which then takes its place. The trainer
    (save_run) and the WebUI (set_label) write the same file from two processes, so each write has a temporary name
    of its own: with one shared <id>.tmp a writer could move the other's half-written file into place, or find its
    own gone. The name does not end in .json, so list_runs and signature never read one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(record), encoding="utf-8")
        _replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def save_run(cfg, run_id: str, started: float, status: dict, state: str = "running",
             root: Path | None = None) -> Path | None:
    """Write (or update) this run's history file; nothing for a run that has no likeness data yet. A label the user
    gave the run is kept."""
    root = history_dir() if root is None else root
    record = build_record(cfg.to_dict(), cfg.arch_name(), run_id, started, status, state)
    if not has_data(record) or not _can_write(root):
        return None
    path = root / f"{run_id}.json"
    record["probe_images"] = keep_probe_images(run_id, status, root)
    # the maps are copied once the run is over (this runs often while it trains); a copy already kept stays marked
    if state != "running":
        keep_maps(run_id, record["job_dir"], root)
    if (root / run_id / MAPS_SUBDIR / "maps.jsonl").is_file():
        record["maps"] = True
    # the label is read last, right before the write: copying the pictures takes a while, and a label the WebUI set
    # meanwhile (set_label) was written over with the one read before it
    for left in range(3 if state != "running" else 0, -1, -1):  # (the last save of a run is worth a longer wait)
        try:
            record["label"] = read_object(path).get("label", "")
            break
        except ValueError:  # (damaged: written anew)
            break
        except OSError:  # held by another program: written now, the label would be lost
            if left:
                continue
            if state != "running":
                raise
            return None  # (the next save repeats it)
    _write(path, record)
    storage.write_marker(root, "history")
    return path


_BIG_EXPONENT = re.compile(r"[eE]\+?\d{3}")
_LONG_NUMBER, _LONG_NUMBER_10TH = re.compile(r"\d{200}"), re.compile(r"\d{20}")


def _not_finite(text: str) -> bool:
    """True when a record's text holds NaN, Infinity or what a number too large for a float can look like (an exponent
    of three digits, 200 digits in a row). One pattern for all of it took several times as long as parsing the record.
    200 digits in a row are 20 in every 10th character, which is what is looked for first."""
    return ("NaN" in text or "Infinity" in text or _BIG_EXPONENT.search(text) is not None
            or (_LONG_NUMBER_10TH.search(text[::10]) is not None and _LONG_NUMBER.search(text) is not None))


def _finite(x):
    """x (from JSON) without NaN, Infinity and numbers too large for a float: None in their place. A chart point
    ([step, value]) that held one and a probe whose step was one are left out of their list. A run's settings stay as
    they are: an infinite one is allowed (hull_clip: no clipping) and Run again needs it."""
    if isinstance(x, dict):
        return {k: v if k in ("config", "config_all") else _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        out = []
        for v in x:
            new = _finite(v)
            if isinstance(v, list) and len(v) == 2 and None in new and None not in v:
                continue
            if isinstance(v, dict) and v.get("step") is not None and new["step"] is None:
                continue
            out.append(new)
        return out
    if isinstance(x, (int, float)):
        try:
            return x if math.isfinite(x) else None
        except OverflowError:
            return None
    return x


def _healed(rec: dict) -> dict:
    """A saved record that holds numbers that are not finite (imported before import_fleet_runs left them out), as the
    readers can use it: the whole Runs list failed on one."""
    rec = _finite(rec)
    for key in ("step", "total", "started", "updated"):
        if rec.get(key) is None:
            rec[key] = 0
    return rec


# the records list_runs parsed, by file name with the time and size they were read at, of one history folder: a running
# training rewrites its own record at every probe and save, and every other one was parsed again for it
_parsed: dict = {"root": None, "files": {}}
_parsed_lock = threading.Lock()
PARSED_SETTLED = 2.0  # seconds: a file written this recently is read again (two writes can share a time stamp)


def _read_run(path: Path) -> dict | None:
    """A saved run's record; None for a file that is not one."""
    text = path.read_text(encoding="utf-8")
    try:
        rec = json.loads(text)
        if isinstance(rec, dict) and rec.get("id") and "identity" in rec and "probes" in rec:
            return _healed(rec) if _not_finite(text) else rec
    except ValueError:
        pass
    return None


def list_runs(root: Path | None = None) -> list[dict]:
    """Every saved run, newest first. Each record is the caller's own dict, but what is in it is shared with the next
    call: replace a value (rec["probes"] = ...), never change one in place."""
    root = history_dir() if root is None else root
    key = os.path.abspath(root)
    with _parsed_lock:
        before = _parsed["files"] if _parsed["root"] == key else {}
    now, files, runs = time.time(), {}, []
    for p in sorted(root.glob("*.json")) if root.is_dir() else []:
        if p.name.startswith("_"):  # _hidden_vast.json and the like: not a run
            continue
        try:
            st = p.stat()
            stamp = (st.st_mtime_ns, st.st_size)
            held = before.get(p.name)
            rec = held[1] if held is not None and held[0] == stamp else _read_run(p)
        except (OSError, ValueError):
            continue
        if now - st.st_mtime > PARSED_SETTLED:
            files[p.name] = (stamp, rec)
        if rec is not None:
            runs.append(dict(rec))
    with _parsed_lock:
        _parsed.update(root=key, files=files)
    return sorted(runs, key=_started, reverse=True)


def _started(rec: dict) -> float:
    try:
        return float(rec.get("started") or 0)
    except (TypeError, ValueError, OverflowError):  # text or a list, from a damaged record or an instance
        return 0.0


def experiment_of(record: dict) -> tuple[str, str]:
    """(experiment, arm) a run was tagged with: its full config (config_all) first, else the kept subset (config);
    ("", "") for a run that was not tagged."""
    for key in ("config_all", "config"):
        cfg = record.get(key)
        if isinstance(cfg, dict) and (cfg.get("experiment") or cfg.get("experiment_arm")):
            return str(cfg.get("experiment") or "").strip(), str(cfg.get("experiment_arm") or "").strip()
    return "", ""


EXPERIMENTS_FILE = "_experiments.json"  # beside the runs; the leading _ keeps list_runs and signature off it
EXPERIMENT_CHOICE_KEYS = ("metric", "start", "how", "baseline_arm")


def load_experiments(root: Path | None = None) -> dict:
    """{experiment name: {"metric", "start", "how", "baseline_arm"}}, the panel choices kept per experiment. Runs link
    to an experiment by their own config keys, so this holds nothing else; a missing or broken file reads as empty."""
    root = history_dir() if root is None else root
    try:
        data = json.loads((root / EXPERIMENTS_FILE).read_text(encoding="utf-8"))
        found = data.get("experiments") if isinstance(data, dict) else None
    except (OSError, ValueError):
        return {}
    if not isinstance(found, dict):
        return {}
    return {str(name): dict(choices) for name, choices in found.items() if isinstance(choices, dict)}


EXPERIMENTS_LOCK = "_experiments.lock"
EXPERIMENTS_READ_TRIES = 5
_experiment_locks: dict = {}


class ExperimentsUnreadable(Exception):
    """The experiments file is there and could not be read for a write, so nothing was written. `corrupt` is False:
    it stayed locked or unreadable (a reader on Windows, a permission); the busy lock is ExperimentsBusy."""

    def __init__(self, path, detail: str = ""):
        super().__init__(f"Your experiment choices file {Path(path).name} could not be read"
                         + (f" ({detail})" if detail else "") + "; nothing was saved.")
        self.path, self.detail = Path(path), detail


class ExperimentsBusy(ExperimentsUnreadable):
    """The cross-process lock on the experiments file could not be taken: nothing was read for writing or written."""

    def __init__(self, path, detail: str = ""):
        super().__init__(path, detail)
        self.args = ("Your experiment choices file is busy; nothing was saved.",)


class HistoryUnavailable(PermissionError):
    """The history folder cannot be written now (save_experiment_ex's check before anything is read)."""


def _try_os_lock(f) -> bool:
    """The OS lock on an open file without waiting: True when taken."""
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _enter_lock(lock, wait: float | None) -> None:
    """lock.__enter__(), or with `wait` seconds at most (OSError when the lock stays held: another thread or another
    process is writing). The lock is let go by lock.__exit__ as usual."""
    if wait is None:
        lock.__enter__()
        return
    deadline = time.monotonic() + wait
    if not lock.threads.acquire(timeout=max(0.0, wait)):
        raise OSError("the experiments file is being written by another page")
    if lock.depth > 0:  # (this thread holds it already: re-entrant)
        lock.depth += 1
        return
    f = None
    try:
        lock.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(lock.path, "a+b")  # noqa: SIM115
        while not _try_os_lock(f):
            if time.monotonic() >= deadline:
                raise OSError("the experiments file is being written by another program")
            time.sleep(0.05)
    except BaseException:
        if f is not None:
            with contextlib.suppress(OSError):
                f.close()
        lock.threads.release()
        raise
    lock.file, lock.depth = f, 1


def _experiments_lock(root: Path):
    from .train_queue import QueueLock

    key = str(Path(root).resolve())
    lock = _experiment_locks.get(key)
    if lock is None:
        lock = _experiment_locks.setdefault(key, QueueLock(Path(root) / EXPERIMENTS_LOCK, strict=True))
    return lock


def _read_experiments_for_write(path: Path) -> tuple[dict, bool]:
    """({name: choices}, corrupt) for a writer that holds the lock: a missing file is ({}, False); a file that was
    read and is not the experiments object is ({}, True) (it is moved aside, never written over); one that stays
    locked or cannot be read raises ExperimentsUnreadable (nothing is replaced)."""
    text = None
    for attempt in range(EXPERIMENTS_READ_TRIES):
        try:
            text = path.read_text(encoding="utf-8")
            break
        except FileNotFoundError:
            return {}, False
        except PermissionError as e:
            if attempt == EXPERIMENTS_READ_TRIES - 1:
                raise ExperimentsUnreadable(path, str(e)) from e
            time.sleep(0.05 * (attempt + 1))
        except UnicodeDecodeError:
            return {}, True
        except OSError as e:
            raise ExperimentsUnreadable(path, str(e)) from e
    try:
        data = json.loads(text)
    except ValueError:
        return {}, True
    found = data.get("experiments") if isinstance(data, dict) else None
    if not isinstance(found, dict):
        return {}, True
    return {str(n): dict(c) for n, c in found.items() if isinstance(c, dict)}, False


def _move_aside(path: Path) -> Path:
    """The unreadable file renamed to `_experiments.unreadable-<YYYYmmdd-HHMMSS>.json` (the hidden lists likewise; a
    number added when that name is taken), as votes.py keeps an unreadable votes file. Callers hold the lock."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target, n = path.with_name(f"{path.stem}.unreadable-{stamp}.json"), 1
    while target.exists():
        n += 1
        target = path.with_name(f"{path.stem}.unreadable-{stamp}-{n}.json")
    _replace(path, target)
    return target


def save_experiment_ex(name: str, choices: dict, root: Path | None = None,
                       wait: float | None = None) -> tuple[dict, str | None]:
    """Keep one experiment's panel choices, the writer both pages share: under the cross-process lock
    (_experiments.lock), read, change one entry, written whole and atomically. Returns (the choices kept, the name the
    unreadable file was moved aside to, else None). A file that is there and cannot be parsed is moved aside
    (_experiments.unreadable-<time>.json) before the new one is written, never written over. Raises ValueError (no
    name), ExperimentsBusy (the lock), ExperimentsUnreadable (the file stays locked or unreadable: nothing written),
    HistoryUnavailable (a PermissionError) when the history folder cannot be written now, OSError for a failed write
    (PermissionError: the file is held by another program). wait: seconds to wait for the lock at most (the new UI's
    route: 2), else ExperimentsBusy; None waits as the classic page always has."""
    root = history_dir() if root is None else Path(root)
    name = str(name or "").strip()
    if not name:
        raise ValueError("No experiment named.")
    if not _can_write(root):
        raise HistoryUnavailable("The history folder is not available.")
    kept = {k: choices[k] for k in EXPERIMENT_CHOICE_KEYS if k in choices}
    path = root / EXPERIMENTS_FILE
    lock = _experiments_lock(root)
    try:
        _enter_lock(lock, wait)
    except OSError as e:
        raise ExperimentsBusy(path, str(e)) from e
    try:
        everything, corrupt = _read_experiments_for_write(path)
        moved = None
        if corrupt:
            try:
                moved = _move_aside(path).name
            except OSError as e:  # it cannot be kept, so it is not replaced
                raise ExperimentsUnreadable(path, str(e)) from e
        everything[name] = kept
        _write(path, {"version": 1, "experiments": everything})
    finally:
        lock.__exit__(None, None, None)
    return kept, moved


def save_experiment(name: str, choices: dict, root: Path | None = None) -> bool:
    """Keep one experiment's panel choices (save_experiment_ex: locked, atomic, an unreadable file moved aside, never
    written over). False when the history cannot be written now, the file is busy or stays unreadable."""
    try:
        save_experiment_ex(name, choices, root)
    except (ValueError, OSError, ExperimentsUnreadable):  # the choices stay as they are on the page
        return False
    return True


def signature(root: Path | None = None) -> tuple:
    """Changes whenever a history file is added, changed or removed (the page's cheap poll). With the size too: two
    writes can share a time stamp where the clock is coarse (Windows)."""
    root = history_dir() if root is None else root
    if not root.is_dir():
        return ()
    # one directory listing: on Windows its entries carry the size and time, so there is no stat per file. A record is
    # written whole into a temporary file and moved into place (_write), so an entry never shows a half-written one.
    try:
        with os.scandir(root) as it:
            entries = [(os.path.normcase(e.name), e) for e in it if not e.name.startswith("_")]
    except OSError:  # (the folder went or cannot be listed: nothing in it, as a glob finds)
        return ()
    entries = sorted((ke for ke in entries if ke[0].endswith(".json")), key=lambda ke: ke[0])  # (as paths sort)
    return tuple((e.name, st.st_mtime_ns, st.st_size) for e, st in ((e, e.stat()) for _, e in entries))


def set_label(run_id: str, label: str, root: Path | None = None) -> bool:
    root = history_dir() if root is None else root
    path = root / f"{run_id}.json"
    if not _can_write(root):
        return False
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    rec["label"] = label.strip()
    _write(path, rec)
    return True


class HiddenHeld(OSError):
    """A list of the removed runs cannot be read now, so nothing was removed (its text says so)."""


def check_hidden_lists(root: Path) -> None:
    """Raises HiddenHeld when a hidden list cannot be read now: for a caller that deletes files before it removes."""
    _hidden_for_write(root / HIDDEN_FOLDERS, dict)
    _hidden_for_write(root / HIDDEN_VAST, list)


def _hidden_for_write(path: Path, kind: type):
    """A hidden list (`kind`: list or dict) for a change that is written back. Raises HiddenHeld when it cannot be read
    now: written then, every run removed earlier would come back. A damaged file is kept aside (_move_aside)."""
    try:
        try:
            data = storage.read_json(path, kind())
        except ValueError:
            data = None
        if not isinstance(data, kind):
            log.warning("%s could not be read. It is kept as %s and a new one is started.", path.name,
                        _move_aside(path).name)
            data = kind()
    except OSError as e:
        log.warning("Nothing was removed from the runs list: %s cannot be read now (%s). Try again.", path.name, e)
        raise HiddenHeld("The list of removed runs cannot be read now (another program holds it): nothing was removed. "
                         "Try again.") from e
    return data


def hidden_vast(root: Path | None = None) -> set[str]:
    """The vast.ai runs the user removed from the list (the import does not bring them back)."""
    root = history_dir() if root is None else root
    try:
        data = json.loads((root / HIDDEN_VAST).read_text(encoding="utf-8"))
        return {str(x) for x in data} if isinstance(data, list) else set()
    except (OSError, ValueError):
        return set()


HIDDEN_FOLDERS = "_hidden_folders.json"  # beside _hidden_vast.json: the job folders removed from the runs list


def folder_key(folder) -> str:
    """The name a job folder goes by in the hidden list: the same text as the new UI's `local:` id
    (rulztrainer/app/runs.local_token), so the list holds no path."""
    key = os.path.normcase(str(Path(folder).resolve()))
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:24]


def folder_mark(folder, status: dict | None = None) -> str:
    """Which run a job folder holds now: its status.json's run_id (runs since v2.29.0), else the time its config.yaml
    was written. A folder is hidden only while its mark is the one it was hidden with, so a new run in the same
    folder shows again."""
    folder = Path(folder)
    if status is None:
        try:
            status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = None
    rid = status.get("run_id") if isinstance(status, dict) else None
    if rid:
        return f"run:{rid}"
    try:
        return f"cfg:{(folder / 'config.yaml').stat().st_mtime_ns}"
    except OSError:
        return "old"


def hidden_folders(root: Path | None = None) -> dict[str, str]:
    """{folder_key: folder_mark} of the job folders the user removed from the runs list (the files are all there)."""
    root = history_dir() if root is None else root
    try:
        data = json.loads((root / HIDDEN_FOLDERS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}


def folder_hidden(folder, hidden: dict[str, str], status: dict | None = None) -> bool:
    """Is this job folder on the hidden list, still holding the run it was hidden with?"""
    if not hidden:
        return False
    try:
        mark = hidden.get(folder_key(folder))
    except (OSError, RuntimeError, ValueError):
        return False
    return mark is not None and mark == folder_mark(folder, status)


def hide_folders(folders, root: Path | None = None) -> int:
    """Put job folders on the hidden list: the new UI's runs list leaves them out and import_jobs makes no run of
    them, until a new run is trained in them or Import old runs is pressed (unhide_folders). Nothing in the folders
    is touched. Returns how many were added; 0 when the history folder cannot be written. Raises HiddenHeld when the
    list cannot be read now."""
    root = history_dir() if root is None else root
    if not _can_write(root):
        return 0
    folders = list(folders)
    hidden = _hidden_for_write(root / HIDDEN_FOLDERS, dict) if folders else {}
    n = 0
    for folder in folders:
        try:
            key, mark = folder_key(folder), folder_mark(folder)
        except (OSError, RuntimeError, ValueError):
            continue
        if hidden.get(key) != mark:
            hidden[key] = mark
            n += 1
    if n:
        _write(root / HIDDEN_FOLDERS, dict(sorted(hidden.items())))
    return n


def unhide_folders(root: Path | None = None) -> int:
    """Empty the hidden list (Import old runs: every job folder on disk counts again). Returns how many it held."""
    root = history_dir() if root is None else root
    n = len(hidden_folders(root))
    if n and _can_write(root):
        with contextlib.suppress(OSError):
            (root / HIDDEN_FOLDERS).unlink()
        return n
    return 0


def imported_from(rec: dict) -> Path | None:
    """The job folder Import old runs made this record from (an id ending in -imported), while it is still a job
    folder on this computer. Removing such a record hides that folder too, or the next import would make the record
    again."""
    d = rec.get("job_dir")
    if not d or not str(rec.get("id") or "").endswith("-imported"):
        return None
    try:
        folder = Path(d)
        return folder if (folder / "status.json").is_file() else None
    except (OSError, ValueError):
        return None


def delete_runs(run_ids: list[str], root: Path | None = None) -> int:
    """Remove runs from the history (the record and the probe thumbnails). A vast.ai run's id is also put on the
    hidden list, so the next import of the Fleet's records leaves it out; the Fleet's record and the downloaded files
    are never touched. Returns how many were removed. Raises HiddenHeld when the hidden list cannot be read now
    (nothing is removed)."""
    root = history_dir() if root is None else root
    n = 0
    if not _can_write(root):
        return 0
    vast = [r for r in run_ids if str(r).startswith(VAST_PREFIX)]
    if vast:
        hidden = _hidden_for_write(root / HIDDEN_VAST, list)
        _write(root / HIDDEN_VAST, sorted({str(x) for x in hidden} | set(vast)))
    for rid in run_ids:
        p = root / f"{rid}.json"
        if p.is_file() and p.parent == root:
            p.unlink()
            n += 1
        images = root / rid
        if images.is_dir() and images.parent == root:
            import shutil

            shutil.rmtree(images, ignore_errors=True)
    return n


JOB_IMAGE_DIRS = ("samples", "probes")  # a job folder's picture folders: thousands of files, no job folders inside


def status_files(output: Path) -> list[Path]:
    """Every status.json under output, sorted. Like output.rglob("status.json"), but it does not walk the folders
    that are not jobs (SCAN_DIRS) or, inside a job folder, its samples/ and probes/ pictures (one listing of those
    outweighs everything else on a long-lived output tree)."""
    found: list[Path] = []
    for here, dirs, files in os.walk(output):
        if "status.json" in files:
            found.append(Path(here) / "status.json")
            dirs[:] = [d for d in dirs if d not in JOB_IMAGE_DIRS]
        dirs[:] = [d for d in dirs if not (Path(here) == output and d in SCAN_DIRS)]
    return sorted(found)


def import_jobs(output: Path | None = None, root: Path | None = None) -> int:
    """History for the job folders (output/**/status.json) from before the history existed: one run per folder whose
    job has no history yet and whose status.json holds likeness scores. A race run saved before the history kept each
    configuration's probes apart gets them from its folder, and a run saved before the history kept probe images or
    raw probe scores (probe_raw, for its spreadsheet) gets them when its folder still holds that same run (the same
    probe scores). A folder the user removed from the runs list (hidden_folders) gets no run. Returns how many runs
    were added or updated."""
    root = history_dir() if root is None else root
    import yaml

    from .config import quick_yaml

    if not _can_write(root):
        return 0
    output = output or ROOT / "output"
    runs = list_runs(root)
    have = {r["job"] for r in runs}
    hidden = hidden_folders(root)
    unsplit = [r for r in runs if (r.get("config") or {}).get("race") and "racers" not in r["probes"]]
    incomplete: dict[str, list[dict]] = {}  # without probe images or raw scores; a job name can have several runs
    for r in runs:
        if ("probe_images" not in r or "probe_raw" not in r or "sweeps" not in r or "maps" not in r
                or "config_all" not in r):
            incomplete.setdefault(r["job"], []).append(r)

    def one(status_path: Path) -> dict | None:
        """The record to write for this job folder, new or updated; None when there is nothing to do."""
        job_dir = status_path.parent
        if any(part in SCAN_DIRS for part in job_dir.relative_to(output).parts):
            return None
        cfg_path = job_dir / "config.yaml"
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            cfg = quick_yaml(cfg_path.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError, yaml.YAMLError):
            return None
        if not isinstance(status, dict) or not isinstance(cfg, dict):
            return None
        job = cfg.get("job_name") or job_dir.name
        changed = False
        series = probe_series(status.get("probes") or [], race_names(status))
        split = [r for r in unsplit if r["job"] == job and race_names(status)
                 and r["probes"].get("combined") == series.get("combined")]  # (the folder may hold a later run)
        if split:
            rec = split[0]
            unsplit.remove(rec)
            rec["probes"] = series
            changed = True
        same = [r for r in incomplete.get(job, []) if series.get("combined")
                and r["probes"].get("combined") == series.get("combined")]
        if same:
            rec = same[0]  # the folder still holds this very run: its probe images and scores are its own
            incomplete[job].remove(rec)
            if "probe_images" not in rec:
                images = keep_probe_images(rec["id"], status, root)
                if images:
                    rec["probe_images"] = images
                    changed = True
            if "probe_raw" not in rec:
                raw = probe_raw(status)
                if raw["records"]:
                    rec["probe_raw"] = raw
                    changed = True
            if "sweeps" not in rec:
                rec["sweeps"] = sweep_series(status, job_dir)
                changed = True
            if "maps" not in rec and keep_maps(rec["id"], job_dir, root):
                rec["maps"] = True
                changed = True
            if "config_all" not in rec and cfg:
                rec["config_all"] = cfg
                changed = True
        if changed:
            return rec
        if job in have:
            return None
        if folder_hidden(job_dir, hidden, status):
            return None  # removed from the runs list by the user: no run is made of it again (unhide_folders)
        try:
            from .config import TrainConfig

            arch = TrainConfig.from_dict(cfg).arch_name()
        except Exception:  # noqa: BLE001 - an old config the current code cannot read
            arch = ""
        state = "error" if status.get("error") else "finished" if status.get("done") else "stopped"
        started, updated = cfg_path.stat().st_mtime, status_path.stat().st_mtime
        record = build_record({**cfg, "job_name": job}, arch, new_run_id(job, started) + "-imported", started, status,
                              state, updated, folder=job_dir)
        record["job_dir"] = str(job_dir.resolve())
        if not has_data(record):
            return None
        record["probe_images"] = keep_probe_images(record["id"], status, root)
        if keep_maps(record["id"], job_dir, root):
            record["maps"] = True
        return record

    added = 0
    for status_path in status_files(output) if output.is_dir() else []:
        try:
            record = one(status_path)
        except Exception as e:  # noqa: BLE001 - one damaged job folder never stops the others
            log.warning("The run in %s could not be imported: %s: %s", status_path.parent, type(e).__name__, e)
            continue
        if record is not None:
            _write(root / f"{record['id']}.json", record)
            have.add(record["job"])
            added += 1
    if added:
        storage.write_marker(root, "history")
    return added


def fleet_signature(fleet_dir: Path = FLEET_RUNS_DIR) -> tuple:
    """Changes whenever a Fleet run record is added, changed or removed (the page's cheap poll); () without a Fleet."""
    try:
        return tuple((p.name, st.st_mtime_ns, st.st_size)
                     for p, st in ((p, p.stat()) for p in sorted(fleet_dir.glob("*.json"))))
    except OSError:
        return ()


def _mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


_SPLIT_TEXT = re.compile(r"[A-Za-z0-9._+-]{1,200}")


def fleet_split_fields(fr: dict) -> dict:
    """What a Fleet record says about the split race it is a part of (release 4e), for its imported history record:
    "fleet_group" (the split's name: the job name, which a later split can use again) and "fleet_split" ({"id", "parts"}:
    the split's own id and the job names of all its parts, from rulz_fleet's plan). Only well-formed text is kept; a
    record from before 4.101.0 has neither, and an older imported record keeps lacking them until its Fleet data changes
    (VAST_IMPORT_VERSION is unchanged, so nothing is imported again for this)."""
    out: dict = {}
    group = fr.get("group")
    if isinstance(group, str) and _SPLIT_TEXT.fullmatch(group):
        out["fleet_group"] = group
    split = fr.get("split")
    if out and isinstance(split, dict) and isinstance(split.get("id"), str) and _SPLIT_TEXT.fullmatch(split["id"]):
        parts = split.get("parts")
        parts = [p for p in parts if isinstance(p, str) and _SPLIT_TEXT.fullmatch(p)][:64] \
            if isinstance(parts, list) else []
        out["fleet_split"] = {"id": split["id"], "parts": list(dict.fromkeys(parts))}
    return out


def import_fleet_runs(fleet_dir: Path = FLEET_RUNS_DIR, root: Path | None = None, ended: bool = False,
                      later=frozenset()) -> int:
    """History for the training runs the Fleet tracked on vast.ai instances (one JSON per run in the Fleet's runs
    folder): id "vast-<key>", the likeness data from the run's downloaded status.json where there is one, else from
    the Fleet's own record; probe images from the download's probes/ folder. A run is rewritten only when its Fleet
    data changed or its record was imported by an older version (VAST_IMPORT_VERSION); a label the user gave it is kept; runs the user removed (delete_runs) are not brought back.
    ended (SaladCloud, whose machines end with their run): only the runs that have ended, and those without likeness data
    too, because the saved run is the one way to its files. later: machines, and keys of runs, that are not saved yet. A run
    that went on on another machine is saved as the one there, and not a second time (moved_to).
    Returns how many runs were added or updated."""
    root = history_dir() if root is None else root
    if not fleet_dir.is_dir() or not _can_write(root):
        return 0
    hidden = hidden_vast(root)

    def one(path: Path) -> bool:
        try:
            fr = _finite(json.loads(path.read_text(encoding="utf-8")))  # (an instance can report Infinity)
        except (OSError, ValueError):
            return False
        if not isinstance(fr, dict) or not fr.get("key") or ended and fr.get("state") == "running":
            return False
        if fr.get("instance") in later or fr["key"] in later:
            return False
        run_id = VAST_PREFIX + re.sub(r"[^A-Za-z0-9._-]+", "_", str(fr["key"]))
        if run_id in hidden:
            return False
        if fr.get("moved_to"):
            if (root / f"{run_id}.json").is_file():  # (it had ended, and was saved before it went on)
                delete_runs([run_id], root)
            return False
        folder = Path(fr["folder"]) if fr.get("folder") else None
        if folder is not None and not folder.is_dir():
            folder = None
        status_path = folder / "status.json" if folder else None
        stamp = [VAST_IMPORT_VERSION, fr.get("modified"), fr.get("step"), fr.get("state"), fr.get("ended"),
                 _mtime(status_path) if status_path else 0, sorted(fr.get("downloaded") or []),
                 str(folder or "")]  # the folder too: moving the downloads imports the run again
        out_path = root / f"{run_id}.json"
        try:
            old = read_object(out_path)
        except ValueError:
            old = {}
        except OSError:  # held by another program: written now, its label would be lost (the next import repeats it)
            return False
        if (old.get("source") or {}).get("stamp") == stamp:
            return False
        status, cfg, downloaded_status = None, None, None
        if status_path and status_path.is_file():
            try:
                st = _finite(json.loads(status_path.read_text(encoding="utf-8")))
                if isinstance(st, dict):
                    downloaded_status = st
                    if st.get("probes"):
                        status = st
            except (OSError, ValueError):
                pass
            if status is not None:
                try:
                    import yaml

                    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001 - missing or unreadable: the Fleet record's copy
                    cfg = None
        if status is None:
            status = {"probes": fr.get("probes") or [], "step": fr.get("step"), "total": fr.get("total")}
        for field in ("clock", "clock_racers", "clock_of"):
            if downloaded_status is not None and field in downloaded_status:
                status[field] = downloaded_status[field]
            elif field in fr:
                status[field] = fr[field]
        if not isinstance(cfg, dict) or not cfg:
            cfg = fr.get("config") if isinstance(fr.get("config"), dict) else {}
        cfg = {**cfg, "job_name": cfg.get("job_name") or fr.get("job") or ""}
        try:
            from .config import TrainConfig

            arch = TrainConfig.from_dict(cfg).arch_name()
        except Exception:  # noqa: BLE001 - a config the current code cannot read
            arch = ""
        started = fr.get("started") or fr.get("first_seen") or 0
        record = build_record(cfg, arch, run_id, started, status, VAST_STATES.get(fr.get("state"), "stopped"),
                              fr.get("ended") or fr.get("modified") or started, folder=folder)
        if not ended and not has_data(record):
            return False
        record["job_dir"] = str(folder) if folder else ""
        record["source"] = {"kind": "vast", "instance": fr.get("instance"), "gpu": fr.get("gpu"), "key": fr["key"],
                            "stamp": stamp}
        record.update(fleet_split_fields(fr))
        record["probe_images"] = keep_probe_images(run_id, status, root, folder) if folder else []
        if folder and keep_maps(run_id, folder, root):
            record["maps"] = True
        record["label"] = old.get("label", "")
        try:
            _write(out_path, record)
        except OSError:
            return False
        return True

    added = 0
    for path in sorted(fleet_dir.glob("*.json")):
        try:
            added += one(path)
        except Exception as e:  # noqa: BLE001 - what an instance sent can be damaged: only that run is left out
            log.warning("The vast.ai run in %s could not be imported: %s: %s", path.name, type(e).__name__, e)
    if added:
        storage.write_marker(root, "history")
    return added


# ------------------------------------------------------------------ changing the save folder

def plan_save_folder(text) -> dict:
    """Check a new history folder the user typed. Returns {"path", "old", "warnings", "files", "bytes", "has_old"};
    raises storage.StorageError with the reason. Nothing is created or changed."""
    old = history_dir()
    new, warnings = storage.validate_root(text, kind="history", old=old, default=HISTORY_DIR,
                                          output_dir=ROOT / "output")
    files, size = storage.tree_stats(old) if old.is_dir() else (0, 0)
    return {"path": new, "old": old, "warnings": warnings, "files": files, "bytes": size,
            "has_old": storage.has_data(old)}


def _switch_to(new: Path):
    def switch():
        storage.set_history_dir(None if storage.same_path(new, HISTORY_DIR) else new)
    return switch


def carry_skip_lists(old: Path, new: Path) -> int:
    """Start fresh: the old folder's lists (files named _*.json, such as _hidden_vast.json: the vast.ai runs the user
    removed) go along, so removed runs do not come back through the imports. Existing files in new are kept."""
    n = 0
    if not old.is_dir():
        return 0
    new.mkdir(parents=True, exist_ok=True)
    for p in old.glob("_*.json"):
        if p.is_file() and not (new / p.name).exists():
            try:
                import shutil

                shutil.copy2(p, new / p.name)
                n += 1
            except OSError:
                pass
    return n


def apply_save_folder(text, mode: str = "fresh", progress=None, blocked=None) -> dict:
    """Switch the history to the folder `text`. mode "move": the old folder's data goes there (storage.move_folder);
    "fresh": the old data stays where it is and the new folder starts empty (its skip lists are carried over).
    blocked: a function that returns why now is not the time ("" when it is), asked right before anything is moved or
    switched (the WebUI passes "a training run is going"). Raises storage.StorageError (the setting unchanged) when
    the folder is refused or a move fails before the switch. Returns {"path", "method", "files", "bytes",
    "leftovers"}."""
    def check() -> None:
        why = blocked() if blocked else ""
        if why:
            raise storage.StorageError(why)

    with storage.move_guard("history"):
        plan = plan_save_folder(text)
        old, new = plan["old"], plan["path"]
        if storage.history_move():
            raise storage.StorageError("An earlier move of the history was not finished: resume or cancel it first.")
        check()
        if mode == "move" and plan["has_old"]:
            result = storage.move_folder(old, new, kind="history", switch=_switch_to(new),
                                         set_move=storage.set_history_move, clear_move=storage.clear_history_move,
                                         progress=progress, check=check)
            return {**result, "path": new}
        if plan["has_old"]:
            carry_skip_lists(old, new)
            storage.write_marker(old, "history")  # adopted: its data stays there
        new.mkdir(parents=True, exist_ok=True)
        storage.write_marker(new, "history")
        check()
        _switch_to(new)()
        return {"path": new, "method": "fresh" if plan["has_old"] else "nothing", "files": 0, "bytes": 0,
                "leftovers": []}


def resume_save_move(progress=None) -> dict:
    """Finish a move that was cut off (the journal in storage.json)."""
    with storage.move_guard("history"):
        journal = storage.history_move()
        if not journal:
            raise storage.StorageError("No move to resume.")
        if storage.pid_alive(journal.get("pid")) and int(journal.get("pid") or 0) != os.getpid():
            raise storage.StorageError("That move is still going in another program.")
        new = Path(journal["to"])
        return storage.move_folder(journal["from"], new, kind="history", switch=_switch_to(new),
                                   set_move=storage.set_history_move, clear_move=storage.clear_history_move,
                                   journal=journal, progress=progress)


def cancel_save_move() -> dict:
    with storage.move_guard("history"):
        journal = storage.history_move()
        if not journal:
            raise storage.StorageError("No move to cancel.")
        return storage.cancel_move(journal, storage.clear_history_move)
