"""Clarity: how sharp a probe render is, beside the face and body scores (which ignore image quality).

One number per saved probe picture, measured on the CPU in about 20 ms: the variance of the picture's Laplacian (the
4-neighbour kernel selftrain.sharpness uses) divided by the variance of its grayscale (its contrast), times 1000. Low
for a soft, smeared or flat-textured picture. It is logged only: it never feeds `combined`, the best checkpoint, a race
drop or winner, the lr control or any other decision.

The choices, from the owner's pair of Krea 2 runs (a LoRA on blocks 6-13 that looked soft against the all-blocks run
that scored the same) and six pairs of identical all-blocks twin runs (_research/clarity-score-plan.md):

  - the whole picture, not a face box: the soft look is everywhere, and a box needs a face the body probes may lack;
  - contrast-normalised: the raw Laplacian variance of identical twin runs differed 0.67-1.07x, the normalised index
    0.81-1.12x, so the 30% "softer" marker (SOFT_RATIO) sits above the noise; the pair itself read 0.28 / 0.52
    (face / body) of the all-blocks run;
  - at most MAX_AREA pixels, shrunk with Lanczos and never enlarged: the same picture saved at 1024 and 2048 reads
    alike, while a picture saved at a smaller area is a different measurement. The measured area is stored with the
    index, and runs measured at different areas are not compared (soft_flags, compare_sets).

The records (likeness.ProbeRecord) carry face_clarity / body_clarity (step means of the index), clarity_seeds (the
index per picture, in seed order, None for an unreadable one) and clarity_detail ([raw, contrast, area] per picture).
A finished run that has none gets them from the pictures still on disk (measure_run), written to a sidecar
clarity.jsonl; likeness.jsonl is never rewritten, and merged_records fills the fields from the sidecar for every
reader. Only one real pair of runs stands behind the 30%.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path

log = logging.getLogger("rulztrainer")

MAX_AREA = 1024 * 1024  # pixels: a bigger picture is shrunk to this area (never enlarged), so runs saved at 1024 or
# 2048 read alike; the area actually measured is stored and only equal areas are compared
SCALE = 1000.0  # the index: Laplacian variance / grayscale variance x SCALE (readable numbers, a few to a few hundred)
SOFT_RATIO = 0.70  # "softer": below 70% of the crispest at the same area. Identical twin runs differ up to ~20%
KINDS = ("face", "body")
FIELDS = ("face_clarity", "body_clarity", "clarity_seeds", "clarity_detail")
SIDECAR = "clarity.jsonl"
_FLAT = 1e-12  # a grayscale variance under this is a flat picture: nothing to be sharp
_KIND = re.compile(r"_(face|body)_(\d+)\.[A-Za-z0-9]+$")
_RACER = re.compile(r"^(?:(?P<name>.+?)_)?step\d{6}_")  # `<name>_stepNNNNNN_...` while a race runs (history._RACE_IMAGE)
_warned = False
_warned_lock = threading.Lock()  # (measure_run and the LoRA test measure several pictures at once)


def _sig(v: float) -> float:
    return float(f"{v:.6g}")


def measure(path) -> dict | None:
    """One saved picture's clarity: {"index", "raw" (Laplacian variance, grayscale 0..1), "contrast" (grayscale
    variance), "area" (pixels measured, w*h after any shrink)}, or None for a file that cannot be read (logged once;
    never raises into training)."""
    global _warned
    try:
        import numpy as np
        from PIL import Image, ImageOps

        from .pictures import to_rgb

        with Image.open(path) as im:
            im = to_rgb(ImageOps.exif_transpose(im)).convert("L")
            w, h = im.size
            if w * h > MAX_AREA:
                k = math.sqrt(MAX_AREA / (w * h))
                im = im.resize((max(3, math.floor(w * k)), max(3, math.floor(h * k))), Image.Resampling.LANCZOS)  # (floor:
                # never past MAX_AREA)
            g = np.asarray(im, dtype=np.float32) / 255.0
        if g.shape[0] < 3 or g.shape[1] < 3:
            return None
        lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4.0 * g[1:-1, 1:-1]
        raw, contrast = float(lap.var()), float(g.var())
        index = SCALE * raw / contrast if contrast > _FLAT else 0.0
        if not math.isfinite(index):
            return None
        return {"index": _sig(index), "raw": _sig(raw), "contrast": _sig(contrast), "area": int(g.shape[0] * g.shape[1])}
    except Exception as e:  # noqa: BLE001  (a probe must not fail on a picture it cannot read)
        with _warned_lock:
            first, _warned = not _warned, True
        if first:
            log.warning("Clarity: could not measure a probe picture (%s: %s); such pictures show '-'. This warning "
                        "shows once", type(e).__name__, e)
        return None


def _mean(values) -> float | None:
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    return _sig(sum(vals) / len(vals)) if vals else None


def step_summary(per_picture: dict) -> dict:
    """The record's four clarity fields from {kind: [measure() result | None, ...]} (pictures in seed order): the mean
    index per kind over the measured pictures (None without one), the index per picture and [raw, contrast, area] per
    picture. All four None when no picture of either kind was looked at."""
    kinds = {k: list(per_picture.get(k) or []) for k in KINDS}
    if not any(kinds.values()):
        return {f: None for f in FIELDS}
    return {"face_clarity": _mean(m["index"] for m in kinds["face"] if m),
            "body_clarity": _mean(m["index"] for m in kinds["body"] if m),
            "clarity_seeds": {k: [m["index"] if m else None for m in kinds[k]] for k in KINDS},
            "clarity_detail": {k: [[m["raw"], m["contrast"], m["area"]] if m else None for m in kinds[k]]
                               for k in KINDS}}


def record_fields(seeds) -> dict:
    """What the controller puts on a ProbeRecord from a probe's seeds dict (seeds["clarity"]: {kind: [measure(), ...]},
    set by the trainer's scoring); all None without it."""
    got = (seeds or {}).get("clarity") if isinstance(seeds, dict) else None
    return step_summary(got) if isinstance(got, dict) else {f: None for f in FIELDS}


def _get(rec, name):
    return rec.get(name) if isinstance(rec, dict) else getattr(rec, name, None)


def people_fields(records) -> dict:
    """The flat row's fields of a per-person probe: the mean of the people's step means; the per-picture lists of every
    person, one after the other."""
    recs = list(records)
    out = {"face_clarity": _mean(_get(r, "face_clarity") for r in recs),
           "body_clarity": _mean(_get(r, "body_clarity") for r in recs)}
    seeds = {k: [] for k in KINDS}
    detail = {k: [] for k in KINDS}
    seen = False
    for r in recs:
        cs, cd = _get(r, "clarity_seeds"), _get(r, "clarity_detail")
        if isinstance(cs, dict) and isinstance(cd, dict):
            seen = True
            for k in KINDS:
                seeds[k] += list(cs.get(k) or [])
                detail[k] += list(cd.get(k) or [])
    out["clarity_seeds"], out["clarity_detail"] = (seeds, detail) if seen else (None, None)
    return out


# ---------------------------------------------------------------- comparing


AREA_TOLERANCE = 0.05  # two areas are "the same size" when they differ by at most 5% of the larger


def same_area(a, b) -> bool:
    """Were two pictures measured at the same size? True when both areas are known and differ by at most
    AREA_TOLERANCE of the larger (a 832x1248 body picture and the same probe shrunk to the area cap are one size)."""
    try:
        if not a or not b or isinstance(a, bool) or isinstance(b, bool):
            return False
        return abs(a - b) <= AREA_TOLERANCE * max(a, b)
    except TypeError:
        return False


def area_groups(areas: dict) -> list:
    """The keys of {key: area | None} grouped by same_area (a key without an area is in no group): a list of key lists,
    areas taken in ascending order, each key joining the first group whose first area it matches."""
    groups: list = []  # [anchor area, [keys]]
    for key, a in sorted(((k, a) for k, a in areas.items() if isinstance(a, (int, float)) and not isinstance(a, bool)
                          and a > 0), key=lambda kv: kv[1]):
        for g in groups:
            if same_area(g[0], a):
                g[1].append(key)
                break
        else:
            groups.append([a, [key]])
    return [g[1] for g in groups]


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def soft_below(values: dict, areas: dict) -> dict:
    """{key: percent below the crispest} for the keys that are softer: a value under SOFT_RATIO x the best among the
    keys measured at the same area (same_area). Keys with a None value or a None area, and keys alone at their area,
    are never in it."""
    out = {}
    have = {k: areas.get(k) for k, v in values.items() if _finite(v)}
    for keys in area_groups(have):
        if len(keys) < 2:
            continue
        best = max(values[k] for k in keys)
        for k in keys:
            if best > 0 and values[k] < SOFT_RATIO * best:
                out[k] = round(100.0 * (1.0 - values[k] / best))
    return out


def soft_flags(values: dict, areas: dict) -> dict:
    """{key: True where the value is below SOFT_RATIO x the best among the keys measured at the same area}. Every key
    of `values` is in the answer; a None value, a None area or a unique area is never flagged."""
    below = soft_below(values, areas)
    return {k: k in below for k in values}


def picture(rec, kind: str, seed: int):
    """(index, area) of one probe picture (kind, seed index) from its record's clarity fields, None when it was not
    measured (or the record has no clarity fields)."""
    if not isinstance(rec, dict):
        return None
    seeds, detail = rec.get("clarity_seeds"), rec.get("clarity_detail")
    try:
        index = seeds[kind][seed]
        d = detail[kind][seed] if isinstance(detail, dict) else None
        area = d[2] if d else None
    except (TypeError, KeyError, IndexError):
        return None
    return None if index is None else (index, area)


def picture_named(rec, name: str):
    """(index, area) of the probe picture called `name` (a file name) in a record. The numbers are in seed order, one per
    face or body picture of the record as it was written. When the record still lists every one of them the n-th
    picture of its kind has the n-th number (whatever number the file name carries); when the list is shorter (a view
    dropped the files that are gone), the n-th is no longer the n-th, so the picture's own number from its file name
    (`..._face_<i>.png`) is the seed. None when the picture is not in the record, was not measured, or the record has
    no clarity fields."""
    if not isinstance(rec, dict):
        return None
    name = Path(str(name).replace("\\", "/")).name
    kind = _picture_kind(name)
    if kind is None:
        return None
    same = [Path(str(i).replace("\\", "/")).name for i in rec.get("images") or [] if isinstance(i, str)]
    same = [n for n in same if _picture_kind(n) == kind]
    if name not in same:
        return None
    seeds = rec.get("clarity_seeds")
    seeds = seeds.get(kind) if isinstance(seeds, dict) else None
    if not isinstance(seeds, list):
        return None
    seed = same.index(name) if len(same) == len(seeds) else int(_KIND.search(name)[2])
    return picture(rec, kind, seed) if 0 <= seed < len(seeds) else None


def picture_of(rec, name: str, person: str = ""):
    """picture_named for a probe record of a run page: the person's own record when the picture is a person's."""
    if not isinstance(rec, dict):
        return None
    if person:
        people = rec.get("people")
        rec = people.get(person) if isinstance(people, dict) else None
    return picture_named(rec, name)


def kind_points(records, kind: str) -> dict:
    """{step: (mean index, area | None)} of a kind from records (dicts or ProbeRecords), later rows replacing earlier
    ones of the same step; the area is the one every measured picture shares (None when they differ or are unknown)."""
    out = {}
    for r in records or []:
        step = _get(r, "step")
        v = _get(r, f"{kind}_clarity")
        if not isinstance(step, int) or isinstance(step, bool) or not _finite(v):
            continue
        det = _get(r, "clarity_detail")
        areas = [d[2] for d in ((det or {}).get(kind) or []) if isinstance(d, (list, tuple)) and len(d) == 3
                 and _finite(d[2]) and d[2] > 0] if isinstance(det, dict) else []
        one = bool(areas) and all(same_area(areas[0], a) for a in areas)
        out[step] = (v, max(areas) if one else None)
    return out


def compare_sets(per_key: dict) -> dict:
    """The comparison of several runs, rows or checkpoints at matching steps. per_key: {key: records (dicts or
    ProbeRecords)}. Returns {"soft": {kind: {str(step): {key: percent below the crispest}}}, "mixed": {kind: [step,
    ...]}} where "mixed" lists the steps at which two or more keys have a value measured at different areas (not
    comparable). A step is only looked at when at least two keys have a value."""
    pts = {k: {kind: kind_points(recs, kind) for kind in KINDS} for k, recs in per_key.items()}
    soft: dict = {kind: {} for kind in KINDS}
    mixed: dict = {kind: [] for kind in KINDS}
    for kind in KINDS:
        steps = sorted({s for p in pts.values() for s in p[kind]})
        for s in steps:
            have = {k: p[kind][s] for k, p in pts.items() if s in p[kind]}
            if len(have) < 2:
                continue
            below = soft_below({k: v[0] for k, v in have.items()}, {k: v[1] for k, v in have.items()})
            if below:
                soft[kind][str(s)] = below
            known = {k: v[1] for k, v in have.items()}
            if len(area_groups(known)) > 1 or (any(a is None for a in known.values()) and len(area_groups(known))):
                mixed[kind].append(s)  # (sizes that are not the same size, or a size known for some and not others)
    return {"soft": soft, "mixed": mixed}


def run_softer(records) -> dict:
    """The within-run softer rule: {"face": {step: percent below the crispest}, "body": {...}} of one run's checkpoints
    (records: dicts or ProbeRecords). Only steps above 0 count: step 0 is the no-LoRA reference, not a checkpoint.
    Checkpoints are grouped by the area they were measured at; softer = value < SOFT_RATIO x the best of its group
    (a checkpoint alone at its area, or without a value or area, is never in it)."""
    out: dict = {}
    for kind in KINDS:
        pts = {s: p for s, p in kind_points(records, kind).items() if s > 0}
        out[kind] = soft_below({s: v for s, (v, _a) in pts.items()}, {s: a for s, (_v, a) in pts.items()})
    return out


def race_table(variants) -> dict:
    """A race's table (status["race"]["clarity"], race.json): each configuration's latest probe {"face", "body",
    "step"} (from its controller's last_clarity) and, among the rows whose latest probes are at the same step and
    picture area, which are softer than the crispest: {"rows", "soft": {kind: {"<step>": {name: percent below}}},
    "mixed": {kind: [steps]}}. Logged only."""
    rows, recs = {}, {}
    for v in variants:
        last = getattr(v.state.get("controller"), "last_clarity", None)
        if last and (_finite(last.get("face_clarity")) or _finite(last.get("body_clarity"))):
            rows[v.name] = {"face": last.get("face_clarity"), "body": last.get("body_clarity"), "step": last["step"]}
            recs[v.name] = [last]
    sets = compare_sets(recs)
    return {"rows": rows, "soft": sets["soft"], "mixed": sets["mixed"]}


def series_of(records) -> dict:
    """{"face_clarity": [[step, value]], "body_clarity": [...]} of records, in step order (the series history.probe_series
    keeps), and "clarity_area": {kind: [[step, area]]} for the steps with a known area."""
    out: dict = {"clarity_area": {}}
    for kind in KINDS:
        pts = kind_points(records, kind)
        out[f"{kind}_clarity"] = [[s, round(pts[s][0], 3)] for s in sorted(pts)]
        out["clarity_area"][kind] = [[s, pts[s][1]] for s in sorted(pts) if pts[s][1] is not None]
    return out


# ---------------------------------------------------------------- finished runs: the sidecar


def racer_of(images) -> str:
    """The race configuration a probe's pictures say it is of (`<name>_stepNNNNNN_...`), "" for a plain one."""
    for p in images or []:
        m = _RACER.match(Path(str(p).replace("\\", "/")).name)
        if m:
            return m["name"] or ""
    return ""


_STEP = re.compile(r"step\d{6}_")


def _picture_kind(name: str) -> str | None:
    """face / body for a probe picture of the likeness probes, None for a prompt-check or other picture. The check
    marker is looked for after the `stepNNNNNN_` part, so a race configuration called lr_check-1 is not one."""
    m = _STEP.search(name)
    tail = name[m.end():] if m else name
    if tail.startswith("check-") or "_check-" in tail:
        return None
    m = _KIND.search(name)
    return m[1] if m else None


def _read_rows(path: Path) -> list:
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # (a half-written last line of a run that is still going)
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        return []
    return rows


def run_records(run_dir) -> list:
    """The probe rows of a run folder: likeness.jsonl, else status.json's probes."""
    d = Path(run_dir)
    rows = _read_rows(d / "likeness.jsonl")
    if rows:
        return rows
    try:
        st = json.loads((d / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    probes = st.get("probes") if isinstance(st, dict) else None
    return [p for p in probes if isinstance(p, dict)] if isinstance(probes, list) else []


def _pictures(images) -> list:
    """[(file name, kind)] of a record's face and body pictures."""
    names = [Path(p.replace("\\", "/")).name for p in images or [] if isinstance(p, str)]
    return [(name, kind) for name in names if (kind := _picture_kind(name)) is not None]


def _people(rec: dict) -> dict:
    """A record's people, those with a record of their own."""
    people = rec.get("people")
    return {k: v for k, v in people.items() if isinstance(v, dict)} if isinstance(people, dict) else {}


def _measure_all(run_dir: Path, records) -> dict:
    """{file name: measure() | None} of every picture the records and their people list, found in run_dir/probes by file
    name (the paths in a record are the machine's that made them): each measured once however many records list it (a
    per-person run lists each picture in the flat row and in its person's), several at once."""
    from .pictures import on_threads

    names = dict.fromkeys(name for rec in records for r in (rec, *_people(rec).values())
                          for name, _kind in _pictures(r.get("images")))

    def one(name: str):
        f = run_dir / "probes" / name
        return measure(f) if f.is_file() else None

    return dict(zip(names, on_threads(one, names)))


def _measured(images, results: dict) -> dict:
    """{kind: [measure() | None per picture]} of a record's pictures, from _measure_all's results."""
    per: dict = {k: [] for k in KINDS}
    for name, kind in _pictures(images):
        per[kind].append(results[name])
    return per


def _looked(per: dict) -> bool:
    return any(m for kind in KINDS for m in per.get(kind) or [])


def _earlier_rows(d: Path) -> dict:
    """The sidecar a run already has, to merge a new measure into: {"rows": [...], (step, racer, names): row,
    (step, racer): row of one without names}."""
    out: dict = {"rows": []}
    for row in _read_rows(d / SIDECAR):
        step = row.get("step")
        if not isinstance(step, int) or isinstance(step, bool):
            continue
        out["rows"].append(row)
        racer = str(row.get("racer") or "")
        if isinstance(row.get("names"), list):
            out[(step, racer, tuple(row["names"]))] = row
        else:
            out[(step, racer)] = row
    return out


def _earlier(earlier: dict, row: dict):
    key = (row["step"], row["racer"])
    return earlier.get(key + (tuple(row.get("names") or ()),)) or earlier.get(key)


def _keep_earlier(new: dict, old: dict) -> dict:
    """The four fields of `new` where a picture the earlier measure had a number for is None now (the picture is gone),
    the means recomputed from the merged per-picture numbers. Pictures are matched by position (same names): a
    different count leaves the new fields as they are."""
    ns, nd = new.get("clarity_seeds"), new.get("clarity_detail")
    os_, od = old.get("clarity_seeds"), old.get("clarity_detail")
    if not (isinstance(os_, dict) and isinstance(od, dict)):
        return {f: new.get(f) for f in FIELDS}
    if not (isinstance(ns, dict) and isinstance(nd, dict)):
        return {f: old.get(f) for f in FIELDS}
    seeds = {k: list(ns.get(k) or []) for k in KINDS}
    detail = {k: list(nd.get(k) or []) for k in KINDS}
    for k in KINDS:
        if len(seeds[k]) != len(os_.get(k) or []) or len(detail[k]) != len(od.get(k) or []):
            continue
        for i, v in enumerate(seeds[k]):
            if v is None and os_[k][i] is not None:
                seeds[k][i], detail[k][i] = os_[k][i], od[k][i]
    return {"face_clarity": _mean(seeds["face"]), "body_clarity": _mean(seeds["body"]),
            "clarity_seeds": seeds, "clarity_detail": detail}


_locks: dict = {}
_locks_guard = threading.Lock()
REPLACE_TRIES = 6  # (Windows: a reader can hold the target for a moment)


def _lock_of(d: Path):
    with _locks_guard:
        return _locks.setdefault(str(d.resolve()), threading.Lock())


def _write_rows(d: Path, rows: list) -> None:
    """clarity.jsonl whole or not at all: a temporary file of this writer's own name beside it, then os.replace, tried
    again for a moment when Windows refuses; the temporary file is removed on a failure (atomic.writing's way, without
    its torch import)."""
    path = d / SIDECAR
    tmp = d / f"{SIDECAR}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def measure_run(run_dir) -> dict:
    """Measure the probe pictures still on disk of a finished run and write run_dir/clarity.jsonl (one row per probe:
    step, racer, the four record fields, "source": "measured", "names"; a per-person probe also "people": {person:
    fields}). Each picture is measured once. A picture that is gone counts as None, and keeps the number an earlier
    measure of it had (the rows already in the file are merged with the new ones: re-measuring never loses a number;
    a row none of whose pictures could be measured is left as it was, or not written). Written atomically, one measure
    at a time per folder; likeness.jsonl and status.json are only read. Returns {"steps_measured",
    "pictures_measured", "pictures_missing"}; no file is written when no picture could be measured."""
    d = Path(run_dir)
    with _lock_of(d):
        rows_out: list = []
        steps = 0
        earlier = _earlier_rows(d)
        used: set = set()
        replaced: dict = {}
        records = [r for r in run_records(d) if isinstance(r.get("step"), int) and not isinstance(r["step"], bool)]
        results = _measure_all(d, records)
        measured = sum(1 for m in results.values() if m)
        for rec in records:
            step = rec["step"]
            images = rec.get("images") or []
            per = _measured(images, results)
            own = {}
            got = _looked(per)
            for key, prec in _people(rec).items():
                pper = _measured(prec.get("images"), results)
                if any(pper.values()):
                    own[str(key)] = step_summary(pper)
                    got = got or _looked(pper)
            if not got:
                continue  # (an earlier row of it stays as it was)
            row = {"step": step, "racer": racer_of(images), **step_summary(per), "source": "measured",
                   "names": _names(images)}
            old = _earlier(earlier, row)
            if old is not None:  # a picture gone since the last measure keeps the number it had
                row.update(_keep_earlier(row, old))
                for key in set(own) | set(old.get("people") or {}):
                    kept = _keep_earlier(own.get(key) or {}, (old.get("people") or {}).get(key) or {})
                    if kept.get("clarity_seeds") is not None:
                        own[key] = {**(own.get(key) or {}), **kept}
            if own:
                row["people"] = own
                row.update(people_fields(own.values()))  # (as live: the mean of the people's means)
            steps += 1
            if old is not None:
                used.add(id(old))
                replaced[id(old)] = row
            else:
                rows_out.append(row)
        if measured:
            # an earlier row of a record that is gone (or has no picture left) is kept: re-measuring never loses numbers
            final = [replaced.get(id(r), r) for r in earlier["rows"]] + rows_out
            final.sort(key=lambda r: r["step"])  # (stable: the order of a step's rows stays)
            _write_rows(d, final)
    return {"steps_measured": steps, "pictures_measured": measured, "pictures_missing": len(results) - measured}


def _names(images) -> list:
    return [Path(i.replace("\\", "/")).name for i in images or [] if isinstance(i, str)]


def read_sidecar(run_dir) -> dict:
    """The rows of run_dir/clarity.jsonl, keyed (step, racer) (the later row wins) and, for a row that has "names" (the
    file names of the record's pictures), also (step, racer, tuple(names)): a resumed run logs a step twice with
    different pictures. {} without a sidecar."""
    out = {}
    for row in _read_rows(Path(run_dir) / SIDECAR):
        step = row.get("step")
        if isinstance(step, int) and not isinstance(step, bool):
            racer = str(row.get("racer") or "")
            out[(step, racer)] = row
            if isinstance(row.get("names"), list):
                out[(step, racer, tuple(row["names"]))] = row
    return out


def record_holds(record, status) -> bool:
    """Does a folder's status.json belong to this run record? (its run_id, when it has one). A run downloaded from
    vast.ai holds: its own download folder carries the instance's run id, not the record's "vast-..." id (the rule
    app/subruns._held_status uses). No record: always."""
    if not isinstance(record, dict):
        return True
    rid = status.get("run_id") if isinstance(status, dict) else None
    if not rid or rid == record.get("id"):
        return True
    src = record.get("source")
    return isinstance(src, dict) and src.get("kind") == "vast" and bool(record.get("job_dir"))


def _lacks(rec) -> bool:
    return all(rec.get(f) is None for f in FIELDS)


def merged_records(run_dir, records) -> list:
    """`records` (probe rows as dicts: likeness.jsonl rows, status["probes"]) with the clarity fields filled from the
    run's sidecar where a record has none of its own. A new list of new dicts; a record that has the fields, or finds
    no sidecar row (by step and race configuration), comes back as it is. run_dir None or without a sidecar: the same
    records."""
    recs = [r for r in records or []]
    side = read_sidecar(run_dir) if run_dir is not None else {}
    if not side:
        return recs
    out = []
    for r in recs:
        if not isinstance(r, dict):
            out.append(r)
            continue
        new = r
        listed = r.get("images")
        key = (r.get("step"), racer_of(listed) if listed or "racer" not in r else str(r.get("racer") or ""))
        row = side.get(key + (tuple(_names(listed)),))
        if row is None:  # a row without "names" (an older sidecar) matches by step and race configuration alone
            row = side.get(key)
            if row is not None and isinstance(row.get("names"), list):
                mine = set(_names(listed))
                if not ((mine and mine <= set(row["names"])) or "images" not in r):  # (a probe_raw entry: no pictures)
                    row = None  # it is another record's of that step (a resumed run)
                # (a record whose pictures are some of the row's: a view dropped the files that are gone)
        if row is not None and _lacks(r):
            new = {**r, **{f: row.get(f) for f in FIELDS}}
        people = r.get("people")
        if row is not None and isinstance(people, dict) and isinstance(row.get("people"), dict):
            fixed = {k: ({**p, **{f: row["people"][k].get(f) for f in FIELDS}}
                         if isinstance(p, dict) and k in row["people"] and _lacks(p) else p)
                     for k, p in people.items()}
            if fixed != people:
                new = {**new, "people": fixed}
        out.append(new)
    return out
