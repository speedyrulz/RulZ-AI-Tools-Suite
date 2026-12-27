"""Dataset check: problems in a training set that are known to hurt character LoRAs, found before training, on the CPU.

What it looks at (all of it from the photos and their names; nothing is trained and no GPU is used):
  - near-identical photos (SSCD, the copy detector of copycheck.py): a LoRA tends to copy a photo it saw twice. Pairs
    above the copy limit are joined into groups (a photo that matches two others makes one group of three);
  - faces (InsightFace, as the likeness probes): photos with no face, with several faces of similar size (the LoRA may
    learn the wrong person), with a face too small to teach anything, or with the face cut off by the frame; how big
    the face is in the picture; and the spread of head poses (frontal / three-quarter / profile, from the five face
    keypoints);
  - framing (promptcheck.frame_of, as the prompt check of a run): how many photos are headshots, waist-up or full body,
    so a set made of face close-ups does not get asked for full-body probes;
  - resolution: photos that would be upscaled at the training resolution, and how many aspect buckets the set makes;
  - captions: photos with the same name and different endings (a.jpg, a.png), which train on one caption file.

Nothing here decides anything: it reports, in plain sentences (warnings), and the Dataset page offers to move extra
copies out (lookfilter.move_out).

Caches, all inside the dataset's own <folder>/.rulz_cache/, keyed by the file's path inside the dataset and its
[modification time in ns, size] so that a re-run only reads the files that changed:
  sscd.npz               SSCD descriptors (512 floats a photo)
  datacheck_items.json   every photo's faces (boxes, keypoints), pose landmarks and size
  check.json             the last report (written whole or not at all)
Raw detections are cached, not their classification, so changing a threshold below needs no new detection.

The thresholds are starting values chosen from the literature the other checks of this app cite and from the two test
sets this was built on; none is calibrated on many datasets. Each says what it is.
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .pictures import IMAGE_EXTS, keep_last, shared_caption_note, skipped, without_originals

log = logging.getLogger("rulztrainer")

VERSION = 1
CACHE_DIR = ".rulz_cache"
SSCD_FILE = "sscd.npz"
ITEMS_FILE = "datacheck_items.json"
REPORT_FILE = "check.json"

# ---- thresholds (starting values; see the module note)
COPY_MAX = 0.5  # the copy limit before the set's own baseline raises it (copycheck.copy_limit): the literature's
#                 partial-copy cosine (Somepalli et al. 2023)
# Head pose from the five face keypoints. The nose tip sits about 0.44 inter-eye distances in front of the eye line
# (3 cm over 6.3 cm), so with the nose's horizontal offset from the eye midpoint t, in inter-eye distances as seen,
# t = 0.44 * tan(yaw). The 20 and 60 degree cut-offs are the usual frontal / profile bands of pose-spread advice for
# LoRA sets; the keypoints are rough, so the classes are rough too.
NOSE_PROTRUSION = 0.44
FRONTAL_MAX_YAW = 20.0  # up to this many degrees either way: frontal
PROFILE_MIN_YAW = 60.0  # from this: profile; in between: three-quarter
FRONTAL_WARN_SHARE = 0.8  # more of the photos with a face than this share frontal: say so
SPREAD_MIN_PHOTOS = 10  # the pose and framing spread are only judged on sets of at least this many photos
FRAME_MIN_SHARE = 0.10  # fewer than this share of full-body (or headshot) photos: say so
CUT_OFF_WARN_SHARE = 0.25  # a face cut off by the frame in more than this share of the photos: say so
UPSCALE_AREA = 1.25  # a photo whose pixel area is under 1 / this of the training area is upscaled
# the largest face's height as a share of the picture's height; the 0.24 and 0.34 edges are promptcheck's full-body
# and headshot limits
SIZE_EDGES = [0.0, 0.10, 0.17, 0.24, 0.34, 0.50, 1.0]
MAX_LISTED = 12  # names a warning could list; the panel lists all


class CheckCancelled(Exception):
    """cancel() answered True: the caches of the files done so far are kept."""


# ---------------------------------------------------------------- files and caches


def list_images(folder, exclude_dirs: list[Path] | None = None) -> list[Path]:
    """The dataset's training images (the same ones the trainer reads: no .rulz_cache, excluded_by_look or hidden)."""
    root = Path(folder)
    if not root.is_dir():
        return []
    excluded = [Path(d).resolve() for d in (exclude_dirs or [])]
    return without_originals(sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not skipped(p, root)
        and not any(p.resolve().is_relative_to(d) for d in excluded)))


def caption_of(p: Path) -> Path:
    """The picture's caption file as the Dataset page finds it: <name>.txt, else <name>.json."""
    txt = p.with_suffix(".txt")
    return txt if txt.is_file() else p.with_suffix(".json")


def rel_in(root: Path, p) -> str | None:
    """The file's path inside the dataset folder `root` (already resolved), None for a file outside it."""
    try:
        return Path(p).resolve().relative_to(root).as_posix()
    except ValueError:
        return None


def rel_of(folder, p) -> str:
    return rel_in(Path(folder).resolve(), p) or Path(p).name


def stamp_of(p) -> list[int] | None:
    try:
        st = Path(p).stat()
    except OSError:
        return None
    return [int(st.st_mtime_ns), int(st.st_size)]


def _cache_dir(folder) -> Path:
    d = Path(folder) / CACHE_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_text(path: Path, text: str) -> None:
    from .atomic import writing

    with writing(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def load_descriptors(folder) -> dict[str, tuple[list[int], np.ndarray]]:
    """{relative path: (stamp, descriptor)} from sscd.npz, {} when missing or unreadable."""
    path = Path(folder) / CACHE_DIR / SSCD_FILE
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as z:
            paths, stamps, descs = z["paths"], z["stamps"], z["descs"]
        return {str(k): ([int(stamps[i][0]), int(stamps[i][1])], descs[i]) for i, k in enumerate(paths)}
    except Exception as e:  # noqa: BLE001  (a torn or foreign file: describe the photos again)
        log.warning("Dataset check: could not read %s (%s); the photos are described again", path, e)
        return {}


def save_descriptors(folder, entries: dict[str, tuple[list[int], np.ndarray]]) -> None:
    from .atomic import writing

    keys = sorted(entries)
    if not keys:
        return
    stamps = np.array([entries[k][0] for k in keys], dtype=np.int64)
    descs = np.stack([np.asarray(entries[k][1], dtype=np.float32) for k in keys])
    with writing(_cache_dir(folder) / SSCD_FILE) as tmp:
        with open(tmp, "wb") as fh:
            np.savez(fh, paths=np.array(keys), stamps=stamps, descs=descs)


def load_items(folder) -> dict[str, dict]:
    path = Path(folder) / CACHE_DIR / ITEMS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != VERSION or not isinstance(data.get("items"), dict):
        return {}
    return data["items"]


def save_items(folder, items: dict[str, dict]) -> None:
    _write_text(_cache_dir(folder) / ITEMS_FILE, json.dumps({"version": VERSION, "items": items}))


def fresh_item(item: dict | None, stamp) -> dict | None:
    """The cached item when it was taken from this very file (same time and size), else None."""
    if item and stamp is not None and list(item.get("stamp") or []) == list(stamp):
        return item
    return None


# ---------------------------------------------------------------- pure analysis


def group_pairs(pairs) -> list[dict]:
    """Near-duplicate pairs (a, b, cosine) joined into groups with union-find: a photo that matches two others, or two
    pairs that share a photo, make one group. Returns [{"files": [sorted names], "pairs": [[a, b, cos]]}], the biggest
    group first, then the closest."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups: dict[str, dict] = {}
    for a, b, cos in pairs:
        g = groups.setdefault(find(a), {"files": set(), "pairs": []})
        g["files"].update((a, b))
        g["pairs"].append([a, b, round(float(cos), 4)])
    out = [{"files": sorted(g["files"]), "pairs": sorted(g["pairs"], key=lambda p: -p[2])} for g in groups.values()]
    return sorted(out, key=lambda g: (-len(g["files"]), -g["pairs"][0][2], g["files"][0]))


def settle_duplicates(names: list[str], mat) -> tuple[float, float | None, list[dict]]:
    """(limit, baseline, groups) for SSCD descriptors `mat` (one row per name), in one pass.

    The limit is raised to the photos' own typical best match (copycheck.copy_limit), and in a set full of copies that
    typical match is itself a copy score: the copies raised the bar that should catch them, and each round of moving
    the others out and checking again found the next batch (13 rounds on a real 1,115-picture set). So those rounds
    are played here, each on the photos the earlier rounds left (every file but the first of each group is set aside,
    what Move the others out does by default), until a round finds nothing; the groups are all rounds' pairs joined.
    Regrouping every photo at the last limit instead chained groups through the set-aside photos and walked the limit
    down to 0.50 (763 set aside on that set where the rounds by hand stopped at 526). The returned limit and baseline
    are the last round's, so a Check after the default move finds nothing more."""
    from .copycheck import copy_limit
    from .likeness import reference_ceiling

    mat = np.asarray(mat, dtype=np.float32)
    sims = mat @ mat.T
    left = list(range(len(names)))
    pairs: list = []
    limit, baseline = COPY_MAX, None
    while len(left) >= 2:  # each round that finds pairs sets at least one photo aside: this ends
        baseline = reference_ceiling(mat[left])
        limit = copy_limit(COPY_MAX, baseline)
        # row by row over the upper triangle: a copy of sims for these photos plus the pairs' index arrays would take
        # several times what sims itself does
        idx = np.asarray(left)
        found = []
        for a in range(len(left) - 1):
            row = sims[idx[a], idx[a + 1:]]
            for h in np.flatnonzero(row > limit):
                found.append((names[left[a]], names[left[a + 1 + int(h)]], float(row[h])))
        if not found:
            break
        pairs += found
        aside = {n for g in group_pairs(found) for n in g["files"][1:]}
        left = [k for k in left if names[k] not in aside]
    return float(limit), baseline, group_pairs(sorted(pairs, key=lambda p: -p[2]))


def yaw_degrees(kps) -> float | None:
    """Rough head yaw in degrees from the five InsightFace keypoints (left eye, right eye, nose, left mouth corner,
    right mouth corner, as seen in the picture): 0 is frontal, the sign says which way the nose points (positive:
    towards the right of the picture, along the line from the left eye to the right one). None when the eyes are not
    apart. See NOSE_PROTRUSION."""
    if kps is None or len(kps) < 3:
        return None
    (lx, ly), (rx, ry), (nx, ny) = (tuple(map(float, kps[i][:2])) for i in range(3))
    ex, ey = rx - lx, ry - ly
    span = ex * ex + ey * ey
    if span < 1e-9:
        return None
    # the nose's offset from the eyes' midpoint measured along the eye-to-eye line, so a tilted head is not a turned one
    t = ((nx - (lx + rx) / 2.0) * ex + (ny - (ly + ry) / 2.0) * ey) / span
    return math.degrees(math.atan(t / NOSE_PROTRUSION))


def pose_class(yaw: float | None) -> str | None:
    """"frontal" (up to FRONTAL_MAX_YAW degrees), "profile" (PROFILE_MIN_YAW and over), else "three_quarter"."""
    if yaw is None:
        return None
    a = abs(yaw)
    return "frontal" if a <= FRONTAL_MAX_YAW else "profile" if a >= PROFILE_MIN_YAW else "three_quarter"


def size_share_bins(shares) -> dict:
    """Counts of the largest faces' height shares in SIZE_EDGES' bins: {"bins": [edges], "counts": [n per bin]}."""
    counts = [0] * (len(SIZE_EDGES) - 1)
    for s in shares:
        for i in range(len(counts)):
            if s < SIZE_EDGES[i + 1] or i == len(counts) - 1:
                counts[i] += 1
                break
    return {"bins": list(SIZE_EDGES), "counts": counts}


def _bucket(w: int, h: int, side: int) -> tuple[int, int]:
    """The training bucket of a w x h photo at a square-equivalent side: the dataset's own rule (bucket_size) with the
    default bucket settings of a new run."""
    from .config import TrainConfig
    from .dataset import bucket_size

    return bucket_size(w, h, TrainConfig(), side)


def resolution_check(sizes: dict[str, tuple[int, int]], resolutions=None) -> dict:
    """sizes: {name: (width, height)}; resolutions: megapixels as the Train tab's Training resolutions (None or []: 1 MP).
    The target is the largest of them (the one a photo is upscaled to the most). A photo is listed when the training
    area is more than UPSCALE_AREA times its own area, with that factor (an area ratio; 1.25 is 12% on each side).
    buckets: the aspect buckets the set creates over all the resolutions."""
    from .config import mp_to_side

    mps = sorted({float(m) for m in (resolutions or []) if float(m) > 0}) or [1.0]
    sides = sorted({mp_to_side(m) for m in mps})
    target = sides[-1] ** 2
    upscaled = []
    for name, (w, h) in sizes.items():
        if w * h > 0 and target / (w * h) > UPSCALE_AREA:
            upscaled.append([name, round(target / (w * h), 2)])
    upscaled.sort(key=lambda r: -r[1])
    buckets = set()
    top: dict[str, int] = {}
    for name, (w, h) in sizes.items():
        if w * h <= 0:
            continue
        for side in sides:
            b = _bucket(w, h, side)
            buckets.add((side, b))
            if side == sides[-1]:
                key = f"{b[0]}x{b[1]}"
                top[key] = top.get(key, 0) + 1
    return {"target_mp": mps[-1], "upscaled": upscaled, "buckets": len(buckets),
            "bucket_sizes": dict(sorted(top.items(), key=lambda kv: -kv[1]))}


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def build_warnings(report: dict) -> list[str]:
    """Plain sentences for what the report found, the most important first (empty: nothing to say)."""
    out: list[str] = []
    n = int(report.get("count") or 0)
    groups = (report.get("duplicates") or {}).get("groups") or []
    if groups:
        k = len(groups)
        out.append(f"{k} {_plural(k, 'group', 'groups')} of near-identical photos: a LoRA tends to copy such photos; "
                   "keep one of each")
    if report.get("shared_captions"):
        out.append(report["shared_captions"])
    fc = report.get("faces") or {}
    if fc.get("available", True):
        for key, text in (("no_face", "show no face the check can find: they add little to the likeness"),
                          ("ambiguous", "show several faces of similar size: the LoRA may learn the wrong person"),
                          ("too_small", "have a face too small to teach the face")):
            k = len(fc.get(key) or [])
            if k:
                out.append(f"{k} of {n} photos {text}" if k > 1 else f"1 of {n} photos "
                           + text.replace("show", "shows", 1).replace("have", "has", 1))
        k = len(fc.get("cut_off") or [])
        if n and k / n > CUT_OFF_WARN_SHARE:
            out.append(f"{k} of {n} photos have the face cut off by the frame")
        pose = fc.get("pose") or {}
        posed = sum(int(pose.get(c) or 0) for c in ("frontal", "three_quarter", "profile"))
        front = int(pose.get("frontal") or 0)
        if posed >= SPREAD_MIN_PHOTOS and front / posed > FRONTAL_WARN_SHARE:
            out.append(f"{front} of {posed} photos are frontal: add three-quarter and profile views")
    fr = report.get("framing") or {}
    if n >= SPREAD_MIN_PHOTOS and fr:
        full, head = int(fr.get("full") or 0), int(fr.get("headshot") or 0)
        if full / n < FRAME_MIN_SHARE:
            out.append(f"Only {full} of {n} photos {_plural(full, 'shows', 'show')} the full body; "
                       "full-body probes will drift")
        if head / n < FRAME_MIN_SHARE:
            out.append(f"Only {head} of {n} photos {_plural(head, 'is a close face shot', 'are close face shots')}; "
                       "headshot probes will drift")
    res = report.get("resolution") or {}
    up = res.get("upscaled") or []
    if up:
        out.append(f"{len(up)} {_plural(len(up), 'photo', 'photos')} would be upscaled more than "
                   f"{UPSCALE_AREA:g}x in area at {res.get('target_mp', 1.0):g} MP: small photos train soft")
    bad = report.get("unreadable") or []
    if bad:
        shown = ", ".join(bad[:MAX_LISTED]) + (f" and {len(bad) - MAX_LISTED} more" if len(bad) > MAX_LISTED else "")
        out.append(f"{len(bad)} {_plural(len(bad), 'picture', 'pictures')} could not be read and "
                   f"{_plural(len(bad), 'was', 'were')} left out of the check: {shown}")
    for note in report.get("unavailable") or []:
        out.append(note)
    return out


# ---------------------------------------------------------------- detectors (replaceable in tests)


def _make_checker(models_dir, device):
    from .copycheck import CopyChecker

    checker = CopyChecker(models_dir, device)
    checker._load()  # here, not at the first picture: a model that cannot load is no unreadable picture
    return checker


def _make_face_scorer(device):
    from .facesim import FaceScorer

    return FaceScorer("cuda" if str(device).startswith("cuda") else "cpu")


def _make_body_scorer(models_dir):
    from .bodysim import BodyScorer

    return BodyScorer(models_dir)


def _face_record(face) -> dict:
    kps = getattr(face, "kps", None)
    return {"bbox": [round(float(v), 1) for v in face.bbox],
            "kps": None if kps is None else [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in kps],
            "det": round(float(getattr(face, "det_score", 0.0) or 0.0), 3)}


def _pose_record(found, size) -> list | None:
    """Pose landmarks in source pixels as [[x, y, visibility] * 33]: BodyScorer finds them on a picture at most 1536 px
    on its longer side (the trainer's _probe_frame rescales the same way)."""
    if found is None:
        return None
    pts, vis = found
    scale = max(size) / 1536.0 if max(size) > 1536 else 1.0
    return [[round(float(p[0]) * scale, 1), round(float(p[1]) * scale, 1), round(float(v), 3)]
            for p, v in zip(pts, vis)]


def _frame_of_item(item: dict, faces_known: bool) -> str:
    """The frame of one cached item; faces_known False: the face boxes are not used (no face model, or none for it)."""
    from . import promptcheck

    size = tuple(item["size"])
    boxes = [tuple(f["bbox"]) for f in item.get("faces") or []] if faces_known else None
    pose = None
    if item.get("pose"):
        arr = np.asarray(item["pose"], dtype=np.float32)
        pose = (arr[:, :2], arr[:, 2])
    fr = promptcheck.frame_of(size, boxes, pose)["frame"]
    return fr or "unknown"


# ---------------------------------------------------------------- the check


def run_check(folder, *, resolutions=None, progress=None, device: str = "cpu", models_dir=None, cancel=None,
              exclude_dirs: list[Path] | None = None) -> dict:
    """Run every check on the dataset folder, save the report (and the caches) in <folder>/.rulz_cache/ and return it.

    progress(fraction, text) is called as it goes; cancel() answering True stops it between files with CheckCancelled
    (what was read so far stays cached). resolutions: the run's Training resolutions in megapixels (None: 1 MP)."""
    t0 = time.time()
    folder = Path(folder)
    models_dir = models_dir or "models"

    def say(frac: float, text: str) -> None:
        if progress:
            progress(min(1.0, max(0.0, frac)), text)

    def stop() -> None:
        if cancel and cancel():
            raise CheckCancelled()

    files = list_images(folder, exclude_dirs)
    root = folder.resolve()
    names = [rel_in(root, p) or p.name for p in files]
    stamps = {n: stamp_of(p) for n, p in zip(names, files)}
    n = len(files)
    unavailable: list[str] = []

    # --- 1. near-identical photos (SSCD)
    descs = load_descriptors(folder)
    descs = {k: v for k, v in descs.items() if k in stamps and v[0] == stamps[k]}
    todo = [(nm, p) for nm, p in zip(names, files) if nm not in descs]
    unreadable: list[str] = []
    dup_ok = True
    checker = None
    if todo:
        say(0.0, "Loading the copy detector...")
        try:  # a model that cannot load is said once; a picture that cannot be read only costs that picture
            checker = _make_checker(models_dir, device)
        except Exception as e:  # noqa: BLE001
            dup_ok = False
            unavailable.append("The near-identical photo check was skipped: the copy detector could not be loaded "
                               f"({type(e).__name__}: {e}).")
    try:
        for i, (nm, p) in enumerate(todo if checker is not None else []):
            stop()
            say(0.3 * i / max(1, len(todo)), f"Looking for near-identical photos: {i + 1} of {len(todo)} new")
            try:
                descs[nm] = (stamps[nm], np.asarray(checker.embed(p), dtype=np.float32))
            except Exception as e:  # noqa: BLE001  (an unreadable photo: left out of the comparison)
                log.warning("Dataset check: could not describe %s: %s", p, e)
                unreadable.append(nm)
    finally:
        if todo and checker is not None:
            save_descriptors(folder, descs)
    checker = None  # the copy detector is done with: its weights would sit in RAM beside the face and pose models
    use = [nm for nm in names if nm in descs]
    groups: list = []
    limit, baseline = COPY_MAX, None
    if len(use) >= 2:
        limit, baseline, groups = settle_duplicates(use, np.stack([descs[nm][1] for nm in use]))

    # --- 2. faces, pose, sizes
    items = load_items(folder)
    cur: dict[str, dict] = {}
    for nm in names:
        old = fresh_item(items.get(nm), stamps[nm])
        if old:
            cur[nm] = old
    scorer = body = None
    face_ok = pose_ok = True
    pending = [(nm, p) for nm, p in zip(names, files)
               if nm not in cur or "faces" not in cur[nm] or not cur[nm].get("pose_done")]
    need_faces = any(nm not in cur or "faces" not in cur[nm] for nm, _ in pending)
    need_pose = any(nm not in cur or not cur[nm].get("pose_done") for nm, _ in pending)
    if need_faces:
        say(0.3, "Loading the face model...")
        try:
            scorer = _make_face_scorer(device)
        except Exception as e:  # noqa: BLE001
            face_ok = False
            unavailable.append(f"The face check was skipped: the face model could not be loaded ({type(e).__name__}: {e}).")
    if need_pose:
        say(0.3, "Loading the pose model...")
        try:
            body = _make_body_scorer(models_dir)
        except Exception as e:  # noqa: BLE001
            pose_ok = False
            unavailable.append("The pose model could not be loaded, so framing is judged from the faces alone "
                               f"({type(e).__name__}: {e}).")
    try:
        for i, (nm, p) in enumerate(pending):
            stop()
            say(0.3 + 0.7 * i / max(1, len(pending)), f"Reading faces and poses: {i + 1} of {len(pending)} new")
            item = cur.get(nm) or {"stamp": stamps[nm]}
            # each step on its own: a picture that fails one step is only missing from what that step reports
            if "size" not in item:
                try:
                    from .facesim import image_size

                    item["size"] = list(image_size(p))
                except Exception as e:  # noqa: BLE001
                    log.warning("Dataset check: could not read %s: %s", p, e)
                    if nm not in unreadable:
                        unreadable.append(nm)
                    continue
            with keep_last():  # both read the picture whole
                if "faces" not in item and face_ok:
                    try:
                        item["faces"] = [_face_record(f) for f in scorer.faces(p)]
                    except Exception as e:  # noqa: BLE001
                        log.warning("Dataset check: could not find faces in %s: %s", p, e)
                        if nm not in unreadable:
                            unreadable.append(nm)
                if not item.get("pose_done") and pose_ok:
                    try:
                        item["pose"] = _pose_record(body.landmarks(p), item["size"])
                        item["pose_done"] = True
                    except Exception as e:  # noqa: BLE001
                        log.warning("Dataset check: could not find the pose in %s: %s", p, e)
            cur[nm] = item
    finally:
        if pending:
            save_items(folder, {**{k: v for k, v in items.items() if k not in cur}, **cur})
    say(1.0, "Writing the report...")

    sizes = {nm: tuple(cur[nm]["size"]) for nm in names if nm in cur}
    faces_known = face_ok and bool(cur)
    no_face, ambiguous, too_small, cutoff, shares = [], [], [], [], []
    pose = {"frontal": 0, "three_quarter": 0, "profile": 0}
    pose_of: dict[str, float] = {}
    framing = {"headshot": 0, "upper": 0, "full": 0, "unknown": 0, "files": {}}
    if faces_known:
        from .facesim import cut_off, subject_problem

        for nm in names:
            it = cur.get(nm)
            if it is None or "faces" not in it:
                continue
            fl = it["faces"]
            if not fl:
                no_face.append(nm)
                continue
            objs = [SimpleNamespace(bbox=f["bbox"]) for f in fl]
            problem = subject_problem(objs)
            if problem.startswith("ambiguous"):
                ambiguous.append(nm)
            elif problem.startswith("face too small"):
                too_small.append(nm)
            if cut_off(fl[0]["bbox"], tuple(it["size"])):
                cutoff.append(nm)
            h = float(it["size"][1])
            if h > 0:
                shares.append((fl[0]["bbox"][3] - fl[0]["bbox"][1]) / h)
            yaw = yaw_degrees(fl[0].get("kps"))
            cls = pose_class(yaw)
            if cls:
                pose[cls] += 1
                pose_of[nm] = round(yaw, 1)
    for nm in names:
        it = cur.get(nm)
        frame = "unknown" if it is None else _frame_of_item(it, faces_known and "faces" in it)
        framing["files"][nm] = frame
        framing[frame] += 1
    # No outfit / background repetition check: an offline test (2026-11-30) of region masks + DINOv2 / SigLIP 2
    # clustering reached pairwise F1 0.4-0.46 on two hand-labelled sets against 0.8 needed, so "repetition" stays None.

    report = {
        "version": VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "folder": str(folder), "count": n,
        "seconds": round(time.time() - t0, 1),
        "duplicates": {"available": dup_ok, "limit": round(float(limit), 4), "baseline": None if baseline is None else round(float(baseline), 4),
                       "groups": groups},
        "faces": {"available": faces_known or not names, "no_face": no_face, "ambiguous": ambiguous,
                  "too_small": too_small, "cut_off": cutoff, "size_share": size_share_bins(shares), "pose": pose,
                  "yaw": pose_of},
        "framing": framing,
        "resolution": resolution_check(sizes, resolutions),
        "shared_captions": shared_caption_note(files, caption_of),  # (its sentence, "" for none)
        "repetition": None,  # the outfit / background repetition check is built separately; see build_warnings
        "unavailable": unavailable,
        "unreadable": sorted(set(unreadable)),
        "stamps": {nm: stamps[nm] for nm in names},
    }
    report["warnings"] = build_warnings(report)
    _write_text(_cache_dir(folder) / REPORT_FILE, json.dumps(report, indent=1))
    return report


# ---------------------------------------------------------------- the saved report


def is_stale(report: dict, folder, exclude_dirs: list[Path] | None = None) -> bool:
    """True when the dataset's images are not the ones the report was made from: one added, removed or changed."""
    saved = report.get("stamps") or {}
    files = list_images(folder, exclude_dirs)
    if len(files) != len(saved):
        return True
    root = Path(folder).resolve()
    return any(saved.get(rel_in(root, p) or p.name) != stamp_of(p) for p in files)


def load_report(folder, exclude_dirs=None) -> dict | None:
    """<folder>/.rulz_cache/check.json with "stale" set (files changed since it was made), or None."""
    path = Path(folder) / CACHE_DIR / REPORT_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != VERSION:
        return None
    try:
        if not _names_inside(data, folder):  # a report naming files outside this dataset (a copied or crafted folder)
            return None
        data["stale"] = is_stale(data, folder, exclude_dirs=exclude_dirs)
    except (AttributeError, TypeError, KeyError, IndexError, ValueError):  # wrong types inside: a damaged report
        return None
    return data


def _report_names(data: dict) -> list:
    """Every file name a report holds (the panel shows, thumbnails and may move these)."""
    names = []
    for g in (data.get("duplicates") or {}).get("groups") or []:
        names += list(g.get("files") or [])
    faces = data.get("faces") or {}
    for key in ("no_face", "ambiguous", "too_small", "cut_off"):
        names += [x[0] if isinstance(x, (list, tuple)) else x for x in faces.get(key) or []]
    names += list(((data.get("framing") or {}).get("files") or {}).keys())
    names += [x[0] if isinstance(x, (list, tuple)) else x for x in (data.get("resolution") or {}).get("upscaled") or []]
    names += [x[0] if isinstance(x, (list, tuple)) else x for x in data.get("unreadable") or []]
    return names


def _names_inside(data: dict, folder) -> bool:
    """True when every name is a plain relative path that stays inside the dataset folder: no drive, no UNC path, no
    '..', nothing that resolves elsewhere."""
    root = Path(folder).resolve()
    for n in _report_names(data):
        if not isinstance(n, str) or not n or Path(n).is_absolute() or Path(n).drive or n.startswith(("\\\\", "//")):
            return False
        if ".." in Path(n).parts:
            return False
        try:
            (root / n).resolve().relative_to(root)
        except ValueError:
            return False
    return True
