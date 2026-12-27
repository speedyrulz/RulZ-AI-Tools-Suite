"""Look consistency filter: finds dataset images whose face drifts from the look you want (after Fizgig's).

Pick a few baseline images that nail the look (3 is a good number: one photo would bake its own angle and light into
every score). Every image's largest face is embedded with the trainer's face model (InsightFace ArcFace, as the
likeness probes) and scored by its mean cosine similarity to the baselines (the same as the similarity to their
centroid, so no one photo's framing dominates). ArcFace conventions: the same person across varied photos lands about
0.30 to 0.70; a different person rarely clears 0.25.

The outlier fence is the median minus 1.5 x the interquartile range of the scored faces, never below 0.25 (it needs at
least 4 faces). Images under it are suggested; baselines and images without a face never are. Marked images move to
<dataset>/excluded_by_look/ with their captions, keeping their sub-folders, so they can be moved back; nothing is
deleted, and training skips that folder.

Body outliers work the same way (kind "body"): the score is the cosine similarity of the picture's body window (the
trainer's body score: neck to mid-thigh, turned upright, the person cut out on grey, embedded with DINOv2) to the body
windows of the body baselines, so a picture with a different build, skin, hair or outfit than the baselines falls under
the fence. A picture without shoulders and hips in the frame, or with less than WINDOW_MIN_SCORE_COVER of its window
inside it, has no body score. DINOv2 cosines sit high and close together (no ArcFace-style 0.45 / 0.30 rules), so the
verdicts read off the fence and the median, and the fence has no floor.

The scores are saved to <dataset>/look_scores.json (body: look_scores_body.json). With look_warmup on, training eases the outliers that stayed in
(real but unusual shots: tight angles, profiles) in: their loss weight starts at look_warmup_start and ramps to full
over look_warmup_epochs epochs, while the identity forms from the typical images. Fizgig's own fizgig_look_scores.json
is read too."""
from __future__ import annotations

import json
import math
import logging
import os
import shutil
import statistics
from pathlib import Path

from . import ignoremask
from .pictures import ORIGINAL_EXTS, without_originals

log = logging.getLogger("rulztrainer")

SCORES_FILE = "look_scores.json"
BODY_SCORES_FILE = "look_scores_body.json"
FIZGIG_FILE = "fizgig_look_scores.json"
KINDS = ("face", "body")


def scores_file(kind: str = "face") -> str:
    return BODY_SCORES_FILE if kind == "body" else SCORES_FILE
EXCLUDED_DIR = "excluded_by_look"
MATCH, BORDERLINE, FENCE_FLOOR = 0.45, 0.30, 0.25
MIN_FACES = 4  # the fence needs this many scored faces
CAPTION_EXTS = (".txt", ".json")
# In <dataset>/.rulz_cache: {"from": {name in excluded_by_look: the name it had}} for pictures set aside one at a time
# that had to take a numbered name there, so that bringing one back gives it its own name again.
ORIGINS_FILE = "set_aside.json"


def verdict(score, kind: str = "face", median=None, cutoff=None) -> str:
    """match (solid), borderline (drifting), drift (likely off-look or someone else) or no face / no body. Faces read
    ArcFace's conventions; a body score (DINOv2 cosines, close together) reads off the scan's median and fence."""
    if score is None:
        return "no body" if kind == "body" else "no face"
    if kind == "body":
        if cutoff is None:
            return "match"
        if score < cutoff:
            return "drift"
        return "borderline" if median is not None and score < (cutoff + median) / 2 else "match"
    return "match" if score >= MATCH else "borderline" if score >= BORDERLINE else "drift"


def score_images(files, baselines, embed, progress=None) -> dict[str, float | None]:
    """{image: mean cosine similarity to the baselines' faces, or None without a face}. embed(path) -> unit vector or
    None. Raises ValueError naming any baseline without a face."""
    import numpy as np

    base = [embed(b) for b in baselines]
    missing = [Path(b).name for b, e in zip(baselines, base) if e is None]
    if missing:
        raise ValueError(f"No face found in baseline {', '.join(missing)}: pick images with a clear face")
    if not base:
        raise ValueError("Pick at least one baseline image")
    out: dict[str, float | None] = {}
    files = list(files)
    for i, p in enumerate(files, 1):
        emb = embed(p)
        out[str(p)] = None if emb is None else float(np.mean([float(np.dot(b, emb)) for b in base]))
        if progress:
            progress(i, len(files))
    return out


def fence(scores, kind: str = "face") -> tuple[float | None, float | None]:
    """(median, cutoff) of the scored pictures: cutoff = median - 1.5 x IQR, at least FENCE_FLOOR for faces (none for
    bodies); (None, None) under MIN_FACES scored pictures."""
    vals = sorted(v for v in (scores.values() if isinstance(scores, dict) else scores) if v is not None)
    if len(vals) < MIN_FACES:
        return None, None
    q1, med, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    cut = med - 1.5 * (q3 - q1)
    return med, (max(cut, FENCE_FLOOR) if kind == "face" else cut)


def suggest(scores: dict, baselines=(), kind: str = "face") -> set[str]:
    """The images under the fence; never a baseline, never one without a score."""
    _, cut = fence(scores, kind)
    if cut is None:
        return set()
    keep = {str(b) for b in baselines}
    return {p for p, s in scores.items() if s is not None and s < cut and p not in keep}


def safe_name(n) -> bool:
    """A pure-string check of a name read from a saved file, before any file system call: a "/"-separated path
    inside the folder (no drive, no UNC path, no leading separator, no "..", no dot part, no ":", no backslash)."""
    if not isinstance(n, str) or not n or "\x00" in n or "\\" in n or ":" in n or n.startswith("/"):
        return False
    return all(part not in ("", ".", "..") and not part.startswith(".") for part in n.split("/"))


def _finite(v) -> float | None:
    """A score, median or cutoff as a finite float, else None (a string, NaN, Infinity, a list)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        v = float(v)
    except OverflowError:  # (an integer of more than 308 digits)
        return None
    return v if math.isfinite(v) else None


def _rel(folder: Path, p) -> str:
    try:
        return Path(p).resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        return Path(p).name


def _stamp(p) -> list[int] | None:
    """An image's [modification time in ns, size]: a file replaced under the same name no longer matches its score."""
    try:
        st = Path(p).stat()
    except OSError:
        return None
    return [st.st_mtime_ns, st.st_size]


def save_scores(folder, baselines, scores, kind: str = "face") -> Path:
    """<folder>/look_scores.json (body: look_scores_body.json): the baselines, the fence and every image's score,
    keyed by its path inside the dataset folder (the file travels with the dataset), with each image's stamp."""
    folder = Path(folder)
    scores = {p: (None if s is None else _finite(s)) for p, s in scores.items()
              if s is None or _finite(s) is not None}  # (NaN or Infinity is never written: dropped)
    med, cut = fence(scores, kind)
    payload = {"baselines": [_rel(folder, b) for b in baselines], "median": med, "cutoff": cut,
               "scores": {_rel(folder, p): s for p, s in scores.items()},
               "stamps": {_rel(folder, p): _stamp(p) for p in scores}}
    path = folder / scores_file(kind)
    from .atomic import writing

    with writing(path) as tmp:  # whole or not at all: a killed save must not leave a torn scores file
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_scores(folder, kind: str = "face") -> dict | None:
    """The saved scan of a dataset folder as {"baselines": [paths], "cutoff", "median", "scores": {path: score}} with
    absolute paths, or None. Faces read Fizgig's file (scores keyed by file stem) when there is no RulzTrainer one."""
    folder = Path(folder)
    for name in ((BODY_SCORES_FILE,) if kind == "body" else (SCORES_FILE, FIZGIG_FILE)):
        p = folder / name
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):  # (RecursionError: nested very deep)
            log.warning("Could not read %s", p)
            continue
        # The file is not trusted: every name passes safe_name before it is joined to the folder (a UNC or ".."
        # key would make that join a path elsewhere), wrong types are ignored, a score is a finite number or None.
        if not isinstance(data, dict):
            data = {}
        scores = data.get("scores") if isinstance(data.get("scores"), dict) else {}
        scores = {k: (None if v is None else _finite(v)) for k, v in scores.items()
                  if safe_name(k) and (v is None or _finite(v) is not None)}
        bases = data.get("baselines") if isinstance(data.get("baselines"), list) else []
        base = [str(folder / b) for b in bases if safe_name(b)]
        if name == FIZGIG_FILE:  # keyed by stem: match the images in the folder itself
            from .dataset import IMAGE_EXTS

            found = [q for q in folder.iterdir() if q.is_file() and q.suffix.lower() in IMAGE_EXTS]
            stems = {q.stem: q for q in without_originals(found)}
            scores = {str(stems[k]): v for k, v in scores.items() if k in stems}
            stamps = {}
        else:
            scores = {str(folder / k): v for k, v in scores.items()}
            raw = data.get("stamps") if isinstance(data.get("stamps"), dict) else {}
            stamps = {str(folder / k): v for k, v in raw.items() if safe_name(k)}
        return {"baselines": base, "cutoff": _finite(data.get("cutoff")), "median": _finite(data.get("median")),
                "scores": scores, "stamps": stamps, "file": str(p)}
    return None


def outliers(folder, kinds=KINDS) -> set[str]:
    """Resolved paths of the images of a dataset folder that its saved scans (face and / or body) put under their
    fence (and that are still there, the same file: one replaced or re-cropped under its name since the scan is not
    the image that scored low): the ones the look warm-up eases in."""
    out: set[str] = set()
    for kind in kinds:
        data = load_scores(folder, kind)
        if not data or data.get("cutoff") is None:
            continue
        cut = float(data["cutoff"])
        stamps = data.get("stamps") or {}
        out |= {str(Path(p).resolve()) for p, s in data["scores"].items()
                if isinstance(s, (int, float)) and s < cut and Path(p).is_file()
                and (p not in stamps or stamps[p] == _stamp(p))}
    return out


def _same_bytes(a: Path, b: Path) -> bool:
    try:
        return a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def _free(target: Path, image: Path | None) -> bool:
    """`target` is free for `image`: no file there, and no caption under its stem either (a picture put there must
    never read a caption that was there before), except the same caption bytes an earlier sibling left (a.png and
    a.jpg sharing a.txt). A picture of the same stem already there must have the same captions as well: else one of
    the two would get a caption that was never its own."""
    if os.path.lexists(target):
        return False
    for ext in CAPTION_EXTS:
        t = target.with_suffix(ext)
        if t.exists() and not (image is not None and image.with_suffix(ext).is_file()
                               and _same_bytes(image.with_suffix(ext), t)):
            return False
    if image is not None and _stem_shared(target):
        for ext in CAPTION_EXTS:
            if image.with_suffix(ext).is_file() and not target.with_suffix(ext).exists():
                return False
    return True


def _near(p: Path, media, fold=os.path.normcase) -> list[Path]:
    """The other files in p's folder with p's stem and an ending in `media`."""
    key = fold(p.stem)  # (normcase: on Windows a.png and A.jpg share a.txt)
    try:
        # the names first, the disk last: is_file() for every entry of a folder of 20,000 pictures took 0.3 s, once for
        # each picture moved, and far longer on a network drive
        with os.scandir(p.parent) as entries:
            near = [e.name for e in entries if fold(e.name).startswith(key)]
        return [q for q in (p.parent / n for n in near)
                if fold(q.stem) == key and q != p and q.suffix.lower() in media and q.is_file()]
    except OSError:
        return []


def _stem_shared(p: Path, media=None) -> bool:
    """Another picture (`media`: another set of endings) with p's stem is in p's folder. The .jfif or .jpe original of p
    (pictures.originals) is none: the caption is p's alone."""
    from .dataset import IMAGE_EXTS

    media = IMAGE_EXTS if media is None else media
    return bool(_near(p, media if p.suffix.lower() in ORIGINAL_EXTS else media - ORIGINAL_EXTS))


def _originals_of(p: Path) -> list[Path]:
    """The .jfif and .jpe files beside image `p` that are its originals and no other picture's. They go where it goes:
    left alone in the folder they would be pictures themselves, and the photo that was taken out would train on."""
    from .dataset import IMAGE_EXTS

    if p.suffix.lower() in ORIGINAL_EXTS:
        return []
    near = _near(p, IMAGE_EXTS, str.lower)  # (lower: as pictures.originals compares the names)
    return near if all(q.suffix.lower() in ORIGINAL_EXTS for q in near) else []


def _rename(src: Path, target: Path) -> None:
    """A move that leaves one file, never two. shutil.move copies and then removes after a rename that failed, so a
    file open in another program would end up in both places: the copy is taken away again. `target` is free."""
    was_there = os.path.lexists(target)
    try:
        shutil.move(str(src), str(target))
    except OSError:
        if not was_there and os.path.lexists(src):
            try:
                Path(target).unlink(missing_ok=True)
            except OSError as e:
                log.warning("Could not remove the half-made copy %s: %s", target, e)
        raise


def _move(src: Path, dest: Path, image: bool = False, beside=()) -> Path:
    """Move `src` to `dest`, or to dest_2, dest_3 ... when that is taken; for an image (`image`), the first numbered
    name whose caption names are free as well (_free), and the names of its originals (`beside`, _originals_of)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    target, n = dest, 2
    while not (_free(target, src) and not any(os.path.lexists(target.with_suffix(q.suffix)) for q in beside)
               if image else not target.exists()):
        target = dest.with_name(f"{dest.stem}_{n}{dest.suffix}")
        n += 1
    _rename(src, target)
    return target


def _move_originals(beside: list[Path], target: Path, done: list) -> list[str]:
    """The originals of an image (`beside`, _originals_of it before it moved to `target`) go along. Returns what could
    not go along; `done` as in _move_captions."""
    errors = []
    for q in beside:
        dest = target.with_suffix(q.suffix)
        try:
            _rename(q, dest)
            done.append((q, dest, "move"))
        except OSError as e:
            errors.append(f"{q.name}: {e}")
    return errors


def _move_captions(p: Path, target: Path, done: list | None = None) -> list[str]:
    """The caption / json of image `p` (just moved to `target`) go along. Another image of the same stem still in p's
    folder (a.png and a.jpg both captioned by a.txt) shares them, so they are copied then and moved with the last.
    Returns what could not go along (never skipped silently). A video or sound of the same stem shares them as well.
    `done`: gets (caption, where it went, "copy" | "move" | "removed") for each one, for _undo."""
    from .dataset import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS

    errors: list[str] = []
    done = [] if done is None else done
    shared = _stem_shared(p, {e.lower() for e in (*IMAGE_EXTS, *VIDEO_EXTS, *AUDIO_EXTS)})
    for ext in CAPTION_EXTS:
        cap = p.with_suffix(ext)
        if not cap.is_file():
            continue
        dest = target.with_suffix(ext)
        try:
            if shared:
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(cap), str(dest))
                    done.append((cap, dest, "copy"))
                elif not _same_bytes(cap, dest):
                    errors.append(f"{cap.name}: {dest.name} is there already; the caption stayed where it was")
            elif dest.exists() and _same_bytes(cap, dest):  # the copy an earlier sibling left
                cap.unlink()
                done.append((cap, dest, "removed"))
            elif dest.exists():
                errors.append(f"{cap.name}: {dest.name} is there already; the caption stayed where it was")
            else:
                done.append((cap, _move(cap, dest), "move"))
        except OSError as e:
            errors.append(f"{cap.name}: {e}")
    return errors


def _move_mask(folder: Path, p: Path, target: Path, done: list) -> list[str]:
    """The ignored areas (ignoremask.py) of image `p` (just moved to `target`) go along, under the name it has there.
    Returns what could not go along; `done` as in _move_captions."""
    src = ignoremask.mask_path(folder, p.relative_to(folder))
    if not src.is_file():
        return []
    dest = ignoremask.mask_path(folder, target.relative_to(folder))
    home = folder.resolve()
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not src.resolve().is_relative_to(home) or not dest.parent.resolve().is_relative_to(home):
            return [f"{p.name}: its ignored areas are a link out of the dataset; they stayed where they were"]
        dest.unlink(missing_ok=True)  # (a mask left there by hand: no picture had this name, or it would not be free)
        _rename(src, dest)
        done.append((src, dest, "move"))
    except OSError as e:
        return [f"{p.name}: its ignored areas could not go along: {e}"]
    return []


def _undo(p: Path, target: Path, done: list) -> list[str]:
    """Put a picture moved to `target` and what went along (`done`, as _move_captions and _move_mask filled it) back.
    Returns what could not be put back."""
    errors: list[str] = []
    for cap, dest, how in reversed(done):
        try:
            if how == "copy":
                dest.unlink()
            elif os.path.lexists(cap):
                continue
            elif how == "removed":  # (the same bytes are at `dest`)
                shutil.copy2(str(dest), str(cap))
            else:
                _rename(dest, cap)
        except OSError as e:
            errors.append(f"{dest.name}: {e}")
    try:
        if not os.path.lexists(p):
            _rename(target, p)
    except OSError as e:
        errors.append(f"{target.name}: {e}")
    return errors


def read_origins(folder) -> dict[str, str]:
    """{name in excluded_by_look: the name the picture had}. The file is not trusted (a copied or crafted dataset): an
    entry counts only when it takes a number off the name in the same folder, which is all that setting aside adds."""
    try:
        data = json.loads((Path(folder) / ".rulz_cache" / ORIGINS_FILE).read_text(encoding="utf-8"))["from"]
        items = list(data.items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    out = {}
    for place, was in items:
        if not (safe_name(place) and safe_name(was)):
            continue
        a, b = Path(place), Path(was)
        if a.parent == b.parent and a.suffix == b.suffix and a.stem.startswith(b.stem + "_") \
                and a.stem[len(b.stem) + 1:].isdigit():
            out[place] = was
    return out


def _note_origin(folder: Path, place: str, was: str | None) -> None:
    """Remember (or, with None, forget) the name `place` in excluded_by_look had. Written only when it changes; a
    folder that cannot be written keeps the numbered name, nothing else is lost."""
    now = read_origins(folder)
    if now.get(place) == was:
        return
    if was is None:
        now.pop(place, None)
    else:
        now[place] = was
    path = folder / ".rulz_cache" / ORIGINS_FILE
    try:
        if not now:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(exist_ok=True)
        from .atomic import writing

        with writing(path) as tmp:
            tmp.write_text(json.dumps({"from": now}, indent=1), encoding="utf-8")
    except OSError as e:
        log.warning("Could not save %s: %s", path, e)


def move_out(folder, paths, places: dict | None = None, whole: bool = False) -> tuple[list[str], list[str]]:
    """Move images, their captions, their ignored areas and their .jfif or .jpe originals (_originals_of) into
    <folder>/excluded_by_look/ (same sub-folders); nothing is deleted. Returns (moved images, errors). `places` is
    filled with {image as moved: where it went} (the name may be numbered).
    `whole` (one picture set aside by the person): a picture whose caption cannot go along stays where it is, and the
    name it had is remembered when it had to take another, so that it comes back under its own."""
    folder = Path(folder)
    moved, errors = [], []
    for raw in paths:
        p = Path(raw)
        if not p.is_file():
            continue
        try:
            rel = p.resolve().relative_to(folder.resolve())
        except ValueError:
            errors.append(f"{p.name}: not inside {folder}")
            continue
        if rel.parts and rel.parts[0] == EXCLUDED_DIR:
            continue
        beside = _originals_of(p)
        try:
            target = _move(p, folder / EXCLUDED_DIR / rel, image=True, beside=beside)
        except OSError as e:
            errors.append(f"{p.name}: {e}")
            continue
        done: list = []
        own = p if p.is_relative_to(folder) else folder / rel
        problems = (_move_originals(beside, target, done) + _move_captions(p, target, done)
                    + _move_mask(folder, own, target, done))
        errors += problems
        if problems and whole:
            errors += _undo(p, target, done)
            ignoremask.drop_empty(folder, ignoremask.mask_path(folder, target.relative_to(folder)))
            if p.is_file():
                continue
        moved.append(str(p))  # (moved as soon as the image moved: a caption that could not follow is an error)
        ignoremask.drop_empty(folder, ignoremask.mask_path(folder, own.relative_to(folder)))
        if places is not None:
            places[str(p)] = target
        place = target.relative_to(folder / EXCLUDED_DIR).as_posix()
        _note_origin(folder, place, rel.as_posix() if whole and place != rel.as_posix() else None)
    return moved, errors


def excluded_images(folder) -> list[Path]:
    """The pictures set aside, without the originals that went along with them."""
    from .dataset import IMAGE_EXTS

    d = Path(folder) / EXCLUDED_DIR
    return without_originals(sorted(p for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXTS)) if d.is_dir() else []


def move_back(folder, names=None) -> tuple[list[str], list[str]]:
    """Move everything in <folder>/excluded_by_look/ back where it was (a file of the same name that appeared since
    gets a numbered copy beside it). `names` (paths inside excluded_by_look): only those, and a picture whose caption
    cannot come back stays set aside. Returns (moved images, errors)."""
    folder = Path(folder)
    root = folder / EXCLUDED_DIR
    moved, errors = [], []
    if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        return [], [f"{EXCLUDED_DIR} is a link, not a folder of this dataset: nothing was moved"]
    real_root = os.path.normcase(os.path.realpath(root)).rstrip("\\/") + os.sep
    origins = read_origins(folder)
    for p in excluded_images(folder) if names is None else [root / n for n in names]:
        if not p.is_file():
            continue
        if not os.path.normcase(os.path.realpath(p)).startswith(real_root):  # (a link inside it leads elsewhere)
            errors.append(f"{p.name}: a link out of {EXCLUDED_DIR}; left where it is")
            continue
        place = p.relative_to(root).as_posix()
        beside = _originals_of(p)
        try:
            target = _move(p, folder / origins.get(place, place), image=True, beside=beside)
        except OSError as e:
            errors.append(f"{p.name}: {e}")
            continue
        done: list = []
        problems = (_move_originals(beside, target, done) + _move_captions(p, target, done)
                    + _move_mask(folder, p, target, done))
        errors += problems
        if problems and names is not None:
            errors += _undo(p, target, done)
            ignoremask.drop_empty(folder, ignoremask.mask_path(folder, target.relative_to(folder)))
            if p.is_file():
                continue
        moved.append(str(target))
        ignoremask.drop_empty(folder, ignoremask.mask_path(folder, p.relative_to(folder)))
        _note_origin(folder, place, None)
    for d in sorted((d for d in root.rglob("*") if d.is_dir()), reverse=True) if root.is_dir() else []:
        try:
            d.rmdir()
        except OSError:
            pass
    try:
        root.rmdir()
    except OSError:
        pass
    return moved, errors


def warmup_factor(epoch: float, start: float, epochs: float) -> float:
    """The loss weight of a look outlier after `epoch` epochs: start, rising linearly to 1 at `epochs`."""
    if epochs <= 0:
        return 1.0
    return start + (1.0 - start) * min(1.0, max(0.0, epoch) / epochs)


# ---------------------------------------------------------------- the face embedding

_SCORERS: dict = {}


def face_embedder(provider: str = "cpu", det_size: int = 640, progress=None):
    """embed(path) -> the largest face's ArcFace embedding (unit vector) or None: the trainer's face model, loaded
    once per process."""
    from . import facesim

    key = (provider, int(det_size))
    if key not in _SCORERS:
        _SCORERS[key] = facesim.FaceScorer(provider, int(det_size), progress=progress)
    scorer = _SCORERS[key]

    def embed(path):
        fs = scorer.faces(path)
        return fs[0].normed_embedding.astype("float32") if fs else None

    return embed


_BODY: dict = {}


def shed_frames(err: BaseException) -> BaseException:
    """`err` (and the errors it was raised from) without its traceback, returned to be raised again: a traceback's
    frames keep the functions they ran alive (frame.clear() empties their locals, not the function), so a failed scan's
    embedder, and the body model its closure holds, would outlive drop_body. Only the error's text is shown anyway."""
    seen = set()
    e = err
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        e.__traceback__ = None
        e = e.__cause__ or e.__context__
    return err


def drop_body(models_dir="models", device: str = "cpu") -> bool:
    """Forget the body scorer body_embedder keeps for that device and, on a GPU, give its memory back to the driver
    (torch.cuda.empty_cache), so a Body scan that lets its GPU claim go afterwards leaves that VRAM free. True when
    there was one."""
    had = _BODY.pop((str(models_dir), device), None) is not None
    if str(device).startswith("cuda"):
        try:
            import gc

            gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - no torch or no CUDA: nothing held
            pass
    return had


def body_embedder(models_dir="models", device: str = "cpu", progress=None):
    """embed(path) -> the picture's body-window embedding (DINOv2, the trainer's AppearanceScorer: the neck to mid-thigh
    cut out, upright, on grey) or None when the window is not in the frame (no shoulders and hips, or less than
    bodysim.WINDOW_MIN_SCORE_COVER of it inside the photo). Loaded once per process and device."""
    from . import bodysim

    key = (str(models_dir), device)
    if key not in _BODY:
        _BODY[key] = bodysim.AppearanceScorer(models_dir, device, progress=progress)
    scorer = _BODY[key]

    def embed(path):
        win = scorer.window(path)
        if win is None or win[1] < bodysim.WINDOW_MIN_SCORE_COVER:
            return None
        return scorer._embed(win[0])

    return embed
