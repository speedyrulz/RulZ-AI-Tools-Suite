"""Export dataset (1.14.0): copy the listed images and their captions into a NEW dataset folder, ready for RulZ
Trainer (or Kohya / OneTrainer, with the `N_name` folder repeats). No Qt here.

The user's own images and caption files are only read: everything is written into `<parent>/<name>.rulz-partial`,
which becomes `<parent>/<name>` only when all of it is copied. A cancelled or failed run removes that one folder.
"""
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import folder_settings as fs

PARTIAL = ".rulz-partial"
MARGIN = 16 * 1024 * 1024  # free space wanted on top of the files themselves
# the image types RulZ Trainer reads (rulztrainer/dataset.py); the Captioner lists a few more (.gif, .tif)
TRAINER_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
REPEAT_RE = re.compile(r"^(\d+)_.+")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}")  # as RulZ Trainer's dataset_name_error
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
MAX_REPEAT = 100


class ExportError(Exception):
    """The export cannot go on; the message says why and is shown as it is."""


class Cancelled(Exception):
    """The user cancelled the run."""


@dataclass
class Plan:
    files: list = field(default_factory=list)    # [(source image path, dest parts incl. file name, caption)]
    folders: list = field(default_factory=list)  # [(key, shown path, image count, exported name)]
    left_nocaption: int = 0
    left_flagged: int = 0
    left_shared: int = 0       # images whose caption file is the one of an earlier image (photo.png, photo.jpg)
    not_trainer: int = 0       # exported images of a type RulZ Trainer skips
    repeats_used: bool = False  # a folder is exported as N_name

    @property
    def count(self):
        return len(self.files)

    def rel(self, f):
        return "/".join(f[1])


# ------------------------------------------------------------------ names and the Trainer
def name_error(name, parent):
    """Why a dataset cannot be called `name` in the folder `parent`, or None when it can."""
    name = (name or "").strip()
    if not name:
        return "Give the dataset a name."
    if (not NAME_RE.fullmatch(name) or name.endswith(".") or name.split(".")[0].lower() in RESERVED):
        return "Use letters, digits, spaces, - _ and . (starting with a letter or digit), up to 64 characters."
    if parent:
        base = Path(parent)
        if (base / name).exists():
            return f"There is already a folder called {name} there. Pick another name."
        if (base / (name + PARTIAL)).exists():
            return f"The folder {name}{PARTIAL} is left over from an earlier export there. Pick another name."
    return None


def is_trainer(folder):
    """True when `folder` is a RulZ Trainer install (the Optimizer's test)."""
    try:
        return bool(folder) and (Path(folder) / "rulztrainer" / "config.py").is_file()
    except OSError:
        return False


def find_trainer(setting="", app_dir=None):
    """The RulZ Trainer folder: the `trainer_dir` setting when it is one, else a sibling `RulzTrainer` folder
    next to the Captioner's app folder (the suite's apps/ folder), else None."""
    if setting and is_trainer(setting):
        return Path(setting)
    app = Path(app_dir) if app_dir else Path(__file__).resolve().parents[1]
    sibling = app.parent / "RulzTrainer"
    return sibling if is_trainer(sibling) else None


def datasets_dir(trainer):
    return Path(trainer) / "datasets"


# ------------------------------------------------------------------ layout
def _volume_name(shown):
    p = Path(shown)
    name = p.name or p.drive.replace(":", "").strip("\\/ ")
    return name or "images"


def layout(folders, repeats=None):
    """{folder key: exported path parts} for `folders` ({folder key: shown path}). Every source folder keeps
    its own name: the folders are laid out below their common ancestor (one level up when that ancestor is
    itself a source, so a single folder keeps its name). With no common ancestor (other drives) each folder
    is just its name, and a clash gets " (2)". A folder with a repeat count N above 1 gets `N_<name>` for its
    own name part (an existing `5_` in front of it is replaced)."""
    repeats = repeats or {}
    parts = {k: Path(shown).parts for k, shown in folders.items()}
    if not parts:
        return {}
    cf = {k: tuple(x.casefold() for x in v) for k, v in parts.items()}
    first = next(iter(cf.values()))
    n = 0
    while n < len(first) and all(len(v) > n and v[n] == first[n] for v in cf.values()):
        n += 1
    if n and any(len(v) == n for v in cf.values()) and n > 1:
        n -= 1  # the common ancestor is a source itself: start one level up, so it keeps its name
    rel = {}
    if n:
        for k, v in parts.items():
            rel[k] = tuple(v[n:]) or (_volume_name(folders[k]),)
        starts = {k: n for k in parts}
    else:
        taken, rel, starts = {}, {}, {}
        for k, v in parts.items():
            base = _volume_name(folders[k])
            name, i = base, 1
            while name.casefold() in taken:
                i += 1
                name = f"{base} ({i})"
            taken[name.casefold()] = k
            rel[k] = (name,)
            starts[k] = len(v) - 1
    out = {}
    for k, r in rel.items():
        full = parts[k]
        named = []
        for i, comp in enumerate(r):
            real = Path(*full[:starts[k] + i + 1]) if n else Path(*full)
            rk = fs.key_of(real)
            cnt = repeats.get(rk, 1) if rk in folders else 1
            m = REPEAT_RE.match(comp)
            named.append(f"{cnt}_{comp[m.end(1) + 1:] if m else comp}" if cnt > 1 else comp)
        out[k] = tuple(named)
    seen = {}
    for k in sorted(out, key=lambda x: out[x]):  # two sources can end up as one name: 3_a and a (3 repeats)
        base, i = out[k], 1
        while "/".join(out[k]).casefold() in seen:
            i += 1
            out[k] = base[:-1] + (f"{base[-1]} ({i})",)
        seen["/".join(out[k]).casefold()] = k
    return out


def count_flagged(items):
    """How many of the (path, caption, flagged) items have a caption and are flagged by the caption check."""
    return sum(1 for _, caption, flagged in items if flagged and caption.strip())


def build_plan(items, repeats=None, leave_flagged=False):
    """What would be exported from `items` ([(path, caption, flagged)], in list order). Images without a
    caption are always left out; flagged ones only when `leave_flagged`."""
    plan = Plan()
    kept, seen = [], set()
    for path, caption, flagged in items:
        if not caption.strip():
            plan.left_nocaption += 1
        elif flagged and leave_flagged:
            plan.left_flagged += 1
        else:
            stem = os.path.normcase(os.path.splitext(str(path))[0])
            if stem in seen:  # photo.png and photo.jpg share photo.txt: only the first one is exported
                plan.left_shared += 1
                continue
            seen.add(stem)
            kept.append((str(path), caption))
    folders, shown, counts = {}, {}, {}
    for path, _ in kept:
        d = os.path.dirname(path)
        if d not in folders:
            folders[d] = fs.key_of(d)
        k = folders[d]
        shown.setdefault(k, os.path.abspath(d))
        counts[k] = counts.get(k, 0) + 1
    lay = layout(shown, repeats)
    for path, caption in kept:
        k = folders[os.path.dirname(path)]
        plan.files.append((path, lay[k] + (os.path.basename(path),), caption))
        plan.not_trainer += os.path.splitext(path)[1].lower() not in TRAINER_EXTS
    plan.folders = sorted(((k, shown[k], counts[k], os.sep.join(lay[k])) for k in shown),
                          key=lambda t: t[1].lower())
    plan.repeats_used = any(REPEAT_RE.match(p) for k in lay for p in lay[k])
    return plan


def target_error(plan, parent, name):
    """Why `parent/name` cannot be the new dataset: it would lie inside a folder the images come from, or
    hold one. None when it is fine."""
    final = fs.key_of(Path(parent) / name.strip())
    for key, shown, _, _ in plan.folders:
        if fs.is_inside(final, key):
            return f"That folder is inside {shown}, which the images come from. Choose another folder."
        if fs.is_inside(key, final):
            return f"That folder would contain {shown}, which the images come from. Choose another folder."
    return None


# ------------------------------------------------------------------ the copy
def _existing(path):
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def _metadata(plan):
    return "".join(json.dumps({"file_name": plan.rel(f), "text": f[2]}, ensure_ascii=False) + "\n"
                   for f in plan.files)


def run_export(plan, parent, name, metadata=False, progress=None, cancelled=None):
    """Copy the plan into `parent/name` and return that path. Raises ExportError (the message says what) or
    Cancelled; in both cases the temporary folder is removed and nothing else was written. progress(done,
    total) is called after each image; cancelled() is asked before each."""
    name = name.strip()
    err = name_error(name, parent) or target_error(plan, parent, name)
    if err:
        raise ExportError(err)
    if not plan.files:
        raise ExportError("There is nothing to export.")
    stop = cancelled or (lambda: False)
    total = 0
    for f in plan.files:  # every image must be readable, and the copy must fit
        if stop():
            raise Cancelled()
        try:
            total += os.path.getsize(f[0])
        except OSError as e:
            raise ExportError(f"{f[0]} can't be read ({e.strerror or e}). Nothing was exported.")
        total += len(f[2].encode("utf-8"))
    if metadata:
        total += len(_metadata(plan).encode("utf-8"))
    parent = Path(parent)
    try:
        free = shutil.disk_usage(_existing(parent)).free
    except OSError as e:
        raise ExportError(f"The free space on {parent} can't be read ({e.strerror or e}).")
    if free < total + MARGIN:
        raise ExportError(f"There is not enough free space on that drive: the copy needs {total / 2**20:,.0f} MB "
                          f"(and a little more) and {free / 2**20:,.0f} MB is free. Nothing was exported.")
    final, tmp = parent / name, parent / (name + PARTIAL)
    made = False
    try:
        parent.mkdir(parents=True, exist_ok=True)
        tmp.mkdir()
        made = True
        for i, f in enumerate(plan.files, 1):
            if stop():
                raise Cancelled()
            dest = tmp.joinpath(*f[1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(f[0], dest)
            except OSError as e:
                raise ExportError(f"{f[0]} couldn't be copied ({e.strerror or e}). Nothing was exported.")
            dest.with_suffix(".txt").write_bytes(f[2].encode("utf-8"))
            if progress:
                progress(i, len(plan.files))
        if metadata:
            (tmp / "metadata.jsonl").write_bytes(_metadata(plan).encode("utf-8"))
        if stop():
            raise Cancelled()
        os.rename(tmp, final)
        made = False
        return final
    except OSError as e:
        raise ExportError(f"The export failed ({e.strerror or e}). Nothing was exported.")
    finally:
        if made:
            shutil.rmtree(tmp, ignore_errors=True)  # only our own temporary copy
