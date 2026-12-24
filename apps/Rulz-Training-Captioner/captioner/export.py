"""Export dataset (1.14.0): copy the listed images and their captions into a NEW dataset folder, ready for RulZ
Trainer (or Kohya / OneTrainer, with the `N_name` folder repeats). No Qt here.

The user's own images and caption files are only read: everything is written into `<parent>/<name>.rulz-partial`,
which becomes `<parent>/<name>` only when all of it is copied. A cancelled or failed run removes that one folder.
"""
import json
import os
import re
import shutil
import stat
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import folder_settings as fs
from .config import VIDEO_EXTS

PARTIAL = ".rulz-partial"
RENAME_TRIES = 20   # a virus scanner or the search indexer has a file just written open for a moment, and Windows
RENAME_WAIT = 0.25  # then refuses to rename its folder (seconds between the tries)
MARGIN = 16 * 1024 * 1024  # free space wanted on top of the files themselves
COPY_CHUNK = 8 * 1024 * 1024  # a clip can be many GB: copied in pieces, so Cancel works between them
# the image types RulZ Trainer reads (rulztrainer/dataset.py); the Captioner lists a few more (.gif, .tif).
# It reads video clips too (config.VIDEO_EXTS), so they are exported with their captions.
TRAINER_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"} | VIDEO_EXTS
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
    left_unchecked: int = 0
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
        try:
            if (base / name).exists():
                return f"There is already a folder called {name} there. Pick another name."
            if (base / (name + PARTIAL)).exists():
                return f"The folder {name}{PARTIAL} is left over from an earlier export there. Pick another name."
        except OSError as e:  # a share that refuses the login, a locked drive
            return f"{parent} can't be opened ({e.strerror or e}). Choose another folder."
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
    # the last part of the drive: "D" for D:\, "dataset" for the root of the share \\nas\dataset
    name = p.name or re.split(r"[\\/]", p.drive.replace(":", "").strip("\\/ "))[-1]
    return name or "images"


def _count_in(name):
    """The repeat count a folder name carries (5_anna: 5), or None. A year (2024_trip) or a date (20240131_trip, six
    digits or more) is part of the name."""
    m = REPEAT_RE.match(name)
    return int(m.group(1)) if m and not re.fullmatch(r"(19|20)\d\d|\d{6,}", m.group(1)) else None


def layout(folders, repeats=None):
    """{folder key: exported path parts} for `folders` ({folder key: shown path}). Every source folder keeps
    its own name: the folders are laid out below their common ancestor (one level up when that ancestor is
    itself a source, so a single folder keeps its name). With no common ancestor (other drives) each folder
    is just its name, and a clash gets " (2)". A folder with a repeat count N above 1 gets `N_<name>` for its
    own name part (an existing `5_` in front of it is replaced). A listed folder with count 1 below an
    exported N_ folder is named `1_<name>`, because the Trainer would give it N. Every folder's path is built
    from the final names of its ancestors, so a renamed folder takes its listed subfolders with it."""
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
    # with a repeat anywhere the Trainer's Folder repeats is turned on, and it would read 2024_trip as 2024 times
    used = any(repeats.get(k, 1) > 1 for k in folders) or any(
        _count_in(c) is not None for v in rel.values() for c in v)
    out, resolved, taken = {}, {}, set()
    for k in sorted(rel, key=lambda x: (len(parts[x]), cf[x])):  # ancestors first
        full, final = parts[k], ()
        for i, comp in enumerate(rel[k]):
            end = min(len(full), starts[k] + i + 1)
            ck = cf[k][:end]
            if ck in resolved:  # an ancestor already named: its descendants follow its final name
                final = resolved[ck]
                continue
            rk = fs.key_of(Path(*full[:end]))
            source = rk in folders
            cnt = repeats.get(rk, 1) if source else 1
            own = _count_in(comp)
            above = _inherited(final)
            if cnt > 1:
                name = f"{cnt}_{comp.split('_', 1)[1] if own is not None else comp}"
            elif source and own is None and used and (REPEAT_RE.match(comp) or above > 1):
                name = f"1_{comp}"  # RulZ Trainer uses the nearest N_ folder: say "once" for this one
            else:
                name = comp
            cand, j = name, 1
            while "/".join(final + (cand,)).casefold() in taken:  # two folders ended up with one name
                j += 1
                cand = f"{name} ({j})"
            final += (cand,)
            taken.add("/".join(final).casefold())
            resolved[ck] = final
        out[k] = final
    return out


def _inherited(parts):
    """The repeat count of the nearest N_ folder among `parts` (1 when there is none)."""
    for p in reversed(parts):
        m = REPEAT_RE.match(p)
        if m:
            return int(m.group(1))
    return 1


def flagged(issues):
    """True when the caption check's [(code, message)] hold anything that says the caption is broken. A caption that
    is only too long is a good one: "Leave out flagged images" must not drop it."""
    return any(code != "toolong" for code, _ in issues or ())


# ------------------------------------------------------------------ the trigger word
def _trigger_match(caption, trigger):
    """The match of `trigger` and the comma after it at the very start of `caption`, else None. The comma is what
    makes it the trigger: "ohwx person, ..." and "ohwx_2, ..." are other words."""
    trigger = _clean_trigger(trigger)
    if not trigger:
        return None
    return re.match(rf"\s*{re.escape(trigger)}\s*,", caption or "", re.IGNORECASE)


def _clean_trigger(trigger):
    return str(trigger or "").strip().rstrip(",").rstrip()


def starts_with_trigger(caption, trigger):
    """True when `caption` starts with the trigger word followed by a comma, in any letter case."""
    return _trigger_match(caption, trigger) is not None


def without_trigger(caption, trigger):
    """`caption` without the trigger word and its comma at the start. A caption that is only the trigger stays as it
    is: an empty caption file would be worse than a doubled trigger."""
    m = _trigger_match(caption, trigger)
    rest = caption[m.end():].lstrip() if m else ""
    return rest or caption


def common_trigger(plan, trigger_of):
    """(trigger, "") when every image of the plan has the same trigger word (letter case aside), else ("", why):
    "none" when no image has one, "differ" otherwise, an image without one among images with one included, because
    RulZ Trainer adds one trigger to the whole dataset."""
    found = {}
    for f in plan.files:
        t = _clean_trigger(trigger_of(f[0])) if trigger_of else ""
        found.setdefault(t.casefold(), t)
    if len(found) > 1:
        return "", "differ"
    t = next(iter(found.values()), "")
    return (t, "") if t else ("", "none")


def drop_trigger(plan, trigger):
    """A copy of the plan whose captions (the .txt copies and metadata.jsonl) leave the trigger out. Only what is
    written into the new folder changes."""
    return replace(plan, files=[(path, parts, without_trigger(caption, trigger))
                                for path, parts, caption in plan.files])


def count_flagged(items):
    """How many of the (path, caption, flagged) items have a caption and are flagged by the caption check."""
    return sum(1 for _, caption, flagged in items if flagged and caption.strip())


def count_unchecked(items, checked):
    """How many of the items have a caption that is not marked as checked (`checked`: the paths of those that are)."""
    return sum(1 for path, caption, _ in items if caption.strip() and path not in checked)


def build_plan(items, repeats=None, leave_flagged=False, checked=None):
    """What would be exported from `items` ([(path, caption, flagged)], in list order). Images without a
    caption are always left out; flagged ones only when `leave_flagged`, and those whose caption is not marked as
    checked only when `checked` (the paths of the ones that are) is given."""
    plan = Plan()
    kept = []
    for path, caption, flagged in items:
        if not caption.strip():
            plan.left_nocaption += 1
        elif flagged and leave_flagged:
            plan.left_flagged += 1
        elif checked is not None and path not in checked:
            plan.left_unchecked += 1
        else:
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
    plan.repeats_used = any(_count_in(p) is not None for k in lay for p in lay[k])
    return plan


def target_error(plan, parent, name):
    """Why `parent/name` cannot be the new dataset: it would lie inside a folder the images come from, or
    hold one. None when it is fine."""
    target = Path(parent) / name.strip()
    finals = {fs.key_of(target), fs.key_of(_real(target))}  # as typed, and with junctions and symlinks followed
    for key, shown, _, _ in plan.folders:
        keys = {key, fs.key_of(_real(shown))}
        if any(fs.is_inside(f, k) for f in finals for k in keys):
            return f"That folder is inside {shown}, which the images come from. Choose another folder."
        if any(fs.is_inside(k, f) for f in finals for k in keys):
            return f"That folder would contain {shown}, which the images come from. Choose another folder."
    return None


def _real(path):
    try:
        return os.path.realpath(str(path))
    except (OSError, ValueError):
        return str(path)


# ------------------------------------------------------------------ the copy
def _existing(path):
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def _copy_file(src, dest, stop):
    """Copy `src` to `dest` in pieces with the modification time kept (like shutil.copy2), asking `stop()`
    between pieces: raises Cancelled, leaving a partial `dest` for the caller's cleanup of its folder."""
    with open(src, "rb") as fin, open(dest, "wb") as fout:
        while True:
            if stop():
                raise Cancelled()
            piece = fin.read(COPY_CHUNK)
            if not piece:
                break
            fout.write(piece)
    shutil.copystat(src, dest)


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
    made, written = False, set()

    def cleanup():
        """Remove our temporary folder; True when something of it is still there."""
        if made:
            for folder, _, names in os.walk(tmp):  # copies of read-only images are read-only: Windows keeps those
                for n in names:
                    try:
                        os.chmod(os.path.join(folder, n), stat.S_IWRITE)
                    except OSError:
                        pass
            shutil.rmtree(tmp, ignore_errors=True)
            return tmp.exists()
        return False

    failure = None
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
                if os.path.getsize(f[0]) > COPY_CHUNK:  # a big clip: in pieces, so Cancel works meanwhile
                    _copy_file(f[0], dest, stop)
                else:
                    shutil.copy2(f[0], dest)
            except OSError as e:
                raise ExportError(f"{f[0]} couldn't be copied ({e.strerror or e}). Nothing was exported.")
            txt = dest.with_suffix(".txt")
            if os.path.normcase(str(txt)) not in written:  # photo.png and photo.jpg share photo.txt
                written.add(os.path.normcase(str(txt)))
                txt.write_bytes(f[2].encode("utf-8"))
            if progress:
                progress(i, len(plan.files))
        if metadata:
            (tmp / "metadata.jsonl").write_bytes(_metadata(plan).encode("utf-8"))
        for attempt in range(1, RENAME_TRIES + 1):
            if stop():
                raise Cancelled()
            try:
                os.rename(tmp, final)
                break
            except PermissionError:
                if attempt == RENAME_TRIES:
                    raise
                time.sleep(RENAME_WAIT)
        made = False
        return final
    except (Cancelled, ExportError) as e:
        failure = e
    except OSError as e:
        failure = ExportError(f"The export failed ({e.strerror or e}). Nothing was exported.")
    except BaseException:
        cleanup()
        raise
    if cleanup():  # a cancel or a failure that could not clean up after itself must not claim "nothing"
        raise ExportError(f"The temporary folder {tmp} could not be fully removed: delete it yourself (it holds "
                          "only copies; your own images and captions were not changed).")
    raise failure
