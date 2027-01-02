"""The Datasets place of the new UI, slice 1 (docs/new-ui-contract.md, "Phase 5: Datasets"): dataset ids, resolving
an id on every request, the names inside a dataset, the locks and "in use", the list, the pictures and captions, the
bulk caption change and its undo, uploads, and the wrappers of the classic delete and copy.

Never imports webui: the classic Dataset tab's functions come through Hooks.datasets (webui.ds_api), bound to one
datasets folder. Every rule the classic tab has (which folder may be deleted, the name rules of a new dataset, what an
upload takes, which caption file a picture has) is the classic function's; this module adds only what the new UI
needs on top: ids, the trust rules of section A and the conflict checks of section B.

Ids: the first 16 hex digits of the SHA-256 of the folder's path made absolute (a relative path is the app folder's,
webui.ROOT), its links and junctions resolved when it is a plain drive path (so a junction and its target are one
dataset with one lock), and case-folded where the file system is (os.path.normcase). A network path (a UNC share, a
device path) is never resolved: a draft row on a network share is never opened."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import threading
import time
from collections import OrderedDict
from pathlib import Path

from rulztrainer import caption_text, ignoremask
from rulztrainer.pictures import left_out_note

from .security import ApiError
from .state import instance_view

IS_WINDOWS = os.name == "nt"  # (tests set it to try the network-path rule on any system)
ID_RE = re.compile(r"^[0-9a-f]{16}$")
DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
SHORT_RE = re.compile(r"~\d")
SHORT_SHAPE_RE = re.compile(r"[^.]{1,8}(\.[^.]{0,3})?")  # the only shape an 8.3 short name has
DEVICE_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
EXCLUDED_DIR = "excluded_by_look"  # lookfilter.EXCLUDED_DIR
CACHE_DIR = ".rulz_cache"
UNDO_FILE = "caption_undo.json"
PAGE_MAX = 96
THUMBS = 4
PREVIEW_ROWS = 20
KNOWN_SECONDS = 2.0  # known()'s owned part is kept this long (and while the datasets folder's change time holds)
UPLOADS_KEPT = 512
MEDIA_KEPT = 4  # datasets whose media lists the pictures page keeps
CAPTIONS_KEPT = 40_000  # caption texts the search keeps, and the bytes of their files together
CAPTION_BYTES_KEPT = 32 * 1024 * 1024
CAPTION_SETTLED = 2.0  # seconds: two writes this close can have one change time, so a newer file is read each time
NETWORK_NOTE = "Network folder: add it to use it."
NOT_ADDED = "Add this folder to the list first."
NO_DATASET = "No such dataset."
NOT_HERE = "This dataset's folder is not on this PC."
BAD_NAME = "Not a file name in this dataset."
NO_DRIVE = "Google Drive is set up in the RulZ AI Trainer on your own PC."
DRIVE_FAILED = "That did not work on this PC."
WHAT = {"copy": "A copy", "hf": "A Hugging Face download", "drive": "A save to Google Drive", "delete": "Deleting",
        "check": "A check",
        "look": "A look scan", "bulk": "A bulk caption change", "move": "A move out of the dataset",
        "marks": "Saving the look marks"}
# What may run on one dataset together (section B): an exclusive kind runs alone; two of one kind never run together;
# a copy and a check never run together (the check reads the pictures the copy adds), nor a copy and a save to Google
# Drive (which wants a folder that does not change); a look scan runs beside a copy or a check, never beside a write of
# the look marks (a scan starts its marks afresh).
EXCLUSIVE = frozenset({"delete", "hf", "move", "bulk"})
PAIRS = frozenset({("copy", "check"), ("check", "copy"), ("copy", "drive"), ("drive", "copy"), ("look", "marks"),
                   ("marks", "look")})
SHARED = frozenset({"marks"})  # (two marks writes may overlap: the write guard puts them one after the other)
LINK_OUT = "The caption file is a link out of the dataset: it is not read or written."
MASK_LINK = "The ignored areas of this picture are a link out of the dataset: they are not read or written."
MASK_OLD = "The picture was changed after its areas were painted, so they are not used. Paint them again."
MASK_BAD = "The file with the ignored areas cannot be read, so they are not used. Paint them again."


def clash(kind: str, other: str) -> bool:
    return (kind == other and kind not in SHARED) or kind in EXCLUSIVE or other in EXCLUSIVE or (kind, other) in PAIRS


def busy(what: str) -> ApiError:
    return ApiError(409, "busy", f"{what} is running on this dataset.")


# ---------------------------------------------------------------- ids and paths


def abs_path(path: str, base) -> str:
    """The path as one spelling: absolute (a relative one read from `base`), never resolved through links (so a
    network share is not opened)."""
    p = str(path)
    if not os.path.isabs(p) and base is not None:
        p = os.path.join(str(base), p)
    return os.path.abspath(p)


def path_key(path: str, base) -> str:
    """The one spelling of a folder: absolute, its links resolved when it is a plain drive path (never a network
    path), case-folded where the file system is."""
    p = abs_path(path, base)
    if plain_drive(path, base):
        try:
            p = os.path.realpath(p)
        except (OSError, ValueError):
            pass
    return os.path.normcase(p).rstrip("\\/")


def dataset_id(path: str, base) -> str:
    return hashlib.sha256(path_key(path, base).encode("utf-8", "surrogatepass")).hexdigest()[:16]


def plain_drive(path: str, base) -> bool:
    """False for a path a Windows draft row may not open: anything that is not a plain drive path (a UNC share, a
    device path, \\\\?\\...). Always True off Windows."""
    if not IS_WINDOWS:
        return True
    return bool(DRIVE_RE.match(abs_path(path, base))) and not str(path).startswith(("\\\\", "//"))


def stamp_of(raw: bytes | None) -> str:
    return "none" if raw is None else hashlib.sha256(raw).hexdigest()[:16]


def read_raw(path: Path) -> bytes | None:
    """A caption file's bytes; None when there is none. Any other OSError (locked, no right) goes to the caller, so a
    caption that cannot be read is never taken for a missing one (and overwritten)."""
    try:
        return Path(path).read_bytes()
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return None


def real_root(folder) -> str | None:
    """`folder` as inside() compares against it (links and junctions resolved, case-folded): for a loop over many files
    of one dataset, which asks for it once. None when it cannot be resolved."""
    try:
        return os.path.normcase(os.path.realpath(folder))
    except (OSError, ValueError):
        return None


def inside(path, folder, root: str | None = None) -> bool:
    """True when `path`, its links and junctions resolved, is inside `folder` (resolved the same way). root:
    real_root(folder) when the caller has it already; the path itself is resolved at every call."""
    try:
        real = os.path.normcase(os.path.realpath(path))
        root = os.path.normcase(os.path.realpath(folder)) if root is None else root
    except (OSError, ValueError):
        return False
    return real.startswith(root.rstrip("\\/") + os.sep)


def write_bytes(path: Path, data: bytes) -> None:
    """Write a caption atomically: the bytes go to a temporary file in the same folder (flushed and synced to disk),
    which then replaces the caption in one step; a failed write leaves the old file as it was and no temporary file.
    A caption that is a link (inside the dataset: callers check) has the file it points to replaced, not the link."""
    target = Path(os.path.realpath(path))
    tmp = target.with_name(f".{target.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            shutil.copymode(target, tmp)  # (the old file's permissions kept)
        except OSError:
            pass
        os.replace(tmp, target)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def folder_digest(folder) -> tuple[str, int]:
    """(a digest of every file's relative name, size and change time in nanoseconds, the bytes of all of them): any
    edit, add or remove changes it. .rulz_cache is left out (thumbnails and saved scans come and go); a link or a
    junction counts as one entry and is never followed."""
    h = hashlib.sha256()
    total = 0
    stack = [""]
    root = str(folder)
    rows = []
    while stack:
        rel = stack.pop()
        try:
            with os.scandir(os.path.join(root, rel)) as it:
                entries = list(it)
        except OSError:
            continue
        for en in entries:
            name = f"{rel}/{en.name}" if rel else en.name
            try:
                st = en.stat(follow_symlinks=False)
                link = en.is_symlink() or bool(getattr(en, "is_junction", lambda: False)())
                is_dir = en.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir and not link:
                if en.name.casefold() != CACHE_DIR:
                    stack.append(name)
                continue
            rows.append((name, st.st_size, st.st_mtime_ns))
            total += st.st_size
    for row in sorted(rows):
        h.update(json.dumps(row).encode("utf-8", "surrogatepass"))
    return h.hexdigest()[:32], total


def safe_control_dir(raw) -> tuple[str, str]:
    """(the control folder a draft row names, a note): an absolute path, a drive, anything with ":" or one that
    starts with a separator is ignored with a note, before the classic resolver ever looks at it (a UNC one would
    open a network share)."""
    name = str(raw or "").strip()
    if not name:
        return "", ""
    if os.path.isabs(name) or ":" in name or name.startswith(("/", "\\")) or DRIVE_RE.match(name):
        return "", (f"The control folder '{name}' on this dataset's row is not a folder inside the dataset: it is "
                    "ignored here.")
    return name, ""


def short_alias(parent: Path, part: str) -> bool:
    """Whether `part` can be the 8.3 short name of something else in `parent` (EXCLUD~1 could name excluded_by_look or
    .rulz_cache). A phone's edited copy (20220101_123456~2.jpg) is too long for one, and a name the folder's own listing
    shows is a file's real name: Windows lists the long names only."""
    if not SHORT_RE.search(part) or not SHORT_SHAPE_RE.fullmatch(part):
        return False
    try:
        return part not in os.listdir(parent)
    except OSError:
        return True


def name_parts(folder, name, allow_excluded: bool = False) -> list[str]:
    """The parts of a name check_name() takes, by the name alone: where its file is (a link out) is not looked at."""
    bad = ApiError(400, "name", BAD_NAME)
    if not isinstance(name, str) or not name or len(name) > 1024 or "\\" in name or "\x00" in name:
        raise bad
    if name.startswith("/") or ":" in name:
        raise bad
    parts = name.split("/")
    for part in parts:
        if part in ("", ".", "..") or part.startswith(".") or part.rstrip(" .") != part:
            raise bad
        if part.split(".")[0].rstrip(" ").lower() in DEVICE_NAMES or part.casefold() == CACHE_DIR:
            raise bad
    if parts[0].casefold() == EXCLUDED_DIR and not allow_excluded:
        raise bad
    if any(short_alias(Path(folder, *parts[:i]), part) for i, part in enumerate(parts)):
        raise bad
    return parts


def check_name(folder: str, name, allow_excluded: bool = False) -> Path:
    """A file inside the dataset folder from a name the page sent (section A): relative, "/"-separated, no "..", no
    absolute path or drive, no dot-prefixed part, no Windows device name, not inside .rulz_cache, not in
    excluded_by_look unless allowed, no 8.3 short name of another file; and the resolved file stays inside the folder
    (no link or junction out). 400 `name` otherwise."""
    p = Path(folder, *name_parts(folder, name, allow_excluded))
    if not inside(p, folder):
        raise ApiError(400, "name", BAD_NAME)
    return p


def rel_name(path: Path, folder: str) -> str:
    """The path inside `folder`, with forward slashes; ValueError when it is not below it. A dataset's files are asked
    one by one, for every page of pictures: the folder's own text at the start of a path answers at once (relative_to
    builds every parent of the path to compare them, some thirty times longer)."""
    path = Path(path)
    text, head = str(path), str(folder) + os.sep
    if len(head) > 3 and text.startswith(head):  # (not for "", "/" or a bare "C:")
        return text[len(head):].replace(os.sep, "/")
    return path.relative_to(folder).as_posix()


def utf8_path(path: Path) -> bool:
    """False for a file name that is not UTF-8 (Linux, from an old archive): no URL can name it."""
    try:
        str(path).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


# ---------------------------------------------------------------- locks and "in use"


class Locks:
    """One short write lock per dataset (held for one write or move) and the new UI's long work on each dataset
    ("in use"). Order: the classic big lock (webui._upload_slots_lock, taken by Hooks.datasets.write_guard) -> this
    dict's lock -> a dataset's write lock; never the other way."""

    def __init__(self):
        self._dict = threading.Lock()
        self._write: dict[str, threading.Lock] = {}
        self._using: dict[str, list[str]] = {}

    def write(self, ident: str) -> threading.Lock:
        with self._dict:
            return self._write.setdefault(ident, threading.Lock())

    def using(self, ident: str) -> list[str]:
        with self._dict:
            return list(self._using.get(ident) or [])

    def take(self, ident: str, kind: str, others=(), refuse: set[str] | None = None) -> None:
        """Mark `kind` as running on the dataset, under this dict's lock, so two takes can never both pass. `others`:
        what else runs on it now that is not a mark (the classic copies, its delete, a Hugging Face download), read by
        the caller outside any lock. Refused (409 `busy`) when one of those or of the marks clashes with `kind`
        (clash(); `refuse` given: the same kind, or one of `refuse`)."""
        with self._dict:
            now = list(self._using.get(ident) or []) + list(others)
            bad = [k for k in now if (clash(kind, k) if refuse is None else (k == kind or k in refuse))]
            if bad:
                raise busy(WHAT.get(bad[0], bad[0]))
            self._using.setdefault(ident, []).append(kind)

    def drop(self, ident: str, kind: str) -> None:
        with self._dict:
            held = self._using.get(ident) or []
            if kind in held:
                held.remove(kind)
            if not held:
                self._using.pop(ident, None)

    @contextlib.contextmanager
    def claim(self, ident: str, kind: str, others=(), refuse: set[str] | None = None):
        """take() for the block, drop() after it."""
        self.take(ident, kind, others, refuse)
        try:
            yield
        finally:
            self.drop(ident, kind)


# ---------------------------------------------------------------- the draft's side


def draft_side(ui) -> dict:
    """What the Datasets routes read from the settings draft: its dataset rows (ticked: the run trains on them), the
    Face / Body references and the effective model family. Empty when there is no draft here."""
    out = {"rows": [], "row_index": [], "face_refs": [], "body_refs": [], "family": ""}
    try:
        d = ui.draft()
    except ApiError:
        return out
    form = d.whole_state().get("form") or {}
    kept = [(i, r) for i, r in enumerate(form.get("datasets") or [])
            if isinstance(r, dict) and str(r.get("path") or "").strip()]
    out["rows"] = [r for _, r in kept]
    out["row_index"] = [i for i, _ in kept]  # (each kept row's index in the draft's own datasets list)
    for key in ("face_refs", "body_refs"):
        value = form.get(key)
        items = value.splitlines() if isinstance(value, str) else list(value or [])
        out[key] = [str(x).strip() for x in items if str(x).strip()]
    try:
        with d._request():  # (the family as the form shows it, read under the draft's lock)
            out["family"] = str(d.form.rules.effective_family() or "")
    except Exception:  # noqa: BLE001 - no family known: the .txt captions (the classic default)
        out["family"] = ""
    return out


def untick(ui, keys: set[str], base) -> int | None:
    """Take the dataset rows whose folder is one of `keys` (path_key) out of the draft through its own PATCH (rev + 1,
    as a person's untick), retried when the draft changed meanwhile. The draft's rev afterwards (None: no draft)."""
    try:
        d = ui.draft()
    except ApiError:
        return None
    for _ in range(5):
        ident, rev = d.ident
        if not ident:
            d.whole_state()
            ident, rev = d.ident
        rows = (d.whole_state().get("form") or {}).get("datasets") or []
        keep = [r for r in rows if not (isinstance(r, dict) and path_key(str(r.get("path") or ""), base) in keys)]
        if len(keep) == len(rows):
            return d.ident[1]
        status, out = d.patch({"id": ident, "rev": rev, "set": {"datasets": keep}})
        if status == 200:
            return int(out.get("rev", d.ident[1]))
        if status != 409:
            return d.ident[1]
    return d.ident[1]


def untick_refs(ui, moved: set[str], base) -> int | None:
    """Take the Face / Body reference lines that name one of the `moved` pictures (absolute paths; compared as
    path_key) out of the draft through its own PATCH (rev + 1), retried when the draft changed meanwhile. The draft's
    rev afterwards (None: no draft)."""
    try:
        d = ui.draft()
    except ApiError:
        return None
    gone = {path_key(str(p), base) for p in moved}
    for _ in range(5):
        ident, rev = d.ident
        if not ident:
            d.whole_state()
            ident, rev = d.ident
        form = d.whole_state().get("form") or {}
        changes = {}
        for key in ("face_refs", "body_refs"):
            value = form.get(key)
            lines = value.splitlines() if isinstance(value, str) else [str(x) for x in value or []]
            keep = [ln for ln in lines if not (ln.strip() and path_key(ln.strip(), base) in gone)]
            if len(keep) != len(lines):
                changes[key] = "\n".join(keep) if isinstance(value, str) else keep
        if not changes:
            return d.ident[1]
        status, out = d.patch({"id": ident, "rev": rev, "set": changes})
        if status == 200:
            return int(out.get("rev", d.ident[1]))
        if status != 409:
            return d.ident[1]
    return d.ident[1]


# ---------------------------------------------------------------- the service


class Datasets:
    """The Datasets routes' work over Hooks.datasets (`api`) and the settings draft (`ui`)."""

    def __init__(self, ui, api, jobs):
        self.ui, self.api, self.jobs = ui, api, jobs
        self.locks = Locks()
        self._extras: dict = {}  # (key, control folder) -> (folder stamp, thumbnails, videos, recordings)
        self._extras_lock = threading.Lock()
        # (key, control folder) -> [folder stamp, media lists, edit pairs or None until asked for], newest last
        self._media: OrderedDict = OrderedDict()
        self._media_lock = threading.Lock()
        self._captions: OrderedDict = OrderedDict()  # caption file -> ((change time, size), its text), oldest first
        self._caption_bytes = 0
        self._captions_lock = threading.Lock()
        self._known: tuple | None = None  # (monotonic time, the datasets folder's change time, owned entries)
        self._known_lock = threading.Lock()
        self._masks: dict = {}  # a photo's and its mask's path, size and time -> ignored()'s answer
        self._uploads: dict = {}  # (dataset id, upload id) -> the target was there before the first piece
        self._uploads_lock = threading.Lock()

    @property
    def base(self):
        return self.api.base()

    # ---- what is known
    def invalidate(self) -> None:
        """Forget known()'s owned part (a dataset was added, made, unlisted, deleted or forgotten here)."""
        with self._known_lock:
            self._known = None

    def _root_stamp(self):
        try:
            return os.stat(self.api.root()).st_mtime_ns
        except OSError:
            return None

    def _owned(self) -> list[dict]:
        """The datasets folder's sub-folders, the registry's folders, the zips on Hugging Face and in Google Drive (here
        or not). A folder of this PC with a zip in Google Drive stays a "folder" and has its row as "drive"; "drive" as
        the source is one that is not on this PC."""
        base, api = self.base, self.api
        out: list[dict] = []
        seen: set[str] = set()

        def add(path: str, source: str, **extra) -> None:
            key = path_key(path, base)
            if key in seen:
                return
            seen.add(key)
            out.append(_entry(path, source, True, base, key, **extra))

        hf = {path_key(api.hf_path(s["name"]), base): s for s in api.hf_list(digests=False)}
        drive = {path_key(api.hf_path(s["name"]), base): s for s in self.drive_rows()}
        root = Path(api.root())
        try:
            children = sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
                              key=lambda p: p.name.lower()) if root.is_dir() else []
        except OSError:
            children = []
        for p in children:
            key = path_key(str(p), base)
            if key in hf:
                src = hf[key]
                add(api.hf_path(src["name"]), "hf", hf=src)
            elif key in drive:
                add(_rel(str(p), base), "folder", drive=drive[key])
            else:
                add(_rel(str(p), base), "folder")
        for p in api.registered():
            add(p, "registry")
        for key, src in hf.items():
            add(api.hf_path(src["name"]), "hf", hf=src)
        for src in drive.values():
            add(api.hf_path(src["name"]), "drive", drive=src)
        return out

    def drive_rows(self, digests: bool = False) -> list[dict]:
        """The datasets with a zip in Google Drive (drivezip.list_sources); none for an api without them."""
        fn = getattr(self.api, "drive_list", None)
        return fn(digests=digests) if callable(fn) else []

    def known(self, side: dict | None = None, fresh: bool = False) -> list[dict]:
        """Every dataset today, without counts: the owned ones (kept KNOWN_SECONDS while the datasets folder's change
        time holds; `fresh` reads them again), then the draft's rows that are none of those (draft-only, read on every
        call). A draft-only row that is not a plain drive path (Windows) is never looked at on disk."""
        side = side if side is not None else draft_side(self.ui)
        now, stamp = time.monotonic(), self._root_stamp()
        with self._known_lock:
            held = self._known
        if fresh or held is None or now - held[0] > KNOWN_SECONDS or held[1] != stamp:
            owned = self._owned()
            with self._known_lock:
                self._known = (now, stamp, owned)
        else:
            owned = held[2]
        out = [dict(e) for e in owned]
        seen = {e["key"] for e in out}
        for r in side["rows"]:
            path = str(r["path"]).strip()
            key = path_key(path, self.base)
            if key not in seen:
                seen.add(key)
                out.append(_entry(path, "draft", False, self.base, key))
        return out

    def resolve(self, ident: str, owned: bool = True, here: bool = True, side: dict | None = None,
                fresh: bool = False) -> dict:
        """The dataset an id names today (section A): 404 `dataset` when no known dataset has it; 409 `not_added` for a
        draft-only row when `owned`; 404 `missing` when `here` and its folder is not on this PC. A miss in the kept
        list is looked up again fresh (a dataset made a moment ago on the classic tab)."""
        if not isinstance(ident, str) or not ID_RE.match(ident):
            raise ApiError(404, "dataset", NO_DATASET)
        side = side if side is not None else draft_side(self.ui)
        for again in ((True,) if fresh else (False, True)):
            for e in self.known(side, fresh=again):
                if e["id"] == ident:
                    if owned and not e["owned"]:
                        raise ApiError(409, "not_added", NOT_ADDED)
                    if here and not Path(e["abs"]).is_dir():
                        raise ApiError(404, "missing", NOT_HERE)
                    return e
        raise ApiError(404, "dataset", NO_DATASET)

    def control(self, entry: dict, side: dict) -> tuple[str, str]:
        """(the control folder the draft's row for this dataset names, a note when it was ignored): safe_control_dir."""
        for r in side["rows"]:
            if path_key(str(r["path"]), self.base) == entry["key"]:
                return safe_control_dir(r.get("control_dir"))
        return "", ""

    def control_dir(self, entry: dict, side: dict) -> str:
        return self.control(entry, side)[0]

    def classic_use(self, entry: dict) -> list[str]:
        """What the classic side runs on the dataset now: a copy into it, its delete, a Hugging Face download of it.
        Takes the classic big lock briefly: never call it under write_guard or this service's dict lock."""
        api, kinds = self.api, []
        if entry["owned"]:
            try:
                if api.copying(entry["abs"]):
                    kinds.append("copy")
                if api.deleting(entry["abs"]):
                    kinds.append("delete")
            except Exception:  # noqa: BLE001
                pass
            name = Path(entry["abs"]).name.casefold()
            if entry["source"] == "hf" and name in api.hf_fetching():
                kinds.append("hf")
        return kinds

    def in_use(self, entry: dict, mine: str | None = None) -> list[str]:
        """What runs on the dataset now (kinds of WHAT): the new UI's marks (one `mine` left out: the caller's own),
        its jobs and the classic side (classic_use). Never call it under write_guard."""
        marks = self.locks.using(entry["id"])
        if mine is not None and mine in marks:
            marks.remove(mine)
        kinds = marks + [j["kind"] for j in self.jobs.running(entry["id"])] + self.classic_use(entry)
        return list(dict.fromkeys(kinds))

    def recheck(self, entry: dict, kind: str) -> None:
        """Under the caller's own `kind` mark: refused (409 `busy`) when anything else that clashes runs."""
        for k in self.in_use(entry, mine=kind):
            if clash(kind, k):
                raise busy(WHAT.get(k, k))

    def drain(self, entry: dict) -> None:
        """Wait for a write into the dataset that started before the caller's mark (the write guard taken once and let
        go); every later write sees the mark under the guard and is refused."""
        try:
            with self.api.write_guard(entry["abs"], inside=self.locks.write(entry["id"])):
                pass
        except self.api.slot_gone:
            raise busy(WHAT["delete"]) from None

    def start_job(self, entry: dict, kind: str, work, text: str = "", before=None, about: dict | None = None) -> dict:
        """Start `work` as a job of `kind` on the dataset: its mark is taken first (atomic against every other mark and
        job of this service), the classic side is checked after it, `before()` runs (a GPU claim), then the job
        starts; the mark is let go when the work ends, before the job's state leaves "running"."""
        from .dsjobs import Busy

        self.locks.take(entry["id"], kind)
        try:
            for k in self.classic_use(entry):
                if clash(kind, k):
                    raise busy(WHAT.get(k, k))
            if before is not None:
                before()

            def run(ctx):
                try:
                    return work(ctx)
                finally:
                    self.locks.drop(entry["id"], kind)

            try:
                return self.jobs.start(entry["id"], kind, run, text=text, about=about)
            except Busy:
                raise busy(WHAT.get(kind, kind)) from None
        except BaseException:
            self.locks.drop(entry["id"], kind)
            raise

    # ---- the list
    def _extras_of(self, entry: dict, cdir: str) -> tuple[list[str], int, int]:
        """(up to 4 picture names spread over the dataset, video clips, sound recordings), kept while the folder's
        stamp holds."""
        api = self.api
        stamp = api.folder_stamp(entry["abs"])
        slot = (entry["key"], cdir)
        with self._extras_lock:
            held = self._extras.get(slot)
        if stamp is not None and held is not None and held[0] == stamp:
            return held[1], held[2], held[3]
        imgs, vids, *sounds = api.media(entry["abs"], cdir)  # (a media hook may give just the pictures and the clips)
        shown = [p for p in imgs if utf8_path(p)]
        pick = shown[::max(1, len(shown) // THUMBS)][:THUMBS]
        thumbs = [rel_name(p, entry["abs"]) for p in pick]
        videos, recordings = len(vids), len(sounds[0]) if sounds else 0
        if stamp is not None:
            with self._extras_lock:
                self._extras[slot] = (stamp, thumbs, videos, recordings)
        return thumbs, videos, recordings

    def _media_of(self, entry: dict, cdir: str) -> tuple:
        """api.media(folder, cdir) (the pictures, the clips, the recordings, the pictures of a type that is not read),
        the last MEDIA_KEPT datasets' kept while the folder's stamp holds (api.folder_stamp: the name, size and change
        time of every file under it, so a file added, removed or renamed in any subfolder gives another one). Taken
        before the walk, so a change during it is seen next time. The lists are copied out, never shared."""
        folder = entry["abs"]
        stamper = getattr(self.api, "folder_stamp", None)
        stamp = stamper(folder) if stamper is not None else None
        slot = (entry["key"], cdir)
        if stamp is not None:
            with self._media_lock:
                held = self._media.get(slot)
                if held is not None and held[0] == stamp:
                    self._media.move_to_end(slot)
                    return tuple(list(part) for part in held[1])
        found = tuple(self.api.media(folder, cdir))
        with self._media_lock:
            if stamp is None:  # (part of the folder cannot be read: _pairs_of must not take an earlier look's pairs)
                self._media.pop(slot, None)
                return found
            self._media[slot] = [stamp, tuple(list(part) for part in found), None]
            self._media.move_to_end(slot)
            while len(self._media) > MEDIA_KEPT:
                self._media.popitem(last=False)
        return found

    def _pairs_of(self, entry: dict, cdir: str, imgs: list) -> dict | None:
        """api.edit_pairs of the folder with `imgs`, _media_of's pictures of just now: kept beside those lists for as
        long as they are, since the control folder lies inside the dataset (webui.resolve_control_dir), so the
        folder's stamp covers it. The answer is a copy, never shared."""
        with self._media_lock:
            held = self._media.get((entry["key"], cdir))
            if held is not None and held[1][0] != imgs:  # (changed since, or not kept: worked out for this request)
                held = None
            pairs = None if held is None else held[2]
        if pairs is None:
            pairs = self.api.edit_pairs(entry["abs"], cdir, imgs)
            if held is not None:
                held[2] = pairs
        return pairs and {k: list(v) if isinstance(v, list) else v for k, v in pairs.items()}

    def listing(self) -> list[dict]:
        side = draft_side(self.ui)
        base, api = self.base, self.api
        entries = self.known(side)
        row_keys = [path_key(str(r["path"]), base) for r in side["rows"]]
        ticked = set(row_keys)
        safe = [e for e in entries if e["owned"] or plain_drive(e["raw"], base)]
        cdirs: dict[str, str] = {}  # the row's path as written -> its control folder (the classic list keys it so)
        by_key: dict[str, str] = {}  # path_key -> its control folder (this list's own look-up)
        for r in side["rows"]:
            cdir = safe_control_dir(r.get("control_dir"))[0]
            if cdir and plain_drive(str(r["path"]), base):
                cdirs[str(r["path"])] = cdir
                by_key[path_key(str(r["path"]), base)] = cdir
        extra = [e["raw"] for e in safe if not e["owned"]]
        rows = {path_key(r["path"], base): r for r in api.listing(extra, cdirs)}
        drives = {s["name"]: s for s in self.drive_rows(digests=True)} if any(e.get("drive") for e in entries) else {}
        out = []
        for e in entries:
            network = not plain_drive(e["raw"], base)
            row = rows.get(e["key"]) if (e["owned"] or not network) else None
            exists = (e["owned"] or not network) and Path(e["abs"]).is_dir()
            cdir = by_key.get(e["key"], "")
            thumbs, videos, recordings = ([], None, None)
            if e["owned"] and exists:
                try:
                    thumbs, videos, recordings = self._extras_of(e, cdir)
                except OSError:
                    thumbs, videos, recordings = [], None, None
            src = e.get("hf")
            item = {"id": e["id"], "name": Path(e["abs"]).name or e["path"], "path": e["path"],
                    "source": e["source"], "owned": e["owned"],
                    "deletable": bool(e["owned"] and e["source"] == "folder" and exists and api.can_delete(e["raw"])),
                    "network": network, "exists": bool(exists),
                    "images": row.get("images") if row else None, "captions": row.get("captioned") if row else None,
                    "videos": videos, "recordings": recordings, "thumbs": thumbs, "training": e["key"] in ticked,
                    "draft_rows": [i for i, k in zip(side.get("row_index") or range(len(row_keys)), row_keys)
                                   if k == e["key"]],
                    "check": row.get("check") if row else None,
                    "hf": {"name": src["name"], "has_password": bool(src.get("has_password")),
                           "downloaded": bool(exists), "link": str(src.get("link") or ""),
                           "save_cache": bool(src.get("save_cache")), "cache": hf_cache_view(src.get("cache"))}
                    if src else None,
                    "in_use": None, "note": NETWORK_NOTE if (network and not e["owned"]) else ""}
            zipped = e.get("drive")
            item.update(self._drive_item(e, drives.get(zipped["name"], zipped) if zipped else None, bool(exists)))
            using = self.in_use(e)
            item["in_use"] = WHAT.get(using[0], using[0]) if using else None
            out.append(item)
        return out

    def _in_root(self, e: dict) -> bool:
        """A folder directly in the datasets folder: the only ones that can have a zip in Google Drive."""
        return e["source"] == "folder" and path_key(str(Path(e["abs"]).parent), self.base) == \
            path_key(str(self.api.root()), self.base)

    def _drive_item(self, e: dict, src: dict | None, exists: bool) -> dict:
        """What the list says of a dataset and Google Drive: {"drive": its zip or null, "drive_save": what saving would
        be: "save" (there is no zip yet), "again" (the folder changed since), "same" (nothing changed; another password,
        perhaps), null (not offered)}."""
        save = "save" if exists and self._in_root(e) else None
        if src is None:
            return {"drive": None, "drive_save": save}
        note = ""
        if save:
            save = "again" if src["changed_here"] else "same"
            if not (e["drive"]["here"] or src["here"]):
                save, note = None, "The zip in Google Drive was not made from this folder."
        cache = src.get("cache")
        return {"drive_save": save, "drive": {
            "name": src["name"], "uid": src["uid"], "size": int(src["size"]), "encrypted": src["encrypted"],
            "has_password": src["has_password"], "missing_password": src["missing_password"], "packed": src["packed"],
            "changed_here": bool(src["changed_here"]), "save_cache": bool(src["save_cache"]),
            "cache": {"size": cache["size"], "saved": cache["saved"]} if cache else None, "note": note}}

    # ---- pictures and captions
    def caption_of(self, img: Path, json_wins: bool, folder: str, root: str | None = None) -> dict:
        """The picture's caption for the page; a caption that is a link out of the dataset, or cannot be read, is
        that picture's "error" (its text is not read). root: real_root(folder), for a caller that asks for many."""
        cap, is_json = self.api.caption_target(img, json_wins)
        try:
            file = rel_name(cap, folder)
        except ValueError:
            file = Path(cap).name
        out = {"file": file, "kind": "json" if is_json else "txt", "text": "", "stamp": "none"}
        if not inside(cap, folder, root):
            out["error"] = LINK_OUT
            return out
        try:
            raw = read_raw(cap)
        except OSError as err:
            out["error"] = f"The caption file could not be read: {err.strerror or type(err).__name__}."
            return out
        out.update(text=caption_text.decode_caption(raw) if raw is not None else "", stamp=stamp_of(raw))
        return out

    def searched_text(self, img: Path, json_wins: bool, folder: str, root: str | None, dirs: dict) -> str | None:
        """caption_of's text for a filter over the whole dataset, None where caption_of has an "error". It is asked for
        at every key press, so a file is opened only when its change time or size is not the kept one's. dirs: a dict
        for one pass: whether a folder lies inside the dataset (looked up once; a plain file in it does too)."""
        file = str(self.api.caption_target(img, json_wins)[0])
        parent = os.path.dirname(file)
        if parent not in dirs:
            dirs[parent] = inside(os.path.join(parent, "x"), folder, root)
        at = None
        if dirs[parent]:
            try:
                st = os.lstat(file)
                if stat.S_ISREG(st.st_mode):  # (a link may lead anywhere: caption_of looks where)
                    at = (st.st_mtime_ns, st.st_size)
            except FileNotFoundError:
                return ""
            except OSError:
                pass
        with self._captions_lock:
            kept = self._captions.get(file)
            if kept is not None:
                if kept[0] == at:
                    return kept[1]
                self._drop_caption(file)
        cap = self.caption_of(img, json_wins, folder, root)
        if cap.get("error"):
            return None
        if at is not None and at[1] <= CAPTION_BYTES_KEPT and time.time() - at[0] / 1e9 > CAPTION_SETTLED:
            with self._captions_lock:
                self._drop_caption(file)  # (another request may have kept it meanwhile)
                self._captions[file] = (at, cap["text"])
                self._caption_bytes += at[1]
                while len(self._captions) > CAPTIONS_KEPT or self._caption_bytes > CAPTION_BYTES_KEPT:
                    self._drop_caption(next(iter(self._captions)))
        return cap["text"]

    def _drop_caption(self, file: str) -> None:
        kept = self._captions.pop(file, None)
        if kept is not None:
            self._caption_bytes -= kept[0][1]

    def json_wins(self, side: dict) -> bool:
        return side["family"] in self.api.json_archs

    def aside_file(self, e: dict, name) -> Path:
        """A set aside picture from its name inside excluded_by_look (the same checks as any name; the resolved file
        stays inside the dataset)."""
        # (the name on its own: no "..", drive or dot part)
        name_parts(Path(e["abs"], EXCLUDED_DIR), name, allow_excluded=True)
        p = check_name(e["abs"], f"{EXCLUDED_DIR}/{name}", allow_excluded=True)
        if p.suffix.lower() not in self.api.image_exts:
            raise ApiError(404, "name", "No such picture in this dataset.")
        return p

    def set_aside(self, e: dict) -> list[tuple[str, Path]]:
        """(name inside excluded_by_look, file) of every set aside picture (none when that folder is a link out)."""
        from rulztrainer.lookfilter import excluded_images

        aside = Path(e["abs"]) / EXCLUDED_DIR
        if aside.is_symlink() or getattr(aside, "is_junction", lambda: False)():
            return []
        out = []
        for p in excluded_images(e["abs"]):
            name = p.relative_to(aside).as_posix()
            try:
                if self.aside_file(e, name).is_file():
                    out.append((name, p))
            except ApiError:
                pass
        return out

    def pictures(self, ident: str, offset: int, limit: int, q: str = "", show: str = "all") -> dict:
        """One page of the pictures. q: a text the caption holds (any case). show: "all", "no_caption", "flagged" (by
        the saved Check) or "moved" (the set aside pictures, named inside excluded_by_look). The filters cover the whole
        dataset, before the page is cut: `matching` counts what passes them, `total` every picture of the dataset."""
        side = draft_side(self.ui)
        e = self.resolve(ident, side=side)
        api, folder = self.api, e["abs"]
        cdir, note = self.control(e, side)
        if offset == 0:
            try:
                api.clean_parts(folder)  # (an upload left unfinished more than 6 h ago, as the classic tab opens it)
            except OSError:
                pass
        imgs, vids, *others = self._media_of(e, cdir)  # (one walk for the pictures, the clips and the rest)
        sounds, unread = (*others, [], [])[:2]
        wins = self.json_wins(side)
        root = real_root(folder)
        from .dsscan import Scans, look_map

        flags = Scans(self).flags(e, cdir)
        moved = show == "moved"
        plain = show == "all" and not q  # (nothing to look for: only the page's own pictures are named)
        shown = imgs[offset:offset + limit] if plain else imgs
        found = self.set_aside(e) if moved else [(rel_name(p, folder), p) for p in shown]
        if show == "flagged":
            found = [(n, p) for n, p in found if n in flags]
        if q or show == "no_caption":
            want, kept, dirs = q.casefold(), [], {}
            for n, p in found:
                text = self.searched_text(p, wins, folder, root, dirs)
                if want and want not in (text or "").casefold():
                    continue
                if show == "no_caption" and (text is None or text.strip()):
                    continue
                kept.append((n, p))
            found = kept
        page, matching = (found, len(imgs)) if plain else (found[offset:offset + limit], len(found))
        refs = {k: {path_key(p, self.base) for p in side[k]} for k in ("face_refs", "body_refs")}
        looks = {} if moved else look_map(folder, [n for n, _ in page])
        pics = []
        for name, img in page:
            try:
                size = img.stat().st_size
            except OSError:
                size = None
            key = path_key(str(img), self.base)
            pics.append({"name": name, "bytes": size,
                         "caption": self.caption_of(img, wins, folder, root),
                         "refs": {"face": key in refs["face_refs"], "body": key in refs["body_refs"]},
                         "look": looks.get(name), "flags": [] if moved else flags.get(name, []),
                         **self.ignored(folder, img),
                         **({"moved": True} if moved else {})})
        pairs = self._pairs_of(e, cdir, imgs)
        out = {"total": len(imgs), "matching": matching, "offset": offset, "pictures": pics,
               "pairs": {k: pairs[k] for k in ("control_dir", "missing", "duplicates")} if pairs else None,
               "videos": len(vids), "recordings": len(sounds), "json_captions": wins, "family": side["family"]}
        if note:
            out["control_note"] = note
        # a folder named `control` that is not the control folder set on the row (none, or another folder): its
        # pictures would train as ordinary ones (webui.unset_control_hint)
        hint = getattr(api, "unset_control_hint", None)
        text = hint(folder, cdir) if callable(hint) else ""
        if text:
            out["control_hint"] = text
        left = left_out_note([*unread, *imgs]) if unread else ""  # (.heic, .tif ...: nothing else on the page shows them)
        if left:
            out["left_out"] = left
        return out

    def picture(self, ident: str, name, fresh: bool = False, allow_excluded: bool = False) -> tuple[dict, Path]:
        """A picture of the dataset. allow_excluded (viewing only, never a write): `name` is a set aside picture's,
        inside excluded_by_look."""
        e = self.resolve(ident, fresh=fresh)
        p = self.aside_file(e, name) if allow_excluded else check_name(e["abs"], name)
        if p.suffix.lower() not in self.api.image_exts or not p.is_file():
            raise ApiError(404, "name", "No such picture in this dataset.")
        return e, p

    def thumb(self, ident: str, name, allow_excluded: bool = False) -> Path:
        e, p = self.picture(ident, name, allow_excluded=allow_excluded)
        return Path(self.api.thumb(p, e["abs"]))

    @contextlib.contextmanager
    def writing(self, e: dict):
        """One short write into the dataset: refused while it is being deleted or a Hugging Face download swaps its
        folder (409 `busy`), looked at before the guard and again under it (a delete or a download that took its mark
        meanwhile); the classic big lock, then this dataset's write lock, held for the block."""
        using = self.in_use(e)
        for kind in ("delete", "hf"):
            if kind in using:
                raise busy(WHAT[kind])
        try:
            with self.api.write_guard(e["abs"], inside=self.locks.write(e["id"])):
                marks = self.locks.using(e["id"])  # (this dict's lock under the big one: the documented order)
                for kind in ("delete", "hf"):
                    if kind in marks:
                        raise busy(WHAT[kind])
                if not Path(e["abs"]).is_dir():
                    raise ApiError(404, "missing", NOT_HERE)
                if Path(e["abs"]).name.casefold() in self.api.hf_fetching() and e["source"] == "hf":
                    raise busy(WHAT["hf"])
                yield
        except self.api.slot_gone:
            raise busy(WHAT["delete"]) from None

    def save_caption(self, ident: str, name, body) -> dict:
        if not isinstance(body, dict) or set(body) - {"text", "stamp", "file", "force"}:
            raise ApiError(400, "bad_request", 'The body is {"text", "stamp", "file", "force"?}.')
        text, stamp, file, force = body.get("text"), body.get("stamp"), body.get("file"), body.get("force", False)
        if not isinstance(text, str) or not isinstance(stamp, str) or not isinstance(file, str) \
                or not isinstance(force, bool):
            raise ApiError(400, "bad_request", "text, stamp and file are texts; force is true or false.")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise ApiError(400, "bad_request", "text is not valid text.") from None
        side = draft_side(self.ui)
        e, img = self.picture(ident, name, fresh=True)
        with self.writing(e):
            cap, is_json = self.api.caption_target(img, self.json_wins(side))
            if not inside(cap, e["abs"]):
                raise ApiError(400, "name", LINK_OUT)
            if rel_name(cap, e["abs"]) != file:
                raise ApiError(409, "target", "The caption file for this picture changed. Reload the dataset.")
            try:
                raw = read_raw(cap)
            except OSError as err:
                raise ApiError(409, "unreadable", f"{cap.name} cannot be read now ({err.strerror or err}): it was "
                                                  "not saved.") from None
            if stamp_of(raw) != stamp and not force:
                theirs = caption_text.decode_caption(raw) if raw is not None else ""
                return {"_status": 409, "error": "changed", "message": "The caption changed on disk since this page "
                        "read it.", "theirs": theirs, "stamp": stamp_of(raw)}
            try:
                status, warn = self.api.write_caption(cap, is_json, text, writer=write_bytes)
                after = read_raw(cap)
            except OSError as err:
                raise ApiError(500, "write", f"Could not save {cap.name}: {err.strerror or err}") from None
            out = {"stamp": stamp_of(after)}
            if warn:
                out["warning"] = status
            return out

    # ---- ignored areas (ignoremask.py): the parts of a photo painted over, which add nothing to the training loss
    def ignored(self, folder: str, img: Path) -> dict:
        """A picture's card: {"ignored": the share of it (0..1) that is painted over, null for none}, and with a mask
        that a run would not use "ignored_problem", why."""
        path = ignoremask.mask_path(folder, rel_name(img, folder))
        try:
            m = path.stat()
        except (OSError, ValueError):
            return {"ignored": None}
        try:
            p = img.stat()
            key = (str(path), m.st_size, m.st_mtime_ns, p.st_size, p.st_mtime_ns)
        except OSError:
            return {"ignored": None}
        got = self._masks.get(key)
        if got is None:
            try:
                mask = ignoremask.load(Path(folder), img)
                got = {"ignored": round(mask.ignored, 4) if mask is not None else None}
            except ignoremask.Outdated:
                got = {"ignored": None, "ignored_problem": MASK_OLD}
            except Exception:  # noqa: BLE001 - a broken mask or photo: the card still shows
                got = {"ignored": None, "ignored_problem": MASK_BAD}
            if len(self._masks) > 4096:
                self._masks.clear()
            self._masks[key] = got
        return dict(got)

    @staticmethod
    def _photo_tag(img: Path) -> str:
        """Which version of a photo is there now, for the mask editor: another photo of the same pixel size saved over it
        while the editor is open must not get the areas painted on the first."""
        st = img.stat()
        return f"{st.st_size}-{st.st_mtime_ns}"

    def _mask_of(self, ident: str, name) -> tuple[dict, Path, Path, tuple[int, int, int], str]:
        """(the dataset, the picture, its mask file, the picture's facts, its tag) for the mask routes."""
        e, img = self.picture(ident, name, fresh=True)
        path = ignoremask.mask_path(e["abs"], rel_name(img, e["abs"]))
        if not inside(path, e["abs"]):
            raise ApiError(400, "name", MASK_LINK)
        try:
            tag = self._photo_tag(img)  # (first: a photo replaced in between has a tag of before, which no save takes)
            facts = ignoremask.picture_facts(img)
        except Exception:  # noqa: BLE001 - Pillow cannot open it
            raise ApiError(409, "unreadable", f"{img.name} cannot be read as a picture.") from None
        return e, img, path, facts, tag

    @staticmethod
    def _mask_raw(path: Path) -> bytes | None:
        try:
            return ignoremask.read_bytes(path)
        except OSError as err:
            raise ApiError(409, "unreadable", f"The ignored areas cannot be read now ({err.strerror or err}).") from None

    def mask(self, ident: str, name) -> dict:
        """What the editor opens with: the picture's upright size, the mask as a PNG in base64 (null for none, and for
        one that cannot be used any more: then `problem` says why), and the stamp and the photo's tag to save with."""
        _, _, path, facts, tag = self._mask_of(ident, name)
        raw = self._mask_raw(path)
        out = {"width": facts[1], "height": facts[2], "photo": tag, "stamp": stamp_of(raw), "png": None,
               "ignored": None}
        if raw is None:
            return out
        try:
            _, share = ignoremask.decode(raw, facts)
        except ignoremask.Outdated:
            out["problem"] = MASK_OLD
        except ignoremask.MaskError:
            out["problem"] = MASK_BAD
        else:
            out.update(png=base64.b64encode(raw).decode("ascii"), ignored=round(share, 4) or None)
        return out

    def save_mask(self, ident: str, name, stamp, photo, data: bytes | None) -> dict:
        """Save a picture's ignored areas from the PNG the editor drew (black: ignored), or with None take them away.
        `stamp`: the one the editor read; another one on disk is 409 `changed`. `photo`: the tag read with it; another
        photo there now is 409 `picture`. A mask with nothing painted is no file."""
        if not isinstance(stamp, str) or not stamp or not isinstance(photo, str) or not photo:
            raise ApiError(400, "bad_request", "stamp and photo are the ones read with the ignored areas.")
        e, img, path, facts, tag = self._mask_of(ident, name)
        moved_on = ApiError(409, "picture", "The picture changed since its ignored areas were opened: open it again.")
        if tag != photo:
            raise moved_on
        raw = None
        if data is not None:  # (unpacked before the locks: a large photo's mask takes a moment)
            try:
                im = ignoremask.check_png(data, facts[1:])
                raw = ignoremask.encode(im, facts) if ignoremask.ignored_share(im) > 0 else None
            except ignoremask.MaskError as err:
                raise ApiError(400, "mask", str(err)) from None
        with self.writing(e):
            try:
                same = img.is_file() and self._photo_tag(img) == photo and ignoremask.picture_facts(img) == facts
            except Exception:  # noqa: BLE001 - it is being replaced
                same = False
            if not same:
                raise moved_on
            now = self._mask_raw(path)
            if stamp_of(now) != stamp:
                return {"_status": 409, "error": "changed", "message": "The ignored areas of this picture were changed "
                        "somewhere else since this page read them.", "stamp": stamp_of(now)}
            try:
                if raw is None:
                    path.unlink(missing_ok=True)
                    ignoremask.drop_empty(Path(e["abs"]), path)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_bytes(path, raw)
            except OSError as err:
                raise ApiError(500, "write", f"Could not save the ignored areas: {err.strerror or err}") from None
            return {"stamp": stamp_of(raw), **self.ignored(e["abs"], img)}

    # ---- bulk caption change
    @staticmethod
    def bulk_params(body) -> dict:
        keys = {"find", "replace", "match_case", "whole_word", "trigger", "where", "apply", "token"}
        if not isinstance(body, dict) or set(body) - keys:
            raise ApiError(400, "bad_request", "The body takes: " + ", ".join(sorted(keys)) + ".")
        p = {"find": body.get("find", ""), "replace": body.get("replace", ""),
             "match_case": body.get("match_case", False), "whole_word": body.get("whole_word", False),
             "trigger": body.get("trigger", ""), "where": body.get("where", "start")}
        if not all(isinstance(p[k], str) for k in ("find", "replace", "trigger", "where")) \
                or not all(isinstance(p[k], bool) for k in ("match_case", "whole_word")):
            raise ApiError(400, "bad_request", "find, replace, trigger and where are texts; match_case and whole_word "
                                               "are true or false.")
        if p["where"] not in ("start", "end"):
            raise ApiError(400, "bad_request", 'where is "start" or "end".')
        p["trigger"] = p["trigger"].strip()
        if not p["find"] and not p["trigger"]:
            raise ApiError(400, "empty", "Give a text to find or a trigger word to add.")
        if "\n" in p["trigger"] or "\r" in p["trigger"]:
            raise ApiError(400, "bad_request", "The trigger word is one line.")
        return p

    @staticmethod
    def changed_text(text: str, p: dict) -> str:
        out = text
        if p["find"]:
            pattern = re.escape(p["find"])
            if p["whole_word"]:
                pattern = rf"(?<!\w){pattern}(?!\w)"
            out = re.sub(pattern, lambda _m: p["replace"], out, flags=0 if p["match_case"] else re.IGNORECASE)
        trig = p["trigger"]
        if trig and not re.search(rf"(?<!\w){re.escape(trig)}(?!\w)", out, flags=re.IGNORECASE):
            body = out.strip()
            out = trig if not body else (f"{trig}, {out.lstrip()}" if p["where"] == "start"
                                         else f"{out.rstrip()}, {trig}")
        return out

    def _bulk_plan(self, e: dict, side: dict, p: dict) -> dict:
        """Every .txt caption the change would alter, as the bytes it would write: each caption keeps its own form
        (its mark, its codec, its line endings). A caption that is a link out of the dataset, cannot be read, does not
        read back to the same bytes or cannot hold the new text in its codec is left alone and counted (unreadable)."""
        api, folder = self.api, e["abs"]
        cdir = self.control_dir(e, side)
        wins = self.json_wins(side)
        changes, json_skipped, no_caption, unreadable = [], 0, 0, 0
        seen: set[str] = set()  # (a.png and a.jpg read one a.txt: one change)
        root = real_root(folder)
        for img in api.images(folder, cdir):
            cap, is_json = api.caption_target(img, wins)
            if is_json:
                json_skipped += 1
                continue
            if not inside(cap, folder, root):
                unreadable += 1
                continue
            try:
                raw = read_raw(cap)
            except OSError:
                unreadable += 1
                continue
            if raw is None:
                no_caption += 1
                continue
            if os.path.normcase(cap) in seen:  # (Windows: a.png and A.jpg share one caption as well)
                continue
            seen.add(os.path.normcase(cap))
            try:
                name_parts(folder, rel_name(cap, folder))
            except ApiError:  # (the undo takes no such name: a change to it could not be taken back)
                unreadable += 1
                continue
            before = caption_text.decode_caption(raw)
            if caption_text.encode_like(before, raw) != raw:
                unreadable += 1
                continue
            after = self.changed_text(before, p)
            if after == before:
                continue
            new = caption_text.encode_like(after, raw)
            if new is None:
                unreadable += 1
                continue
            changes.append({"name": rel_name(img, folder), "file": rel_name(cap, folder), "path": cap,
                            "before": before, "after": after, "stamp": stamp_of(raw), "raw": raw, "new": new})
        token = hashlib.sha256(json.dumps([p, [(c["file"], c["stamp"]) for c in changes]], sort_keys=True)
                               .encode("utf-8", "surrogatepass")).hexdigest()[:32]
        plan = {"count": len(changes), "changes": [{k: c[k] for k in ("name", "before", "after")}
                                                    for c in changes[:PREVIEW_ROWS]],
                "json_skipped": json_skipped, "no_caption": no_caption, "unreadable": unreadable, "token": token,
                "_all": changes}
        trig = p["trigger"]
        for r in side["rows"]:
            if trig and path_key(str(r["path"]), self.base) == e["key"] \
                    and str(r.get("trigger") or "").strip().casefold() == trig.casefold():
                plan["note"] = f"This dataset already adds '{trig}' at training time."
        return plan

    def bulk(self, ident: str, body) -> dict:
        p = self.bulk_params(body)
        apply, token = body.get("apply", False), body.get("token")
        if not isinstance(apply, bool) or (apply and not isinstance(token, str)):
            raise ApiError(400, "bad_request", "apply is true or false; apply needs the preview's token.")
        side = draft_side(self.ui)
        e = self.resolve(ident, side=side, fresh=True)
        if not apply:
            plan = self._bulk_plan(e, side, p)
            plan.pop("_all")
            return plan
        # The bulk mark is taken first and everything else is checked under it; the undo copy (every caption's
        # bytes before, and the stamp each will have after) is on disk before the first caption is written; the
        # write guard is taken for one caption at a time, so uploads and the list are not held up, and a classic
        # delete that starts meanwhile stops the pass (409 busy).
        with self.locks.claim(e["id"], "bulk"):
            self.recheck(e, "bulk")
            plan = self._bulk_plan(e, side, p)
            if plan["token"] != token:
                raise ApiError(409, "changed", "The captions changed since the preview: preview again.")
            todo = [{"name": c["file"], "before_b64": base64.b64encode(c["raw"]).decode("ascii"),
                     "after_stamp": stamp_of(c["new"])} for c in plan["_all"]]
            with self.writing(e):
                try:
                    self._save_undo(e["abs"], {"state": "pending", "files": todo})
                except OSError as err:
                    raise ApiError(500, "undo", f"The undo copy could not be saved ({err.strerror or err}): no "
                                                "caption was changed.") from None
            written: list[dict] = []
            changed: list[str] = []
            failed: list[str] = []
            root = real_root(e["abs"])
            try:
                for c, snap in zip(plan["_all"], todo):
                    with self.writing(e):
                        try:
                            now = read_raw(c["path"]) if inside(c["path"], e["abs"], root) else b"\0link"
                        except OSError:
                            now = b"\0unreadable"
                        if stamp_of(now) != c["stamp"]:  # (another program wrote it just now)
                            changed.append(c["file"])
                            continue
                        try:
                            write_bytes(c["path"], c["new"])
                        except OSError:  # (atomic: the caption is as it was)
                            failed.append(c["file"])
                            continue
                        written.append(snap)
            finally:
                try:
                    with self.writing(e):
                        if written:
                            self._save_undo(e["abs"], {"state": "done", "files": written})
                        else:
                            self._undo_path(e["abs"]).unlink(missing_ok=True)
                except (OSError, ApiError):
                    pass  # (the pending copy stays: undo restores what it lists that still has its after stamp)
        out = {"count": len(written), "undo": {"available": bool(written), "count": len(written)}}
        if changed:
            out["skipped"] = changed
        if failed:
            out["failed"] = failed
        return out

    @staticmethod
    def _undo_path(folder: str) -> Path:
        return Path(folder) / CACHE_DIR / UNDO_FILE

    def _save_undo(self, folder: str, data) -> None:
        """Write the undo copy atomically. Never makes the dataset folder (a deleted one stays deleted): only its
        .rulz_cache, and OSError when that cannot be made or written."""
        if isinstance(data, list):
            data = {"files": data}
        path = self._undo_path(folder)
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps({"time": time.time(), **data}, indent=1), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def _read_undo(self, folder: str) -> dict | None:
        try:
            data = json.loads(self._undo_path(folder).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("files"), list):
            return None
        return data

    def undo_state(self, ident: str) -> dict:
        e = self.resolve(ident)
        data = self._read_undo(e["abs"])
        if data is None:
            return {"available": False, "count": 0, "time": None}
        return {"available": True, "count": len(data["files"]), "time": data.get("time")}

    def undo(self, ident: str) -> dict:
        e = self.resolve(ident, fresh=True)
        restored, skipped, failed, left = 0, [], [], []
        with self.locks.claim(e["id"], "bulk"):  # (the guard per file, as bulk)
            self.recheck(e, "bulk")
            data = self._read_undo(e["abs"])
            if data is None:
                raise ApiError(409, "no_undo", "There is no bulk caption change to undo.")
            for f in data["files"]:
                name = f.get("name") if isinstance(f, dict) else None
                try:
                    cap = check_name(e["abs"], name)
                except ApiError:
                    skipped.append(str(name))
                    continue
                before = None
                if isinstance(f.get("before_b64"), str):
                    try:
                        before = base64.b64decode(f["before_b64"], validate=True)
                    except ValueError:
                        before = None
                elif isinstance(f.get("before"), str):  # (an undo copy from before the bytes were kept)
                    before = f["before"].encode("utf-8")
                with self.writing(e):
                    try:
                        now = read_raw(cap)
                    except OSError:
                        now = b"\0unreadable"
                    if cap.suffix.lower() != ".txt" or before is None:
                        skipped.append(name)
                    elif stamp_of(now) == f.get("after_stamp"):
                        try:
                            write_bytes(cap, before)
                            restored += 1
                        except OSError:  # (atomic: the caption is as it was; the copy keeps it for the next undo)
                            failed.append(name)
                            left.append(f)
                    elif not (data.get("state") == "pending" and now == before):
                        skipped.append(name)  # (changed since; a pending copy's caption the pass never reached is not)
            with self.writing(e):
                if left:
                    try:
                        self._save_undo(e["abs"], {**{k: v for k, v in data.items() if k not in ("files", "time")},
                                                   "files": left})
                    except OSError:
                        pass  # (the whole copy stays: what was restored no longer has its after stamp)
                else:
                    self._undo_path(e["abs"]).unlink(missing_ok=True)
        out = {"restored": restored, "skipped": skipped}
        if failed:
            out["failed"] = failed
        return out

    # ---- upload
    def upload(self, ident: str, name, offset: int, total: int, data: bytes, uid: str | None) -> dict:
        e = self.resolve(ident, fresh=True)
        api = self.api
        if not isinstance(name, str) or not name:
            raise ApiError(400, "upload", "name is the file's name.")
        fname = Path(name.replace("\\", "/")).name  # (the classic rule: the name only, never a folder)
        if fname and fname.split(".")[0].rstrip(" ").lower() in DEVICE_NAMES:
            raise ApiError(400, "name", f"{fname}: a name Windows keeps for a device; rename it and upload it again.")
        target = Path(e["abs"]) / fname if fname else None
        if fname.lower().endswith(ignoremask.EXT):  # (webui.upload_target puts a photo's ignored areas there)
            target = ignoremask.mask_path(e["abs"], fname[:-len(ignoremask.EXT)])
        if uid is not None and uid != "":
            tag = uid
        else:  # one id per file and per state of the file it replaces: the same file sent again later is a new upload
            try:
                st = target.stat() if target is not None else None
                was = f"{st.st_size}:{st.st_mtime_ns}" if st else "none"
            except OSError:
                was = "none"
            tag = hashlib.sha1(f"{e['id']}|{fname}|{total}|{was}".encode("utf-8", "surrogatepass")).hexdigest()[:20]
        last = offset + len(data) == total
        slot = (e["id"], tag, fname)
        try:
            with self.writing(e):
                there = bool(target is not None and target.exists())
                if offset == 0:  # ("replaced" is decided before this upload's first piece)
                    with self._uploads_lock:
                        self._uploads[slot] = there
                        while len(self._uploads) > UPLOADS_KEPT:
                            del self._uploads[next(iter(self._uploads))]
                _, done = api.upload_piece(e["abs"], name, offset, total, data, tag)
        except api.offset_error as err:
            return {"_status": 409, "error": "offset", "message": str(err), "have": err.have}
        except ValueError as err:
            raise ApiError(400, "upload", str(err)) from None
        except OSError as err:
            return {"_status": 500, "error": "write", "message": f"{type(err).__name__}: {err.strerror or err}",
                    "fatal": bool(api.lasting(err))}
        out = {"done": bool(done), "have": offset + len(data)}
        if done:
            with self._uploads_lock:
                held = self._uploads.get(slot)
            out["replaced"] = bool(there if held is None else held) and bool(last)
        return out

    # ---- create, add, unlist
    def create(self, name) -> str:
        if not isinstance(name, str):
            raise ApiError(400, "bad_request", 'The body is {"name": <the new dataset\'s name>}.')
        try:
            rel = self.api.create(name)
        except (ValueError, OSError) as err:
            raise ApiError(400, "name", str(err)) from None
        finally:
            self.invalidate()
        return dataset_id(rel, self.base)

    def unlist(self, ident: str) -> int | None:
        e = self.resolve(ident, here=False, fresh=True)
        if e["source"] != "registry":
            raise ApiError(409, "not_registered", "Only a folder added with Add a folder can leave the list.")
        try:
            self.api.unregister(e["raw"])
        except ValueError as err:
            raise ApiError(409, "registry", str(err)) from None
        finally:
            self.invalidate()
        return untick(self.ui, {e["key"]}, self.base)

    # ---- delete
    def _delete_plan(self, e: dict) -> dict:
        api = self.api
        why = api.delete_refusal(e["raw"])
        if why:
            raise ApiError(409, "refused", why)
        info = api.delete_info(e["abs"])
        recycle = bool(info.get("recycle"))
        if recycle:
            words = (f"Its folder {e['path']} goes to the Recycle Bin on the machine running RulZ AI Trainer: restore "
                     "it from there. Windows deletes a folder for good, past the Recycle Bin, when it is bigger than "
                     "the Recycle Bin's size limit (videos can be).")
        elif IS_WINDOWS:
            words = f"Its folder {e['path']} is on a network drive: Windows deletes it for good (no Recycle Bin)."
        else:
            words = (f"This machine has no Recycle Bin (Linux, Docker, vast.ai): the folder {e['path']} is deleted "
                     "for good.")
        if e.get("drive"):
            row = next((s for s in self.drive_rows(digests=True) if s["name"] == e["drive"]["name"]), e["drive"])
            words += (" Its zip stays in Google Drive, and the dataset stays in the list." +
                      (" The folder changed since that zip was made: those changes are only in the folder."
                       if row["changed_here"] else ""))
        plan = {"images": int(info.get("images") or 0), "captions": int(info.get("captioned") or 0),
                "bytes": int(info.get("bytes") or 0), "disposal": "recycle" if recycle else "permanent", "why": words}
        digest, _ = folder_digest(e["abs"])
        plan["token"] = hashlib.sha256(json.dumps([e["id"], plan, digest]).encode()).hexdigest()[:32]
        return plan

    def delete(self, ident: str, body) -> dict:
        if not isinstance(body, dict) or set(body) - {"apply", "token"}:
            raise ApiError(400, "bad_request", 'The body is {"apply": false} or {"apply": true, "token"}.')
        apply, token = body.get("apply", False), body.get("token")
        if not isinstance(apply, bool) or (apply and not isinstance(token, str)):
            raise ApiError(400, "bad_request", "apply is true or false; apply needs the plan's token.")
        e = self.resolve(ident, fresh=True)
        if e["source"] != "folder":
            raise ApiError(409, "refused", "Only a dataset made in the datasets folder can be deleted; a folder added "
                                           "with Add a folder only leaves the list, a zip on Hugging Face or in Google "
                                           "Drive has a button of its own.")
        if not apply:
            using = self.in_use(e)
            if using:
                raise busy(WHAT.get(using[0], using[0]))
            return self._delete_plan(e)
        # The mark first (every new write and job is refused from here), then the writes already under way are let
        # finish, then everything is checked and the plan's token compared under the mark, then the classic delete.
        with self.locks.claim(e["id"], "delete"):
            self.drain(e)
            self.recheck(e, "delete")
            if self._delete_plan(e)["token"] != token:
                raise ApiError(409, "changed", "The dataset changed since the plan: look at it again.")
            try:
                binned = self.api.delete(e["raw"])
            except ValueError as err:
                raise ApiError(409, "refused", str(err)) from None
            except OSError as err:
                gone = not Path(e["abs"]).exists()
                if not gone:
                    raise ApiError(500, "delete", f"Could not delete {Path(e['abs']).name}: {err}. Some files may "
                                                  "already be gone.") from None
                binned = False
            finally:
                self.invalidate()
        rev = untick(self.ui, {e["key"]}, self.base)
        return {"deleted": True, "disposal": "recycle" if binned else "permanent", "draft_rev": rev}

    # ---- copy from a folder
    def copy_from(self, ident: str, body) -> dict:
        if not isinstance(body, dict) or set(body) != {"path"} or not isinstance(body.get("path"), str) \
                or not body["path"].strip():
            raise ApiError(400, "bad_request", 'The body is {"path": <a folder on this machine>}.')
        src = body["path"].strip()
        if "\x00" in src:
            raise ApiError(400, "bad_request", "path is not a path a folder can have.")
        e = self.resolve(ident, fresh=True)
        api = self.api

        def work(ctx):
            def progress(i, n):
                ctx.progress(i / n if n else None, f"{i} of {n} files looked at")

            res = api.copy(src, e["abs"], progress=progress, cancel=ctx.cancelled)
            out = {"copied": int(res.get("copied") or 0), "kept": int(res.get("kept") or 0),
                   "skipped": int(res.get("ignored") or 0)}
            if res.get("control_copied"):
                out["control_copied"] = int(res["control_copied"])
            if res.get("cancelled"):
                out["cancelled"] = True
            return out

        return self.start_job(e, "copy", work, text="Copying...")

    # ---- Hugging Face zips (a password is never in an answer, a job, a log line or an error)
    def hf_text(self, text, *secrets_) -> str:
        """Text safe to answer: hfzip.scrub's (no token, no address), every given secret taken out."""
        out = str(self.api.hf_scrub(text))
        for s in secrets_:
            if isinstance(s, str) and s:
                out = out.replace(s, "<password>")
        return out

    def hf_view(self, s: dict) -> dict:
        path = self.api.hf_path(s["name"])
        return {"name": s["name"], "id": dataset_id(path, self.base), "path": path.replace("\\", "/"),
                "link": str(s.get("link") or ""), "repo_id": str(s.get("repo_id") or ""),
                "file": str(s.get("path") or ""), "size": int(s.get("size") or 0),
                "has_password": bool(s.get("has_password")), "here": bool(s.get("here")),
                "changed_here": bool(s.get("changed_here")), "downloaded": Path(abs_path(path, self.base)).is_dir(),
                "save_cache": bool(s.get("save_cache")), "cache": hf_cache_view(s.get("cache"))}

    def hf_source(self, name: str, digests: bool = False) -> dict:
        for s in self.api.hf_list(digests=digests):
            if s["name"] == name:
                return s
        raise ApiError(404, "hf", "There is no Hugging Face zip by that name.")

    def hf_entry(self, name: str, fresh: bool = False) -> dict:
        path = self.api.hf_path(name)
        ident = dataset_id(path, self.base)
        for e in self.known(fresh=fresh):
            if e["id"] == ident:
                return e
        return _entry(path, "hf", True, self.base, path_key(path, self.base))

    def hf_sources(self) -> list[dict]:
        return [self.hf_view(s) for s in self.api.hf_list(digests=True)]

    def hf_job(self, name: str, overwrite: bool, check=None) -> dict:
        """The download job, after the checks every way of starting one goes through: not while the run going on
        this PC trains on the zip's folder, not while anything else runs on it (the job's own mark). `check(e)` runs
        under that mark, after the writes already under way are let finish (a plan's token compared there)."""
        api = self.api
        path = api.hf_path(name)
        if api.hf_run_uses(path):
            raise ApiError(409, "busy", f"{name} is being trained on by the run going on this PC; downloading it "
                                        "again would replace its files under the run. Wait for the run to end.")
        e = self.hf_entry(name, fresh=True)

        def work(ctx):
            try:
                api.hf_fetch(name, progress=lambda text, frac=None: ctx.progress(frac, self.hf_text(text)),
                             cancel=ctx.cancelled, overwrite_changes=overwrite)
            except Exception as err:  # noqa: BLE001 - the classic texts, scrubbed
                changed = api.hf_changed_error()
                if changed and isinstance(err, changed):
                    raise RuntimeError(api.hf_kept) from None
                if ctx.cancelled():
                    from .dsjobs import Cancelled

                    raise Cancelled("Cancelled: nothing was changed.") from None
                raise RuntimeError(self.hf_text(err if isinstance(err, ValueError)
                                                else f"{type(err).__name__}: {err}")) from None
            finally:
                self.invalidate()
            return {"name": name, "downloaded": True}

        def before():
            if check is not None:
                if Path(e["abs"]).is_dir():  # (a zip never unzipped has no folder: nothing to wait for, and the
                    self.drain(e)            # classic guard refuses a missing folder of the datasets folder)
                check(e)

        return self.start_job(e, "hf", work, text=f"Downloading {name}...", before=before)

    def hf_add(self, body) -> dict:
        if not isinstance(body, dict) or set(body) - {"rows", "download"} or not isinstance(body.get("rows"), list) \
                or not isinstance(body.get("download", False), bool) or not body["rows"] or len(body["rows"]) > 50:
            raise ApiError(400, "bad_request", 'The body is {"rows": [{"link", "name", "password"}, ...], '
                                               '"download": true | false}.')
        rows = body["rows"]
        for r in rows:
            if not isinstance(r, dict) or set(r) - {"link", "name", "password"} \
                    or not all(isinstance(r.get(k, ""), str) for k in ("link", "name", "password")):
                raise ApiError(400, "bad_request", 'Each row is {"link", "name", "password"} (texts).')
        added, failed, jobs = [], [], []
        try:
            for i, r in enumerate(rows):
                link, name, pw = r.get("link", "").strip(), r.get("name", "").strip(), r.get("password", "")
                try:
                    src = self.api.hf_add(link, name, pw)
                except Exception as err:  # noqa: BLE001 - its readable reason on the row, never the password
                    text = err if isinstance(err, ValueError) else f"Could not add it: {type(err).__name__}: {err}"
                    failed.append({"row": i, "name": name, "message": self.hf_text(text, pw)})
                    continue
                added.append({"name": src["name"], "id": dataset_id(self.api.hf_path(src["name"]), self.base)})
        finally:
            self.invalidate()
        if body.get("download"):
            for a in added:
                try:
                    jobs.append(self.hf_job(a["name"], overwrite=False))
                except ApiError as err:
                    failed.append({"row": None, "name": a["name"], "message": err.message})
        return {"added": added, "failed": failed, "jobs": jobs}

    def hf_download(self, name: str, body) -> dict:
        if not isinstance(body, dict) or set(body) - {"apply", "token"}:
            raise ApiError(400, "bad_request", 'The body is {"apply": false} or {"apply": true, "token"}.')
        apply, token = body.get("apply", False), body.get("token")
        if not isinstance(apply, bool) or (apply and not isinstance(token, str)):
            raise ApiError(400, "bad_request", "apply is true or false; apply needs the plan's token.")
        s = self.hf_source(name, digests=True)
        e = self.hf_entry(name, fresh=True)
        path = self.api.hf_path(name)
        if self.api.hf_run_uses(path):
            raise ApiError(409, "busy", f"{name} is being trained on by the run going on this PC; downloading it "
                                        "again would replace its files under the run. Wait for the run to end.")
        using = self.in_use(e)
        if using:
            raise busy(WHAT.get(using[0], using[0]))
        plan = self._hf_plan(name, s, e)
        if not apply:
            return plan

        def check(entry):  # (under the hf mark: nothing writes into the folder from here until the download ends)
            if self._hf_plan(name, self.hf_source(name, digests=True), entry)["token"] != token:
                raise ApiError(409, "changed", "The dataset changed since the plan: look at it again.")

        return {"job": self.hf_job(name, overwrite=plan["changed"], check=check)}

    def _hf_plan(self, name: str, s: dict, e: dict) -> dict:
        changed = bool(s.get("changed_here"))
        digest = folder_digest(e["abs"])[0] if Path(e["abs"]).is_dir() else "none"
        return {"name": name, "id": e["id"], "changed": changed,
                "message": (f"{name} has files changed on this PC since it was unzipped. Downloading again replaces "
                            "your changes (edited captions, added or removed images) with what is in the zip."
                            if changed else f"Download {name} and unzip it into {self.api.hf_path(name)}."),
                "token": hashlib.sha256(f"{name}|{changed}|{digest}".encode("utf-8", "surrogatepass"))
                .hexdigest()[:32]}

    def hf_save_cache(self, name: str, body) -> dict:
        """Turn "Save cache for reuse" on or off for one source (docs/vast-send-contract.md section 13): after a vast.ai
        run of it, its dataset cache is saved next to the zip on Hugging Face and put back on the next Send. Off keeps
        a cache already saved (it is still put back)."""
        if not isinstance(body, dict) or set(body) != {"on"} or not isinstance(body.get("on"), bool):
            raise ApiError(400, "bad_request", 'The body is {"on": true | false}.')
        self.hf_source(name)
        from rulztrainer import hfzip

        try:
            src = hfzip.set_save_cache(name, body["on"], root=self.api.root())
        except ValueError as err:
            raise ApiError(404, "hf", self.hf_text(err)) from None
        except OSError as err:
            raise ApiError(500, "hf", f"Could not save it: {self.hf_text(err)}") from None
        return {"name": name, "save_cache": bool(src.get("save_cache")), "cache": hf_cache_view(src.get("cache"))}

    def hf_password(self, name: str, body) -> dict:
        if not isinstance(body, dict) or set(body) != {"password"} or not isinstance(body.get("password"), str):
            raise ApiError(400, "bad_request", 'The body is {"password": <text; empty removes it>}.')
        pw = body["password"]
        self.hf_source(name)
        why = self.api.hf_password(name, pw)
        if why:
            raise ApiError(400, "hf", self.hf_text(why, pw))
        return {"name": name, "has_password": bool(pw)}

    def _forget_plan(self, name: str, drop: bool, s: dict, e: dict) -> dict:
        folder = Path(e["abs"])
        here = folder.is_dir()
        can_drop = here and bool(s.get("here") or s.get("changed_here"))
        if drop and not can_drop:
            raise ApiError(400, "bad_request", "Only a folder this zip unzipped can be deleted with it.")
        counts = {"images": 0, "captions": 0}
        digest, size = folder_digest(folder) if here else ("none", 0)
        if here:
            imgs = self.api.images(e["abs"], "")
            counts = {"images": len(imgs), "captions": sum(1 for i in imgs if i.with_suffix(".txt").is_file()
                                                            or i.with_suffix(".json").is_file())}
        plan = {"name": name, "id": e["id"], "folder": here, "can_delete_folder": can_drop, **counts,
                "bytes": size, "disposal": "permanent",
                "message": "It leaves the list and its saved password is deleted from this PC. The zip stays on "
                           "Hugging Face." + (" With Delete the folder too, its folder is deleted for good: no "
                                              "Recycle Bin." if can_drop else "")}
        if can_drop and s.get("changed_here"):
            plan["warning"] = (f"{name} has files changed on this PC since it was unzipped (edited captions, added "
                               "or removed images): deleting the folder deletes those changes for good.")
        plan["token"] = hashlib.sha256(json.dumps([name, plan, drop, digest if drop else ""])
                                       .encode("utf-8", "surrogatepass")).hexdigest()[:32]
        return plan

    def hf_forget(self, name: str, body) -> dict:
        if not isinstance(body, dict) or set(body) - {"delete_folder", "apply", "token"}:
            raise ApiError(400, "bad_request", 'The body is {"delete_folder", "apply", "token"?}.')
        drop, apply, token = body.get("delete_folder", False), body.get("apply", False), body.get("token")
        if not isinstance(drop, bool) or not isinstance(apply, bool) or (apply and not isinstance(token, str)):
            raise ApiError(400, "bad_request", "delete_folder and apply are true or false; apply needs the plan's "
                                               "token.")
        s = self.hf_source(name, digests=True)
        e = self.hf_entry(name, fresh=True)
        if not apply:
            return self._forget_plan(name, drop, s, e)
        # With the folder: the delete mark first, the writes under way let finish, then every check and the token
        # under the mark (as Delete). Without it: only a download running on it refuses.
        claim = self.locks.claim(e["id"], "delete") if drop else contextlib.nullcontext()
        with claim:
            if drop:
                self.drain(e)
                self.recheck(e, "delete")
                if self.api.hf_run_uses(self.api.hf_path(name)):
                    raise ApiError(409, "busy", f"{name} is being trained on by the run going on this PC: its folder "
                                                "is not deleted. Stop the run first.")
            elif "hf" in self.in_use(e):
                raise busy(WHAT["hf"])
            if self._forget_plan(name, drop, self.hf_source(name, digests=True), e)["token"] != token:
                raise ApiError(409, "changed", "The dataset changed since the plan: look at it again.")
            try:
                deleted = bool(self.api.hf_remove(name, delete_folder=drop))
            except (OSError, ValueError) as err:
                raise ApiError(409, "hf", f"Could not forget {name}: {self.hf_text(err)}") from None
            finally:
                self.invalidate()
        rev = untick(self.ui, {e["key"]}, self.base) if deleted else None
        return {"name": name, "deleted_folder": deleted, "draft_rev": rev}


    # ---- zips in Google Drive (docs/drive-to-rentals-contract.md, sections 6 and 14; as above, a password stays in
    # the request)
    def _fleet_drive(self):
        """The one Fleet, whose Google Drive is connected; ApiError else."""
        hooks = self.ui.hooks
        fleet = hooks.fleet() if hooks.fleet is not None else None
        if fleet is None or getattr(fleet, "library", None) is None:
            raise ApiError(503, "unavailable", NO_DRIVE)
        now = self.drive_view()
        if not now["connected"]:
            raise ApiError(409, "not_connected", now["line"])
        return fleet

    def drive_view(self) -> dict:
        """{"available", "connected", "line", "jobs" (the saves, newest first)} for the page: whether a dataset can go
        to Google Drive now. Asks nothing of Google."""
        hooks = self.ui.hooks
        try:
            fleet = hooks.fleet() if hooks.fleet is not None and instance_view(hooks) is None else None
            state = fleet.drive.status()["state"] if fleet is not None else ""
        except Exception as err:  # noqa: BLE001  (the list is shown all the same)
            print(f"[new ui] google drive: reading the settings: {type(err).__name__}", flush=True)
            state = ""
        line = {"ready": "", "": NO_DRIVE,
                "again": "Google no longer accepts the sign-in: connect Google Drive again."}
        return {"available": bool(state), "connected": state == "ready",
                "line": line.get(state, "Google Drive is not connected: connect it on the GPUs page first."),
                "jobs": [j for j in self.jobs.all() if j["kind"] == "drive"]}

    def _drive_entry(self, ident: str) -> dict:
        e = self.resolve(ident, here=False, fresh=True)
        if not e.get("drive"):
            raise ApiError(404, "drive", "This dataset has no zip in Google Drive.")
        return e

    def _drive_job(self, e: dict, name: str, work, text: str, password: str | None) -> dict:
        """work(progress, cancel) -> a row of drivezip, as the dataset's "drive" job. Its errors are answered with their
        own texts and "error_kind" ("password", "disk", "zip", or a DriveError's), never with the password."""
        from rulztrainer import drivelib

        from .dsjobs import Cancelled

        trouble = drivelib._rulz_drive().DriveError

        class Failed(RuntimeError):
            def __init__(self, text: str, kind=None):
                super().__init__(text)
                self.kind = kind

        def run(ctx):
            try:
                row = work(lambda said, part=None: ctx.progress(part, self.hf_text(said, password)), ctx.cancel)
            except trouble as err:
                if err.kind == "cancelled":
                    raise Cancelled("Cancelled: nothing was changed.") from None
                raise Failed(self.hf_text(err.message, password), err.kind) from None
            except ValueError as err:
                raise Failed(self.hf_text(err, password), getattr(err, "kind", None)) from None
            except Exception as err:  # noqa: BLE001  (its text may quote anything)
                print(f"[new ui] google drive: a dataset: {type(err).__name__}", flush=True)
                raise Failed(DRIVE_FAILED) from None
            finally:
                self.invalidate()
            return {"name": name, "id": e["id"], "size": int(row["size"]), "encrypted": bool(row["encrypted"])}

        return self.start_job(e, "drive", run, text=text, about={"name": name})

    def drive_save(self, ident: str, body) -> dict:
        """The folder of a dataset as a zip in Google Drive, new or once more."""
        if not isinstance(body, dict) or set(body) - {"password"} or \
                not isinstance(body.get("password"), (str, type(None))):
            raise ApiError(400, "bad_request", 'The body is {"password"?: <text>}: "" for none, left out to keep it.')
        password = body.get("password")
        e = self.resolve(ident, fresh=True)
        if e["source"] == "hf":
            raise ApiError(409, "refused", "This dataset has its zip on Hugging Face already.")
        if not self._in_root(e):
            raise ApiError(409, "refused", "Only a dataset in the datasets folder can be saved to Google Drive: make "
                                           "one and copy the pictures into it.")
        name = Path(e["abs"]).name
        why = hfzip_name_error(name)
        if why:
            raise ApiError(409, "refused", f"Rename the dataset folder first. {why}")
        fleet = self._fleet_drive()
        return {"job": self._drive_job(e, name, lambda progress, cancel: self.api.drive_save(
            name, password, drive=fleet.drive, library=fleet.library, progress=progress, cancel=cancel,
            in_use=self._send_uses()), f"Zipping {name}...", password)}

    def drive_add(self, body) -> dict:
        """A zip of this PC as a new dataset in Google Drive."""
        if not isinstance(body, dict) or set(body) - {"path", "name", "password"} or \
                not {"path", "name"} <= set(body) or not all(isinstance(v, str) for v in body.values()) or \
                not body["path"].strip() or "\x00" in body["path"]:
            raise ApiError(400, "bad_request", 'The body is {"path": <a .zip file of this PC>, "name", "password"?}.')
        path, name, password = Path(body["path"].strip()), body["name"].strip(), body.get("password", "")
        path = path if path.is_absolute() else Path(self.base) / path
        why = hfzip_name_error(name)
        if why:
            raise ApiError(400, "name", why)
        if path.suffix.lower() != ".zip" or not path.is_file():
            raise ApiError(400, "file", "Choose a .zip file of this PC.")
        if (Path(self.api.root()) / name).exists() or any(
                str(s["name"]).casefold() == name.casefold() for s in self.api.hf_list(digests=False)):
            raise ApiError(409, "name", f"There is already a dataset called {name}.")
        fleet = self._fleet_drive()
        e = self.hf_entry(name, fresh=True)
        return {"id": e["id"], "job": self._drive_job(e, name, lambda progress, cancel: self.api.drive_add(
            path, name, password, drive=fleet.drive, library=fleet.library, progress=progress, cancel=cancel),
            f"Reading {path.name}...", password)}

    def _send_uses(self):
        """in_use(uid) of drivezip: whether a send may still fetch that file; None when nobody can say it."""
        try:
            sends = self.ui.hooks.send.manager()
        except Exception:  # noqa: BLE001  (no such service, or one that did not start)
            sends = None
        return sends.drive_in_use if sends is not None else None

    def _drive_change(self, e: dict, fn, *args, secret: str | None = None):
        """One short change of a dataset's record."""
        try:
            return fn(e["drive"]["name"], *args)
        except ValueError as err:
            raise ApiError(409, "drive", self.hf_text(err, secret)) from None
        except OSError as err:
            raise ApiError(500, "drive", f"Could not save it ({type(err).__name__}).") from None
        finally:
            self.invalidate()

    def drive_save_cache(self, ident: str, body) -> dict:
        """"Save cache for reuse" of a dataset with a zip in Google Drive: hf_save_cache's."""
        if not isinstance(body, dict) or set(body) != {"on"} or not isinstance(body.get("on"), bool):
            raise ApiError(400, "bad_request", 'The body is {"on": true | false}.')
        e = self._drive_entry(ident)
        row = self._drive_change(e, self.api.drive_save_cache, body["on"])
        return {"id": e["id"], "name": row["name"], "save_cache": bool(row["save_cache"])}

    def drive_password(self, ident: str, body) -> dict:
        """The saved password of the zip (empty forgets it). The zip itself does not change."""
        if not isinstance(body, dict) or set(body) != {"password"} or not isinstance(body.get("password"), str):
            raise ApiError(400, "bad_request", 'The body is {"password": <text; empty forgets it>}.')
        e, password = self._drive_entry(ident), body["password"]
        self._drive_change(e, self.api.drive_password, password, secret=password)
        return {"id": e["id"], "name": e["drive"]["name"], "has_password": bool(password)}

    def _drive_remove_plan(self, e: dict, row: dict) -> dict:
        here, cache = Path(e["abs"]).is_dir(), row.get("cache")
        words = ("The dataset's folder stays on this PC and in the list." if here else
                 "The dataset leaves the list: it is not on this PC.")
        if row["encrypted"]:
            words += " The zip's saved password is deleted from this PC, and without it nobody can open the zip."
        words += " With Delete the file too, the zip"
        words += f"{' and the saved cache are' if cache else ' is'} deleted from Google Drive for good; else it stays "
        words += "there and in the list of files in Google Drive."
        plan = {"id": e["id"], "name": row["name"], "folder": here, "size": int(row["size"]),
                "cache_size": int(cache["size"]) if cache else None, "changed_here": bool(row["changed_here"]),
                "message": words}
        seen = json.dumps([plan, row["uid"], cache and cache["uid"]])
        plan["token"] = hashlib.sha256(seen.encode()).hexdigest()[:32]
        return plan

    def drive_remove(self, ident: str, body) -> dict:
        """Forget the zip of a dataset, and with delete_file delete it and the saved cache in Google Drive. The folder
        of this PC is never touched."""
        if not isinstance(body, dict) or set(body) - {"delete_file", "apply", "token"}:
            raise ApiError(400, "bad_request", 'The body is {"delete_file", "apply", "token"?}.')
        drop, apply, token = body.get("delete_file", False), body.get("apply", False), body.get("token")
        if not isinstance(drop, bool) or not isinstance(apply, bool) or (apply and not isinstance(token, str)):
            raise ApiError(400, "bad_request", "delete_file and apply are true or false; apply needs the plan's token.")

        def look() -> tuple[dict, dict]:
            e = self._drive_entry(ident)
            row = next((s for s in self.drive_rows(digests=True) if s["name"] == e["drive"]["name"]), None)
            if row is None:
                raise ApiError(404, "drive", "This dataset has no zip in Google Drive.")
            uids = [row["uid"], *([row["cache"]["uid"]] if row.get("cache") else [])]
            try:
                needed = self.ui.hooks.send is not None and any(map(self._send_uses(), uids))
            except Exception as err:  # noqa: BLE001  (not known is not "no")
                print(f"[new ui] google drive: asking the sends: {type(err).__name__}", flush=True)
                raise ApiError(409, "in_use", "It is not known whether a send to vast.ai still needs the zip, so nothing "
                                              "was removed. Try again.") from None
            if needed:
                raise ApiError(409, "in_use", f"A send to vast.ai may still need the zip of {row['name']}: wait for it "
                                              "to end, or cancel it.")
            return e, row

        e, row = look()
        if not apply:
            if "drive" in self.in_use(e):
                raise busy(WHAT["drive"])
            return self._drive_remove_plan(e, row)
        with self.locks.claim(e["id"], "drive"):
            e, row = look()
            if self._drive_remove_plan(e, row)["token"] != token:
                raise ApiError(409, "changed", "The dataset changed since the plan: look at it again.")
            fleet = self._fleet_drive() if drop else None  # (before anything is forgotten)
            self._drive_change(e, self.api.drive_remove)
            deleted, told = [], []
            if drop:  # (the record first: the library removes no file that a dataset uses)
                for uid in [row["uid"], *([row["cache"]["uid"]] if row.get("cache") else [])]:
                    try:
                        text, gone = self.ui.drive_remove(fleet, uid)
                    except ApiError as err:
                        text, gone = err.message, False
                        if err.code != "not_found":
                            text = f"The file in Google Drive could not be deleted: {text} It is still in the Google " \
                                   "Drive list."
                    if gone and uid == row["uid"]:
                        text = f"The zip of {row['name']} is deleted from Google Drive."
                    deleted.append(gone)
                    told.append(text)
        gone = not Path(e["abs"]).is_dir()
        rev = untick(self.ui, {e["key"]}, self.base) if gone else None
        said = f"{row['name']} no longer uses its zip. The file stays in Google Drive."
        if drop:
            said = told[0] if all(deleted) else " ".join(told)
        return {"id": e["id"], "name": row["name"], "deleted_file": drop and all(deleted), "message": said,
                "draft_rev": rev}


def hfzip_name_error(name: str) -> str | None:
    from rulztrainer import hfzip

    return hfzip.name_error(name)


def hf_cache_view(cache) -> dict | None:
    """A source's saved dataset cache as the page shows it: {"size" (bytes), "saved" (unix time or None), "commit"}, or
    None when none was saved."""
    if not isinstance(cache, dict) or not cache.get("commit"):
        return None
    saved = cache.get("saved")
    return {"size": int(cache.get("size") or 0), "commit": str(cache["commit"]),
            "saved": saved if isinstance(saved, (int, float)) and not isinstance(saved, bool) else None}


def _entry(path: str, source: str, owned: bool, base, key: str, **extra) -> dict:
    """A known dataset: its id (of `key`, path_key's spelling), its path as the page shows it, as written ("raw"),
    absolute ("abs")."""
    shown = str(path) if str(path).startswith(("\\\\", "//")) else str(path).replace("\\", "/")
    return {"id": hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:16], "path": shown,
            "raw": str(path), "abs": abs_path(path, base), "key": key, "source": source, "owned": owned, **extra}


def _rel(path: str, base) -> str:
    """A path inside the app folder relative to it, forward slashes (webui._relative's spelling of a dataset)."""
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix() if base is not None else path
    except (ValueError, OSError):
        return path
