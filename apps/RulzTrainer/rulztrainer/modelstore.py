"""Downloaded model files on a vast.ai rental: list them with their sizes, tell which ones a run still needs, and
delete the ones the user picks to free disk when switching models. Never on a home PC: delete() refuses unless
machine.vast_instance() finds a rental.

Interface (all functions are safe to call from a worker thread; none imports torch at module import)

    list_entries(models_dir=None, hf_cache=None, *, root=None, fresh=False) -> list[Entry]
        What can be offered for deletion, largest first. Entry kinds:
          "models"  <models_dir>/<org>__<repo> folders holding weight files (>= MIN_BYTES)
          "hf"      Hugging Face hub cache model repos (models--org--repo, >= MIN_BYTES), their files in the cache's
                    shared store (<cache>/blobs, huggingface_hub 2.x) included
          "linked"  <models_dir>/linked/<hash>/<name> (a model link's download)
          "sent"    <models_dir>/sent/<digest>/<name> (uploaded from the PC: cannot be downloaded again)
          "bucket"  single large files below <models_dir>/bucket (the provisioned model bucket)
        Helper models (face/body scorers, tokenizers, the compile cache, HELPER_REPOS) are never listed.
    needed_ids(configs, models_dir=None, hf_cache=None, *, root=None, queue_file=None) -> (set[str], unresolved: bool)
    needed_reasons(...same...) -> (dict[id, "the new model" | "queued run <job>"], unresolved: list[str])
        What the given configs (the new pick: TrainConfig or its to_dict()) and every run waiting in
        output/_queue.json need. unresolved (non-empty): some config's needs could not be worked out, and why;
        then nothing is selectable and delete() refuses everything.
    global_busy(root=None) -> list[str]
        Why no deletion may run now (a training job, a LoRA test, a probe / render helper / intruder process...).
    checklist(configs, models_dir=None, hf_cache=None, ...) -> dict
        Everything the dialog / the "Downloaded models" list shows: {"on_rental", "busy": [global reasons],
        "unresolved": [reasons], "entries": [Entry.to_dict() + {"needed_by", "status", "selectable", "ticked"}],
        "ticked_bytes"}. status: "" | "needed by ..." | "downloading" | "the model bucket is still downloading" |
        "cannot tell what ... needs" (unresolved: nothing selectable).
        ticked: the default tick (known A/B entries that are not needed or busy, and nothing when unresolved).
    delete(ids, models_dir=None, hf_cache=None, needed_configs=(), *, wait=30.0, ...) -> Result
        Deletes entries by id only (never paths), under cleanup_lock, re-checking everything inside it and again
        before each entry. Result(freed_bytes, deleted, refused=[(id, reason)], failed=[(id, error)], error, unresolved).
        error: the whole action was refused (not a rental, a job running, unresolved needs, the lock not free).
    cleanup_lock(models_dir=None, *, wait=0.0, lock_file=None)   context manager; CleanupBusy when not free in time
    start_guard(*, wait=..., lock_file=None)                      the same lock, for every start of a run / test /
                                                                  fetch / queue add: "check + announce start" inside.
                                                                  Re-entrant in one thread. Lock order everywhere:
                                                                  this lock, then JOB.start_lock, then the queue's.
    on_rental() -> bool                                           machine.vast_instance() is not None (once per
                                                                  process). Off a rental start_guard and activity
                                                                  hold nothing (no deletion can run there).
    cleanup_running(lock_file=None) -> bool                       a deletion runs now (its state file; never
                                                                  touches the lock)
    activity(what, *, wait=..., lock_file=None, root=None)        context manager for work in this process that
                                                                  writes models (the WebUI's download buttons):
                                                                  deletions are refused while it lasts
    load_settings(path=None) -> {"ask_on_model_change": bool}     .rulz_settings.json, key "model_cleanup"
    save_settings(data, path=None)                                keeps every other key of the file

The lock is one file per install (LOCK_FILE, in output/), not per models_dir: starters pass configs with their own
models_dir and scripts/vast/rulz_agent.py works with paths relative to the install, so one fixed file is the only
place every party is sure to agree on. It is an OS lock on an open file (msvcrt / fcntl), so a crash frees it.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
LOCK_FILE = ROOT / "output" / "_model_cleanup.lock"
SETTINGS_FILE = ROOT / ".rulz_settings.json"
SETTINGS_KEY = "model_cleanup"
QUEUE_NAME = Path("output") / "_queue.json"
JOB_NAME = ".webui_job.json"
TESTS_NAME = Path("output") / "_tests"
FETCH_NAME = Path("output") / "_fetch"

MIN_BYTES = 1_000_000_000  # smaller things are not worth a line in the list (tokenizers, configs, LoRAs)
FRESH_SECONDS = 600.0  # a partial file written to within this time is a download still going
# An upload from the PC into models/sent (<name>.part, or a folder's .rulz_incoming stage) counts as going on for a
# day, not 10 minutes: a Send pauses for hours (the PC asleep, the network gone) and resumes from the .part, and the
# file cannot be downloaded again, so deleting a paused upload costs the whole transfer. A day-old part is abandoned.
SENT_UPLOAD_SECONDS = 24 * 3600.0
QUEUED_TEST_GAP = 120.0  # loratest.QUEUED_START_GAP: a test folder with no pid yet counts as starting this long
SIZE_TTL = 30.0  # seconds a measured folder size is reused (sizing tens of GB of folders takes a while)
INTERACTIVE_WAIT = 5.0  # a Start click waits this long for a deletion to end, then says to try again
DELETE_WAIT = 30.0  # a deletion waits this long for starts (and the queue's tick) to let go of the lock
ACTIVITY_NAME = Path("output") / "_model_activity"  # in-process downloads that hold models: one file each
AUTO_WAIT = 600.0  # an automatic start (agent) waits up to this long
BUSY_MESSAGE = "Models are being deleted to free disk; try again in a moment."
START_BUSY_MESSAGE = "The trainer is busy starting another run; try again in a moment."

WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".ckpt", ".pth")
PARTIAL_SUFFIXES = (".part", ".incomplete", ".fpart", ".fmap")
SIDECAR_SUFFIXES = (".ok", ".part", ".fpart", ".fmap")  # beside a linked / sent file, deleted with it
# folders directly under models_dir that are never a model of their own (helpers, caches, the other kinds)
NOT_MODEL_DIRS = {"adaface", "facenet", "sscd", ".rulz_compile", "linked", "sent", "bucket"}
NOT_MODEL_PREFIXES = ("tokenizer__", "strangers__", ".")
# Helper models: scorers and tokenizers the trainer fetches for itself whatever model it trains. Never listed, so
# never deleted (a run would only fetch them again, and some are used between runs by the WebUI's checks).
#   facebook/sam3, facebook/dinov2-base, google/siglip2-base-patch16-384: body scoring (bodysim, bodyanchor)
#   minchul/cvlface_adaface_vit_base_webface4m: AdaFace face scoring (adaface.py; also models/adaface)
#   Qwen/Qwen3-8B, Qwen/Qwen3-4B: FLUX.2 single-file tokenizers (flux2/single_file.py)
#   Qwen/Qwen3-VL-4B-Instruct: the Krea 2 / FIBO 2.0 / FLUX.3 single-file tokenizer (krea2/single_file.py)
#   google/umt5-xxl: Wan 2.2's tokenizer fallback (wan22/loading.py)
#   circlestone-labs/Anima-Base-v1.0-Diffusers: Anima's tokenizer / config helper (anima/loading.py HELPER_REPO)
#   google/siglip2-base-patch16-naflex: the SigLIP 2 features of Ostris MGIT's decoded-picture loss (mgit/losses.py)
# InsightFace lives in ~/.insightface, outside every folder looked at here.
HELPER_REPOS = frozenset(r.lower() for r in (
    "facebook/sam3", "facebook/dinov2-base", "google/siglip2-base-patch16-384",
    "minchul/cvlface_adaface_vit_base_webface4m", "Qwen/Qwen3-8B", "Qwen/Qwen3-4B", "Qwen/Qwen3-VL-4B-Instruct",
    "google/umt5-xxl", "circlestone-labs/Anima-Base-v1.0-Diffusers", "google/siglip2-base-patch16-naflex"))
# processes that may hold any model: while one runs, nothing is deleted (`python -m <module>`)
MODEL_PROCESS_MODULES = ("rulztrainer.train", "rulztrainer.loratest", "rulztrainer.probeworker",
                         "rulztrainer.renderhelper", "rulztrainer.intruders")
TEST_FINAL_STATES = ("refused", "done", "stopped", "failed")  # loratest.FINAL_STATES (loratest loads torch)
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
FILE_EXT_RE = re.compile(r"\.(safetensors|gguf|bin|pt|pth|ckpt|json|txt|yaml|yml|py|png|jpg|onnx|model)$", re.I)


class CleanupBusy(Exception):
    """The cleanup lock was not free in time: a deletion (or a start, for the cleaner) holds it. Raised by start_guard
    and activity, its text says which (busy_message): show str(e)."""


def busy_message(lock_file=None) -> str:
    """What a refused start says: BUSY_MESSAGE only while a deletion really runs, else START_BUSY_MESSAGE."""
    return BUSY_MESSAGE if cleanup_running(lock_file) else START_BUSY_MESSAGE


# ---------------------------------------------------------------- entries

@dataclass
class Entry:
    id: str  # opaque: "models:<name>", "hf:<repo id>", "linked:<hash>/<name>", "sent:<digest>/<name>", "bucket:<rel>"
    kind: str  # models | hf | linked | sent | bucket
    label: str  # the repo id, or the file / folder name
    path: str
    size_bytes: int  # bytes a deletion frees: real files only (a symlink counts 0, its target is never touched),
    # and for hf the files of the cache's shared store that only this repo uses
    redownloadable: bool
    note: str = ""
    known: bool = False  # a repo id this code itself names (presets, defaults, download tables)
    repo_id: str = ""  # models / hf entries
    busy: str = ""  # "" | "downloading" | "the model bucket is still downloading"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    freed_bytes: int = 0
    deleted: list = field(default_factory=list)
    refused: list = field(default_factory=list)  # [(id, reason)]
    failed: list = field(default_factory=list)  # [(id, error)]
    error: str = ""  # the whole action was refused
    unresolved: list = field(default_factory=list)  # why some config's needs could not be worked out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["refused"] = [list(x) for x in self.refused]
        d["failed"] = [list(x) for x in self.failed]
        return d


_size_cache: dict[str, tuple[float, int, list]] = {}
_size_lock = threading.Lock()


def _measure(path: Path, fresh: bool = False) -> tuple[int, list[tuple[str, float]]]:
    """(bytes of real files below path, [(partial file, mtime)]). Symlinks count 0 and are not followed."""
    key = str(path)
    now = time.time()
    if not fresh:
        with _size_lock:
            hit = _size_cache.get(key)
        if hit is not None and now - hit[0] < SIZE_TTL:
            return hit[1], hit[2]
    total, partials = 0, []

    def visit(p: str, st) -> None:
        nonlocal total
        total += st.st_size
        if p.endswith(PARTIAL_SUFFIXES) or f"{os.sep}.rulz_incoming{os.sep}" in p:
            partials.append((p, st.st_mtime))

    try:
        st = os.lstat(path)
    except OSError:
        return 0, []
    import stat as _stat

    if _stat.S_ISLNK(st.st_mode):
        pass
    elif _stat.S_ISREG(st.st_mode):
        visit(str(path), st)
    elif _stat.S_ISDIR(st.st_mode):
        for folder, _dirs, names in os.walk(path, followlinks=False):
            for name in names:
                p = os.path.join(folder, name)
                try:
                    s = os.lstat(p)
                except OSError:
                    continue
                if _stat.S_ISREG(s.st_mode):
                    visit(p, s)
    with _size_lock:
        _size_cache[key] = (now, total, partials)
    return total, partials


def _forget_size(path) -> None:
    with _size_lock:
        for key in [k for k in _size_cache if k == str(path) or k.startswith(str(path) + os.sep)]:
            _size_cache.pop(key, None)


def _has_weights(path: Path) -> bool:
    for _folder, _dirs, names in os.walk(path, followlinks=False):
        if any(n.lower().endswith(WEIGHT_SUFFIXES) for n in names):
            return True
    return False


SHARED_NAME_RE = re.compile(r"^[0-9a-f]{64}$")
SHARED_MARKER = ".huggingface-shared-blobs"
CACHE_REPO_PREFIXES = ("models--", "datasets--", "spaces--")


def _regular(path: Path) -> bool:
    """A real file, not a link; False when it cannot be looked at (Path.is_file raises on a folder closed to us)."""
    import stat as _stat

    try:
        return _stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _shared_target(link: Path, cache: Path) -> Path | None:
    """The file in the cache's shared store a repo's blobs/<etag> links to, else None. huggingface_hub 2.x keeps a
    large file once for the whole cache, in <cache>/blobs/<2 hex>/<64 hex>, and a repo's own blob is a link to it. A
    link to anywhere else is never followed."""
    try:
        if not link.is_symlink():
            return None
        target = os.path.abspath(os.path.join(os.path.abspath(link.parent), os.readlink(link)))
    except OSError:
        return None
    name = os.path.basename(target)
    if not SHARED_NAME_RE.match(name):
        return None
    store = cache / "blobs"
    mine = store / name[:2] / name
    if os.path.normcase(target) != os.path.normcase(os.path.abspath(mine)):
        return None
    if os.path.islink(store) or os.path.islink(mine.parent) or not _regular(mine):
        return None
    return mine


def _shared_files(repo_dir: Path, cache: Path) -> dict[Path, int]:
    """{file in the shared store: its bytes} of everything a cache repo links to, each file once."""
    out: dict[Path, int] = {}
    for link in _children(repo_dir / "blobs"):
        target = _shared_target(link, cache)
        if target is not None and target not in out:
            with contextlib.suppress(OSError):
                out[target] = target.stat().st_size
    return out


def _shared_users(cache: Path) -> dict[Path, set[str]]:
    """{file in the shared store: the cache folders (model, dataset and space repos) that link to it}, read from the
    links themselves."""
    users: dict[Path, set[str]] = {}
    for d in _children(cache):
        if d.name.startswith(CACHE_REPO_PREFIXES) and not d.is_symlink() and d.is_dir():
            for target in _shared_files(d, cache):
                users.setdefault(target, set()).add(d.name)
    return users


def _default_hf_cache() -> Path | None:
    try:
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)
    except Exception:  # noqa: BLE001  (no huggingface_hub: no hub cache to list)
        return None


_known: dict = {"repos": None, "family": None}
_known_lock = threading.Lock()


def _repo_strings(value, out: set[str]) -> None:
    if isinstance(value, str):
        v = value.strip().split("#", 1)[0]
        if REPO_RE.match(v) and not FILE_EXT_RE.search(v):
            out.add(v)
    elif isinstance(value, dict):
        for k, v in value.items():
            _repo_strings(k, out)
            _repo_strings(v, out)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            _repo_strings(v, out)


def known_repo_ids() -> set[str]:
    """The repo ids this code names itself, lower case: every repo-shaped string in config.py's and archs.py's tables
    (MODEL_PRESETS, PRESETS, COMFY_*, ARCH_TURBO, ARCH_SAMPLE_LORA, ARCH_TRAINING_ADAPTER, ...) and every
    `*REPO* = "org/name"` constant of the family loaders (read as text: importing them loads torch). Built once."""
    with _known_lock:
        if _known["repos"] is not None:
            return set(_known["repos"])
    found: set[str] = set()
    try:
        from . import config

        for name, value in vars(config).items():
            if name.isupper():
                _repo_strings(value, found)
    except Exception:  # noqa: BLE001  (a broken install: fewer known repos, so fewer default ticks)
        pass
    try:
        from . import archs  # loads torch; this runs in the UI's worker thread, never at import

        for name, value in vars(archs).items():
            if name.isupper():
                _repo_strings(value, found)
    except Exception:  # noqa: BLE001
        pass
    pattern = re.compile(r'^\s*[A-Z0-9_]*REPO[A-Z0-9_]*\s*(?::\s*\w+\s*)?=\s*["\']([^"\']+)["\']', re.M)
    for py in Path(__file__).resolve().parent.rglob("*.py"):
        try:
            text = py.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in pattern.finditer(text):
            _repo_strings(m.group(1), found)
    repos = {r.lower() for r in found}
    with _known_lock:
        _known["repos"] = repos
    return set(repos)


def _repo_of_models_folder(name: str) -> str:
    return name.replace("__", "/", 1)


def list_entries(models_dir=None, hf_cache=None, *, root=None, fresh: bool = False) -> list[Entry]:
    """Everything that may be offered for deletion, largest first (see the module's docstring)."""
    models = Path(models_dir) if models_dir is not None else MODELS_DIR
    cache = Path(hf_cache) if hf_cache is not None else _default_hf_cache()
    root = Path(root) if root is not None else models.parent
    known = None
    out: list[Entry] = []

    def is_known(repo: str) -> bool:
        nonlocal known
        if known is None:
            known = known_repo_ids()
        return repo.lower() in known

    # A: models/<org>__<repo>
    for d in _children(models):
        name = d.name
        if (name in NOT_MODEL_DIRS or name.startswith(NOT_MODEL_PREFIXES) or "__" not in name
                or d.is_symlink() or not d.is_dir()):
            continue
        repo = _repo_of_models_folder(name)
        if repo.lower() in HELPER_REPOS:
            continue
        size, _ = _measure(d, fresh)
        if size < MIN_BYTES or not _has_weights(d):
            continue
        out.append(Entry(f"models:{name}", "models", repo, str(d), size, True, "", is_known(repo), repo))
    # B: the Hugging Face hub cache (listed by folder: scan_cache_dir leaves out the repos it calls corrupted, such as
    # a first download that stopped before its snapshot, which are just the ones that waste disk)
    if cache is not None:
        users = _shared_users(cache)
        for d in _children(cache):
            if not d.name.startswith("models--") or d.is_symlink() or not d.is_dir():
                continue
            repo = d.name[len("models--"):].replace("--", "/", 1)
            if repo.lower() in HELPER_REPOS:
                continue
            own, _ = _measure(d, fresh)
            shared = _shared_files(d, cache)
            kept = sum(n for f, n in shared.items() if users.get(f, set()) - {d.name})
            size = own + sum(shared.values()) - kept  # what deleting this one frees
            if size + kept < MIN_BYTES:
                continue
            note = "Hugging Face download cache"
            if kept >= MIN_BYTES // 10:  # (less would read 0.0 GB)
                note += f"; {kept / 1024 ** 3:.1f} GB more is shared with other downloads and stays until they go too"
            out.append(Entry(f"hf:{repo}", "hf", repo, str(d), size, True, note, is_known(repo), repo))
    # C: model links and files sent from the PC
    for kind, note, again in (("linked", "from a link", True),
                              ("sent", "uploaded from your PC; cannot be downloaded again", False)):
        for h in _children(models / kind):
            if h.name.startswith(".") or h.is_symlink() or not h.is_dir():
                continue
            bases: dict[str, None] = {}
            for f in _children(h):
                if f.name.startswith("."):
                    continue
                base = f.name
                for suffix in SIDECAR_SUFFIXES:
                    if base.endswith(suffix):
                        base = base[: -len(suffix)]
                        break
                bases.setdefault(base, None)
            for base in bases:
                main = h / base
                size = sum(_measure(p, fresh)[0] for p in _with_sidecars(main))
                if size < MIN_BYTES:
                    continue
                out.append(Entry(f"{kind}:{h.name}/{base}", kind, base, str(main), size, again, note))
    # D: the model bucket, file by file
    bucket = models / "bucket"
    if bucket.is_dir() and not bucket.is_symlink():
        for folder, dirs, names in os.walk(bucket, followlinks=False):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            for name in names:
                if name.startswith("."):
                    continue
                p = Path(folder) / name
                size, _ = _measure(p, fresh)
                if size < MIN_BYTES:
                    continue
                rel = p.relative_to(bucket).as_posix()
                out.append(Entry(f"bucket:{rel}", "bucket", rel, str(p), size, True,
                                 "from the model bucket (download_models.sh fetches it again)"))
    _mark_busy(out, models, root, fresh)
    out.sort(key=lambda e: (-e.size_bytes, e.id))
    return out


def _children(folder: Path) -> list[Path]:
    try:
        return sorted(folder.iterdir())
    except OSError:
        return []


def _with_sidecars(main: Path) -> list[Path]:
    return [main] + [Path(str(main) + s) for s in SIDECAR_SUFFIXES if Path(str(main) + s).exists()
                     or Path(str(main) + s).is_symlink()]


def _entry_parts(e: Entry) -> list[Path]:
    """What deleting the entry removes."""
    if e.kind in ("linked", "sent"):
        return _with_sidecars(Path(e.path))
    return [Path(e.path)]


def _mark_busy(entries: list[Entry], models: Path, root: Path, fresh: bool) -> None:
    now = time.time()
    fetching = _live_fetches(root)
    bucket_alive = None
    for e in entries:
        e.busy = ""
        partials = [x for p in _entry_parts(e) for x in _measure(p, fresh)[1]]
        uploads = [m for f, m in partials if e.kind == "sent" and (f.endswith(".part") or ".rulz_incoming" in f)]
        if any(now - mtime < FRESH_SECONDS for _, mtime in partials):
            e.busy = "downloading"
        elif any(now - mtime < SENT_UPLOAD_SECONDS for mtime in uploads):
            e.busy = "uploading from your PC (unfinished)"
        elif e.kind == "sent" and any(_inside(f, Path(e.path)) for f in fetching):
            e.busy = "downloading"
        elif e.kind == "bucket":
            if bucket_alive is None:
                bucket_alive = bucket_sync_alive()
            if bucket_alive:
                e.busy = "the model bucket is still downloading"


def _inside(path: Path, folder: Path) -> bool:
    a, b = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(folder))
    return a == b or a.startswith(b.rstrip(os.sep) + os.sep)


# ---------------------------------------------------------------- processes

def _pid_alive(pid, created=None) -> bool:
    try:
        import psutil

        proc = psutil.Process(int(pid))
        if created is not None and abs(proc.create_time() - float(created)) > 1.0:
            return False
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except ImportError:
        try:
            os.kill(int(pid), 0)
            return True
        except (OSError, TypeError, ValueError):
            return False
    except Exception:  # noqa: BLE001  (psutil.Error, a bad pid)
        return False


def _cmdlines() -> list[tuple[int, list[str]]]:
    """[(pid, argv)] of every process; raises when the processes cannot be read (the callers count that as busy)."""
    import psutil

    out = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            out.append((proc.info["pid"], list(proc.info.get("cmdline") or [])))
        except Exception:  # noqa: BLE001
            continue
    return out


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def bucket_sync_alive() -> bool:
    """scripts/vast/download_models.sh (or its `hf buckets sync`) runs now. Decided by the processes, not by
    machine.bucket_download(), which reads "running" forever after a sync that was killed. Unknown counts as alive."""
    try:
        procs = _cmdlines()
    except Exception:  # noqa: BLE001
        return True
    for _pid, argv in procs:
        if any(a.endswith("download_models.sh") for a in argv):
            return True
        if any(argv[i] == "buckets" and argv[i + 1] == "sync" for i in range(len(argv) - 1)):
            return True
    return False


def _live_fetches(root: Path) -> list[Path]:
    """The files rulz_agent.py works on now: file-fetch destinations still downloading, and the sent zips a
    dataset-unzip is unpacking (its state names the zip by its mark, hfzip:<sha256>; the sent records in
    models/sent/.ok give that sha256's path). A zip still waiting for its unzip is not known here."""
    out, marks = [], set()
    for f in _children(root / FETCH_NAME):
        if f.suffix != ".json":
            continue
        data = _read_json(f)
        if not isinstance(data, dict) or data.get("state") not in ("starting", "running"):
            continue
        pid = data.get("pid")
        alive = _pid_alive(pid, data.get("created")) if pid is not None \
            else time.time() - float(data.get("updated") or 0) < 30
        if not alive:
            continue
        if data.get("dest"):
            dest = Path(str(data["dest"]))
            out.append(dest if dest.is_absolute() else root / dest)
        elif str(data.get("mark") or "").startswith("hfzip:"):
            marks.add(str(data["mark"])[len("hfzip:"):].lower())
    if marks:
        for rec in _children(root / "models" / "sent" / ".ok"):
            data = _read_json(rec) if rec.suffix == ".json" else None
            if isinstance(data, dict) and str(data.get("sha256") or "").lower() in marks and data.get("path"):
                p = Path(str(data["path"]))
                out.append(p if p.is_absolute() else root / p)
    return out


def global_busy(root=None) -> list[str]:
    """Why nothing may be deleted now: processes that may hold any model. Empty when deleting is allowed."""
    root = Path(root) if root is not None else ROOT
    reasons = []
    job = _read_json(root / JOB_NAME)
    if isinstance(job, dict) and job.get("pid") is not None and _pid_alive(job["pid"], job.get("create_time")):
        reasons.append(f"a training job is running ({Path(str(job.get('job_dir') or '')).name or 'pid ' + str(job['pid'])})")
    now = time.time()
    for d in _children(root / TESTS_NAME):
        status = _read_json(d / "status.json")
        if not isinstance(status, dict) or (status.get("state") or "queued") in TEST_FINAL_STATES:
            continue
        pid = status.get("pid")
        if pid is not None:
            live = _pid_alive(pid, status.get("pid_created"))
        else:
            try:
                live = now - (d / "status.json").stat().st_mtime < QUEUED_TEST_GAP
            except OSError:
                live = False
        if live:
            reasons.append(f"LoRA test {d.name} is running")
    for f in _children(root / ACTIVITY_NAME):
        data = _read_json(f) if f.suffix == ".json" else None
        if isinstance(data, dict) and data.get("pid") is not None and _pid_alive(data["pid"], data.get("create_time")):
            reasons.append(f"{data.get('what') or 'a download'} is running")
    try:
        procs = _cmdlines()
    except Exception as e:  # noqa: BLE001
        reasons.append(f"the running processes could not be checked ({type(e).__name__})")
        procs = []
    me = os.getpid()
    seen = set()
    for pid, argv in procs:
        if pid == me:
            continue
        for i, a in enumerate(argv[:-1]):
            if a == "-m" and argv[i + 1] in MODEL_PROCESS_MODULES:
                what = argv[i + 1].split(".", 1)[1]
                if what not in seen:
                    seen.add(what)
                    reasons.append({"train": "a training process is running",
                                    "loratest": "a LoRA test process is running",
                                    "probeworker": "a probe renderer is running",
                                    "renderhelper": "a render helper is running",
                                    "intruders": "an intruder-reduction run is running"}[what] + f" (pid {pid})")
    return reasons


# ---------------------------------------------------------------- what the configs need

def _strings(value, out: list[str]) -> None:
    if isinstance(value, str):
        if value.strip():
            out.append(value.strip())
    elif isinstance(value, dict):
        for v in value.values():
            _strings(v, out)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            _strings(v, out)


ALL_LINKED = "\0every linked file"  # a value meaning: every models/linked entry (a link not resolved to its file)


def _links(value, out: list) -> None:
    """Every transformer_link string and every model-link record (a dict with a sha256 and a name) in a config."""
    if isinstance(value, dict):
        sha = str(value.get("sha256") or "").lower()
        if re.fullmatch(r"[0-9a-f]{64}", sha) and value.get("name"):
            out.append(value)
        for k, v in value.items():
            if k == "transformer_link" and isinstance(v, str) and v.strip():
                out.append(v.strip())
            else:
                _links(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _links(v, out)


def _link_values(raw: dict, models: Path) -> list[str]:
    """The models/linked files a config's links mean: a pinned link that finished downloading, through
    modellink.remembered (links.json); a model-link record, through its sha256 (modellink.local_place). A link that
    cannot be traced to its file here (unpinned, not downloaded yet) gives ALL_LINKED: every linked entry is kept."""
    found: list = []
    _links(raw, found)
    if not found:
        return []
    try:
        from . import modellink
    except Exception:  # noqa: BLE001
        return [ALL_LINKED]
    out = []
    for item in found:
        try:
            if isinstance(item, dict):
                out.append(str(modellink.local_place(item, models)))
                continue
            hit = modellink.remembered(item, models)
        except Exception:  # noqa: BLE001
            hit = None
        out.append(str(hit[1]) if hit else ALL_LINKED)
    return out


def _family_repos(fam: str) -> list[str]:
    from .config import family_named_in

    repos = [r for r in known_repo_ids() if family_named_in(r) == fam]
    if not repos:
        raise ValueError(f"no default model is known for {fam}")
    return repos


def _config_strings(cfg, models: Path | None = None) -> list[str]:
    """Every string a config holds, plus what it resolves to: its planned single-file downloads (repos), the files its
    model links mean, and the family's known repos (every one: a superset) when model_path is empty (the family
    loader's default) or when the planner refuses the config (a run of it would not start as it is; the form may be
    half way through a pick). ValueError: cannot be worked out."""
    from .config import TrainConfig

    raw = cfg if isinstance(cfg, dict) else cfg.to_dict()
    try:
        tc = cfg if isinstance(cfg, TrainConfig) else TrainConfig.from_dict(dict(raw))
        fam = tc.arch_name()
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"the config does not load: {e}") from e
    out: list[str] = []
    _strings(raw, out)
    _strings(tc.to_dict(), out)
    out += _link_values(raw, Path(models) if models is not None else MODELS_DIR)
    family_default = not (tc.model_path or "").strip()
    try:
        from .comfy_files import planned_downloads

        for _field, repo, _file in planned_downloads(tc):
            out.append(repo)
    except ValueError:
        family_default = True
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"its downloads cannot be planned: {type(e).__name__}: {e}") from e
    if family_default:
        out += _family_repos(fam)
    return out


def _queued_configs(root: Path, queue_file) -> list[tuple[str, dict]]:
    """[(label, config)] of the waiting runs, read without the queue's lock (the file is replaced whole, so a read
    sees one version): the cleaner holds the cleanup lock and must not wait on the queue's, which a start holds while
    it waits on the cleanup lock."""
    path = Path(queue_file) if queue_file is not None else root / QUEUE_NAME
    if not path.exists():
        return []
    data = _read_json(path)
    if not isinstance(data, dict):
        raise ValueError("the queue file cannot be read")
    out = []
    for e in data.get("waiting") or []:
        if not isinstance(e, dict) or not isinstance(e.get("config"), dict):
            raise ValueError("a queue entry has no config")
        out.append((f"queued run {e.get('job') or e['config'].get('job_name') or e.get('id')}", e["config"]))
    return out


def needed_reasons(configs, models_dir=None, hf_cache=None, *, root=None, queue_file=None,
                   entries: list[Entry] | None = None) -> tuple[dict[str, str], list[str]]:
    """({entry id: "needed by" text}, unresolved): what the configs (the new pick) and the queued runs need.
    unresolved: why some config's needs could not be worked out ([] when all were); nothing may be deleted then."""
    models = Path(models_dir) if models_dir is not None else MODELS_DIR
    cache = Path(hf_cache) if hf_cache is not None else _default_hf_cache()
    root = Path(root) if root is not None else models.parent
    if entries is None:
        entries = list_entries(models, cache, root=root)
    if isinstance(configs, (dict,)) or hasattr(configs, "to_dict"):
        configs = [configs]
    labelled = [("the new model", c) for c in configs or []]
    unresolved: list[str] = []
    try:
        labelled += _queued_configs(root, queue_file)
    except ValueError as e:
        unresolved.append(f"the queued runs ({e})")
    roots = [models] + ([cache] if cache is not None else [])
    needed: dict[str, str] = {}
    for label, cfg in labelled:
        try:
            values = _config_strings(cfg, models)
        except Exception as e:  # noqa: BLE001  (ValueError, or anything a broken config raises)
            unresolved.append(f"{label} ({e})")
            continue
        for e in entries:
            if e.id not in needed and _needs(e, values, root, roots):
                needed[e.id] = label
    return needed, unresolved


def needed_ids(configs, models_dir=None, hf_cache=None, *, root=None, queue_file=None) -> tuple[set[str], bool]:
    reasons, unresolved = needed_reasons(configs, models_dir, hf_cache, root=root, queue_file=queue_file)
    return set(reasons), bool(unresolved)


def _as_path(value: str, root: Path) -> Path | None:
    if "/" not in value and "\\" not in value:
        return None
    if "://" in value or "\n" in value:
        return None
    try:
        p = Path(value).expanduser()
        return p if p.is_absolute() else root / p
    except (OSError, ValueError, RuntimeError):
        return None


def _needs(e: Entry, values: list[str], root: Path, roots: list[Path]) -> bool:
    """A config value names the entry: its repo id (or models folder name) appears in it, or it is a path at or
    inside the entry, or a folder (below a models root, never the root itself) that holds the entry. Ambiguity marks
    needed: krea/Krea-2 inside krea/Krea-2-Turbo is needed too."""
    keys = []
    if e.repo_id:
        keys = [e.repo_id.lower(), e.repo_id.replace("/", "__", 1).lower(), "models--" + e.repo_id.replace("/", "--").lower()]
    entry_path = Path(e.path)
    if e.kind == "linked" and ALL_LINKED in values:
        return True
    for v in values:
        low = v.lower()
        if any(k in low for k in keys):
            return True
        p = _as_path(v, root)
        if p is None:
            continue
        if _inside(p, entry_path):
            return True
        if _inside(entry_path, p) and any(_inside(p, r) and not _inside(r, p) for r in roots):
            return True
    return False


# ---------------------------------------------------------------- the dialog's view

def checklist(configs, models_dir=None, hf_cache=None, *, root=None, queue_file=None, vast=None) -> dict:
    """The list as the dialog and the "Downloaded models" panel show it (see the module's docstring)."""
    from . import machine

    models = Path(models_dir) if models_dir is not None else MODELS_DIR
    root = Path(root) if root is not None else models.parent
    entries = list_entries(models, hf_cache, root=root)
    needed, unresolved = needed_reasons(configs, models, hf_cache, root=root, queue_file=queue_file, entries=entries)
    busy = global_busy(root)
    on_rental = (vast or machine.vast_instance)() is not None
    rows, ticked_bytes = [], 0
    unknown = ("cannot tell what " + "; ".join(unresolved) + " needs") if unresolved else ""
    for e in entries:
        d = e.to_dict()
        by = needed.get(e.id, "")
        status = f"needed by {by}" if by else e.busy or unknown
        selectable = on_rental and not by and not e.busy and not unresolved
        ticked = (selectable and not busy and not unresolved and e.known and e.kind in ("models", "hf"))
        d.update(needed_by=by, status=status, selectable=selectable, ticked=ticked)
        ticked_bytes += e.size_bytes if ticked else 0
        rows.append(d)
    return {"on_rental": on_rental, "busy": busy, "unresolved": unresolved, "entries": rows,
            "ticked_bytes": ticked_bytes}


# ---------------------------------------------------------------- the lock

def _try_lock(f) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


_held = threading.local()  # lock path -> depth, for this thread: a start inside the queue's tick holds it already


@contextlib.contextmanager
def _hold(lock_file, wait: float):
    path = Path(lock_file) if lock_file is not None else LOCK_FILE
    key = os.path.normcase(os.path.abspath(path))
    depth = getattr(_held, "depth", None)
    if depth is None:
        depth = _held.depth = {}
    if depth.get(key):
        depth[key] += 1
        try:
            yield
        finally:
            depth[key] -= 1
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")  # noqa: SIM115
    locked = False
    try:
        deadline = time.monotonic() + max(0.0, float(wait))
        while not _try_lock(f):
            if time.monotonic() >= deadline:
                raise CleanupBusy(BUSY_MESSAGE)
            time.sleep(0.1)
        locked = True
        depth[key] = 1
        try:
            yield
        finally:
            depth[key] = 0
    finally:
        if sys.platform == "win32" and locked:
            with contextlib.suppress(OSError):
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        f.close()  # releases the lock (fcntl; and on Windows whatever an unlock above missed)


def _state_file(lock_file) -> Path:
    return (Path(lock_file) if lock_file is not None else LOCK_FILE).with_suffix(".json")


@contextlib.contextmanager
def cleanup_lock(models_dir=None, *, wait: float = 0.0, lock_file=None):
    """The cleaner's hold on the install's lock (models_dir is accepted for the interface; the lock is per install,
    see the module's docstring). CleanupBusy when a start or another cleanup holds it longer than `wait`. While held,
    a small state file beside the lock says a deletion runs (cleanup_running reads it, never the lock)."""
    with _hold(lock_file, wait):
        state = _state_file(lock_file)
        _write_json(state, {"pid": os.getpid(), "create_time": _create_time(os.getpid()), "started": time.time()})
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                state.unlink()


_RENTAL: dict = {"value": None}  # this process runs on a vast.ai rental (machine.vast_instance), worked out once


def on_rental() -> bool:
    """machine.vast_instance() is not None, asked once per process (tests set _RENTAL["value"])."""
    if _RENTAL["value"] is None:
        try:
            from . import machine

            _RENTAL["value"] = machine.vast_instance() is not None
        except Exception:  # noqa: BLE001  (cannot tell: hold the lock, as on a rental)
            _RENTAL["value"] = True
    return bool(_RENTAL["value"])


@contextlib.contextmanager
def _start_hold(lock_file, wait: float):
    """The start's hold: while the lock is held by another start (or the WebUI's queue tick, which holds it for the
    whole tick) and no deletion runs, the start goes on waiting (up to AUTO_WAIT): CleanupBusy, whose text says models
    are being deleted, is raised only when a deletion really runs (cleanup_running), or after AUTO_WAIT."""
    begun = time.monotonic()
    while True:
        try:
            ctx = _hold(lock_file, min(float(wait), 1.0) if wait > 0 else 0.0)
            ctx.__enter__()
            break
        except CleanupBusy:
            waited = time.monotonic() - begun
            if (cleanup_running(lock_file) and waited >= wait) or waited >= max(float(wait), AUTO_WAIT):
                raise CleanupBusy(busy_message(lock_file)) from None
            if wait <= 0:
                time.sleep(0.1)  # (a try that does not wait: do not spin)
    try:
        yield
    finally:
        ctx.__exit__(None, None, None)


@contextlib.contextmanager
def _bounded_hold(lock_file, wait: float):
    """An interactive hold: never waits past `wait` (a click on the WebUI's event loop must not hang), then
    CleanupBusy with busy_message's text."""
    try:
        ctx = _hold(lock_file, wait)
        ctx.__enter__()
    except CleanupBusy:
        raise CleanupBusy(busy_message(lock_file)) from None
    try:
        yield
    finally:
        ctx.__exit__(None, None, None)


def start_guard(*, wait: float = INTERACTIVE_WAIT, lock_file=None, patient: bool = False):
    """Hold around a start's "check + announce" (the job / state file written, the process started): a cleanup then
    sees the start, or the start waits for the cleanup to end. CleanupBusy (its text: busy_message) after `wait`
    seconds. patient=True (automatic starts off the event loop: the agent): a start or the queue's tick holding the
    lock is waited for longer (_start_hold, up to AUTO_WAIT). Off a rental (on_rental) no deletion can ever run:
    nothing is held at all."""
    if not on_rental():
        return contextlib.nullcontext()
    return _start_hold(lock_file, wait) if patient else _bounded_hold(lock_file, wait)


def cleanup_running(lock_file=None) -> bool:
    """A deletion runs now: its state file is there and its process lives (a file left by a crash is not). Never
    touches the lock itself, so it cannot make a start's own try at the lock fail."""
    data = _read_json(_state_file(lock_file))
    return isinstance(data, dict) and data.get("pid") is not None and _pid_alive(data["pid"], data.get("create_time"))


def _create_time(pid):
    try:
        import psutil

        return psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001
        return None


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


_activity_count = [0]
_activity_lock = threading.Lock()


@contextlib.contextmanager
def activity(what: str, *, wait: float = INTERACTIVE_WAIT, lock_file=None, root=None, patient: bool = False):
    """Mark work in this process that holds or writes models (a download the WebUI runs itself): it starts under the
    lock (CleanupBusy while a deletion runs, after `wait`), and while it lasts a file in output/_model_activity says
    so; global_busy then refuses every deletion. A file left by a crash names a dead pid and is ignored."""
    if not on_rental():  # no deletion ever runs off a rental: no lock, no file
        yield
        return
    folder = (Path(root) if root is not None else ROOT) / ACTIVITY_NAME
    with _activity_lock:
        _activity_count[0] += 1
        n = _activity_count[0]
    path = folder / f"{os.getpid()}-{threading.get_ident()}-{n}.json"
    with (_start_hold(lock_file, wait) if patient else _bounded_hold(lock_file, wait)):
        _write_json(path, {"pid": os.getpid(), "create_time": _create_time(os.getpid()), "what": str(what),
                           "started": time.time()})
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            path.unlink()


# ---------------------------------------------------------------- deleting

def _safe_place(e: Entry, place: tuple[Path, Path] | None) -> str:
    """"" when the entry lies below its kind's folder (models/, models/linked/, the hub cache...) with no symbolic
    link anywhere from the top folder (models_dir or the hub cache, which may itself be a link) down to it, else why
    not."""
    if place is None:
        return "it is not inside the models folder or the download cache"
    top, below = (os.path.abspath(x) for x in place)
    p = os.path.abspath(e.path)
    if Path(p).is_symlink():
        return "it is a symbolic link"
    if not _inside(p, below) or os.path.normcase(p) == os.path.normcase(below) or not _inside(below, top):
        return "it is not inside the models folder or the download cache"
    rel = os.path.relpath(p, top)
    if os.path.normcase(os.path.realpath(p)) != os.path.normcase(os.path.join(os.path.realpath(top), rel)):
        return "a folder on its way is a symbolic link"
    return ""


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _shared_sweeper():
    """huggingface_hub's own removal of one file of the shared store: under its lock, only when nothing links to the
    file any more. A private module (nothing public deletes one repo): None when this version does not have it."""
    try:
        from huggingface_hub.utils._shared_blobs import sweep_shared_blob

        return sweep_shared_blob
    except Exception:  # noqa: BLE001
        return None


def _delete_hf(e: Entry, cache: Path, result: Result) -> None:
    """The chosen models--org--repo folder, and the files of the cache's shared store nothing else links to. Not the
    library's delete_revisions: it picks revisions by commit hash across the whole cache, so a fork sharing a commit
    would lose its files too. rmtree removes symlinks (the snapshots' links to blobs) without following them. The
    shared files' bytes are added to result.freed_bytes here: _delete_one measures the repo's own folder only."""
    shared = _shared_files(Path(e.path), cache)
    me = Path(e.path).name
    users = _shared_users(cache)
    own = {f: size for f, size in shared.items() if not users.get(f, set()) - {me}}
    sweep = _shared_sweeper() if own else None
    # before anything is removed: without its links, a shared file has no owner left. The library keeps a file whose
    # store has no marker or whose list of users (.refs) is missing.
    if own and (sweep is None or not _regular(cache / "blobs" / SHARED_MARKER)
                or not all(_regular(f.with_name(f.name + ".refs")) for f in own)):
        raise RuntimeError("its files in the cache's shared store cannot be removed from here, so nothing was deleted; "
                           "`hf cache rm` in a terminal may do it")
    try:
        shutil.rmtree(e.path)
    finally:  # also after a removal that stopped half way
        # The links decide, read again now, not only the library's .refs list: a cache that was copied can hold a
        # link the list does not name, and the library would remove that file.
        users = _shared_users(cache)
        for f, size in own.items():
            if users.get(f):
                continue
            with contextlib.suppress(Exception):
                sweep(f, cache_dir=cache)
            if not _regular(f):
                result.freed_bytes += size
    left = sum(size for f, size in own.items() if _regular(f) and not users.get(f))
    if left:
        raise RuntimeError(f"{left / 1024 ** 3:.1f} GB of its files are still in the cache's shared store; "
                           "`hf cache prune` in a terminal may remove them")


def _sent_record(e: Entry, models: Path) -> Path | None:
    """rulz_agent.py's record of a finished sent file: models/sent/.ok/<sha1 of "models/sent/<d>/<name>">.json."""
    import hashlib

    if e.kind != "sent":
        return None
    rel = "/".join(("models", "sent", *e.id.split(":", 1)[1].split("/")))
    return models / "sent" / ".ok" / (hashlib.sha1(rel.encode("utf-8")).hexdigest()[:24] + ".json")


def delete(ids, models_dir=None, hf_cache=None, needed_configs=(), *, root=None, queue_file=None, vast=None,
           wait: float = DELETE_WAIT, lock_file=None) -> Result:
    """Delete the entries with these ids (see the module's docstring). Never raises for a refusal: Result says."""
    from . import machine

    models = Path(models_dir) if models_dir is not None else MODELS_DIR
    cache = Path(hf_cache) if hf_cache is not None else _default_hf_cache()
    root = Path(root) if root is not None else models.parent
    ids = [str(i) for i in (ids or [])]
    result = Result()
    if (vast or machine.vast_instance)() is None:
        result.error = "Models are only deleted on a vast.ai rental, never on this PC."
        result.refused = [(i, result.error) for i in ids]
        return result
    places = {"models": (models, models), "linked": (models, models / "linked"), "sent": (models, models / "sent"),
              "bucket": (models, models / "bucket"), "hf": (cache, cache) if cache is not None else None}
    try:
        with cleanup_lock(models, wait=wait, lock_file=lock_file):
            busy = global_busy(root)
            if busy:
                result.error = "Nothing was deleted: " + "; ".join(busy) + "."
                result.refused = [(i, result.error) for i in ids]
                return result
            entries = {e.id: e for e in list_entries(models, cache, root=root, fresh=True)}
            needed, result.unresolved = needed_reasons(needed_configs, models, cache, root=root,
                                                       queue_file=queue_file, entries=list(entries.values()))
            if result.unresolved:
                result.error = ("Nothing was deleted: cannot tell what " + "; ".join(result.unresolved)
                                + " needs.")
                result.refused = [(i, result.error) for i in ids]
                return result
            for i in ids:
                try:  # every check and step of one entry inside this: a failure never loses the others' results
                    _delete_one(i, entries.get(i), needed, places, models, cache, root, result)
                except Exception as err:  # noqa: BLE001
                    result.failed.append((i, f"{type(err).__name__}: {err}"))
    except CleanupBusy:
        result.error = ("The trainer is busy starting a run (or another deletion runs); try again in a moment."
                        if not cleanup_running(lock_file) else "Another deletion runs now; try again in a moment.")
        result.refused = [(i, result.error) for i in ids]
    return result


def _delete_one(i: str, e: Entry | None, needed: dict, places: dict, models: Path, cache, root: Path,
                result: Result) -> None:
    if e is None:
        result.refused.append((i, "not in the list of downloaded models (gone, or never offered)"))
        return
    if i in needed:
        result.refused.append((i, f"needed by {needed[i]}"))
        return
    place = _safe_place(e, places.get(e.kind))
    if place:
        result.refused.append((i, place))
        return
    busy = global_busy(root)  # again before each: a process may have started (not through a start)
    if busy:
        result.refused.append((i, "; ".join(busy)))
        return
    _mark_busy([e], models, root, fresh=True)
    if e.busy:
        result.refused.append((i, e.busy))
        return
    parts = _entry_parts(e)
    before = sum(_measure(p, True)[0] for p in parts)
    error = ""
    try:
        if e.kind == "hf":
            _delete_hf(e, cache, result)
        else:
            for p in parts:
                _remove(p)
            record = _sent_record(e, models)
            if record is not None:
                with contextlib.suppress(OSError):
                    record.unlink()
            if e.kind in ("linked", "sent"):
                with contextlib.suppress(OSError):
                    Path(e.path).parent.rmdir()  # only when nothing else is left in it
    except Exception as err:  # noqa: BLE001
        error = f"{type(err).__name__}: {err}"
    finally:
        for p in parts:
            _forget_size(p)
    try:
        left = sum(_measure(p, True)[0] for p in parts)
        result.freed_bytes += max(0, before - left)
        if not error and any(p.exists() or p.is_symlink() for p in parts):
            error = "some files could not be removed"
    except Exception as err:  # noqa: BLE001
        error = error or f"{type(err).__name__}: {err}"
    if error:
        result.failed.append((i, error))
    else:
        result.deleted.append(i)


# ---------------------------------------------------------------- settings

def load_settings(path=None) -> dict:
    """{"ask_on_model_change": bool} (default True) from the WebUI's .rulz_settings.json, key "model_cleanup"."""
    from .notify import read_key

    data = read_key(Path(path) if path is not None else SETTINGS_FILE, SETTINGS_KEY)
    data = data if isinstance(data, dict) else {}
    ask = data.get("ask_on_model_change", True)
    return {"ask_on_model_change": ask if isinstance(ask, bool) else True}


def save_settings(data: dict, path=None) -> None:
    """Save the settings and keep every other key of the file. OSError when it cannot be written."""
    from .notify import write_key

    ask = (data or {}).get("ask_on_model_change", True)
    write_key(Path(path) if path is not None else SETTINGS_FILE, SETTINGS_KEY,
              {"ask_on_model_change": ask if isinstance(ask, bool) else True})
