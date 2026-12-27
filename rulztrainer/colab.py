"""Training on Google Colab, this PC's side: a run packed into one file for Google Drive, and its results brought back.

Colab is not reached over ssh as a vast.ai instance is. Google forbids ssh and working through a web page on a runtime
without paid compute units, and its command line tool does not run on Windows. So the run travels as a file:

    <Google Drive>/RulzTrainer/runs/<job>.rulzrun.zip     the package (pack), made here
    <Google Drive>/RulzTrainer/output/<job>/              the run's folder, kept up to date by the notebook

The notebook (scripts/colab/RulzTrainer_Colab.ipynb, its work in scripts/colab/rulz_colab.py) takes the package, trains
and copies LoRAs, pictures, logs and resume states to Drive as they appear. A session Colab ended goes on from the newest
state when the notebook is run again.

What goes into a package is told by the same rules as a send to vast.ai (scripts/vast/rulz_plan.py): the dataset folders,
the model files that are only on this PC, and the settings with their paths rewritten. A dataset from a Hugging Face zip
is downloaded by Colab itself, never packed; a password-protected one whose files changed here is refused, as it would be
written to Drive unencrypted. No token and
no password is ever put into a package: the notebook reads them from Colab's Secrets."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path

FORMAT = 1  # of run.json; rulz_colab.py refuses a newer one
SUFFIX = ".rulzrun.zip"
FOLDER = "RulzTrainer"  # in My Drive (rulz_colab.py looks there)
ID_FILE = "colab_run.json"  # in the run's folder on Drive: which package it came from
COPIED = ".colab_copied.json"  # in the run's folder here: written once a copy from Drive was whole
NOTEBOOK = ("https://colab.research.google.com/github/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/"
            "scripts/colab/RulzTrainer_Colab.ipynb")
PREFS = Path.home() / ".rulztrainer" / "colab.json"  # the folder picked last; tests point this elsewhere
FREE_DRIVE = 15e9  # bytes: what a Google account without a storage plan has
BLOCK = 4 * 1024 * 1024


class ColabError(ValueError):
    """What cannot be done, in words for the person."""


class Cancelled(Exception):
    pass


def _plan_module():
    """scripts/vast/rulz_plan.py (standard library only; it needs no vast.ai account)."""
    folder = str(Path(__file__).resolve().parents[1] / "scripts" / "vast")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import rulz_plan

    return rulz_plan


# ---------------------------------------------------------------- where Google Drive is


def drive_folders(home: Path | None = None, letters: str = "DEFGHIJKLMNOPQRSTUVWXYZ") -> list[Path]:
    """The "My Drive" folders of Google Drive for desktop on this PC (none when it is not installed or its folder has
    a name in another language: the person then picks the folder)."""
    home = home or Path.home()
    tries = [home / "My Drive", home / "Google Drive" / "My Drive"]
    if sys.platform == "win32":
        tries = [Path(f"{c}:/My Drive") for c in letters] + tries
    cloud = home / "Library" / "CloudStorage"
    try:
        tries += [p / "My Drive" for p in sorted(cloud.glob("GoogleDrive-*"))]
    except OSError:
        pass
    out = []
    for p in tries:
        try:
            if p.is_dir() and p not in out:
                out.append(p)
        except OSError:
            continue
    return out


def read_folder() -> str:
    try:
        value = json.loads(PREFS.read_text(encoding="utf-8")).get("folder")
    except (OSError, ValueError, AttributeError):
        return ""
    return value if isinstance(value, str) else ""


def save_folder(folder) -> None:
    try:
        PREFS.parent.mkdir(parents=True, exist_ok=True)
        PREFS.write_text(json.dumps({"folder": str(folder)}), encoding="utf-8")
    except OSError:
        pass  # (only a convenience: the next dialog offers the default again)


def default_folder(root: Path) -> tuple[Path, bool]:
    """(folder, whether it is in a Google Drive folder of this PC): the one picked last, else RulzTrainer in Google
    Drive for desktop, else colab_runs here (the package is then uploaded to Drive by hand)."""
    drives = drive_folders()
    saved = read_folder()
    if saved and Path(saved).is_dir():
        return Path(saved), on_drive(saved, drives)
    if drives:
        return drives[0] / FOLDER, True
    return Path(root) / "colab_runs", False


def on_drive(folder, drives: list[Path] | None = None) -> bool:
    """Whether the folder is exactly where the notebook looks (RulzTrainer in a My Drive folder)."""
    drives = drive_folders() if drives is None else drives
    here = os.path.normcase(os.path.abspath(str(folder)))
    return any(here == os.path.normcase(os.path.abspath(str(d / FOLDER))) for d in drives)


def check_folder(text: str) -> Path:
    """A typed folder as an absolute path. ColabError when it cannot be used."""
    text = (text or "").strip()
    if not text:
        raise ColabError("Pick the folder the run is saved in.")
    if _plan_module().network_text(text):  # (opening one can hand this PC's sign-in to that computer)
        raise ColabError("A network folder cannot be used here.")
    p = Path(text).expanduser()
    if not p.is_absolute():
        raise ColabError("Type the whole path of the folder.")
    if p.exists() and not p.is_dir():
        raise ColabError(f"{p} is a file, not a folder.")
    if not p.exists() and not p.parent.is_dir():
        raise ColabError(f"The folder {p.parent} does not exist.")
    if any(os.path.normcase(os.path.abspath(str(p))) == os.path.normcase(os.path.abspath(str(d))) for d in drive_folders()):
        return p / FOLDER  # My Drive itself was picked: the notebook looks in RulzTrainer
    return p


# ---------------------------------------------------------------- what a run needs


def resumable(config: dict) -> bool:
    """Whether a run that Colab cut off can go on (the trainer keeps no states of a race or a full fine-tune)."""
    if _plan_module().racing(config) or config.get("finetune"):
        return False
    return bool(config.get("save_state", True)) and bool(config.get("save_state_every") or config.get("save_every"))


def _colab_words(text) -> str:
    text = str(text)
    for old, new in (("The instance", "Colab"), ("the instance", "Colab"), ("instance folder", "Colab's folder")):
        text = text.replace(old, new)
    return text


def plan(config: dict, root: Path, datasets_root: Path | None = None):
    """rulz_plan.SendPlan of the run for one Colab GPU. A model link stays in the settings: the trainer on Colab
    downloads the file itself, as it does here."""
    rp = _plan_module()
    config = dict(config)
    lost = ""
    if config.get("body_score") in ("smplx", "smplx_ratio"):  # its model is never downloaded: the one here goes along
        from . import bodyshape

        models = Path(root) / (config.get("models_dir") or "models")
        found = bodyshape.find_nlf(str(config.get("nlf_model") or ""), models)
        if found is not None:
            config["nlf_model"] = str(found)
        else:
            lost = "The body score needs NLF's model file, which is not on this PC: the run trains without body scores."
    link = str(config.get("transformer_link") or "").strip()
    problem = ""
    if link:
        from . import modellink

        problem = modellink.link_problem(config)
        config["transformer_link"] = ""
    out = rp.plan_send(config, Path(root), 1, datasets_root=datasets_root, drive=False)
    if link:
        from . import modellink

        out.config["transformer_link"] = modellink.strip_token(link)
        if problem:
            out.blockers.append({"key": "transformer_link", "path": "", "reason": problem})
    out.blockers += _opened_zips(out, Path(datasets_root or Path(root) / "datasets"))
    out.notes = [_colab_words(n) for n in out.notes] + ([lost] if lost else [])
    for row in out.changes:
        row["reason"] = _colab_words(row["reason"])
    return out


def _opened_zips(p, datasets: Path) -> list[dict]:
    """A blocker for each dataset out of a password-protected zip that would be packed as plain pictures: a Hugging Face
    one because its files changed here since it was unpacked, one in Google Drive always (Colab does not get its
    zip)."""
    from . import hfzip

    try:
        locked = {str(s["name"]): "its files changed since the password-protected zip was unpacked, so they would lie "
                                  "on Google Drive unencrypted. Upload the zip again, or unpack it again"
                  for s in hfzip.list_sources(datasets) if s.get("has_password") and s.get("changed_here")}
    except (OSError, ValueError):
        locked = {}
    locked.update({str(s["name"]): "its zip in Google Drive has a password, and its files would lie there unencrypted "
                                   "beside it. Use Send to vast.ai, or a copy of the folder as a dataset of its own"
                   for s in _plan_module().drive_zips(datasets, digests=False) if s.get("encrypted")})
    out = []
    for name, why in sorted(locked.items()):
        folder = (datasets / name).resolve()
        for d in p.datasets:
            paths = [d["path"]] if d["kind"] == "folder" else [f["path"] for f in d["files"]] if d["kind"] == "files" else []
            if any(Path(x).resolve() == folder or folder in Path(x).resolve().parents for x in paths):
                out.append({"key": "datasets", "path": str(folder), "reason": why})
                break
    return out


def warnings(config: dict, p) -> list[str]:
    """What a person should know before packing this run."""
    out = []
    if not resumable(config):
        if _plan_module().racing(config) or config.get("finetune"):
            out.append("A race or a full fine-tune keeps no resume state: if Colab ends the session, it starts again "
                       "from the beginning.")
        else:
            out.append("This run saves no training states: if Colab ends the session, it starts again from the "
                       "beginning. Switch on Save training state, with a save every few hundred steps.")
    if p.total_bytes > FREE_DRIVE * 0.6:
        out.append(f"The package is about {p.total_bytes / 1e9:.1f} GB. Google Drive is 15 GB without a storage plan, "
                   "and the results need room too.")
    return out


def default_choice(entry: dict) -> str:
    return "standard" if entry.get("standard") else "include"


def _dest(entry: dict) -> str:
    """models/sent/<12 hex>/<name> of a model file or folder in the package (rulz_plan.remote_ok's shape)."""
    import re

    path = Path(entry["path"])
    name = re.sub(r"[^A-Za-z0-9._+-]+", "_", path.name).lstrip(".")[-120:].lstrip(".") or "file"
    return f"models/sent/{hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:12]}/{name}"


def _walk(folder: Path):
    """(file, its path below folder) without hidden files and folders, as rulz_plan counts them."""
    def fail(e):
        raise e
    for base, dirs, names in os.walk(folder, onerror=fail):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if not name.startswith("."):
                p = Path(base) / name
                yield p, p.relative_to(folder).as_posix()


def _entries(p, choices: dict) -> tuple[list[tuple[Path, str]], dict]:
    """([(file here, name in the package)], rulz_plan.apply's choices)."""
    out, applied = [], {}
    for d in p.datasets:
        if d["kind"] == "folder":
            out += [(f, f"datasets/{d['name']}/{rel}") for f, rel in _walk(Path(d["path"]))]
        elif d["kind"] == "files":
            out += [(Path(f["path"]), f"datasets/{d['name']}/{f['name']}") for f in d["files"]]
    for i, e in enumerate(p.files):
        how = choices.get(f"f{i}") or default_choice(e)
        if how == "standard":
            if not e.get("standard"):
                raise ColabError(f"There is no standard file for {Path(e['path']).name}.")
            applied[e["path"]] = {"how": "standard"}
            continue
        if how != "include":
            raise ColabError(f"Choose how {Path(e['path']).name} gets to Colab.")
        dest, src = _dest(e), Path(e["path"])
        applied[e["path"]] = {"how": "upload", "remote": dest}
        out += [(f, f"{dest}/{rel}") for f, rel in _walk(src)] if src.is_dir() else [(src, dest)]
    return out, applied


def free_name(job: str, folder: Path, *outputs: Path) -> str:
    """The job name, or its next free one (job_001, ...) when a package, a run on Drive or a run here has it."""
    def taken(name):
        return any(p.exists() for p in (folder / "runs" / (name + SUFFIX), folder / "output" / name,
                                       *(o / name for o in outputs)))
    if not taken(job):
        return job
    n = 1
    while taken(f"{job}_{n:03d}"):
        n += 1
    return f"{job}_{n:03d}"


def pack(config: dict, root: Path, folder: Path, choices: dict | None = None, version: str = "",
         datasets_root: Path | None = None, progress=None, cancel=None) -> dict:
    """Write the run's package into <folder>/runs and answer {"path", "job", "bytes", "id"}. progress(bytes done,
    total); cancel() -> True ends it (Cancelled) and leaves nothing behind. ColabError says what is wrong."""
    root, folder = Path(root), Path(folder)
    p = plan(config, root, datasets_root)
    if p.blockers:
        b = p.blockers[0]
        raise ColabError(f"{b['key']}: {b['reason']}" + (f" ({b['path']})" if b["path"] else ""))
    job = str(config.get("job_name") or "").strip()
    if not job or job in (".", "..") or any(c in job for c in '/\\:*?"<>|') or any(ord(c) < 32 for c in job):
        raise ColabError("The run's name cannot be a folder name. Change it on the Train page.")
    from .config import TrainConfig

    try:
        files, applied = _entries(p, choices or {})
        out = _plan_module().apply(p, applied)
        job = free_name(job, folder, root / str(config.get("output_dir") or "output"), root / "output")
        out["job_name"] = job
        settings = TrainConfig.from_dict(out).to_yaml()
        total = sum(f.stat().st_size for f, _ in files)
    except ColabError:
        raise
    except (OSError, ValueError, TypeError) as e:
        raise ColabError(f"The run could not be packed: {e}") from None
    runs = folder / "runs"
    try:
        runs.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(runs).free
    except OSError as e:
        raise ColabError(f"The folder {runs} cannot be used: {e.strerror or e}") from None
    if free < total + 64 * 1024 * 1024:
        raise ColabError(f"There is not enough room in {runs}: the package needs {total / 1e9:.1f} GB, "
                         f"{free / 1e9:.1f} GB are free.")
    ident = uuid.uuid4().hex
    info = {"format": FORMAT, "id": ident, "job": job, "version": version, "created": time.time(),
            "resumable": resumable(out),
            "zips": [{"name": d["name"], **{k: d["source"][k] for k in ("repo_type", "repo_id", "path", "commit",
                                                                       "sha256", "size")}}
                     for d in p.datasets if d["kind"] == "hf_zip"]}
    target = runs / (job + SUFFIX)
    part = runs / f".{ident}.part"
    done = 0
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            z.writestr("run.json", json.dumps(info, indent=1))
            z.writestr("config.yaml", settings)
            for src, name in files:
                with open(src, "rb") as r, z.open(zipfile.ZipInfo(name), "w", force_zip64=True) as w:
                    while True:
                        if cancel is not None and cancel():
                            raise Cancelled
                        block = r.read(BLOCK)
                        if not block:
                            break
                        w.write(block)
                        done += len(block)
                        if progress is not None:
                            progress(done, total)
        os.replace(part, target)
    except OSError as e:
        raise ColabError(f"The package could not be written: {e.strerror or e}") from None
    finally:
        part.unlink(missing_ok=True)
    return {"path": str(target), "job": job, "bytes": target.stat().st_size, "id": ident}


# ---------------------------------------------------------------- results


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _whole(value) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value \
        and abs(value) < 1e12 else 0


def results(folder: Path, output: Path) -> list[dict]:
    """The runs the notebook saved in <folder>/output, newest first: {"job", "step", "total", "state", "updated",
    "here" (all of it as it is on Drive now was brought back), "blocked" (another run here has the name)}. state: done,
    error or unfinished."""
    rows = []
    try:
        found = [p for p in (Path(folder) / "output").iterdir() if p.is_dir() and (p / ID_FILE).is_file()]
    except OSError:
        return []
    for p in found:
        st, mine = _json(p / "status.json"), _json(p / ID_FILE)
        here = output / p.name
        same = here.is_dir() and _json(here / ID_FILE).get("id") == mine.get("id")
        rows.append({"job": p.name, "step": _whole(st.get("step")), "total": _whole(st.get("total")),
                     "state": "error" if st.get("error") else "done" if st.get("done") else "unfinished",
                     "updated": float(_whole(mine.get("saved"))),
                     "here": same and _json(here / COPIED) == {"id": mine.get("id"), "saved": mine.get("saved")},
                     "blocked": here.exists() and not same})
    return sorted(rows, key=lambda r: r["updated"], reverse=True)


def bring_back(folder: Path, job: str, output: Path, progress=None, cancel=None) -> Path:
    """Copy a run's folder from <folder>/output/<job> into this PC's output folder. Files already here at their size
    and time stay; a folder of another run with that name is never touched."""
    row = next((r for r in results(folder, output) if r["job"] == job), None)
    if row is None:
        raise ColabError(f"There is no run {job} in {Path(folder) / 'output'}.")
    if row["blocked"]:
        raise ColabError(f"Another run on this PC is already called {job}. Rename or remove that folder first.")
    src, dest = Path(folder) / "output" / job, Path(output) / job
    for name in ("status.json", "train.log"):  # the trainer writes both at once when the run is continued here
        try:
            newer = (dest / name).stat().st_mtime - (src / name).stat().st_mtime > 2
        except OSError:
            continue
        if newer:
            raise ColabError(f"{job} was trained further on this PC, so it is not written over. Rename its folder in "
                             "output first to copy the one from Drive too.")
    mark = {k: _json(src / ID_FILE).get(k) for k in ("id", "saved")}
    try:
        files = [(f, rel, f.stat()) for f, rel in _walk(src)]
        # the file that says whose folder this is goes first: a copy that was cut off is then gone on with
        files.sort(key=lambda x: x[1] != ID_FILE)
        total, done = sum(st.st_size for _, _, st in files), 0
        need = sum(st.st_size for _, rel, st in files if not (dest / rel).is_file())
        Path(output).mkdir(parents=True, exist_ok=True)
        if need > shutil.disk_usage(output).free:
            raise ColabError(f"There is not enough room on this PC: the run needs {need / 1e9:.1f} GB.")
        (dest / COPIED).unlink(missing_ok=True)
        for f, rel, st in files:
            if cancel is not None and cancel():
                raise Cancelled
            to = dest / rel
            old = to.stat() if to.is_file() else None
            if old is None or old.st_size != st.st_size or abs(old.st_mtime - st.st_mtime) > 2:
                to.parent.mkdir(parents=True, exist_ok=True)
                tmp = to.with_name(to.name + ".part")
                try:
                    shutil.copy2(f, tmp)
                    os.replace(tmp, to)
                finally:
                    tmp.unlink(missing_ok=True)
            done += st.st_size
            if progress is not None:
                progress(done, total)
        (dest / COPIED).write_text(json.dumps(mark), encoding="utf-8")
    except OSError as e:
        raise ColabError(f"The run could not be copied: {e.strerror or e}") from None
    return dest


# ---------------------------------------------------------------- one task at a time, for the pages


class Task:
    """Packing or bringing back, on a thread of its own; the page asks for view()."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state: dict = {"state": "idle"}

    def view(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _set(self, **fields) -> None:
        with self._lock:
            self._state.update(fields)

    def cancel(self) -> None:
        self._stop.set()

    def start(self, kind: str, job: str, work) -> bool:
        """work(progress, cancel) -> fields of the finished state. False while another task goes."""
        with self._lock:
            if self._state["state"] == "going":
                return False
            self._stop = stop = threading.Event()
            self._state = {"state": "going", "kind": kind, "job": job, "done": 0, "total": 0}

        def body():
            try:
                fields = work(lambda done, total: self._set(done=done, total=total), stop.is_set)
                self._set(state="done", **fields)
            except Cancelled:
                self._set(state="cancelled")
            except ColabError as e:
                self._set(state="failed", error=str(e))
            except Exception as e:  # noqa: BLE001 - the page must hear of it
                self._set(state="failed", error=f"It did not work ({type(e).__name__}).")
        threading.Thread(target=body, daemon=True, name="rulz-colab").start()
        return True


TASK = Task()  # shared by the classic page and the new UI
