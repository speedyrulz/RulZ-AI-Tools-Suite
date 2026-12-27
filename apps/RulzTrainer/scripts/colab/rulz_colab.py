"""Training a RulZ AI Trainer run on Google Colab: what the notebook RulzTrainer_Colab.ipynb calls.

    <My Drive>/RulzTrainer/runs/<job>.rulzrun.zip    a run packed by RulZ AI Trainer on your PC (rulztrainer/colab.py)
    <My Drive>/RulzTrainer/output/<job>/             the run's folder, copied here while it trains

train() unpacks the package on Colab's own disk, starts the trainer as a program of its own and copies LoRAs, pictures,
logs and the newest resume state to Drive every few minutes. Colab ends sessions; run the notebook again and the run goes
on from the newest state on Drive. Training never writes to Drive itself: a slow or full Drive cannot stop it.

It works from notebook cells alone (no ssh, no web page), as Google asks of runtimes without paid compute units.
Runs in the notebook's kernel, from the trainer's folder; standard library only, and the repo's own light modules."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FORMAT = 1  # as rulztrainer/colab.py
SUFFIX = ".rulzrun.zip"
FOLDER = "RulzTrainer"
ID_FILE = "colab_run.json"
UNPACKED = ".colab_package.json"  # in ROOT: the package that lies unpacked on this machine
PID_FILE = ".colab_trainer.pid"
SYNC_EVERY = 120.0  # seconds between copies to Drive
LOOK_EVERY = 5.0
SAY_EVERY = 60.0  # seconds between progress lines (at least)
OLD_STATE_KEPT = 600.0  # seconds an older resume state stays on Drive after a newer whole one was copied
SETTLED = 3.0  # seconds a file must have been left alone before it is copied
STOP_WAIT = 600.0  # seconds a stopped run gets to save
STATE_RE = re.compile(r"state_(\d+)$")
DRIVE_FULL = 28  # errno.ENOSPC


class Problem(Exception):
    """What went wrong, in words for the person."""


class Unsaved(Problem):
    """Files of a run are only on this machine: the session must stay."""


def say(text: str) -> None:
    print(text, flush=True)


def read_json(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------- the machine


def gpu() -> dict:
    """{"name", "gb"} of the GPU, or Problem when the runtime has none."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
        name, mib = out[0].rsplit(",", 1)
        found = {"name": name.strip(), "gb": float(mib) / 1024}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        raise Problem("This runtime has no GPU. In the menu pick Runtime > Change runtime type, choose a GPU, then "
                      "Run all again.") from None
    say(f"GPU: {found['name']}, {found['gb']:.0f} GB")
    if "T4" in found["name"].split():
        say("  A T4 is the slowest GPU here and has no bf16 of its own. If your plan offers an L4 or A100, pick that "
            "under Runtime > Change runtime type.")
    return found


# ---------------------------------------------------------------- the package


def packages(base: Path) -> list[Path]:
    """The packages in <base>/runs, newest first."""
    try:
        found = [p for p in (Path(base) / "runs").iterdir() if p.name.endswith(SUFFIX) and not p.name.startswith(".")]
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []


def pick_package(base: Path, name: str = "") -> Path:
    found = packages(base)
    if not found:
        raise Problem(f"No run was found in {Path(base) / 'runs'}. In RulZ AI Trainer on your PC press Google Colab on the "
                      f"Train page, and make sure the file has finished uploading to Google Drive ({FOLDER}/runs).")
    name = (name or "").strip()
    if not name:
        return found[0]
    want = name[: -len(SUFFIX)] if name.endswith(SUFFIX) else name
    for p in found:
        if p.name[: -len(SUFFIX)] == want:
            return p
    raise Problem(f"There is no run called {want}. In {FOLDER}/runs: "
                  + ", ".join(p.name[: -len(SUFFIX)] for p in found))


def read_info(z: zipfile.ZipFile) -> dict:
    try:
        info = json.loads(z.read("run.json"))
        job = info["job"]
        ok = isinstance(info["format"], int) and isinstance(info["id"], str) and re.fullmatch(r"[0-9a-f]{32}", info["id"])
        ok = ok and plain_name(job) and "config.yaml" in z.namelist()
    except (KeyError, ValueError, TypeError):
        ok = False
    if not ok:
        raise Problem("This file is not a run packed by RulZ AI Trainer.")
    if info["format"] > FORMAT:
        raise Problem("This run was packed by a newer RulZ AI Trainer. Open the notebook from the app again, then "
                      "Runtime > Disconnect and delete runtime, and Run all.")
    zip_rows(info)
    return info


def safe_parts(name: str) -> list[str] | None:
    """The parts of a relative path that stays in its folder, else None."""
    if not isinstance(name, str) or not name or "\\" in name or any(ord(c) < 32 for c in name):
        return None
    parts = name.split("/")
    return None if any(p in ("", ".", "..") for p in parts) else parts


def plain_name(name) -> bool:
    """One folder name and nothing else: no path, no "..", no drive letter."""
    return safe_parts(name) == [name] and not re.match(r"[A-Za-z]:", name)


def zip_rows(info: dict) -> list[dict]:
    """run.json's Hugging Face zip datasets, or Problem when one is not as the app writes it. A dataset's name becomes
    a folder that is deleted and written anew, so it must not lead anywhere else."""
    rows = info.get("zips") or []
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise Problem("The package's list of Hugging Face datasets is damaged. Pack the run again on your PC.")
    for row in rows:
        if not plain_name(row.get("name")):
            raise Problem(f"The package names a dataset that is not a plain folder name: {row.get('name')!r}. Nothing "
                          "was deleted or downloaded. Pack the run again on your PC.")
        if not all(isinstance(row.get(k), str) for k in ("repo_type", "repo_id", "path", "commit", "sha256")):
            raise Problem(f"The package does not say where the dataset {row['name']} comes from. Pack the run again on "
                          "your PC.")
    return rows


def unpack(package: Path, root: Path) -> dict:
    """Put the package's datasets and model files below root (its config.yaml goes to the run's folder later). A
    package that already lies there is not unpacked again. Answers its run.json."""
    try:
        with zipfile.ZipFile(package) as z:
            info = read_info(z)
            if read_json(root / UNPACKED).get("id") == info["id"]:
                return info
            rows = [i for i in z.infolist() if i.filename not in ("run.json", "config.yaml")]
            for i in rows:
                parts = safe_parts(i.filename)
                if parts is None or len(parts) < 3 or parts[0] not in ("datasets", "models") \
                        or (parts[0] == "models" and parts[1] != "sent"):
                    raise Problem(f"The package holds a file that does not belong in it: {i.filename!r}.")
            total = sum(i.file_size for i in rows)
            if total > shutil.disk_usage(root).free:
                raise Problem(f"The run's files need {total / 1e9:.1f} GB and Colab's disk has "
                              f"{shutil.disk_usage(root).free / 1e9:.1f} GB free.")
            say(f"Unpacking {package.name} ({total / 1e9:.2f} GB) ...")
            (root / UNPACKED).unlink(missing_ok=True)  # until this one lies here whole, none does
            # an earlier package's dataset of the same name must not mix with this one's
            for name in sorted({i.filename.split("/")[1] for i in rows if i.filename.startswith("datasets/")}):
                shutil.rmtree(root / "datasets" / name, ignore_errors=True)
            for i in rows:
                to = root.joinpath(*i.filename.split("/"))
                to.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as r, open(to, "wb") as w:
                    shutil.copyfileobj(r, w, 4 * 1024 * 1024)
            (root / UNPACKED).write_text(json.dumps({"id": info["id"]}), encoding="utf-8")
            return info
    except zipfile.BadZipFile:
        raise Problem(f"{package.name} is damaged or has not finished uploading to Google Drive. Wait for the upload, "
                      "then run this again.") from None
    except OSError as e:
        raise Problem(f"The run could not be read from Google Drive: {e.strerror or e}. Run this again.") from None


def fetch_zips(info: dict, root: Path, password: str = "") -> None:
    """Download the run's Hugging Face zip datasets, each at the version the PC checked."""
    zips = zip_rows(info)
    if not zips:
        return
    from rulztrainer import hfzip

    datasets = root / "datasets"
    for row in zips:  # all of them before the first is touched; a link there could still lead out of the folder
        if (datasets / row["name"]).resolve().parent != datasets.resolve():
            raise Problem(f"The dataset folder {row['name']} leads out of {datasets}. Nothing was deleted or downloaded.")
    for row in zips:
        name, sha = row["name"], row["sha256"].lower()
        folder = datasets / name
        try:
            there = (folder / hfzip.UPLOAD_MARK).read_text(encoding="utf-8").strip()
        except OSError:
            there = ""
        if there == f"hfzip:{sha}":
            continue
        shutil.rmtree(folder, ignore_errors=True)
        say(f"Downloading the dataset {name} from Hugging Face ...")
        link = hfzip.resolve_url(row["repo_type"], row["repo_id"], row["commit"], row["path"])
        said = [0.0]

        def progress(text, _fraction):
            if time.time() - said[0] > 20:
                said[0] = time.time()
                say(f"  {text}")
        try:
            if any(s["name"] == name for s in hfzip.list_sources(datasets, digests=False)):
                hfzip.remove_source(name, datasets)
            source = hfzip.add_source(link, name, password, datasets)
            if str(source.get("sha256") or "").lower() != sha:
                raise Problem(f"The zip of {name} on Hugging Face is not the one this run was packed with.")
            hfzip.fetch_here(name, datasets, progress=progress)
        except ValueError as e:
            raise Problem(f"The dataset {name} could not be downloaded: {e} (Colab's Secrets, the key icon on the left: "
                          "HF_TOKEN for a private repository, RULZ_ZIP_PASSWORD for a zip with a password.)") from None
        finally:
            if password and hfzip.PASSWORDS.is_file():  # it is not needed again on this machine
                hfzip.PASSWORDS.unlink()


# ---------------------------------------------------------------- Drive


def is_state(folder: Path) -> bool:
    """A whole resume state (a file emptied by forget() does not count)."""
    try:
        return all((folder / n).stat().st_size > 0 for n in ("train_state.pt", "lora.safetensors"))
    except OSError:
        return False


def newest_state(run_dir: Path) -> Path | None:
    found = [p for p in Path(run_dir).glob("state_*") if STATE_RE.fullmatch(p.name) and is_state(p)]
    return max(found, key=lambda p: int(STATE_RE.fullmatch(p.name)[1])) if found else None


def copy_file(src: Path, dest: Path) -> None:
    """Whole or not at all, with the time of the source."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        shutil.copyfile(src, part)
        if part.stat().st_size != src.stat().st_size:
            raise OSError(f"{src.name} changed while it was copied")
        try:
            shutil.copystat(src, part)
        except OSError:  # (a mount that keeps no times: the copy itself is whole)
            pass
        if dest.is_file() and dest.stat().st_size > 1024 * 1024:
            forget(dest)  # (a best LoRA is written anew again and again: each old one would fill Drive's trash)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def live(rel: str) -> bool:
    """A file the trainer writes again and again while it runs: it never lies still, so what it holds now is copied."""
    return rel == "status.json" or rel.endswith((".log", ".jsonl"))


def copy_now(src: Path, dest: Path) -> None:
    """What the file holds at this moment (status.json is replaced whole, a log only grows)."""
    data = src.read_bytes()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        part.write_bytes(data)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def forget(path: Path) -> None:
    """Delete a file on Drive. Drive moves it to the trash, which counts against the storage: emptied first, it takes
    none there."""
    try:
        with open(path, "wb"):
            pass
        path.unlink()
    except OSError:
        pass


class Mirror:
    """Keeps <drive> like the run's folder <local>: new and changed files are copied, files the trainer deleted go
    from Drive too (rolling checkpoints). A resume state goes only once a newer whole one has been on Drive for a while:
    the mount uploads in the background, and a session cut before that is done must still find the older one. The status
    of an ended run is copied last, and only when all else is there: on Drive it says that the run is complete."""

    def __init__(self, local: Path, drive: Path, info: dict):
        self.local, self.drive, self.info = Path(local), Path(drive), info
        self.seen: dict[str, tuple] = {}
        self.whole: dict[str, float] = {}  # state folder: when it was first seen whole on Drive
        self.problem = ""

    def _listing(self) -> dict[str, tuple]:
        out = {}
        for base, dirs, names in os.walk(self.local):
            here = Path(base)
            if here == self.local:  # a state is copied once it is whole (train_state.pt is written last)
                dirs[:] = [d for d in dirs if not STATE_RE.fullmatch(d) or is_state(here / d)]
            for name in names:
                if name.endswith((".tmp", ".part")) or name in ("STOP", ID_FILE):
                    continue
                p = here / name
                try:
                    st = p.stat()
                except OSError:
                    continue
                out[p.relative_to(self.local).as_posix()] = (st.st_size, st.st_mtime_ns)
        return out

    def adopt(self) -> None:
        """What lies on Drive already (just restored from there, or copied by an earlier run of the cell) is not copied
        again."""
        for rel, (size, mtime) in self._listing().items():
            try:
                st = (self.drive / rel).stat()
            except OSError:
                continue
            if st.st_size == size and abs(st.st_mtime - mtime / 1e9) < 2:
                self.seen[rel] = (size, mtime)

    def sync(self, final: bool = False) -> bool:
        """One round. False (and .problem) when something could not be copied; the next round tries it again."""
        self.problem = ""
        now, files = time.time(), self._listing()
        # small files first, so that a full Drive still gets the logs; a state's train_state.pt last of all
        ended = bool(read_json(self.local / "status.json").get("done"))
        order = sorted(files, key=lambda r: (r == "status.json" and ended, r.endswith("train_state.pt"), files[r][0]))
        for rel in order:
            size, mtime = files[rel]
            if self.seen.get(rel) == files[rel] or (not final and not live(rel) and now - mtime / 1e9 < SETTLED):
                continue
            if rel == "status.json" and ended and (not final or self.problem):
                continue
            try:
                (copy_now if live(rel) else copy_file)(self.local / rel, self.drive / rel)
                self.seen[rel] = files[rel]
            except FileNotFoundError:
                if (self.local / rel).exists():
                    self.problem = f"{rel}: Google Drive is not reachable"
            except OSError as e:
                self.problem = "Google Drive is full" if e.errno == DRIVE_FULL else f"{rel}: {e.strerror or e}"
        try:
            self._tidy(files)
        except OSError as e:  # the mount answers an I/O error now and then: the next round tries again
            self.problem = self.problem or str(e.strerror or e)
        if not self.problem:
            try:
                self.drive.mkdir(parents=True, exist_ok=True)
                part = self.drive / (ID_FILE + ".part")  # (never half written: it says whose folder this is)
                part.write_text(json.dumps(
                    {"id": self.info["id"], "job": self.info["job"], "saved": int(time.time())}), encoding="utf-8")
                os.replace(part, self.drive / ID_FILE)
            except OSError as e:
                self.problem = str(e.strerror or e)
        return not self.problem

    def _tidy(self, files: dict) -> None:
        now = time.time()
        there = {p.name for p in self.drive.glob("state_*") if STATE_RE.fullmatch(p.name) and is_state(p)}
        self.whole = {n: self.whole.get(n, now) for n in there}
        safe = [int(STATE_RE.fullmatch(n)[1]) for n, since in self.whole.items() if now - since >= OLD_STATE_KEPT]
        for rel in [r for r in self.seen if r not in files and not (self.local / r).exists()]:
            top = rel.split("/", 1)[0]
            if STATE_RE.fullmatch(top):
                continue
            forget(self.drive / rel)
            del self.seen[rel]
        for folder in list(self.drive.glob("state_*")) if safe else ():
            m = STATE_RE.fullmatch(folder.name)
            if not m or int(m[1]) >= max(safe) or (self.local / folder.name).exists():
                continue
            for p in sorted(folder.rglob("*"), key=lambda p: p.name != "train_state.pt"):  # it is not whole from here on
                if p.is_file():
                    forget(p)
            shutil.rmtree(folder, ignore_errors=True)
            self.seen = {r: v for r, v in self.seen.items() if not r.startswith(folder.name + "/")}


def restore(drive: Path, local: Path) -> None:
    """The run's folder from Drive onto this machine (all of it: probes and pictures belong to the resumed run)."""
    for src in sorted(p for p in drive.rglob("*") if p.is_file() and not p.name.endswith(".part")):
        rel = src.relative_to(drive)
        if STATE_RE.fullmatch(rel.parts[0]) and not is_state(drive / rel.parts[0]):
            continue
        copy_file(src, local / rel)


def set_aside(folder: Path) -> Path:
    n = 0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    while True:
        to = folder.with_name(f"{folder.name}_replaced_{stamp}" + (f"_{n}" if n else ""))
        if not to.exists():
            folder.rename(to)
            return to
        n += 1


# ---------------------------------------------------------------- the run


def alive(pid: int) -> bool:
    """Whether that pid is a trainer still running (a zombie child is not)."""
    try:
        # our own child: collected here once it ended (its cmdline can still read empty right after the start)
        return os.waitpid(pid, os.WNOHANG)[0] == 0
    except OSError:  # started by a kernel that was restarted since
        pass
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return b"rulztrainer.train" in cmd


def running(root: Path) -> dict | None:
    """The training this machine runs now ({"pid", "id", "job"}), if any."""
    rec = read_json(root / PID_FILE)
    return rec if isinstance(rec.get("pid"), int) and alive(rec["pid"]) else None


def start(root: Path, run_dir: Path, info: dict, resume: Path | None) -> int:
    """Start the trainer on the run's config.yaml, as the WebUI does. Answers its pid."""
    from rulztrainer import jobs_train

    if resume is not None:
        problem = jobs_train.keep_earlier_logs(run_dir)  # the first session's logs stay beside the new ones
        if problem:
            raise Problem(problem)
    for stale in ("status.json", "STOP", "RACE_DROP", "RACE_PICK", "SAVE_NOW", "SAMPLE_NOW"):
        (run_dir / stale).unlink(missing_ok=True)
    (run_dir / "train.log").write_text("", encoding="utf-8")
    cmd = [sys.executable, "-m", "rulztrainer.train", "--config", str(run_dir / "config.yaml")]
    if resume is not None:
        cmd += ["--set", "resume_state=" + json.dumps(resume.relative_to(root).as_posix())]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    env.pop("MPLBACKEND", None)  # the notebook's inline backend does not exist in a program of its own
    env.pop("RULZ_ZIP_PASSWORD", None)
    with open(run_dir / "console.log", "wb") as console:
        proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=console, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    (root / PID_FILE).write_text(json.dumps({"pid": proc.pid, "id": info["id"], "job": info["job"]}), encoding="utf-8")
    return proc.pid


def clock(seconds) -> str:
    s = int(seconds)
    return f"{s // 3600} h {s % 3600 // 60:02d} min" if s >= 3600 else f"{s // 60} min" if s >= 60 else f"{s} s"


def status_line(st: dict) -> str:
    step, total, stage = st.get("step") or 0, st.get("total") or 0, str(st.get("stage") or "starting")
    bits = [stage]
    if stage == "training" and total:
        bits = [f"step {step} of {total}"]
        loss = st.get("avg_loss", st.get("loss"))
        if isinstance(loss, (int, float)):
            bits.append(f"loss {loss:.4f}")
        if isinstance(st.get("eta"), (int, float)) and st["eta"] > 0:
            bits.append(f"{clock(st['eta'])} left")
    return ", ".join(bits)


def tail(path: Path, lines: int = 40) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 64 * 1024))
            return "\n".join(f.read().decode("utf-8", "replace").splitlines()[-lines:])
    except OSError:
        return ""


def follow(pid: int, run_dir: Path, mirror: Mirror, sync_every: float) -> None:
    """Print progress and copy to Drive until the trainer ends. Stopping the cell once stops the run after its step
    (it saves); stopping it again only leaves the cell."""
    said, line, synced, warned, stop_at = 0.0, "", time.time(), "", None
    while alive(pid):
        try:
            now = time.time()
            if stop_at is not None:
                (run_dir / "STOP").touch()  # again and again: a trainer that is still loading removes an older one
            text = status_line(read_json(run_dir / "status.json"))
            if (text != line and now - said >= 15) or now - said >= SAY_EVERY:
                say(f"{time.strftime('%H:%M:%S')}  {text}")
                said, line = now, text
            if now - synced >= sync_every:
                if not mirror.sync() and mirror.problem != warned:
                    say(f"Not everything could be copied to Google Drive ({mirror.problem}). Training goes on and the "
                        "copy is tried again.")
                warned, synced = mirror.problem, time.time()
            if stop_at is not None and now - stop_at > STOP_WAIT:
                say("The run did not stop in time. Its newest saved state is kept.")
                return
            time.sleep(LOOK_EVERY)
        except KeyboardInterrupt:
            if stop_at is not None:
                raise
            stop_at = time.time()
            (run_dir / "STOP").touch()
            say("Stopping: the run saves after its current step, then everything is copied to Google Drive. Please wait.")


def train(drive: str | Path, run: str = "", sync_minutes: float = SYNC_EVERY / 60, root: Path = ROOT) -> dict:
    """The whole of it. drive: the mounted My Drive folder; run: a run's name ("" is the newest package). Answers
    {"job", "state": "done" | "stopped" | "failed", "saved": everything is on Drive, "folder", "running": the trainer
    still goes (it did not stop in time)}."""
    if not Path(drive).is_dir():
        raise Problem("Google Drive is not connected. Run cell 1 again, then this cell.")
    root, base = Path(root), Path(drive) / FOLDER
    os.chdir(root)  # the settings' paths are relative to the trainer's folder
    every = max(30.0, float(sync_minutes) * 60)
    going = running(root)
    if going is not None:  # this cell was run again while the trainer goes on
        info = {"id": going["id"], "job": going["job"]}
        want = (run or "").strip().removesuffix(SUFFIX)
        if want and want != info["job"]:
            raise Problem(f"{info['job']} is still training on this machine. Stop it first, or wait until it is done.")
        say(f"{info['job']} is still training: following it.")
        run_dir, saved = root / "output" / info["job"], base / "output" / info["job"]
        mirror = Mirror(run_dir, saved, info)
        mirror.adopt()
        pid = going["pid"]
    else:
        left = unsaved(root, base)
        if left is not None:
            return left
        package = pick_package(base, run)
        info = unpack(package, root)
        say(f"Run: {info['job']}")
        fetch_zips(info, root, os.environ.get("RULZ_ZIP_PASSWORD", ""))
        run_dir, saved = root / "output" / info["job"], base / "output" / info["job"]
        mirror = Mirror(run_dir, saved, info)
        try:
            resume = prepare(package, run_dir, saved, mirror, info)
        except Unsaved as e:
            say(str(e))
            return {"job": info["job"], "state": "failed", "saved": False, "folder": str(saved), "running": False}
        except OSError as e:
            raise Problem(f"Google Drive could not be read ({e.strerror or e}). Run this cell again.") from None
        if resume is False:
            say(f"{info['job']} is already finished: its files are in Google Drive, {FOLDER}/output/{info['job']}.")
            return {"job": info["job"], "state": "done", "saved": True, "folder": str(saved), "running": False}
        if not mirror.sync(final=True):
            raise Problem(f"Google Drive cannot be written ({mirror.problem}). Free some space (empty its trash too), then "
                          "run this again.")
        pid = start(root, run_dir, info, resume)
        say("Training has started. The first minutes go to downloading the model.")
    follow(pid, run_dir, mirror, every)
    return finish(run_dir, saved, mirror, info, pid)


def rescue(run_dir: Path, saved: Path, mirror: Mirror) -> None:
    """What an earlier try left on this machine and Drive could not take then goes there now, before anything here is
    removed. Not when another session has gone further on Drive since."""
    here, there = newest_state(run_dir), newest_state(saved)
    if there is not None and (here is None or int(here.name[6:]) < int(there.name[6:])):
        return
    mirror.adopt()
    if not mirror.sync(final=True):
        raise Unsaved(f"The files of the last try are not all on Google Drive ({mirror.problem}). Free some space "
                      f"(empty Drive's trash too) and run this cell again before you disconnect: they are still on "
                      f"this machine, in {run_dir}.")


def unsaved(root: Path, base: Path) -> dict | None:
    """The run this machine trained last, brought to Drive before another one is started: the answer of train() when
    that fails, else None."""
    rec = read_json(root / PID_FILE)
    job, ident = str(rec.get("job") or ""), rec.get("id")
    run_dir, saved = root / "output" / job, base / "output" / job
    if not job or not ident or read_json(run_dir / ID_FILE).get("id") != ident:
        return None
    try:
        if not (saved / ID_FILE).is_file() or other_run(saved, {"id": ident}):  # taken away or replaced on Drive
            return None
        rescue(run_dir, saved, Mirror(run_dir, saved, {"id": ident, "job": job}))
    except (Unsaved, OSError) as e:
        say(f"{job}: {e}")
        return {"job": job, "state": "failed", "saved": False, "folder": str(saved), "running": False}
    return None


def other_run(saved: Path, info: dict) -> bool:
    """Whether the folder on Drive is another run's. One whose id cannot be told is this run's when it holds a state."""
    if not saved.is_dir() or not any(saved.iterdir()):
        return False
    try:
        rec = json.loads((saved / ID_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return True
    except ValueError:
        rec = {}
    ident = rec.get("id") if isinstance(rec, dict) else None
    return ident != info["id"] if ident else newest_state(saved) is None


def prepare(package: Path, run_dir: Path, saved: Path, mirror: Mirror, info: dict):
    """The run's folder on this machine, ready to start: the state to go on from, None to start at the beginning, or
    False when the run is already done."""
    if other_run(saved, info):
        say(f"Another run called {info['job']} is on Drive: it is kept as {set_aside(saved).name}.")
    if read_json(run_dir / ID_FILE).get("id") == info["id"]:
        rescue(run_dir, saved, mirror)
    st = read_json(saved / "status.json")
    total, step = st.get("total") or 0, st.get("step") or 0
    if st.get("done") and not st.get("error") and st.get("stage") == "finished" and not (
            total and step < total and stopped(saved)):
        return False
    resume = None
    here, there = newest_state(run_dir), newest_state(saved)
    if read_json(run_dir / ID_FILE).get("id") != info["id"]:
        here = None
    if here is not None and (there is None or int(here.name[6:]) >= int(there.name[6:])):
        resume = here  # the same machine: what is here is at least as new
    else:
        shutil.rmtree(run_dir, ignore_errors=True)
        if there is not None:
            say(f"Fetching the run's files from Google Drive (it goes on from step {int(there.name[6:])}) ...")
            restore(saved, run_dir)
            resume = newest_state(run_dir)
        elif st and any(saved.rglob("*.safetensors")):
            say(f"The earlier try saved no resume state, so the run starts at the beginning. What it left is kept as "
                f"{set_aside(saved).name}.")
        elif st:
            say("The earlier try had saved nothing yet, so the run starts at the beginning.")
            shutil.rmtree(saved, ignore_errors=True)
    mirror.adopt()
    run_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(package) as z:
        (run_dir / "config.yaml").write_bytes(z.read("config.yaml"))
    (run_dir / ID_FILE).write_text(json.dumps({"id": info["id"], "job": info["job"]}), encoding="utf-8")
    if resume is not None:
        say(f"Going on from step {int(resume.name[6:])}.")
    return resume


def stopped(run_dir: Path) -> bool:
    """The run ended because it was asked to (a finished run that early stopping ended is done)."""
    from rulztrainer import jobs_train

    return jobs_train.stop_seen(run_dir) is not None


def finish(run_dir: Path, saved: Path, mirror: Mirror, info: dict, pid: int) -> dict:
    st = read_json(run_dir / "status.json")
    say("Copying everything to Google Drive ...")
    ok = False
    for _ in range(3):
        ok = mirror.sync(final=True)
        if ok:
            break
        time.sleep(min(LOOK_EVERY, 5.0))
    short = bool(st.get("total")) and (st.get("step") or 0) < st["total"]
    going = alive(pid)
    if going:
        state = "stopped"
    elif st.get("done") and not st.get("error"):
        state = "stopped" if short and stopped(run_dir) else "done"
    else:
        state = "failed"
    if state == "failed":
        say("\nThe training failed" + (f": {str(st['error']).strip().splitlines()[0]}" if str(st.get("error") or "").strip()
                                       else ".") + "\nThe end of its log:\n" + tail(run_dir / "console.log"))
    elif going:
        say("The run has NOT stopped yet and still uses the GPU. Run this cell again to follow it.")
    elif state == "stopped":
        say("The run was stopped. Run this cell again to go on from its newest state. To end the session, run cell 4 first.")
    else:
        say("The run is finished.")
    where = f"{FOLDER}/output/{info['job']}"
    say(f"Its files are in Google Drive, {where}." if ok else
        f"NOT everything reached Google Drive ({mirror.problem}). Free some space (empty Drive's trash too) and run this "
        f"cell again before you disconnect: the files are still on this machine, in {run_dir}.")
    return {"job": info["job"], "state": state, "saved": ok, "folder": str(saved), "running": going}
