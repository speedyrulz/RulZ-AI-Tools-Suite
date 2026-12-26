"""What the tests of the Trainer's job command share (tests/test_trainer_jobs_*.py): a Home per test with a temporary
Trainer folder holding the pretend trainer and LoRA test (fake_app), the result of a step before, and the command run
as a real program (`python -m rulztrainer.jobs`) with sitecustomize.py's changes (RTJ_TEST)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
sys.path.insert(0, str(APP))
from rulztrainer import rulz_job as rj  # noqa: E402

WIN = sys.platform == "win32"
NO_WINDOW = 0x08000000 if WIN else 0
CARD = "GPU-00000000-0000-0000-0000-000000000001"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def picture(size: int, mark: str = "") -> bytes:
    """A real small PNG (the dataset check reads its size); `mark` at its end tells the pretend face finder."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (size, size), (size % 255, 80, 120)).save(buf, format="PNG")
    return buf.getvalue() + mark.encode()


def breaks_away() -> bool:
    """A program may break away from the job object here (some CI services forbid it): the training is started so."""
    if not WIN:
        return False
    probe = ("import sys; sys.path.insert(0, sys.argv[1]); from rulztrainer import rulz_job as rj; rj._tie()\n"
             "try:\n p = rj.spawn_detached([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
             "except rj.JobError:\n sys.exit(5)\nrj.end_program(p)\n")
    return subprocess.run([sys.executable, "-c", probe, str(APP)], capture_output=True, timeout=60,
                          creationflags=NO_WINDOW).returncode == 0


def sleeper(seconds: float = 120) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"], creationflags=NO_WINDOW)


def until(what, seconds: float = 30.0, why: str = "waited too long"):
    end = time.monotonic() + seconds
    while True:
        got = what()
        if got:
            return got
        assert time.monotonic() < end, why
        time.sleep(0.05)


class Home:
    def __init__(self, root: Path):
        self.root = root
        self.app = root / "app"
        shutil.copytree(HERE / "fake_app", self.app, ignore=shutil.ignore_patterns("__pycache__"))
        (self.app / "output").mkdir()
        self.out = root / "out"
        self.log = root / "starts.log"
        self.counter = root / "placed.txt"
        self.started: list[subprocess.Popen] = []
        self.n = 0

    # -- the step before
    def caption_step(self, pictures: dict, captions: dict, left_out=()) -> Path:
        """A caption step's result: pictures {id: (name, bytes)}, captions {id: text, or None for none}."""
        folder = self.root / "caption"
        folder.mkdir()
        items = []
        for pid, (name, data) in pictures.items():
            (folder / name).write_bytes(data)
            item = {"id": pid, "state": "done", "file": name, "sha256": sha(data), "from": pid}
            text = captions.get(pid)
            if text is not None:
                (folder / f"{pid}.txt").write_bytes(text.encode())
                item["caption"] = {"file": f"{pid}.txt", "sha256": sha(text.encode()),
                                   "problems": ["It is short."] if len(text) < 8 else []}
            else:
                item["caption"] = {"file": f"{pid}.txt", "sha256": sha(b""), "problems": []}
                (folder / f"{pid}.txt").write_bytes(b"")
            items.append(item)
        for pid in left_out:
            items.append({"id": pid, "state": "left-out", "from": pid, "reason": "No face was found."})
        self._result(folder, "caption", items, {})
        return folder

    def check_step(self, n: int = 4) -> Path:
        folder = self.root / "check"
        folder.mkdir()
        items = []
        for k in range(1, n + 1):
            pid, data, text = f"{k:04d}", picture(40 + k), f"mira_v1, photo {k}".encode()
            (folder / f"{pid}.png").write_bytes(data)
            (folder / f"{pid}.txt").write_bytes(text)
            items.append({"id": pid, "state": "done", "file": f"{pid}.png", "sha256": sha(data), "from": pid,
                          "caption": {"file": f"{pid}.txt", "sha256": sha(text), "problems": []}})
        self._result(folder, "dataset-check", items, {"verdict": "ok", "reasons": []})
        return folder

    def train_step(self, trigger: str = "mira_v1") -> Path:
        folder = self.root / "train"
        folder.mkdir()
        items = []
        for sid, name in (("step-000002", "mira_v1_000002.safetensors"), ("final", "mira_v1.safetensors")):
            data = f"lora {sid}".encode()
            (folder / name).write_bytes(data)
            items.append({"id": sid, "state": "done", "file": name, "sha256": sha(data), "from": None})
        cfg = f"job_name: mira_v1\ntrigger_word: {trigger}\nsample_prompts:\n- a photo of {trigger}\n".encode()
        (folder / "config.yaml").write_bytes(cfg)
        self._result(folder, "train", items, {"best": None, "config": {"file": "config.yaml", "sha256": sha(cfg)}})
        return folder

    @staticmethod
    def _result(folder: Path, kind: str, items: list, summary: dict) -> None:
        r = {"contract": 1, "kind": kind, "version": "1.0.0", "items": items, "summary": summary}
        assert rj.result_ok(r), r
        (folder / "result.json").write_text(json.dumps(r), encoding="utf-8")

    # -- requests
    def request(self, kind: str, source, settings: dict, leave=(), captions=None, name=None, where=None) -> Path:
        r = {"contract": 1, "kind": kind, "workflow": "2026-12-20-mira_v1",
             "input": source if source in (None, "later") else {"folder": str(source), "leaveOut": list(leave),
                                                               "captions": captions or {}},
             "where": where or {"place": "this-pc", "gpu": None if kind in ("dataset-check", "rental-end") else CARD},
             "settings": settings}
        path = self.root / (name or f"request-{kind}.json")
        path.write_text(json.dumps(r), encoding="utf-8")
        return path

    def train_request(self, value=None, name="mira_v1", **kw) -> Path:
        value = {"steps": 6, "save_every": 2} if value is None else value
        return self.request("train", kw.pop("source", None) or self.check_step(),
                            {"config": {"name": "Character", "value": value}, "name": name, "trigger": "mira_v1"}, **kw)

    # -- the command
    def start(self, verb: str, kind: str, request: Path | None = None, test: dict | None = None, env: dict | None = None,
              out: Path | None = None) -> tuple[subprocess.Popen, int]:
        n = self.n
        self.n += 1
        args = [verb, "--kind", kind] + (["--request", str(request)] if request else [])
        if verb == "run":
            args += ["--out", str(out or self.out), "--watch-stdin"]
        cfg = {"root": str(self.app), **(test or {})}
        e = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE), str(APP)]), "RTJ_TEST": json.dumps(cfg),
             "RTJ_FAKE_LOG": str(self.log), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
             "RULZ_VAST_HOME": str(self.root / "vast"), "RULZ_VAST_MACHINES_FILE": str(self.root / "vast-machines.json"),
             **(env or {})}
        e.pop("CUDA_VISIBLE_DEVICES", None)
        p = subprocess.Popen([sys.executable, "-m", "rulztrainer.jobs", *args], cwd=str(APP), env=e,
                             stdin=subprocess.PIPE, stdout=open(self.root / f"stdout{n}.txt", "wb"),
                             stderr=open(self.root / f"stderr{n}.txt", "wb"), creationflags=NO_WINDOW)
        self.started.append(p)
        return p, n

    def events(self, n: int) -> list[dict]:
        """The command's lines so far (a line still being written is left for later); nothing else may be there."""
        raw = (self.root / f"stdout{n}.txt").read_bytes()
        lines = raw.split(b"\n")[:-1]
        found = [rj.line_ok(x.rstrip(b"\r")) for x in lines if x.strip()]
        assert None not in found, raw
        return found

    def end(self, p: subprocess.Popen, n: int, timeout: float = 60) -> tuple[int, list[dict], str]:
        code = p.wait(timeout)
        return code, self.events(n), (self.root / f"stderr{n}.txt").read_text(encoding="utf-8", errors="replace")

    def run(self, verb, kind, request=None, test=None, env=None, timeout=60, out=None):
        return self.end(*self.start(verb, kind, request, test, env, out), timeout=timeout)

    def seen(self, n: int, event: str, **match) -> dict | None:
        for e in self.events(n):
            if e["event"] == event and all(e.get(k) == v or (isinstance(v, str) and v in str(e.get(k)))
                                           for k, v in match.items()):
                return e
        return None

    # -- what happened
    def starts(self) -> list[str]:
        return [x for x in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []

    def job(self) -> dict | None:
        try:
            return json.loads((self.out / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def result(self) -> dict:
        r = json.loads((self.out / "result.json").read_text(encoding="utf-8"))
        assert rj.result_ok(r), r
        return r

    def trainings(self) -> list:
        """The pretend trainings of this home that run now."""
        return rj.find_programs("rulztrainer.train", str(self.app.resolve()))

    def cleanup(self) -> None:
        for p in self.started:
            if p.poll() is None:
                p.kill()
        for p in self.trainings():
            rj.end_program(p)


def run_all(scenarios: dict, base: Path, workers: int = 14) -> dict:
    """Runs every scenario (a function of a Home) side by side; answers {name: the exception or None}."""
    took = {}

    def one(name, fn):
        home = Home(base / name)
        t = time.monotonic()
        try:
            fn(home)
        finally:
            took[name] = round(time.monotonic() - t, 1)
            home.cleanup()

    with ThreadPoolExecutor(workers) as ex:
        futures = {name: ex.submit(one, name, fn) for name, fn in scenarios.items()}
        found = {name: f.exception() for name, f in futures.items()}
    print("seconds per scenario:", dict(sorted(took.items(), key=lambda x: -x[1])))
    return found

