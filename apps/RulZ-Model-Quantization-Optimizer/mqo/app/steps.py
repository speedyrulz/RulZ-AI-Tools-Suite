"""What a job is doing now: its steps, how long each took, how far a copy is, and whether the rest fits its limits.

Standard library only, like the rest of the app. A :class:`Tracker` reads the job's log as it grows and notes when the
app first saw each step, because the log has no times itself. What it knows is kept next to the log: ``steps.json``, and
``log_times.txt`` with one ``<bytes> <time>`` line per look, for the times in front of the log's lines. Nothing here
decides anything about a job; a log from before the ``[mqo] step:`` lines (docs/CONTRACTS.md) gives fewer steps.
"""

from __future__ import annotations

import bisect
import json
import os
import re
import time
from pathlib import Path

REMOTE = ("vast", "instance")
REMOTE_SOURCES = ("hf:", "hf-bucket:", "civitai:", "http://", "https://")
DEFAULT_HOURS = 4  # vast.max_hours when the job does not say
CHUNK = 1024 * 1024
GAP_S = 30  # after a longer pause (the app was closed) nobody knows when the new lines came
SPEED_S = 90  # the speed is the one of this last stretch
SAVE_S = 10

# In the order they happen. A job has some of them.
STEPS = {
    "start": "Starting",
    "offer": "Checking the job",
    "machine": "Waiting for the machine",
    "connect": "Connecting",
    "upload": "Uploading files",
    "install": "Installing",
    "download": "Downloading model files",
    "calibrate": "Calibrating",
    "outputs": "Model-output test",
    "measure": "Measuring layers",
    "blocks": "Block-removal test",
    "compare": "Comparing models",
    "build": "Building the model",
    "verify": "Verifying",
    "copy": "Copying results",
    "delete": "Deleting the machine",
}
ORDER = list(STEPS)
TEXT = {
    "start": "The program is starting and checks the job.",
    "machine": "The machine is rented and starts up. It costs money from now on.",
    "connect": "Connecting to the machine.",
    "install": "The machine installs ComfyUI and what the job needs.",
    "calibrate": "Making test images with the unchanged model and recording what each layer does.",
    "outputs": "Trying the smaller formats on parts of the model and comparing what the model puts out.",
    "measure": "Working out how much each format changes each layer.",
    "blocks": "Leaving out blocks of the model to see which ones matter least.",
    "compare": "Making the same test images with each model.",
    "build": "Writing the new model file.",
    "verify": "Making the same test images with the new model and comparing them.",
    "copy": "Copying the results to this PC.",
    "delete": "Deleting the rented machine, so that it stops costing money.",
}

STEP = "[mqo] step: "
_LINES = (
    (re.compile(r"to upload: (\d+) file\(s\), (\d+) bytes"), "to_upload"),
    (re.compile(r"waiting for the machine(?:: (.*))?$"), "machine"),
    (re.compile(r"connecting$"), "connect"),
    (re.compile(r"upload (\d+)/(\d+) (.*) (\d+)/(\d+) bytes$"), "upload"),
    (re.compile(r"installing$"), "install"),
    (re.compile(r"downloading model files$"), "download"),
    (re.compile(r"testing$"), "calibrate"),
    (re.compile(r"testing (\d+)/(\d+) evaluations$"), "outputs"),
    (re.compile(r"the machine answers; nothing new from the job for (\d+) minutes"), "quiet"),
    (re.compile(r"copying results$"), "copy"),
    (re.compile(r"copy (results|models) (\d+)/(\d+|\?) bytes$"), "copied"),
    (re.compile(r"deleting the machine$"), "delete"),
    (re.compile(r"the machine is deleted$"), "deleted"),
)
# Lines that were there before the step lines, and what they say about where the job is.
_OTHER = (
    (re.compile(r"^Vast instance \d+ created"), "machine"),
    (re.compile(r"^Run folder on your instance: "), "connect"),
    (re.compile(r"^\[mqo\] (\d+ quantizable layers|calibration run |timing run)"), "calibrate"),
    (re.compile(r"^\[mqo\] model-output test"), "outputs"),
    (re.compile(r"^\[mqo\] block-removal test"), "blocks"),
    (re.compile(r"^\[mqo\] compare "), "compare"),
    (re.compile(r"^\[mqo\] (wrote .*\.safetensors|uploaded )"), "build"),
    (re.compile(r"^\[mqo\] verify "), "verify"),
)
_WORDS = {"starting": "install", "running": "download", "complete": "copy"}  # the machine's own status words
_MEASURED = re.compile(r"^\[mqo\] measured (\d+)/(\d+) layers")
_ESTIMATE = re.compile(r"^(?:Offer|Your instance) \S+: .+?/hour; estimate ([\d.]+) hours")


def step_line(line: str):
    """``(what, match)`` of a ``[mqo] step:`` line, else ``None``."""
    if line.startswith(STEP):
        for rx, what in _LINES:
            m = rx.match(line, len(STEP))
            if m:
                return what, m
    return None


def _on(block) -> bool:
    return isinstance(block, dict) and bool(block.get("enabled"))


def plan_for(command: str, target: str, job: dict | None) -> list[str]:
    """The steps a job will have, as far as its file says; [] for a command that is one step."""
    job = job if isinstance(job, dict) else {}
    if command == "run":
        work = ["calibrate", "measure"]
        if _on((job.get("measure") or {}).get("sensitivity") if isinstance(job.get("measure"), dict) else None):
            work.append("outputs")
        if job.get("build") or job.get("recipe"):
            work.append("build")
        if job.get("recipe"):
            work.append("verify")
        if job.get("compare"):
            work = ["compare"]
    elif command in ("calibrate", "measure"):
        work = [command]
    elif command in ("build", "verify"):
        work = [command]
    elif command == "depth":
        work = ["blocks"]
    else:
        return []
    compare = job.get("compare") if isinstance(job.get("compare"), dict) else {}
    listed = [x for key in (job.get("extra_files"), job.get("input_files"), compare.get("models"))
              if isinstance(key, list) for x in key]
    sources = [x.get("source") for x in [job.get("model"), *listed] if isinstance(x, dict)]
    if command != "measure" and any(isinstance(s, str) and s.startswith(REMOTE_SOURCES) for s in sources):
        work.append("download")
    if command == "run" and target in REMOTE:
        work += ["offer", "connect", "install", "copy"] + (["machine", "delete"] if target == "vast" else [])
    else:
        work.append("start")
    return [key for key in ORDER if key in work]


def limit_hours(job: dict | None) -> float:
    """``vast.max_hours`` of a job, or what the engine uses without it."""
    vast = job.get("vast") if isinstance(job, dict) else None
    value = vast.get("max_hours") if isinstance(vast, dict) else None
    return float(value) if type(value) in (int, float) and value > 0 else DEFAULT_HOURS


def _hours_text(seconds: float) -> str:
    if seconds < 90:
        return "about 1 minute"
    if seconds < 5400:
        return f"about {round(seconds / 60)} minutes"
    return f"about {seconds / 3600:.1f} hours"


class Tracker:
    """Follows one job's log. ``folder`` is the job's folder of the app; with ``None`` nothing is written."""

    def __init__(self, folder: Path | None, target: str, plan: list[str] | None, *, started: float | None = None):
        self.folder, self.remote, self.target = folder, target in REMOTE, target
        self.plan = [key for key in plan if key in STEPS] if plan else ["offer" if self.remote else "start"]
        self.offset, self.read_at = 0, started
        self.now = self.plan[0] if self.plan else "start"
        self.seen: dict[str, float | None] = {self.now: started}
        self.to_upload = 0
        self.sizes: dict[str, int] = {}
        self.move: dict | None = None   # the copy that runs: {kind, name, n, files, done, size, samples}
        self.count: dict | None = None  # {key, done, total, samples}
        self.quiet, self.said, self.estimate = 0, "", None
        self.deleted = False
        self.times: list[tuple[int, float | None]] = []
        self.saved = 0.0
        if folder is not None:
            self._load()

    # --- what is kept ---
    _KEPT = ("offset", "read_at", "now", "seen", "to_upload", "sizes", "move", "count", "quiet", "said", "estimate", "deleted")

    def _load(self) -> None:
        try:
            for line in (self.folder / "log_times.txt").read_text(encoding="ascii").splitlines():
                end, _, at = line.partition(" ")
                if int(end) > (self.times[-1][0] if self.times else 0):
                    self.times.append((int(end), float(at) if at != "-" else None))
        except (OSError, ValueError):
            pass
        try:
            kept = json.loads((self.folder / "steps.json").read_text(encoding="utf-8"))
            if kept["now"] in STEPS and isinstance(kept["seen"], dict):
                for key in self._KEPT:
                    setattr(self, key, kept[key])
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _save(self) -> None:
        if self.folder is None:
            return
        path = self.folder / "steps.json"
        try:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({key: getattr(self, key) for key in self._KEPT}), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass  # only the times of the steps would be lost

    # --- reading ---
    def read(self, log: Path, at: float | None = None) -> None:
        """Read what is new in the log. ``at`` is now; the lines get that time if the last look was not long ago."""
        at = time.time() if at is None else at
        known = at if self.read_at is not None and at - self.read_at <= GAP_S else None
        before, start = self.now, self.offset
        try:
            with open(log, "rb") as f:
                f.seek(self.offset)
                while True:
                    raw = f.read(CHUNK)
                    cut = raw.rfind(b"\n") + 1
                    if not cut and len(raw) < CHUNK:  # nothing, or a line that is still being written
                        break
                    raw = raw[:cut or len(raw)]
                    self.feed(raw.decode("utf-8", "replace"), known)
                    self.offset += len(raw)
                    f.seek(self.offset)
        except OSError:
            return
        self.read_at = at
        if self.offset == start:
            return
        if self.offset > (self.times[-1][0] if self.times else 0):
            self.times.append((self.offset, known))
            if self.folder is not None:
                try:
                    with open(self.folder / "log_times.txt", "a", encoding="ascii") as f:
                        f.write(f"{self.offset} {'-' if known is None else round(known, 1)}\n")
                except OSError:
                    pass
        if self.now != before or at - self.saved >= SAVE_S:
            self.saved = at
            self._save()

    def feed(self, text: str, at: float | None) -> None:
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            found = step_line(line)
            if found:
                self._step(*found, at)
                continue
            self.quiet = 0
            if self.remote and line in _WORDS:
                key = _WORDS[line]
                if key == "download" and key not in self.plan:
                    key = next((k for k in self.plan if ORDER.index(k) > ORDER.index("download")), "calibrate")
                self._go(key, at)
                continue
            m = _MEASURED.match(line)
            if m:
                self._go("measure", at)
                self._count("measure", int(m.group(1)), int(m.group(2)), at)
                if m.group(1) == m.group(2) and "build" in self.plan:
                    self._go("build", at)
                continue
            m = _ESTIMATE.match(line)
            if m and self.estimate is None and self.remote:
                self.estimate = float(m.group(1))
                continue
            for rx, key in _OTHER:
                if rx.match(line):
                    self._go(key, at)
                    break

    def _go(self, key: str, at: float | None) -> bool:
        """The job is at this step. A log repeats lines and a machine's log comes late, so it never goes back."""
        if ORDER.index(key) < ORDER.index(self.now):
            return False
        if key != self.now:
            self.now = key
            self.seen[key] = at
            self.said, self.quiet = "", 0
        return True

    def _step(self, what: str, m, at: float | None) -> None:
        if what == "quiet":
            self.quiet = int(m.group(1))
            return
        self.quiet = 0
        if what == "deleted":
            self.deleted = self.now == "delete"
        elif what == "to_upload":
            self.to_upload = int(m.group(2))
        elif what == "upload":
            n, files, name, done, size = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
            if self._go("upload", at):
                self.sizes[str(n)] = size
                before = sum(v for k, v in self.sizes.items() if int(k) < n)
                self._moved("upload", name, before + done, max(self.to_upload, before + size), at, n=n, files=files)
        elif what == "copied":
            if self._go("copy", at):
                size = m.group(3)
                self._moved("copy", m.group(1), int(m.group(2)), None if size == "?" else int(size), at)
        elif self._go(what, at):
            if what == "machine":
                self.said = m.group(1) or self.said
            if what == "outputs":
                self._count("outputs", int(m.group(1)), int(m.group(2)), at)

    @staticmethod
    def _sample(old: dict | None, value: int, at: float | None) -> list:
        samples = list(old["samples"]) if old else []
        if at is None:
            return []
        while len(samples) > 1 and samples[1][0] <= at - SPEED_S:
            samples.pop(0)
        if samples and samples[-1][0] == at:
            samples.pop()
        return [*samples, [at, value]]

    def _moved(self, kind: str, name: str, done: int, size: int | None, at, **more) -> None:
        old = self.move if self.move and self.move["kind"] == kind and (kind == "upload" or self.move["name"] == name) else None
        self.move = {"kind": kind, "name": name, "done": done, "size": size, "samples": self._sample(old, done, at), **more}

    def _count(self, key: str, done: int, total: int, at) -> None:
        old = self.count if self.count and self.count["key"] == key and self.count["total"] == total else None
        self.count = {"key": key, "done": done, "total": total, "samples": self._sample(old, done, at)}

    # --- what the page shows ---
    @staticmethod
    def _speed(samples: list, least_s: float) -> float | None:
        """Per second, over the last samples; None while too little is known."""
        if len(samples) < 2:
            return None
        (t0, v0), (t1, v1) = samples[0], samples[-1]
        return (v1 - v0) / (t1 - t0) if t1 - t0 >= least_s and v1 > v0 else None

    def _bar(self) -> dict | None:
        if self.move and self.move["kind"] == self.now:
            bar = {k: self.move.get(k) for k in ("name", "n", "files", "done", "size")}
            speed = self._speed(self.move["samples"], 5)
            bar.update(unit="bytes", speed=speed)
            if speed and bar["size"] is not None:
                bar["left_s"] = max(0, bar["size"] - bar["done"]) / speed
            return bar
        if self.count and self.count["key"] == self.now:
            bar = {"unit": "steps", "done": self.count["done"], "size": self.count["total"]}
            speed = self._speed(self.count["samples"], 30)
            if speed:
                bar["left_s"] = max(0, bar["size"] - bar["done"]) / speed
            return bar
        return None

    def _sentence(self, bar: dict | None) -> str:
        if self.now == "offer":
            text = ("Checking the job's files and looking for a machine on vast.ai. Nothing is rented yet."
                    if self.target == "vast" else "Checking the job's files and your instance.")
        elif self.now == "upload":
            which = f" (file {bar['n']} of {bar['files']})" if bar and (bar.get("files") or 0) > 1 else ""
            text = f"Copying {bar['name'] if bar else 'your files'}{which} from this PC to the machine, which costs money meanwhile."
        elif self.now == "download":
            text = ("The machine downloads the model files." if self.remote else
                    "Getting the model files. Files that are on this PC already are not downloaded again.")
        else:
            text = TEXT[self.now]
        if self.now == "machine" and self.said:
            text += f" vast.ai says: {self.said}"
        if self.quiet and self.now != "copy":
            text += f" The machine still answers, but nothing new came from the job for {self.quiet} minutes."
        return text

    def _fits(self, bar: dict | None, left_s: float) -> str | None:
        """A warning when what is left to do takes longer than what is left of the limits. Only from a measured speed."""
        if not bar or bar.get("left_s") is None or self.now not in ("upload", "outputs", "measure"):
            return None
        rest = bar["left_s"]
        has = "The job has reached its limits." if left_s <= 0 else f"The job's limits leave {_hours_text(left_s)}."
        if self.now == "upload":
            if rest > left_s:
                return (f"The upload alone needs {_hours_text(rest)} more. {has} It will be stopped before it is finished: "
                        "stop it and raise the limits, or use a model that the machine can download.")
            if self.estimate and rest + self.estimate * 3600 > left_s:
                return (f"This may not fit the job's limits: the upload needs {_hours_text(rest)} more and the work after it "
                        f"{_hours_text(self.estimate * 3600)} by the app's careful estimate. {has}")
        elif rest > left_s:
            return f"This step alone needs {_hours_text(rest)} more at the present speed. {has} It will be stopped before it is finished."
        return None

    def view(self, *, active: bool, succeeded: bool, ended: float | None, at: float | None = None, hours: float | None = None,
             rate: float | None = None, usd: float | None = None) -> dict:
        """The steps with their state (``done``, ``now``, ``todo``, ``stopped``, ``missed``) and seconds; for a job that
        runs also a sentence, the bar, and time and cost against its limits."""
        at = time.time() if at is None else at
        here = ORDER.index(self.now)
        planned = {*self.plan, "upload"} if self.to_upload else self.plan  # what goes up is known before the machine is
        shown = [k for k in ORDER if k in self.seen or (k in planned and ORDER.index(k) > here and not succeeded)]
        rows = []
        for i, key in enumerate(shown):
            start = self.seen.get(key)
            took = None
            if ORDER.index(key) > here:
                state = "todo" if active else "missed"
            else:
                following = shown[i + 1] if key != self.now else None
                end = self.seen.get(following) if following else at if active else ended
                took = max(0, end - start) if start is not None and end is not None else None
                state = "done" if key != self.now or succeeded else "now" if active else "stopped"
                if key == "delete" and self.deleted:
                    state = "done"
                elif following == "delete" and not succeeded and (not active or "copy" not in self.seen):
                    state = "stopped"  # a rental is deleted after a failure too: the step before it did not get done
            rows.append({"key": key, "title": STEPS[key], "state": state, "took": took})
        out: dict = {"list": rows}
        if not active:
            return out
        bar = self._bar()
        out.update(text=self._sentence(bar), bar=bar)
        begun = self.seen.get("machine") if self.target == "vast" else self.seen.get("connect")
        if self.remote and hours and begun is not None:
            most = min(hours, usd / rate) if usd and rate else hours  # whichever limit comes first ends the job
            used = max(0, at - begun)
            out["limits"] = {"used_s": used, "limit_s": most * 3600, "used_usd": used / 3600 * rate if rate else None,
                             "limit_usd": usd, "by_cost": bool(usd and rate and usd / rate < hours)}
            out["warning"] = self._fits(bar, most * 3600 - used)
        return out

    def line_times(self, start: int, raw: bytes) -> list[float | None]:
        """When the app first saw each line of ``raw``, which begins at byte ``start`` of the log."""
        ends = [end for end, _ in self.times]
        out, at = [], start
        for line in raw.split(b"\n")[:None if raw and not raw.endswith(b"\n") else -1]:
            i = bisect.bisect_right(ends, at)
            out.append(self.times[i][1] if i < len(ends) else None)
            at += len(line) + 1
        return out
