"""Automatic test when a run ends: a normal Test LoRAs test of its best, final and newest saves, before the next queued
run starts. One switch for every run on this PC (off by default), in .rulz_settings.json.

This module decides what is tested and keeps which tests wait (output/_autotests.json, so a restarted WebUI goes on
where it was); webui's queue loop starts and watches them. No torch and no GPU here. The first rule is that nothing
here may hold the queue for good: a waiting test holds it, so every way out of waiting ends in finish(), which counts
in memory even when the file cannot be written."""
from __future__ import annotations

import json
import os
import re
import struct
import threading
import time
from pathlib import Path

from rulztrainer import ckptnames, notify, sampleprompts
from rulztrainer.train_queue import QueueLock, read_for_write, write_whole
from rulztrainer.triggers import run_trigger

KEY = "auto_test"  # in .rulz_settings.json: {"on": bool}
SAVES = 2  # the newest step saves, beside the best and the final one
STRENGTHS = (0.8, 1.0, 1.2)  # and one column without a LoRA
SEEDS = (1001, 2002)  # fixed, and not the probes' seed: the best save was chosen on that one
PRESETS = ("headshot_neutral", "full_studio")  # promptcheck.PRESETS, for a run without prompts of its own
MAX_PICTURES = (SAVES + 2) * len(STRENGTHS) * 2 * len(SEEDS) + 2 * len(SEEDS)  # two prompts
START_LIMIT = 3600.0  # seconds a test waits for something that does not hold the queue itself, before it is dropped
KEEP_KEYS = 20  # runs already dealt with, so a second WebUI on this folder does not test them again


# ---------------------------------------------------------------- the switch

def load(path) -> bool:
    """Is it on? A missing or broken value reads as off."""
    data = notify.read_key(path, KEY)
    return isinstance(data, dict) and data.get("on") is True


def save(path, on: bool) -> bool:
    """Save the switch; what else is under the key and in the file stays. Raises OSError when it cannot be written."""
    old = notify.read_key(path, KEY)
    notify.write_key(path, KEY, {**(old if isinstance(old, dict) else {}), "on": bool(on)})
    return load(path)


# ---------------------------------------------------------------- which runs

def config_reason(cfg) -> str:
    """Why a run with these settings is not tested ("" when it is), as the end of a sentence."""
    from rulztrainer.app.rules import is_wan22_14b_arch

    if cfg.race:
        return "a race is not tested"
    if cfg.finetune:
        return "a fine-tune saves a whole model, not a LoRA"
    if cfg.soup_files or cfg.noise_files:
        return "it did not train a new LoRA"
    if is_wan22_14b_arch(cfg.arch_name()):
        return "Wan 2.2 A14B cannot be tested yet"
    if max(cfg.probe_frames, cfg.sample_frames, cfg.train_frames) > 1:
        return "it is a video run, and a test renders still pictures only"
    if cfg.isolation:  # its real trigger word exists only while it trains: a test would ask for the wrong person
        return "LoRA Isolation changes the trigger word while it trains"
    if not device_of(cfg).startswith("cuda"):
        return "it did not train on an NVIDIA GPU"
    if not cfg.sample_model_path:  # the test loads the whole model on one GPU
        if cfg.block_swap > 0:
            return ("it needed block swap, and a test loads the whole model (set a Sampling model that fits the GPU to "
                    "test such runs)")
        if cfg.multi_gpu == "model_split":
            return ("its model was split over several GPUs, and a test loads it on one (set a Sampling model that fits "
                    "one GPU to test such runs)")
    return ""


def device_of(cfg) -> str:
    """The run's first training GPU, where its test runs."""
    first = str(cfg.devices or "").split(",")[0] if cfg.multi_gpu != "off" else str(cfg.device or "")
    first = first.strip().lower() or "cuda:0"
    return "cuda:0" if first == "cuda" else first


def end_reason(status: dict | None, stopped: bool, killed: bool) -> str:
    """Why a run that ended this way is not tested. stopped: its STOP file is there (the trainer takes it away only at
    the next start). A run that its own patience rule ended early has none, and is tested."""
    status = status if isinstance(status, dict) else {}
    if stopped or killed:
        return "you stopped it"
    return "" if status.get("done") and not status.get("error") else "it failed"


def run_reason(cfg, job_dir) -> str:
    """config_reason, then what only the finished run's folder can tell."""
    from rulztrainer.loratest import _per_person_run

    why = config_reason(cfg)
    if why:
        return why
    if _per_person_run(job_dir):
        return "it checked the likeness of each person separately"
    if (Path(job_dir) / "rulz-flow.key").is_file():
        return "a workflow ran it"
    return ""


# ---------------------------------------------------------------- which saves

def _weights_at(path: Path) -> tuple[int, int]:
    """(where the weights start in a .safetensors, how many bytes they take)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        start = 8 + struct.unpack("<Q", f.read(8))[0]
    if start > size:
        raise ValueError("broken header")
    return start, size - start


def same_weights(a: Path, b: Path, chunk: int = 1 << 20) -> bool:
    """Do two saves hold the same weights? Their headers may differ (a final save and the step save of the same step).
    Different ones differ in the first chunk, so only equal files are read whole."""
    (at_a, size_a), (at_b, size_b) = _weights_at(a), _weights_at(b)
    if size_a != size_b:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        fa.seek(at_a)
        fb.seek(at_b)
        while True:
            x, y = fa.read(chunk), fb.read(chunk)
            if x != y:
                return False
            if not x:
                return True


def _saved_at(path: Path) -> int | None:
    """The step in a save's own metadata (ss_steps), None when it has none."""
    try:
        with open(path, "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        return int(head["__metadata__"]["ss_steps"])
    except (OSError, ValueError, KeyError, TypeError, struct.error, OverflowError, MemoryError):
        return None


def _resumed_at(folder: Path, resume_state: str) -> int:
    """The step of the state in this folder that the run carried on from; 0 for a run of its own."""
    from rulztrainer.runplan import carries_on

    if not carries_on(folder, resume_state):
        return 0
    state = Path(resume_state)
    found = re.fullmatch(r"state_([0-9]+)", state.name) or re.fullmatch(r"state_([0-9]+)", state.parent.name)
    return int(found.group(1)) if found else 0


def own_saves(folder: Path, status, resume_state: str = ""):
    """own(name, step, lineage) -> is this file the finished run's? A run carried on in its folder leaves the earlier
    run's later saves there (resumed at 500, ended at 800, and the old 1500 and 2000 beside it). Its own are the ones
    status.json lists as saved, and those up to the step it carried on from (lineage), as trainer.prune_checkpoints
    counts them. step: None for a best save, whose step is in the file; the best of a try that out-of-memory recovery
    carried on from is this run's as well (the trainer keeps it until a higher score replaces it). A status without the
    list tells nothing: every file counts."""
    from rulztrainer import oom_recovery

    listed = status.get("saved") if isinstance(status, dict) else None
    if not isinstance(listed, list):
        return lambda name, step, lineage=True: True
    names = {Path(str(p)).name for p in listed}
    start = _resumed_at(folder, resume_state)
    before = None  # when the earlier run ended (its status.json, moved aside as this run started); None: no recovery
    if oom_recovery.read_tries(folder):
        before = max((p.stat().st_mtime for p in folder.glob("status_segment*.json")), default=0.0)

    def own(name: str, step: int | None, lineage: bool = True) -> bool:
        if name in names:
            return True
        best = step is None
        if best:
            step = _saved_at(folder / name)
        if lineage and step is not None and step <= start:
            return True
        return best and before is not None and (folder / name).stat().st_mtime > before

    return own


def pick_saves(job_dir, job: str, n: int = SAVES, status=None, resume_state: str = "") -> list[dict]:
    """The best save, the final one and the n newest step saves of a run: [{"path", "label"}], each set of weights
    once, and only this run's own (own_saves; status: its status.json, resume_state: its setting). The reward stage's
    files when this run has written its final one: they are what the run ended with."""
    folder = Path(job_dir)
    reward = f"{job}_reward{ckptnames.SUFFIX}"
    try:
        own = own_saves(folder, status, resume_state)
        # (the stage never carries on from an earlier one: only what this run saved in it counts)
        staged = (folder / reward).is_file() and own(reward, None, False)
    except OSError:
        return []
    prefix = f"{job}_reward" if staged else job
    found: dict = {}
    try:
        files = [c for c in (ckptnames.parse(p.name, prefix) for p in folder.iterdir()) if c is not None]
    except OSError:
        return []
    steps = {}
    for c in files:
        if c.expert is None and c.rank is None and c.kind in ("step", "final", "best", "holdout_best"):
            try:
                if not own(c.path.name, c.step, not staged):
                    continue
            except OSError:
                continue
            if c.kind == "step":
                steps[c.step] = c.path.name
            else:
                found[c.kind] = c.path.name
    out: list[dict] = []

    def add(name: str, label: str) -> bool:
        path = folder / name
        try:
            if any(same_weights(path, s["path"]) for s in out) or not _weights_at(path)[1]:
                return False
        except (OSError, ValueError, struct.error):  # a save that broke off
            return False
        out.append({"path": path, "label": label})
        return True

    best = found.get("best") or found.get("holdout_best")
    if best:
        add(best, "best")
    if "final" in found:
        add(found["final"], "final")
    left = n
    for step in sorted(steps, reverse=True):
        if left <= 0:
            break
        left -= add(steps[step], f"step {step:,}")
    return out


def prompts(cfg, preset) -> list[dict]:
    """What the test renders: the run's own probe prompts, else its first two sample prompts, else a headshot and a
    full body preset (preset: webui.lt_preset_prompt). [{"text", "kind"}]."""
    from rulztrainer import promptcheck

    trigger = run_trigger(cfg)  # (as the run's own samples read it: a dataset's when the run has none)

    def text(line) -> str:
        return " ".join(sampleprompts.prompt_text(sampleprompts.fill_trigger(line, trigger)).split())

    out = [{"text": text(p), "kind": kind} for kind, p in (("face", cfg.probe_face_prompt),
                                                           ("body", cfg.probe_body_prompt)) if text(p)]
    if not out:
        samples = dict.fromkeys(t for t in map(text, cfg.sample_prompts or []) if t)
        out = [{"text": t, "kind": "both"} for t in list(samples)[:2]]
    if not out:
        for key in PRESETS:
            found = preset(key, trigger, promptcheck.subject_of(cfg))
            if found:
                out.append({"text": found[0], "kind": found[1]})
    return out


# ---------------------------------------------------------------- what the message says

def _save_text(label: str) -> str:
    return f"the save of {label}" if label.startswith("step ") else f"the {label} save"


def result_text(results) -> str:
    """The winner of a finished test, or that no save beat the base model (as jobs_test.py says it)."""
    if not isinstance(results, dict):
        return "The test is done. Open it in Test LoRAs."
    labels = {c.get("id"): str(c.get("label") or c.get("id")) for c in results.get("contestants") or []}
    win = results.get("winner")
    if not isinstance(win, dict) or win.get("combined") is None:
        return "The pictures are ready, but nothing could be scored (no reference photos, or no face found)."
    if float(win["strength"]) == 0:
        return "No save beat the base model (without a LoRA)."
    out = (f"Winner: {_save_text(labels.get(win['contestant'], str(win['contestant'])))} at strength "
           f"{float(win['strength']):.2f} (combined {float(win['combined']):.1f}).")
    tip = results.get("suggested")
    if isinstance(tip, dict) and tip.get("contestant") is None and isinstance(tip.get("why"), str) and tip["why"]:
        out += f" {tip['why']}"  # (the winner is only the highest likeness: "Nothing passed: 1 copied a training photo")
    elif (isinstance(tip, dict) and tip.get("contestant") is not None and tip.get("strength") is not None
          and (tip["contestant"], float(tip["strength"])) != (win["contestant"], float(win["strength"]))):
        out += (f" Suggested instead (advice only): {_save_text(labels.get(tip['contestant'], str(tip['contestant'])))} "
                f"at strength {float(tip['strength']):.2f}.")
    return out


def failure_text(status: dict) -> str:
    """Why a test failed, for a message that leaves this PC: never the traceback itself."""
    text = str(status.get("error") or "").lower()
    if "out of memory" in text or "outofmemory" in text:
        return ("The LoRA test ran out of memory: it loads the whole model on one GPU. Close other programs that use the "
                "GPU, or set a Sampling model that fits it.")
    return "The LoRA test failed. Open it in Test LoRAs for the reason."


# ---------------------------------------------------------------- which tests wait and run

class AutoTests:
    """output/_autotests.json: {"pending": [entry], "watching": [entry], "last": {"job", "state", "text", "at"},
    "seen": [key]}. An entry is {"key", "job", "job_dir", "at"}, with "test_id" from just before its start. The file's
    lock is shared with another WebUI on this folder; what this process has settled also counts when a write fails."""

    def __init__(self, path, now=time.monotonic):
        self.path = Path(path)
        self.lock = QueueLock(self.path.with_suffix(".lock"))
        self.now = now
        self._good: dict = {}  # the last state read: a file that cannot be read for a moment is not an empty one
        self._over: set[str] = set()
        self._moved: dict[str, dict] = {}  # started here, while the file could not be told so
        self._last: dict | None = None
        self._blocked: dict[str, tuple[float | None, float]] = {}  # key -> (last look, seconds blocked so far)
        self._memory = threading.Lock()

    # ---- storage
    def _read(self, write: bool = False) -> dict:
        """write: for a change that is written back. A damaged file is then kept under another name, never written
        over, and one that cannot be read raises OSError. Either way the tests this process knows of go on."""
        try:
            if write:
                data, aside = read_for_write(self.path)
                if aside is not None:
                    data = self._good
                    print(f"[auto test] {self.path.name} was damaged and is kept as {aside.name}. A LoRA test that waited "
                          "only there is not run: start it yourself in Test LoRAs.", flush=True)
            else:
                data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        except OSError:
            if write:
                raise
            data = self._good
        except ValueError:
            data = self._good
        data = data if isinstance(data, dict) else {}

        def entries(key):
            rows = data.get(key)
            return [e for e in rows if isinstance(e, dict) and isinstance(e.get("key"), str)
                    and isinstance(e.get("job_dir"), str)] if isinstance(rows, list) else []

        seen, last = data.get("seen"), data.get("last")
        self._good = {"pending": entries("pending"), "watching": entries("watching"),
                      "last": last if isinstance(last, dict) else {},
                      "seen": [k for k in seen if isinstance(k, str)] if isinstance(seen, list) else []}
        return {k: list(v) if isinstance(v, list) else dict(v) for k, v in self._good.items()}

    def _state(self, write: bool = False) -> dict:
        """The file with what this process has settled since laid over it. write: as _read."""
        data = self._read(write)
        with self._memory:
            over, moved, last = set(self._over), dict(self._moved), self._last
        data["pending"] = [e for e in data["pending"] if e["key"] not in over and e["key"] not in moved]
        watching = {e["key"]: e for e in data["watching"]} | moved
        data["watching"] = [e for k, e in watching.items() if k not in over]
        if last is not None and last["at"] >= (data["last"].get("at") or 0):
            data["last"] = last
        return data

    def _keep(self) -> bool:
        """Write what is settled in memory already; a failure is printed, never raised."""
        try:
            data = self._state(write=True)
            write_whole(self.path, {**data, "seen": data["seen"][-KEEP_KEYS:]})
            return True
        except OSError as e:
            print(f"[auto test] {self.path.name} could not be written: {e}", flush=True)
            return False

    # ---- reading
    def pending(self) -> list[dict]:
        return self._state()["pending"]

    def watching(self) -> list[dict]:
        return self._state()["watching"]

    def waiting(self) -> list[str]:
        """The job names of the tests waiting to start."""
        return [str(e.get("job") or "") for e in self.pending()]

    def last(self) -> dict:
        """The last thing that came of it: {"job", "state", "text", "at"}; {} before the first."""
        return self._state()["last"]

    # ---- changing
    def add(self, job_dir, key: str) -> bool:
        """A run ended: its test waits. False when this run was seen before. Raises OSError when it cannot be kept."""
        with self.lock:
            data = self._state(write=True)
            if key in data["seen"] or any(e["key"] == key for e in data["pending"] + data["watching"]):
                return False
            # (a run continued in the same folder: one test of what is there now)
            data["pending"] = [e for e in data["pending"] if e["job_dir"] != os.fspath(job_dir)]
            data["pending"].append({"key": key, "job": Path(job_dir).name, "job_dir": os.fspath(job_dir),
                                    "at": time.time()})
            data["seen"].append(key)
            write_whole(self.path, {**data, "seen": data["seen"][-KEEP_KEYS:]})
        return True

    def starting(self, entry: dict, test_id: str) -> None:
        """Written before the start: a WebUI that dies right after it then finds the test instead of starting it
        again. Raises OSError when it cannot be written (the test must not start then)."""
        with self.lock:
            data = self._state(write=True)
            for e in data["pending"]:
                if e["key"] == entry["key"]:
                    e["test_id"] = test_id
            write_whole(self.path, data)
        entry["test_id"] = test_id

    def started(self, entry: dict) -> None:
        """The test runs: from now on it is watched, and the live test itself holds the queue."""
        with self._memory:
            self._moved[entry["key"]] = dict(entry)
        with self.lock:
            if self._keep():  # from here the file knows, for another WebUI on this folder too
                with self._memory:
                    self._moved.pop(entry["key"], None)

    def finish(self, entry: dict, state: str, text: str) -> bool:
        """The entry is dealt with, whatever came of it. True for the one caller that may tell about it."""
        with self.lock:
            data = self._state()
            if not any(e["key"] == entry["key"] for e in data["pending"] + data["watching"]):
                return False
            with self._memory:
                self._over.add(entry["key"])
                self._moved.pop(entry["key"], None)
                self._last = {"job": str(entry.get("job") or ""), "state": state, "text": text, "at": time.time()}
            self._blocked.pop(entry["key"], None)
            self._keep()
        return True

    def note(self, job: str, state: str, text: str) -> None:
        """A run that is not tested at all: only the last line changes."""
        with self.lock:
            with self._memory:
                self._last = {"job": job, "state": state, "text": text, "at": time.time()}
            self._keep()

    # ---- the time limit
    def blocked(self, entry: dict) -> float:
        """The entry could not start now: seconds it has been so. Only time spent looking counts (a PC that slept or a
        long run in between does not), and a restarted WebUI counts from the start again."""
        last, total = self._blocked.get(entry["key"], (None, 0.0))
        now = self.now()
        if last is not None:
            total += min(max(0.0, now - last), 60.0)
        self._blocked[entry["key"]] = (now, total)
        return total

    def unblocked(self, entry: dict) -> None:
        """What is going (a training run, a LoRA test, a scoring run) holds the queue by itself: that wait is not
        counted, as dropping the test would free nothing."""
        _, total = self._blocked.get(entry["key"], (None, 0.0))
        self._blocked[entry["key"]] = (None, total)
