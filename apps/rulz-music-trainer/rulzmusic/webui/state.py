"""What the WebUI process remembers while it runs: the settings, the Train page's form, the job manager.

One person uses the WebUI at a time (it listens on this computer), so this is process-wide state, not per browser tab.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import estimate
from . import formstore
from . import settings as settings_mod
from .jobs import EncodeJob, JobManager, PrepJob, RaceJob, TryJob
from .runconfig import form_defaults
from .runqueue import RunQueue


_GPU_PROBE = ("import json\n"
              "try:\n    import torch\n    there = torch.cuda.is_available()\n"
              "except Exception:\n    there = False\n"
              "p = torch.cuda.get_device_properties(0) if there else None\n"
              "print(json.dumps(p and {'name': p.name, 'gb': p.total_memory / 1024 ** 3}))\n")


def detect_gpu() -> dict[str, Any] | None:
    """`{"name", "gb"}` of the CUDA GPU training would use, or None when there is none.

    `torch.cuda.is_available()` decides (None too when torch is missing or broken). It, the name and the memory come
    from torch's own device list, asked in a short-lived child process with this process's environment: training sees the same devices
    in the same order, and its GPU is always torch's device 0 (CUDA_VISIBLE_DEVICES renumbers the visible ones from
    0). Not in this process: the WebUI does not import torch, and `get_device_properties` initializes CUDA, and the WebUI would then hold GPU memory for
    the rest of its life, memory the training process (a child) could not use. nvidia-smi lists the cards in another
    order on some PCs (PCI order against torch's fastest-first), so it is only the fallback when the child cannot say.
    Blocks for a few seconds: call it from a worker thread."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return None
    try:
        out = subprocess.run([sys.executable, "-c", _GPU_PROBE], capture_output=True, text=True, timeout=120,
                             check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        data = json.loads(out.strip().splitlines()[-1])
        if data is None:  # the child looked and there is none: nvidia-smi is not asked
            return None
        return {"name": str(data["name"]), "gb": float(data["gb"])}
    except Exception:  # noqa: BLE001
        pass
    index = 0
    if visible and visible.split(",")[0].strip().isdigit():
        index = int(visible.split(",")[0])
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10, check=True).stdout
            rows = [r.split(",") for r in out.strip().splitlines() if "," in r]
            name, mib = rows[index]
            return {"name": name.strip(), "gb": float(mib) / 1024.0}
        except Exception:  # noqa: BLE001
            pass
    return None


def gpu_text(gpu: dict[str, Any] | None) -> str:
    if gpu is None:
        return "No CUDA GPU found: training needs one; you can still prepare the dataset."
    return f"{gpu['name']}, {gpu['gb']:.0f} GB"


@dataclass
class AppState:
    settings: settings_mod.Settings = field(default_factory=settings_mod.load)
    jobs: JobManager = field(default_factory=JobManager)
    prep: PrepJob = field(default_factory=PrepJob)
    race: RaceJob = field(default_factory=RaceJob)
    encoder: EncodeJob = field(default_factory=EncodeJob)
    tryit: TryJob = field(default_factory=TryJob)
    queue: RunQueue = field(default_factory=RunQueue)  # the runs that wait for this PC's GPU (watchers.py advances it)
    health: Any = None  # the Dataset page's Check songs (dataset_page.HealthCheck): it outlives the page that started it
    prep_form: dict[str, Any] = field(default_factory=dict)  # the Dataset page's Prepare card
    form: dict[str, Any] = field(default_factory=dict)
    dataset_dir: str = ""
    loaded_note: dict[str, Any] | None = None  # what was just loaded into the form, for the next Train page to say
    keep_form: bool = True  # off when the remembered form cannot be read now: it is not written over
    form_saved: str = ""  # what was last remembered
    monitor_job: str = ""  # the run folder the Monitor shows ("" = the current or last job)
    run_on: str = "pc"  # "pc" | "vast" (shared by the Train page and the Wizard)
    fleet_prefill: dict[str, Any] | None = None  # MT 0.9.0: the Train page's "Add to the fleet queue" (fleet_page.prefill_add)
    compare_run: str | None = None  # MT 0.9.0: the Fleet tab's Compare: open the Compare page with this run ...
    compare_group: str | None = None  # ... or this race's runs together (cleared once the Compare page took it)
    host: str = "127.0.0.1"
    port: int = 7880
    gpu_loaded: bool = False
    gpu: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.link_jobs()
        self.dataset_dir = self.dataset_dir or self.settings.dataset_dir
        if not self.form:
            root = str(self.settings.effective_output_dir())
            self.form = form_defaults(root, self.dataset_dir)
            try:
                self.form.update(formstore.read_form(root))  # as it was left
            except OSError as e:
                self.keep_form = False
                settings_mod.warn(f"The saved Train page settings cannot be read: {e}")

    def remember_form(self) -> None:
        """Keep the Train page's form for the next start (cheap to call: written only when something changed)."""
        data = formstore.remembered(self.form, str(self.output_root()))
        text = json.dumps(data, default=str)
        if not self.keep_form or text == self.form_saved:
            return
        self.form_saved = text
        try:
            formstore.write_form(data)
        except (OSError, ValueError) as e:
            logging.getLogger("rulzmusic").warning("could not remember the Train page's settings: %s", e)

    def link_jobs(self) -> None:
        """Training, preparation, races and encodes share the GPU: each refuses to start while another runs."""
        self.jobs.siblings = [self.prep, self.race, self.encoder, self.tryit]
        self.prep.siblings = [self.jobs, self.race, self.encoder, self.tryit]
        self.race.siblings = [self.jobs, self.prep, self.encoder, self.tryit]
        self.encoder.siblings = [self.jobs, self.prep, self.race, self.tryit]
        self.tryit.siblings = [self.jobs, self.prep, self.race, self.encoder]

    def output_root(self) -> Path:
        return self.settings.effective_output_dir()

    def run_estimate(self, config: dict[str, Any], gpu: dict[str, Any] | None,
                     race: list[dict[str, Any]] | None = None) -> estimate.Estimate:
        """How long the run with this config takes on `gpu` ({"name", "gb"}), or a race with the configs `race`. Earlier
        runs are looked for in the output folder and in the one `config` names. Reads the disk: call it from a worker
        thread."""
        return estimate.for_page(race or [config], gpu, [self.output_root(), Path(config["output_dir"]).parent])


def active_run(st: AppState) -> tuple[Path | None, bool]:
    """The run folder that is training now or trained last, and whether it is running. A race counts through its
    current run. When both a training job and a race have a record, the one that started later wins; (None, False)
    when nothing ever ran."""
    candidates: list[tuple[float, Path, bool]] = []
    rec = st.jobs.record()
    if rec:
        candidates.append((float(rec.get("started") or 0.0), Path(rec["job_dir"]), st.jobs.is_running()))
    race_rec = st.race.record()
    if race_rec:
        run_dir = st.race.current_run_dir()
        if run_dir is not None:
            candidates.append((float(race_rec.get("started") or 0.0), run_dir, st.race.is_running()))
    if not candidates:
        return None, False
    _, path, running = max(candidates, key=lambda c: c[0])
    return path, running


_state: AppState | None = None


def get() -> AppState:
    global _state
    if _state is None:
        _state = AppState()
    return _state


def reset() -> AppState:
    """A fresh state (settings read again from the app folder). The tests use it."""
    global _state
    _state = AppState()
    return _state


__all__ = ["AppState", "active_run", "detect_gpu", "gpu_text", "get", "reset"]
