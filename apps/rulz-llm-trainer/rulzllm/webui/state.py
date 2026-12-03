"""What the WebUI process remembers while it runs: the settings, the forms, the job managers.

One person uses the WebUI at a time (it listens on this computer), so this is process-wide state, not per browser tab.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import settings as settings_mod
from .jobs import DataCheckJob, ExportJob, FitCheckJob, FitPlanJob, JobManager, link_jobs
from .runconfig import form_defaults


def detect_gpu() -> dict[str, Any] | None:
    """`{"name", "gb"}` of the CUDA GPU training would use, or None when there is none.

    `torch.cuda.is_available()` decides (it does not create a CUDA context). The name and memory then come from
    `nvidia-smi`, so this process does not take a CUDA context (and some of the training GPU's memory) for itself;
    without nvidia-smi, from torch."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
    except Exception:  # noqa: BLE001
        return None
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
    try:
        import torch

        props = torch.cuda.get_device_properties(0)
        return {"name": props.name, "gb": props.total_memory / 1024 ** 3}
    except Exception:  # noqa: BLE001
        return None


def gpu_text(gpu: dict[str, Any] | None) -> str:
    if gpu is None:
        return "No CUDA GPU found: training needs one; you can still check the data."
    return f"{gpu['name']}, {gpu['gb']:.0f} GB"


@dataclass
class AppState:
    settings: settings_mod.Settings = field(default_factory=settings_mod.load)
    jobs: JobManager = field(default_factory=JobManager)  # training
    fit: FitCheckJob = field(default_factory=FitCheckJob)
    export: ExportJob = field(default_factory=ExportJob)
    prep: DataCheckJob = field(default_factory=DataCheckJob)
    plan: FitPlanJob = field(default_factory=FitPlanJob)
    form: dict[str, Any] = field(default_factory=dict)  # the Data and Train pages' form (one config)
    export_form: dict[str, Any] = field(default_factory=dict)  # the Export page's choices
    monitor_job: str = ""  # the run folder the Monitor shows ("" = the current or last job)
    host: str = "127.0.0.1"
    port: int = 7890
    gpu_loaded: bool = False
    gpu: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        link_jobs(self.jobs, self.fit, self.export)
        if not self.form:
            self.form = form_defaults(str(self.settings.effective_output_dir()))

    def save_settings(self) -> None:
        settings_mod.save(self.settings)

    def output_root(self) -> Path:
        return self.settings.effective_output_dir()

    def get_gpu(self) -> dict[str, Any] | None:
        if not self.gpu_loaded:
            self.gpu, self.gpu_loaded = detect_gpu(), True
        return self.gpu


def active_run(st: AppState) -> tuple[Path | None, bool]:
    """The run folder that is training now or trained last, and whether it is running; (None, False) when nothing
    ever ran."""
    path = st.jobs.current_job_dir()
    return (path, st.jobs.is_running()) if path else (None, False)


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
