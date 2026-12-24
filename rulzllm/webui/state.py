"""What the WebUI process remembers while it runs: the settings, the forms, the job managers.

One person uses the WebUI at a time (it listens on this computer), so this is process-wide state, not per browser tab.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import presets
from . import settings as settings_mod
from .jobs import DataCheckJob, ExportJob, FitCheckJob, FitPlanJob, JobManager, TaskScoresJob, link_jobs
from .runconfig import form_defaults
from .train_queue import QueueRunner, TrainQueue


def _smi_gpu(smi: str, index: int) -> dict[str, Any] | None:
    """`{"name", "gb"}` of card `index` from nvidia-smi, or None when it cannot be read."""
    try:
        out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        rows = [r.split(",") for r in out.strip().splitlines() if "," in r]
        name, mib = rows[index]
        return {"name": name.strip(), "gb": float(mib) / 1024.0}
    except Exception:  # noqa: BLE001
        return None


def _torch_is_cuda_build() -> bool | None:
    """Whether the installed torch is a CUDA build, from its package metadata (importing torch takes several seconds
    and hundreds of MB in this process): torch's own `version.py` (`cuda = '13.0'` or `None`; found without importing
    torch), else the package version (False for `+cpu`), None when that cannot be told. A plain PyPI wheel on Windows
    is a CPU build without `+cpu` in its version: version.py tells it."""
    try:
        import importlib.util
        import re

        spec = importlib.util.find_spec("torch")
        for folder in (spec.submodule_search_locations or []) if spec else []:
            vf = Path(folder) / "version.py"
            if vf.is_file():
                m = re.search(r"^cuda\s*(?::[^=\n]*)?=\s*(.+)$", vf.read_text(encoding="utf-8"), re.M)
                if m:
                    return m.group(1).strip() != "None"
    except Exception:  # noqa: BLE001
        pass
    try:
        from importlib.metadata import version

        return False if "+cpu" in version("torch") else None
    except Exception:  # noqa: BLE001
        return None


def detect_gpu() -> dict[str, Any] | None:
    """`{"name", "gb"}` of the CUDA GPU training would use, or None when there is none.

    With nvidia-smi and a CUDA build of torch installed, nvidia-smi alone answers (torch is not imported here, so this
    process takes neither the import time nor a CUDA context, and none of the training GPU's memory). Otherwise
    `torch.cuda.is_available()` decides (it does not create a CUDA context), and the name and memory come from
    nvidia-smi when it works, else from torch."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return None
    index = 0
    if visible and visible.split(",")[0].strip().isdigit():
        index = int(visible.split(",")[0])
    smi = shutil.which("nvidia-smi")
    card = None
    if smi:
        card = _smi_gpu(smi, index)
        build = _torch_is_cuda_build()
        if card is not None and build:
            return card
        if build is False:  # a CPU build of torch: training finds no CUDA GPU
            return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
    except Exception:  # noqa: BLE001
        return None
    if card is not None:
        return card
    try:
        import torch

        props = torch.cuda.get_device_properties(0)
        return {"name": props.name, "gb": props.total_memory / 1024 ** 3}
    except Exception:  # noqa: BLE001
        return None


def parse_gpu_list(text: str) -> list[dict[str, Any]]:
    """The rows of `nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits` as
    `[{"index", "name", "gb", "free_gb"}]` (memory in GiB). Lines that do not parse are skipped."""
    cards: list[dict[str, Any]] = []
    for line in (text or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            index, total, free = int(parts[0]), float(parts[-2]), float(parts[-1])
        except ValueError:
            continue
        name = ", ".join(parts[1:-2]).strip()
        cards.append({"index": index, "name": name, "gb": total / 1024.0, "free_gb": free / 1024.0})
    return cards


def detect_gpus() -> list[dict[str, Any]]:
    """Every card nvidia-smi lists, as `[{"index", "name", "gb", "free_gb"}]`; an empty list when there is none.

    The indices are nvidia-smi's, which is what `gpus.devices` means (the trainer sets CUDA_DEVICE_ORDER=PCI_BUS_ID).
    This process never takes a CUDA context for itself: nvidia-smi only. CUDA_VISIBLE_DEVICES of "-1" or "" means
    "no GPU" (the tests and CPU-only runs)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return []
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        # (no console window on Windows: the run queue asks every few seconds)
        out = subprocess.run([smi, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except Exception:  # noqa: BLE001
        return []
    return parse_gpu_list(out)


def card_option_text(card: dict[str, Any]) -> str:
    """"GPU 1: NVIDIA GeForce RTX 5060 Ti, 14.8 of 15.9 GiB free" for a card picker."""
    free = card.get("free_gb")
    total = card.get("gb")
    mem = f", {free:.1f} of {total:.1f} GiB free" if isinstance(free, (int, float)) and isinstance(total, (int, float)) \
        else (f", {total:.1f} GiB" if isinstance(total, (int, float)) else "")
    return f"GPU {card.get('index')}: {card.get('name', '')}{mem}"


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
    taskscores: TaskScoresJob = field(default_factory=TaskScoresJob)
    queue: TrainQueue = field(default_factory=TrainQueue)  # runs waiting for the cards
    runner: QueueRunner | None = None  # what starts them; made by app.main() only
    form: dict[str, Any] = field(default_factory=dict)  # the Data and Train pages' form (one config)
    export_form: dict[str, Any] = field(default_factory=dict)  # the Export page's choices
    monitor_job: str = ""  # the run folder the Monitor shows ("" = the current or last job)
    host: str = "127.0.0.1"
    port: int = 7890
    gpu_loaded: bool = False
    gpu: dict[str, Any] | None = None
    gpus_loaded: bool = False
    gpus: list[dict[str, Any]] = field(default_factory=list)  # every card nvidia-smi lists (detect_gpus)
    saved_form: dict[str, Any] = field(default_factory=dict)  # what the saved-form file holds, to write on change only
    form_locked: bool = False  # the saved form could not be read: it stays as it is until the next start
    loaded_notes: list[tuple[str, str]] = field(default_factory=list)  # for the Train page to show once

    def __post_init__(self) -> None:
        link_jobs(self.jobs, self.fit, self.export)
        self.jobs.on_start = self._note_cards
        if not self.form:
            self.form = form_defaults(str(self.settings.effective_output_dir()))
            saved = presets.load_form()
            self.form_locked = saved is None
            self.form.update(saved or {})
        self.saved_form = presets.clean(self.form)

    def _note_cards(self, rec: dict[str, Any]) -> None:
        """A training run was started: keep what the cards had free, for the run queue. In a thread, as Start is a click
        on the pages' event loop and nvidia-smi can take seconds."""
        threading.Thread(target=self.queue.note_start, args=(rec["started"], detect_gpus), daemon=True).start()

    def save_form(self) -> None:
        """Keep the form for the next start, when it changed. A failed write is tried again at the next call."""
        if self.form_locked:
            return
        now = presets.clean(self.form)
        if now != self.saved_form and presets.save_form(now):
            self.saved_form = now

    def save_settings(self) -> None:
        settings_mod.save(self.settings)

    def output_root(self) -> Path:
        return self.settings.effective_output_dir()

    def get_gpu(self) -> dict[str, Any] | None:
        if not self.gpu_loaded:
            self.gpu, self.gpu_loaded = detect_gpu(), True
        return self.gpu

    def get_gpus(self, refresh: bool = False) -> list[dict[str, Any]]:
        """Every card (see `detect_gpus`). Read once; `refresh=True` reads again (free memory changes)."""
        if refresh or not self.gpus_loaded:
            self.gpus, self.gpus_loaded = detect_gpus(), True
        return self.gpus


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


__all__ = ["AppState", "active_run", "card_option_text", "detect_gpu", "detect_gpus", "gpu_text", "get",
           "parse_gpu_list", "reset"]
