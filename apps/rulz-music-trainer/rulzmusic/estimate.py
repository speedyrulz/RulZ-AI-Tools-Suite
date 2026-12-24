"""How long a run will take, from the times earlier runs measured on the same GPU. No torch.

A run writes its times into status.json (`gpu`, `gpu_gb` and `timing`, see rulzmusic.status). `history` reads them from
the run folders and the downloaded vast.ai runs, and `estimate` multiplies the median of the newest runs with what the
new run will do. Only runs on the same GPU with the same settings that matter for the speed count: without one the answer
is "unknown" with the reason, never a guess from another GPU. A part nobody measured yet (the sample sets, for example)
is named, and the known parts are then not given as a total.

Not in it: setup, installs, uploads and downloads, loading the models, saving and exporting.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from .core.config import LoopConfig
from .families.acestep15.settings import AceStepSettings
from .families.heartmula.settings import HeartMuLaSettings
from .families.stableaudio3.settings import SA3Settings
from .families.yue2.settings import YuE2Settings
from .probes import LOSS_SHARE, LOSS_SONGS, ProbeSettings, loss_check_steps, probe_prompts
from .runfolder import run_config
from .runsettings import RunConfig, SampleSettings, check_finetune_config, loop_settings, run_songs
from .status import STATUS_NAME

log = logging.getLogger("rulzmusic")

NEWEST = 5  # the median is taken over this many of the newest matching runs
DOWNLOADS = "_vast"  # <output folder>/_vast/<instance>/<run>: runs the Fleet downloaded (scripts/vast/rulz_fleet.py)
MAX_STATUS_BYTES = 64 * 2 ** 20  # a larger status.json is not one this app wrote
SETTINGS = {"acestep15": AceStepSettings, "stableaudio3": SA3Settings, "yue2": YuE2Settings,
            "heartmula": HeartMuLaSettings}
# Model settings that do not change how long a step takes, or only by a few percent (the rank). Every other one must be
# the same, so a setting added later keeps runs apart until it is listed here.
SAME_SPEED = {"rank", "alpha", "dropout", "lokr_factor", "device", "tag_position", "loudness_lufs", "audio_source",
              "timestep_mu", "timestep_sigma", "license_accepted", "topk", "temperature"}
TRAINING, SAMPLES, CHECKS, ENCODING = PARTS = ("training", "samples", "held-out checks", "encoding")


# ---------------------------------------------------------------------------------------------------- the GPU

def gpu_key(name: str) -> tuple[str, ...]:
    """What two spellings of one GPU have in common: torch says "NVIDIA GeForce RTX 4070 Ti SUPER" and "NVIDIA RTX 6000
    Ada Generation", vast.ai "RTX 4070S Ti" and "RTX 6000Ada". Laptop cards keep their "laptop"."""
    text = re.sub(r"\d+ ?gb", " ", str(name).lower()).replace("hbm3", "sxm")  # "H100 80GB HBM3" is the SXM card
    text = re.sub(r"sxm\d", "sxm", text).replace("max-q workstation", "max-q")  # vast.ai: "RTX PRO 6000 Max-Q"
    short = {"super": "s", "server": "s", "quadro": "q", "workstation": "ws"}
    left_out = {"nvidia", "geforce", "tesla", "generation", "edition", "blackwell", "gpu"}
    return tuple(sorted(short.get(w, w) for w in re.findall(r"[a-z]+|\d+", text) if w not in left_out))


def same_gpu(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Whether two `gpu_key`s are one GPU. The connector tells two cards apart only when both names give it: vast.ai
    says "Tesla V100" for what torch calls "Tesla V100-SXM2-16GB" or "Tesla V100-PCIE-16GB"."""
    connectors = {"sxm", "pcie"}
    if not (connectors & set(a) and connectors & set(b)):
        a, b = (tuple(w for w in key if w not in connectors) for key in (a, b))
    return a == b


def gpu_name(name: str) -> str:
    """The name as the page shows it: without the maker."""
    return re.sub(r"(?i)\b(nvidia|geforce)\b\s*", "", str(name)).strip() or str(name)


def _memory(name: str, gb: Any) -> float | None:
    """A GPU's memory in GB: as measured, else the size its name gives ("A100-SXM4-80GB"), else None."""
    if _number(gb):
        return float(gb)
    found = re.search(r"(\d+) ?gb", str(name).lower())
    return float(found.group(1)) if found else None


# ---------------------------------------------------------------------------------------------------- earlier runs

@dataclass(frozen=True)
class Run:
    """What one earlier run measured. `speed` and `sets` are the settings its times belong to."""
    gpu: tuple[str, ...]
    gb: float | None
    peak_gb: float
    speed: tuple
    sets: tuple | None
    timing: dict[str, float]  # `held_out_check` is of one song here
    when: float

    def on(self, gpu: str, gb: float | None) -> bool:
        """Whether it ran on this GPU. Cards of one name can have different memory: a run from before its size was
        written down is only known to be another card when it used more than this one has."""
        if not same_gpu(self.gpu, gpu_key(gpu)):
            return False
        if gb is None:
            return True
        return self.peak_gb <= gb if self.gb is None else abs(self.gb - gb) <= 0.1 * max(self.gb, gb)


def _number(value: Any, below: float = 1e9) -> bool:
    """A usable time or size: status files can be damaged or come from another machine."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value < below


def _read(status_file: Path, changed: float) -> Run | None:
    """The run of a status file, or None when it measured nothing that can be used."""
    try:
        status = json.loads(status_file.read_bytes())
        timing = {k: float(v) for k, v in status["timing"].items() if _number(v)}
        name = status["gpu"]
        if "gpu_gb" not in status:  # before 0.33.0 the time per song had the loading of the encoders in it
            timing.pop("encode_song", None)
        if not timing or not isinstance(name, str) or not name:
            return None
        if "held_out_check" in timing:
            songs = len((status.get("held_loss") or {}).get("songs") or ())
            timing["held_out_check"] /= songs or LOSS_SONGS
        cfg = run_config(status_file.parent)
        peak, when = status.get("peak_vram_gb"), status.get("updated")
        return Run(gpu_key(name), _memory(name, status.get("gpu_gb")), float(peak) if _number(peak) else 0.0,
                   speed_key(cfg), sets_key(cfg), timing, float(when) if _number(when, 1e11) else changed)
    except Exception as e:  # noqa: BLE001 - an old, damaged or foreign folder is no history, whatever is wrong with it
        log.debug("no times in %s: %s", status_file, e)
        return None


_known: dict[str, tuple[tuple, Run | None]] = {}  # {status file: (stamp, what it says)}: a file is read once


def _stamp(file: Path) -> tuple[int, int, int] | None:
    try:
        st = os.stat(file)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def history(roots: Iterable[str | Path]) -> list[Run]:
    """The runs with measured times in the output folders `roots` and their downloaded vast.ai runs, newest first. Reads
    the disk: call it from a worker thread."""
    global _known
    found: dict[str, tuple[tuple, Run | None]] = {}
    for root in {os.path.normcase(os.path.abspath(r)): Path(r) for r in roots}.values():
        for pattern in (f"*/{STATUS_NAME}", f"{DOWNLOADS}/*/*/{STATUS_NAME}"):
            for file in root.glob(pattern):
                own = _stamp(file)
                if own is None:
                    continue
                # the settings too: of a run still being downloaded they can arrive after its status
                stamp = (own, *(_stamp(file.with_name(n)) for n in ("run_config.json", "config.yaml")))
                key = os.path.normcase(os.path.abspath(file))
                entry = _known.get(key)
                if entry is None or entry[0] != stamp:
                    entry = (stamp, _read(file, own[0] / 1e9) if own[1] <= MAX_STATUS_BYTES else None)
                found[key] = entry
    _known = found
    return sorted((run for _, run in found.values() if run is not None), key=lambda r: r.when, reverse=True)


# ---------------------------------------------------------------------------------------------------- the settings

def _plain(value: Any) -> Any:
    return tuple(value) if isinstance(value, (list, tuple)) else value


def speed_key(cfg: RunConfig) -> tuple:
    """The settings that decide how long a training step takes, defaults filled in. A full fine-tune's step has an
    optimizer over billions of weights in it, so its settings and grad_accum count too."""
    settings = SETTINGS[cfg.family]
    known = {f.name for f in dataclasses.fields(settings)}
    model = dataclasses.asdict(settings(**{k: _plain(v) for k, v in cfg.model.items() if k in known and v is not None}))
    ft = check_finetune_config(cfg)
    loop = LoopConfig.from_dict(loop_settings(cfg, ft))
    return (cfg.family, loop.batch_size, *sorted((k, _plain(v)) for k, v in model.items() if k not in SAME_SPEED),
            None if ft is None else (ft.optimizer, ft.anchor > 0, ft.window_gb, ft.reserve_gb, loop.grad_accum))


def sets_key(cfg: RunConfig) -> tuple | None:
    """The settings that decide how long one song of a sample set takes. The scoring is in it and does not grow with
    the sampler steps, so the length and the steps must be the same too."""
    if cfg.samples is None:
        return None
    s = SampleSettings.from_dict(cfg.samples)
    probes = None if cfg.probes is None else ProbeSettings.from_dict(cfg.probes)
    # guidance 1 is one pass of the model per sampler step, any other value two
    return (s.seconds, s.steps, s.guidance > 1, s.guidance == 1,
            None if probes is None else (*sorted(probes.scores), probes.device))


# ---------------------------------------------------------------------------------------------------- the estimate

@dataclass
class Estimate:
    """The time of a run, or of a race's runs one after another. `parts`: the seconds of each part that is known;
    `missing`: the parts that are not, with the number of runs they are missing for; `reason`: why nothing is known."""
    gpu: str = ""
    runs: int = 1
    parts: dict[str, float] = field(default_factory=dict)
    missing: dict[str, int] = field(default_factory=dict)
    based_on: int = 0  # earlier runs behind the training time (behind the other parts when that is not known)
    finetune: bool = False
    reason: str = ""

    @property
    def complete(self) -> bool:
        return not self.reason and not self.missing

    @property
    def seconds(self) -> float:
        """The total when it is complete, else what the known parts take at least (encoding can be 0)."""
        return sum(v for k, v in self.parts.items() if self.complete or k != ENCODING)

    def missing_text(self) -> str:
        return ", ".join(k if n == self.runs or k == ENCODING else f"{k} of {n} of the {self.runs} runs"
                         for k, n in self.missing.items())

    def text(self) -> str:
        """The estimate as one line for the page."""
        if self.reason:
            return f"Time unknown: {self.reason}."
        parts = ", ".join(f"{k} {'up to ' if k == ENCODING else ''}{time_text(self.parts[k])}"
                          for k in PARTS if k in self.parts)
        what = f"on {self.gpu}" if self.runs == 1 else f"for {self.runs} runs one after another on {self.gpu}"
        based = f"Based on {self.based_on} earlier run{'' if self.based_on == 1 else 's'}."
        if self.missing:
            return f"Time only partly known {what}: {parts}. Not known yet: {self.missing_text()}. {based}"
        return f"About {time_text(self.seconds)} {what}: {parts}. {based}"

    def not_included(self, rented: bool = False) -> str:
        """What comes on top of the time, as the end of the sentence "Not included: ..."."""
        out = "setup, installs, the upload and model downloads on the instance, " if rented else "model downloads, "
        return out + "loading the models, saving and exporting" + (
            " (a full fine-tune's saves and LoRA extractions can take long)" if self.finetune else "")


def time_text(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "1 min"
    hours, rest = divmod(minutes, 60)
    return " ".join(([f"{hours} h"] if hours else []) + ([f"{rest} min"] if rest else []))


def _median(runs: list[Run], key: str) -> tuple[float | None, list[Run]]:
    """The median of `key` over the newest runs that measured it, and these runs."""
    newest = [r for r in runs if key in r.timing][:NEWEST]
    return (statistics.median(r.timing[key] for r in newest) if newest else None), newest


def _songs_per_set(cfg: RunConfig, training: list[Path], held_out: list[str]) -> int:
    lyrics = cfg.family != "stableaudio3"  # the stages' supports_lyrics
    prompts = (cfg.samples or {}).get("prompts") or []
    if cfg.probes is None:
        return len(prompts) or (2 if lyrics else 1)  # train.default_sample_prompts
    root, probes = Path(cfg.dataset), ProbeSettings.from_dict(cfg.probes)
    first = [training[0].relative_to(root).as_posix()]
    return len(probes.seeds) * len(probe_prompts(root, SimpleNamespace(supports_lyrics=lyrics), probes, first, held_out,
                                                 "mix", prompts))


def estimate(configs: list[dict], gpu: dict[str, Any] | None, runs: list[Run]) -> Estimate:
    """The time of the run with this config on `gpu` ({"name", "gb"}), or with several configs of a race's runs one after
    another. `runs`: `history`. Reads the dataset folder. A ValueError when the config cannot run."""
    if not gpu or not gpu.get("name"):
        return Estimate(reason="no CUDA GPU was found here")
    cfgs = [RunConfig.from_dict(c) for c in configs]
    gb = _memory(gpu["name"], gpu.get("gb"))
    out = Estimate(gpu=gpu_name(gpu["name"]), runs=len(cfgs), finetune=check_finetune_config(cfgs[0]) is not None)
    full_name = out.gpu + (f" ({gb:.0f} GB)" if gb else "")
    here = [r for r in runs if r.on(gpu["name"], gb)]
    if not here:
        out.reason = f"no earlier run on {full_name} has measured it. The first one will"
        return out
    songs = run_songs(cfgs[0])  # a race's runs share them
    songs.check()
    seen: set[int] = set()  # the runs behind the training times
    others: set[int] = set()  # the runs behind the other parts
    encoded = set()
    for cfg in cfgs:
        same = [r for r in here if r.speed == speed_key(cfg)]
        loop = LoopConfig.from_dict(loop_settings(cfg, check_finetune_config(cfg)))
        resumed = re.fullmatch(r"checkpoint-(\d+)", Path(cfg.resume_from).name) if cfg.resume_from else None
        start = int(resumed.group(1)) if resumed else 0

        def median(among: list[Run], key: str) -> float | None:
            unit, newest = _median(among, key)
            (seen if key == "micro_batch" else others).update(id(r) for r in newest)
            return unit

        def add(part: str, unit: float | None, amount: float) -> None:
            if amount <= 0:
                return
            if unit is None:
                out.missing[part] = out.missing.get(part, 0) + 1
            else:
                out.parts[part] = out.parts.get(part, 0.0) + unit * amount

        before = dict(out.parts)
        step = median(same, "micro_batch")
        add(TRAINING, step, max(0, loop.steps - start) * loop.grad_accum * loop.batch_size)
        if cfg.samples is not None:
            s = SampleSettings.from_dict(cfg.samples)
            steps = {loop.steps, *(range(s.every, loop.steps + 1, s.every) if s.every > 0 else ())}
            sets = sum(n > start for n in steps) + (cfg.resume_from is None and (cfg.probes is not None or s.at_start))
            render = median([r for r in same if r.sets == sets_key(cfg)], "render_unit")
            add(SAMPLES, render, sets * _songs_per_set(cfg, songs.training, songs.held_out) * s.seconds * s.steps)
            if songs.held_out:
                measured = min(LOSS_SONGS, len(songs.held_out))
                _, at = loss_check_steps(loop.steps, (loop.save_every, s.every))
                checks = sum(n > start for n in at) + (start == 0)
                unit = median(same, "held_out_check")
                if unit is not None:
                    # above this share of the run the trainer leaves checks out; the one before the training is extra
                    rest = sum(out.parts.get(k, 0.0) - before.get(k, 0.0) for k in (TRAINING, SAMPLES))
                    most = max(1.0, rest * LOSS_SHARE / (1 - LOSS_SHARE) / (unit * measured)) + (start == 0)
                    if checks > most and (step is None or render is None):
                        unit = None  # how many are left out depends on a time nobody measured yet
                    checks = min(checks, most)
                add(CHECKS, unit, checks * measured)
        # a race's runs share the cache, but with section crops an entry belongs to one crop length
        cache = cfg.model.get("max_seconds") if cfg.model.get("section_crops") else None
        if cache not in encoded:
            encoded.add(cache)
            add(ENCODING, median(same, "encode_song"), len(songs.training) + min(LOSS_SONGS, len(songs.held_out)))
    out.based_on = len(seen or others)
    if not out.parts:
        out.reason = (f"no earlier run on {full_name} with the same model, crop length, precision and adapter has "
                      "measured it. The first one will")
    return out


def for_page(configs: list[dict], gpu: dict[str, Any] | None, roots: Iterable[str | Path]) -> Estimate:
    """`estimate` from the runs in the output folders `roots`. It never raises: what goes wrong is the reason of an
    unknown time, because the page must stay able to start or send the run."""
    try:
        return estimate(configs, gpu, history(roots))
    except (ValueError, OSError) as e:
        return Estimate(reason=str(e).rstrip("."))
    except Exception:  # noqa: BLE001
        log.warning("the time estimate failed", exc_info=True)
        return Estimate(reason="it could not be worked out (the log says why)")
