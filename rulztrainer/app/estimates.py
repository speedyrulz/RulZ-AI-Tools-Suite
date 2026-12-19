"""The three rough lines under the Train page's summary (release 3b): will it fit this PC's GPU, how long will it take,
how much disk will it use. Each is {"text", "level": "ok" | "warn" | "unknown", "basis": what it rests on}, worked out
from this PC's own measured runs and tables, never from a guess: a false "fits" or a too-short time is worse than
"unknown", so anything that is not sure says unknown (and why).

Pure functions over what the caller hands in (the config, the history records, a way to find a record's run folder, the
GPU rows, a way to read free disk space): no draft, no route, no webui (trainroutes.py wires them to the hooks).
estimate() never raises; each line fails on its own. Mode "seeds" of the run set: time and disk are for the whole set
(the runs go one after another), memory is per run.

- VRAM: this PC's GPU of the config's `device` only. A measured run of the user's own first (guide.measured_swap, with
  the Guide's inputs: the config's own values, as the Guide's block swap offer reads them), else the Guide's table
  (guide.block_swap_fit: model weights and a flat step allowance, blind to resolution and batch), which may warn but never
  says ok. Multi-GPU, a fine-tune, a race, SDXL, Wan 2.2 A14B, the MiniMax H3 models and a run set to the CPU are unknown.
- Time: finished local runs with a usable training clock that are comparable (same model family, GPU, quantization,
  largest resolution, batch, checkpointing, adapter, optimizer, thinning, identity loss on or off, block swap within 2,
  rank within 2x): steps x seconds per step x the run's own wall / train ratio, as a range over those runs.
- Disk: checkpoint, sample and training-state sizes measured in comparable runs' own folders (a small cache keyed on the
  folders' change times), times what this run's save_every, keep_checkpoints, sample_every and save_state leave, against
  the free space of the output folder's drive (warn above 80% of it)."""
from __future__ import annotations

import math
import os
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable

from rulztrainer import ckptnames, trainclock
from rulztrainer.config import EVERY_KEYS

from . import guide as G
from . import seeds as S

GIB = 1024 ** 3
SKIP_SHARE = 0.15  # of a clock's steps skipped before measuring (the first compile, early samples and probes)
SKIP_MIN = 20  # ... and at least this many
MIN_MEASURED = 200  # steps a clock must still have after the skip (or 10% of this run's steps: the larger)
WARN_SHARE = 0.8  # of the free disk space
SWAP_WITHIN = 2  # blocks a comparable run's block swap may differ by
RANK_WITHIN = 2.0  # factor a comparable run's rank may differ by
RANK_LINEAR = frozenset({"lora", "loha", "glora", "delora", "psoft", "hra"})  # a saved file grows with the rank
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
# keys a comparable run must have equal (a key the record lacks reads as the setting's default)
TIME_SAME = ("transformer_quant", "batch_size", "gradient_accumulation", "gradient_checkpointing", "network_type",
             "optimizer", "finetune", "dora", "multi_gpu", "background_kept")
DEFAULTS = {"transformer_quant": "auto", "batch_size": 1, "gradient_accumulation": 1, "gradient_checkpointing": True,
            "network_type": "lora", "optimizer": "adamw", "finetune": False, "dora": False, "multi_gpu": "off",
            "background_kept": "all", "block_swap": 0, "lora_rank": 16, "id_loss_weight": 0.0, "resolution": 1024,
            "lokr_factor": 8, "oft_block_size": 32, "boft_stages": 2, "finetune_extract_ranks": [64],
            "save_every": 250, "sample_every": 250, "probe_every": 0, "keep_checkpoints": 0, "keep_states": 1, "save_state": True, "save_state_every": 0,
            "save_every_unit": "steps", "sample_every_unit": "steps", "probe_every_unit": "steps",
            "save_state_every_unit": "steps"}


def line(text: str, level: str = "unknown", basis: str = "") -> dict:
    return {"text": text, "level": level, "basis": basis}


def failed(e: BaseException) -> dict:
    return line(f"Could not be worked out ({type(e).__name__}: {e}).", "unknown", "")


# ---- what a config or a record says
def value(c: dict, key: str):
    """c[key], or the setting's default when the dict lacks the key (a record of an older version) or holds None."""
    got = c.get(key)
    if got is None and key.endswith("_every_unit"):  # (a record before 4.148.0: one every_unit for the four)
        got = c.get("every_unit")
    return DEFAULTS.get(key) if got is None else got


def number(x, default=0.0) -> float:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def largest_mp(c: dict) -> float:
    """The largest resolution the run trains at, in megapixels: its own resolutions (else its `resolution` side) and
    any dataset's own."""
    side = number(value(c, "resolution"), 1024.0)
    own = [number(x, 0.0) for x in (c.get("resolutions") or []) if not isinstance(x, bool)]
    sizes = list(own)
    for d in c.get("datasets") or []:
        if isinstance(d, dict):
            theirs = [number(x, 0.0) for x in (d.get("resolutions") or []) if not isinstance(x, bool)]
            # (a dataset with none of its own trains at the run's: its `resolutions`, else its `resolution`)
            sizes += theirs or own or [side * side / 1e6]
    if not sizes:
        sizes = [side * side / 1e6]
    return max(sizes)


def rank_of(c: dict) -> float:
    return number(value(c, "lora_rank"), 0.0)


def same_adapter_size(a: dict, b: dict) -> bool:
    """Whether two configs save adapter files of one shape except for the rank (the other sizes equal)."""
    keys = ("lokr_factor", "oft_block_size", "boft_stages")
    if bool(value(a, "finetune")) or bool(value(b, "finetune")):
        return list(value(a, "finetune_extract_ranks")) == list(value(b, "finetune_extract_ranks"))
    return (all(value(a, k) == value(b, k) for k in keys) and bool(value(a, "dora")) == bool(value(b, "dora"))
            and same_layers(a, b))


def _blocks(c: dict, key: str) -> str:
    text = str(c.get(key) or "").strip().lower()
    return "" if text == "all" else text


def same_layers(a: dict, b: dict) -> bool:
    """Whether two configs put the adapter on the same layers: the target groups and blocks (and the stills' own)."""
    for key in ("lora_targets", "still_lora_targets"):
        if sorted(map(str, a.get(key) or [])) != sorted(map(str, b.get(key) or [])):
            return False
    return all(_blocks(a, k) == _blocks(b, k) for k in ("lora_blocks", "still_lora_blocks"))


def within(a, b, factor: float = 2.0) -> bool:
    """Two settings within `factor` of each other; 0 only matches 0."""
    a, b = number(a), number(b)
    if a <= 0 or b <= 0:
        return a <= 0 and b <= 0
    return max(a, b) / min(a, b) <= factor


def is_local(rec: dict) -> bool:
    """A record of a run on this PC: not one imported from a vast.ai instance (its GPU is another card)."""
    src = rec.get("source")
    return not (isinstance(src, dict) and (src.get("kind") == "vast" or src.get("gpu")))


def rec_config(rec: dict) -> dict | None:
    full = rec.get("config_all")
    return full if isinstance(full, dict) and full else None


def rec_name(rec: dict) -> str:
    return str(rec.get("label") or rec.get("job") or rec.get("id") or "a run")


def family_of(rec: dict, c: dict) -> str:
    return str(rec.get("arch") or "")


# ---- the memory line
def device_index(device) -> int | None:
    """The GPU number a device setting names ("cuda:1" is 1, "cuda" 0); None for the CPU or anything else."""
    text = str(device or "").strip().lower()
    if text == "cuda":
        return 0
    if text.startswith("cuda:") and text[5:].isdigit():
        return int(text[5:])
    return None


def swap_line(count: int) -> str:
    return f"{count} block{'s' if count != 1 else ''}"


def vram_line(cfg, gpu_rows, rows=None) -> dict:
    """Will the run fit this PC's GPU (the one the config's device names)? See the module's note."""
    if cfg.finetune:
        return line("Not estimated for a full fine-tune.", "unknown",
                    "A fine-tune trains the model's weights in windows, which this estimate does not model.")
    if cfg.multi_gpu != "off":
        return line("Not estimated for more than one GPU.", "unknown",
                    "Data parallel and model split put the model on several cards: only a run on one card is estimated.")
    if cfg.race:
        return line("Not estimated for a race.", "unknown", "A race holds several configurations at once.")
    fam = cfg.arch_name()
    if fam == "sdxl" or G.is_wan22_14b_arch(fam) or fam in G.H3_PLAN_FAMILIES:
        return line("Not estimated for this model.", "unknown",
                    "Its memory plan is not the one block swap table this estimate reads.")
    index = device_index(cfg.device)
    if index is None:
        return line(f"This run is set to {cfg.device or 'no device'}, not a GPU.", "unknown", "")
    gpus = [r for r in gpu_rows or [] if isinstance(r, dict)]
    if not gpus:
        return line("No GPU found on this PC to compare with.", "unknown",
                    "The GPU list comes from nvidia-smi; it gave none.")
    row = next((r for r in gpus if str(r.get("index")) == str(index)), None)
    total = number(row.get("total"), 0.0) if row is not None else 0.0
    if total <= 0:
        return line(f"GPU {index} is not in this PC's GPU list.", "unknown", "")
    vram = total / 1024  # (nvidia-smi's MiB, as the Guide reads them)
    name = str(row.get("name") or f"GPU {index}")
    swap = int(cfg.block_swap or 0)
    quant = cfg.transformer_quant
    plan, _recorded = G.measured_swap(cfg, vram, quant, {}, rows=rows)
    if plan is not None:
        need = int(plan["swap"])
        job = (plan.get("row") or {}).get("job") or "unnamed"
        basis = (f"Your finished run '{job}': its measured memory, adjusted for this setup (the Guide's block swap "
                 f"offer reads the same run). {name}, {vram:.0f} GB.")
        if swap >= need and not plan.get("tight"):
            text = f"Fits {vram:.0f} GB" + (f" with {swap_line(swap)} swapped" if swap else " as it is")
            if plan.get("close_call"):
                text += "; the run it is measured on came close to its card's limit: watch the first steps"
            return line(text + ".", "ok", basis)
        if swap >= need:
            return line(f"Fits {vram:.0f} GB only tightly: a smaller adapter, a lighter optimizer or a smaller "
                        "quantization leaves room.", "warn", basis)
        return line(f"May run out of memory: about {swap_line(need)} swapped would fit ({swap_line(swap)} set).",
                    "warn", basis)
    n, _saved, _tight = G.block_swap_fit(cfg, vram, quant)
    weights = G.model_gb_row(cfg).get(G.plan_quant(cfg, vram, quant), 10.0)
    basis = (f"The Guide's memory table for {name} ({vram:.0f} GB): the model's weights plus a flat allowance for a "
             "step. It does not see the resolution or the batch size, and no finished run of yours is comparable.")
    if n > swap:
        return line(f"May run out of memory: the model weights are about {weights:.1f} GB of {vram:.0f} GB and about "
                    f"{swap_line(n)} swapped would be needed ({swap_line(swap)} set).", "warn", basis)
    return line(f"Model weights about {weights:.1f} GB of {vram:.0f} GB; a step's memory is not measured for this "
                "setup.", "unknown", basis)


# ---- the time line
def clock_rates(rec: dict, want_steps: int = 0) -> tuple[float, float, int] | None:
    """(train seconds per step, wall seconds per train second, steps measured) of a record's clock, measured from the
    later part of it: the first 15% of its steps (and at least 20) are skipped, as they hold the first compile and the
    early samples and probes. None when it has no usable clock (trainclock.usable: two rows, not partial), is shared (a
    parallel race), or fewer than max(MIN_MEASURED, 10% of `want_steps`) steps are left to measure."""
    clock = rec.get("clock")
    if not trainclock.usable(clock) or clock.get("shared"):
        return None
    rows = clock["rows"]
    first, last = int(rows[0][0]), int(rows[-1][0])
    start = first + max(SKIP_MIN, math.ceil(SKIP_SHARE * (last - first)))
    steps = last - start
    if steps < max(MIN_MEASURED, math.ceil(0.1 * want_steps)):
        return None
    t0 = trainclock.seconds_at(start, clock, "train")
    w0 = trainclock.seconds_at(start, clock, "wall")
    if t0 is None or w0 is None:
        return None
    train = float(rows[-1][1]) - t0
    wall = float(rows[-1][2]) - w0
    if train <= 0:
        return None
    return train / steps, max(1.0, wall / train), steps


def time_comparable(cfg: dict, rec: dict, c: dict) -> bool:
    """Whether a local record (its full config c) is a run like `cfg` (a config dict) for timing."""
    if rec.get("state") in ("running", "failed", "error") or rec.get("clock_racers") or c.get("race") or str(c.get("resume_state") or ""):
        return False
    if family_of(rec, c) != cfg["_family"]:
        return False
    if not c.get("device") or c.get("device") != cfg.get("device"):
        return False
    if value(c, "multi_gpu") != "off" and (not c.get("devices") or c.get("devices") != cfg.get("devices")):
        return False
    if any(value(c, k) != value(cfg, k) for k in TIME_SAME):
        return False
    if abs(largest_mp(c) - largest_mp(cfg)) > 1e-6:
        return False
    if abs(int(number(value(c, "block_swap"))) - int(number(value(cfg, "block_swap")))) > SWAP_WITHIN:
        return False
    if (number(value(c, "id_loss_weight")) > 0) != (number(value(cfg, "id_loss_weight")) > 0):
        return False
    a, b = rank_of(c), rank_of(cfg)
    if not value(cfg, "finetune") and (a <= 0 or b <= 0 or max(a, b) / min(a, b) > RANK_WITHIN):
        return False
    if not value(cfg, "finetune") and not same_layers(c, cfg):
        return False
    # the wall / train ratio depends on sampling, probing and saving: the same overhead, loosely
    if bool(c.get("sample_prompts")) != bool(cfg.get("sample_prompts")):
        return False
    for key in ("sample_every", "probe_every", "save_every"):
        if value(c, f"{key}_unit") != value(cfg, f"{key}_unit"):  # (steps against epochs: not comparable by number)
            continue
        if not within(value(c, key), value(cfg, key)):
            return False
    return True


def approx_steps_per_epoch(cfg) -> int:
    """About how many steps one epoch is (an interval counted in epochs): the dataset folders' pictures times their repeats (a
    dataset's `samples` caps it), over the pictures one step trains. A folder that cannot be read counts 20 pictures:
    an estimate, not the trainer's exact epoch (which also counts crops, regularisation pictures and the batcher's
    buckets)."""
    from rulztrainer import datacheck

    images = 0
    for sp in cfg.dataset_specs():
        try:
            n = len(datacheck.list_images(sp.path)) * max(1, int(sp.repeats or 1))
        except OSError:
            n = 0
        images += min(n, sp.samples) if sp.samples > 0 else n
    per_step = max(1, int(cfg.batch_size) * int(cfg.gradient_accumulation))
    return max(1, -(-(images or 20) // per_step))


def hours_text(seconds: float) -> str:
    s = int(round(seconds))
    if s < 90:
        return f"{max(s, 1)} s"
    minutes = int(round(s / 60))
    if minutes < 60:
        return f"{minutes} min"
    h, m = divmod(minutes, 60)
    return f"{h} h {m} min" if m else f"{h} h"


def time_line(cfg, cfg_dict: dict, records, count: int) -> dict:
    if cfg.race:
        return line("Not estimated for a race.", "unknown", "A race's time is not estimated yet.")
    mine = {**cfg_dict, "_family": cfg.arch_name()}
    found = []
    for rec in records or []:
        if not is_local(rec):
            continue
        c = rec_config(rec)
        rates = clock_rates(rec, int(cfg.steps)) if c is not None else None
        if c is None or rates is None or not time_comparable(mine, rec, c):
            continue
        found.append((rec, c, rates))
    if not found:
        return line("No finished run like this yet.", "unknown",
                    "Estimated only from your own earlier runs on this PC with the same model, GPU, quantization, "
                    "resolution, batch size, checkpointing, adapter and optimizer; none is like this one.")
    steps = int(cfg.steps)
    each = [steps * sps * ratio for _rec, _c, (sps, ratio, _n) in found]
    lo, hi = min(each) * count, max(each) * count
    swap, rank = number(cfg.block_swap), max(rank_of(mine), 1.0)

    def distance(item):
        rec, c, _ = item
        return (abs(number(value(c, "block_swap")) - swap), abs(math.log2(max(rank_of(c), 1.0) / rank)),
                -number(rec.get("started")))

    nearest = rec_name(min(found, key=distance)[0])
    span = f"about {hours_text(lo)}" if hi < lo * 1.05 else f"about {hours_text(lo)} to {hours_text(hi)}"
    text = f"{span}{f' for {count} runs' if count > 1 else ''} (from {len(found)} of your runs, nearest: '{nearest}')."
    basis = (f"Each of your finished or stopped runs like this one (same model, GPU, quantization, resolution, batch "
             f"size, checkpointing, adapter and its layers, optimizer, thinning, identity loss, sampling on or off; "
             f"block swap within {SWAP_WITHIN}; rank, sample, probe and save intervals within {RANK_WITHIN:g}x): its "
             f"seconds per step x {steps} steps x its own wall time per training second, both measured after the "
             f"first {int(SKIP_SHARE * 100)}% of its steps (at least {SKIP_MIN}), over at least {MIN_MEASURED} steps "
             "(samples and probes included, as it had them)"
             + (f", times {count} runs one after another" if count > 1 else "")
             + ". Model loading, caching and the first compile are not counted.")
    return line(text, "ok", basis)


# ---- the disk line
def folder_facts(folder: Path, job: str) -> dict:
    ckpt, states = [], []
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return {"ckpt": [], "pictures": 0, "picture_bytes": 0, "states": []}
    for e in entries:
        try:
            if e.is_file(follow_symlinks=False):
                c = ckptnames.parse(e.name, job=job)  # (no prefix: the job's file tag is not known here; a final save reads "other")
                if c is not None and c.kind in ("step", "other") and c.rank is None and c.expert is None:
                    ckpt.append(e.stat().st_size)
            elif e.is_dir(follow_symlinks=False) and e.name.startswith("state_"):
                states.append(tree_bytes(Path(e.path)))
        except OSError:
            continue
    pictures, picture_bytes = 0, 0
    samples = folder / "samples"
    for root, _dirs, files in os.walk(samples):
        for name in files:
            if Path(name).suffix.lower() in IMAGE_SUFFIXES:
                try:
                    picture_bytes += os.stat(os.path.join(root, name)).st_size
                    pictures += 1
                except OSError:
                    continue
    return {"ckpt": ckpt, "pictures": pictures, "picture_bytes": picture_bytes, "states": states}


def tree_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total


class Estimator:
    """estimate() with a small cache of folder_facts, kept per run folder while its change time and its samples
    folder's are the same (a folder is read again when a file was added or removed in either)."""

    def __init__(self, limit: int = 64):
        self.limit = limit
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._resolved: dict = {}  # record key -> (folder or None, status.json change time)
        self._history_key = None
        self._measured: tuple = (None, [])  # (the record file's (size, change time), its rows)

    @staticmethod
    def stamp(folder: Path) -> tuple:
        out = [str(folder)]
        for p in (folder, folder / "samples"):
            try:
                out.append(os.stat(p).st_mtime_ns)
            except OSError:
                out.append(None)
        return tuple(out)

    def measured(self) -> list:
        """The measured-run rows, read again only when the record file's size or change time changed."""
        from rulztrainer import measured as M

        try:
            st = os.stat(M.RECORD_FILE)
            sig = (st.st_size, st.st_mtime_ns)
        except OSError:
            sig = None
        with self._lock:
            if sig is not None and self._measured[0] == sig:
                return self._measured[1]
        rows = M.load()
        with self._lock:
            self._measured = (sig, rows)
        return rows

    @staticmethod
    def status_stamp(folder):
        try:
            return os.stat(Path(folder) / "status.json").st_mtime_ns
        except OSError:
            return None

    def cached_dir(self, job_dir_of, history_key):
        """job_dir_of with its answers kept per record while the history (history_key) and the answer's status.json
        are unchanged: a second identical request reads no run folder. Without a key nothing is kept."""
        if job_dir_of is None or history_key is None:
            return job_dir_of

        def one(rec, records):
            key = str(rec.get("id") or rec.get("job"))
            with self._lock:
                kept = self._resolved.get(key)
            if kept is not None and (kept[0] is None or self.status_stamp(kept[0]) == kept[1]):
                return kept[0]
            where = job_dir_of(rec, records)
            with self._lock:
                self._resolved[key] = (where, self.status_stamp(where) if where is not None else None)
            return where

        return one

    def facts(self, folder: Path, job: str) -> dict:
        key, stamp = (str(folder), job), self.stamp(folder)
        with self._lock:
            kept = self._items.get(key)
            if kept is not None and kept[0] == stamp:
                self._items.move_to_end(key)
                return kept[1]
        got = folder_facts(folder, job)
        with self._lock:
            self._items[key] = (stamp, got)
            self._items.move_to_end(key)
            while len(self._items) > self.limit:
                self._items.popitem(last=False)
        return got

    def estimate(self, cfg, run_as: dict | None = None, *, records=(), job_dir_of: Callable | None = None,
                 gpu_rows=(), free_bytes: Callable[[Path], tuple[int, str]] | None = None, history_key=None,
                 measured_rows: Callable[[], list] | None = None) -> dict:
        """{"vram", "time", "disk"}: each a line(). cfg: a TrainConfig; run_as: the draft's run set; records: the
        history records; job_dir_of(record, records): the run folder that still holds the record's run (or None);
        gpu_rows: this PC's GPUs (nvidia-smi rows); free_bytes(path) -> (free bytes, the drive's name). history_key: any
        object that stays the same while the history is unchanged (the resolver's HistoryIndex): the resolved run
        folders are kept for it (and re-checked against their status.json's change time). measured_rows(): the
        measured-run rows (default: the record file, read again only when it changed). Never raises."""
        with self._lock:
            if history_key is not self._history_key:
                self._resolved.clear()
                self._history_key = history_key
        out: dict = {}
        count = 1
        try:
            cfg_dict = cfg.to_dict()
        except Exception:  # noqa: BLE001 - the lines that need it say they cannot be worked out
            cfg_dict = {}
        if (run_as or {}).get("mode") == "seeds":
            try:
                count = max(1, len(S.resolve_seeds(S.own_seed(cfg_dict), run_as.get("seeds") or "")))
            except Exception:  # noqa: BLE001 - a seeds text that does not parse: one run (the summary says so)
                count = 1
        steps = {"vram": lambda: vram_line(cfg, gpu_rows, (measured_rows or self.measured)()),
                 "time": lambda: time_line(cfg, cfg_dict, records, count),
                 "disk": lambda: self.disk_line(cfg, cfg_dict, records, self.cached_dir(job_dir_of, history_key),
                                                free_bytes, count)}
        for name, fn in steps.items():
            try:
                out[name] = fn()
            except Exception as e:  # noqa: BLE001 - one line failing leaves the others
                out[name] = failed(e)
        return out

    def disk_line(self, cfg, c: dict, records, job_dir_of, free_bytes, count: int) -> dict:
        folder = Path(cfg.output_dir)
        free, drive = (free_bytes or default_free)(folder)
        free_text = f"{free / GIB:.0f} GB free on {drive}" if free is not None else "free space unknown"
        family, rank = cfg.arch_name(), rank_of(c)
        linear = cfg.network_type in RANK_LINEAR and not cfg.finetune
        names, ckpt_each, pic_each, state_each = [], 0.0, 0.0, 0.0
        for rec in records or []:
            rc = rec_config(rec)
            if rc is None or not is_local(rec) or family_of(rec, rc) != family or job_dir_of is None:
                continue
            if rec.get("state") in ("running", "failed", "error"):
                continue
            if value(rc, "network_type") != value(c, "network_type") or bool(value(rc, "finetune")) != cfg.finetune:
                continue
            if not same_adapter_size(rc, c):
                continue
            if linear and (rank_of(rc) <= 0 or rank <= 0):
                continue
            if not linear and not cfg.finetune and rank_of(rc) != rank:
                continue
            where = job_dir_of(rec, records)
            if where is None or not Path(where).is_dir():
                continue
            facts = self.facts(Path(where), str(rec.get("job") or Path(where).name))
            if not facts["ckpt"]:
                continue
            scale = rank / rank_of(rc) if linear else 1.0
            names.append(rec_name(rec))
            ckpt_each = max(ckpt_each, sorted(facts["ckpt"])[len(facts["ckpt"]) // 2] * scale)
            if facts["pictures"]:
                pic_each = max(pic_each, facts["picture_bytes"] / facts["pictures"])
            if facts["states"]:
                state_each = max(state_each, max(facts["states"]) * scale)
        if not names:
            return line(f"No finished run like this on disk yet to size it from; {free_text}.", "unknown",
                        "Sized from your own earlier runs' folders (same model, adapter and rank); none is left that "
                        "matches.")
        steps = int(cfg.steps)
        # (an interval counted in epochs: steps = n x this)
        spe = approx_steps_per_epoch(cfg) if any(getattr(cfg, u) == "epochs" for u in EVERY_KEYS.values()) else 1
        save_every = cfg.every_in_steps("save_every", spe)
        sample_every = cfg.every_in_steps("sample_every", spe)
        n_steps = steps // save_every if save_every > 0 else 0
        if cfg.keep_checkpoints > 0:
            n_steps = min(n_steps, cfg.keep_checkpoints)
        n_ckpt = n_steps + 1 + len(cfg.lookahead_switches())  # (and the final save, and a LoRA at each timestep switch)
        parts = [f"{n_ckpt} checkpoint{'s' if n_ckpt != 1 else ''} of {ckpt_each / GIB:.2f} GB"]
        total = n_ckpt * ckpt_each
        n_prompts = len(cfg.sample_prompts or [])  # (no prompts: the trainer renders no samples)
        pictures = ((steps // sample_every if sample_every > 0 else 0) + (1 if cfg.sample_before_training else 0)) \
            * n_prompts
        not_counted = ["model downloads", "caches", "probe pictures"]
        if n_prompts > 0 and (cfg.sample_every > 0 or cfg.sample_before_training):
            if pic_each:
                parts.append(f"{pictures} sample pictures {pictures * pic_each / GIB:.2f} GB")
                total += pictures * pic_each
            else:
                not_counted.insert(0, "sample pictures")
        if cfg.save_state and not cfg.race:
            if state_each:
                every = cfg.every_in_steps("save_state_every", spe) or save_every
                saves = (steps // every if every > 0 else 0) + 1
                kept = min(cfg.keep_states, saves) if cfg.keep_states > 0 else saves
                parts.append(f"training state {kept * state_each / GIB:.2f} GB")
                total += kept * state_each
            else:
                not_counted.insert(0, "training state")
        if cfg.finetune and cfg.finetune_save_delta:
            delta = G.model_gb_row(cfg).get("bf16", 0.0) * GIB
            parts.append(f"the fine-tune's saved delta about {delta / GIB:.1f} GB (the model's bf16 size)")
            total += delta
        total *= count
        sentence = f"about {total / GIB:.1f} GB{f' for {count} runs' if count > 1 else ''} ({', '.join(parts)}"
        sentence += f"{' each' if count > 1 else ''}); {free_text}."
        basis = (f"Sizes measured in your own finished runs' folders with the same model, adapter type and size "
                 f"settings, trained layers (targets and blocks) and rank "
                 f"({', '.join(f'{n!r}' for n in names[:3])}"
                 f"{' and more' if len(names) > 3 else ''}), times what save_every, keep_checkpoints, sample_every and "
                 f"save_state leave. Not counted: {', '.join(not_counted)}.")
        if free is None:
            return line(sentence, "ok", basis)
        if total > free * WARN_SHARE:
            return line(f"{sentence[:-1]} - more than {int(WARN_SHARE * 100)}% of the free space.", "warn", basis)
        return line(sentence, "ok", basis)


def default_free(folder: Path) -> tuple[int | None, str]:
    """(free bytes, the drive's name) of the drive holding `folder` (the nearest folder that exists), (None, "") when
    it cannot be read."""
    try:
        where = Path(folder).resolve()
    except (OSError, ValueError):
        return None, ""
    for p in (where, *where.parents):
        if p.exists():
            try:
                return shutil.disk_usage(p).free, (p.anchor or str(p))
            except OSError:
                return None, ""
    return None, ""


def estimate(cfg, run_as=None, **kw) -> dict:
    """Estimator().estimate(...) with a fresh cache (the pure form; the route keeps one Estimator)."""
    return Estimator().estimate(cfg, run_as, **kw)
