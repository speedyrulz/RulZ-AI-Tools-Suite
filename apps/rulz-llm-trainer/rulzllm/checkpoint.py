"""Training checkpoints: `<job dir>/checkpoints/step-N/` (M1 contract 4.4). They hold what an exact resume needs and
are never the export format (rsLoRA folding is export-only: rulzllm.model.peft_io.save_peft).

    lora.safetensors     LoraSet.raw_state(): the factors as trained ("<module>.lora_A" / ".lora_B", fp32, unfolded)
    lora_config.json     LoraSet.config() plus what rebuilding the adapters without the model needs: the module kind
                         (linear / embedding), peft_exclude (written as PEFT's exclude_modules) and the ModelInfo
    optimizer.pt         {"optimizer": AdamW state_dict, "scheduler": LambdaLR state_dict}
    rng.pt               python, numpy, torch CPU and every CUDA device's generator state
    trainer_state.json   step, epoch, index in the epoch's step plan, kept blocks, data fingerprint, training_hash,
                         losses and held-out history, versions; written LAST, so its presence marks a complete folder.
                         "extra": true when it was saved only because its held-out loss was a new best

A checkpoint is written into `checkpoints/.tmp-step-N-<pid>-<hex>/` and renamed to `step-N` only when every file is
there and on the disk, so a crash or a full disk during a save leaves the previous checkpoints and never a torn one. A
complete one whose rename was refused to the end (another program kept a file in it open) stays under its temporary
name: `candidates` finds it and `adopt` moves it into place on the next resume. Every file loads
with `torch.load(weights_only=True)` or as JSON / safetensors: nothing in a checkpoint runs code when it is read.

Which ones stay (prune, after every save): the newest one, the newest `keep` ordinary ones, every one the user pinned
(rulzllm.keep) and, with the run's held-out history given, the best measured one of those on disk. An extra one takes no
place among the `keep` and goes once it is none of these. When the pins cannot be read nothing is deleted. A folder to
delete first loses its trainer_state.json, so it is incomplete at once, then the pins are read once more, then it goes.

    path = save(job_dir, step, lora_set=..., info=..., optimizer=..., scheduler=..., state={...}, keep=3)
    ckpt = latest(job_dir)                      # newest complete step-N folder, or None
    verify(ckpt)                                # every file can be read (DamagedCheckpoint)
    restore(ckpt, lora_set=..., optimizer=..., scheduler=...); restore_rng(ckpt)
    lora_set, info = lora_from_checkpoint(ckpt) # for the export: no model weights needed
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import random
import re
import shutil
import time
import uuid
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file

from . import keep as keepio

log = logging.getLogger("rulzllm")

FORMAT = "rulzllm-checkpoint-1"
DIR = "checkpoints"
LORA_FILE = "lora.safetensors"
LORA_CONFIG_FILE = "lora_config.json"
OPTIMIZER_FILE = "optimizer.pt"
RNG_FILE = "rng.pt"
STATE_FILE = "trainer_state.json"
FILES = (LORA_FILE, LORA_CONFIG_FILE, OPTIMIZER_FILE, RNG_FILE, STATE_FILE)
STEP_RE = re.compile(r"step-(\d+)")
TMP_PREFIX = ".tmp-step-"
TMP_RE = re.compile(r"\.tmp-step-(\d+)-\d+-[0-9a-f]+")
DELETING = STATE_FILE + ".deleting"  # trainer_state.json of a checkpoint that is being deleted
DAMAGED_PREFIX = "damaged-"  # damaged-step-N: a checkpoint that could not be read, moved aside by a resume
# on Windows a folder cannot be renamed while any file in it is open: a virus scan or a backup of a fresh optimizer.pt
# (hundreds of MB) can take a while
RENAME_SECONDS = 60.0


class CheckpointError(RuntimeError):
    """A checkpoint that is missing, incomplete or does not match what it is restored into."""


class DamagedCheckpoint(CheckpointError):
    """A checkpoint whose files are there but do not hold what was written (a power loss, a broken copy)."""


# ------------------------------------------------------------------------------------------------ finding them
def checkpoints_dir(job_dir) -> Path:
    return Path(job_dir) / DIR


def step_dir(job_dir, step: int) -> Path:
    return checkpoints_dir(job_dir) / f"step-{int(step)}"


def is_complete(path) -> bool:
    """Every checkpoint file is there (trainer_state.json is written last, so a folder renamed into place always is;
    this also refuses a folder someone emptied or a copy that was cut short)."""
    p = Path(path)
    return p.is_dir() and all((p / f).is_file() for f in FILES)


def list_steps(job_dir, *, complete_only: bool = True) -> list[int]:
    """Step numbers of the `step-N` folders, ascending (only complete ones unless `complete_only` is False)."""
    root = checkpoints_dir(job_dir)
    if not root.is_dir():
        return []
    out = []
    for p in root.iterdir():
        m = STEP_RE.fullmatch(p.name)
        if m and p.is_dir() and (not complete_only or is_complete(p)):
            out.append(int(m.group(1)))
    return sorted(out)


def latest(job_dir) -> Path | None:
    """The newest complete checkpoint folder, or None."""
    steps = list_steps(job_dir)
    return step_dir(job_dir, steps[-1]) if steps else None


def kept_tmp(job_dir) -> list[tuple[int, Path]]:
    """(step, folder) of the complete checkpoints still under their temporary name: the rename into place failed (or
    the process ended just before it)."""
    out = []
    for p in checkpoints_dir(job_dir).glob(TMP_PREFIX + "*"):
        m = TMP_RE.fullmatch(p.name)
        if m and is_complete(p):
            out.append((int(m.group(1)), p))
    return sorted(out)


def candidates(job_dir) -> list[tuple[int, Path]]:
    """(step, folder) of every complete checkpoint a resume can use, the newest step first; of one step the folder in
    place comes before a kept temporary one."""
    out = [(s, step_dir(job_dir, s)) for s in list_steps(job_dir)] + kept_tmp(job_dir)
    return sorted(out, key=lambda x: -x[0])  # (a stable sort)


# ------------------------------------------------------------------------------------------------ rng
def rng_state() -> dict:
    """Every random generator the run could draw from, as tensors and plain numbers (weights_only-loadable): python's
    Mersenne Twister, numpy's, torch's CPU generator and every CUDA device's."""
    version, internal, gauss = random.getstate()
    out = {"python": {"version": int(version), "state": torch.tensor(internal, dtype=torch.int64),
                      "gauss": gauss}, "torch": torch.get_rng_state(), "cuda": []}
    try:
        import numpy as np

        name, keys, pos, has_gauss, cached = np.random.get_state()
        out["numpy"] = {"name": str(name), "keys": torch.from_numpy(keys.astype("int64")), "pos": int(pos),
                        "has_gauss": int(has_gauss), "cached": float(cached)}
    except ImportError:
        out["numpy"] = None
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        out["cuda"] = list(torch.cuda.get_rng_state_all())
    return out


def set_rng_state(state: dict) -> None:
    """The inverse of rng_state(). CUDA states are restored when this process has as many devices (a resume on a
    machine with fewer visible cards restores the ones it has and says so)."""
    py = state["python"]
    random.setstate((py["version"], tuple(int(x) for x in py["state"].tolist()), py["gauss"]))
    torch.set_rng_state(state["torch"])
    npst = state.get("numpy")
    if npst is not None:
        try:
            import numpy as np

            np.random.set_state((npst["name"], npst["keys"].numpy().astype(np.uint32), npst["pos"],
                                 npst["has_gauss"], npst["cached"]))
        except ImportError:
            pass
    cuda = state.get("cuda") or []
    if cuda and torch.cuda.is_available():
        n = torch.cuda.device_count()
        if n < len(cuda):
            log.warning("The checkpoint has %d CUDA generator states, this process sees %d devices: restoring %d",
                        len(cuda), n, n)
        for i, s in enumerate(cuda[:n]):
            torch.cuda.set_rng_state(s, i)


def restore_rng(ckpt) -> None:
    with _reading(ckpt, RNG_FILE):
        state = torch.load(Path(ckpt) / RNG_FILE, weights_only=True, map_location="cpu")
    set_rng_state(state)


# ------------------------------------------------------------------------------------------------ saving
def _lora_config(lora_set, info) -> dict:
    """LoraSet.config() plus what lora_from_checkpoint needs to rebuild the adapters without the model."""
    from rulzllm.model.lora import LoraEmbedding

    d = dict(lora_set.config())
    d["kinds"] = {n: ("embedding" if isinstance(m, LoraEmbedding) else "linear") for n, m in lora_set.layers.items()}
    d["peft_exclude"] = list(lora_set.peft_exclude)
    d["model_info"] = dataclasses.asdict(info) if dataclasses.is_dataclass(info) else dict(vars(info))
    return d


def _write_json(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
        f.write("\n")
    _sync(path)


def _sync(path: Path) -> None:
    """Make sure a file is on the disk: without it a power loss after the rename can leave the folder in place with
    empty files in it. A file system that cannot do that is not a reason to fail a save."""
    with contextlib.suppress(OSError):
        with open(path, "r+b") as f:
            os.fsync(f.fileno())


def _sync_dir(path: Path) -> None:
    """The same for a folder's entries (Windows has no such call)."""
    if os.name == "nt":
        return
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _rename(src: Path, dst: Path) -> None:
    """Rename a checkpoint folder, waiting up to RENAME_SECONDS for another program to close the files in it."""
    deadline, wait, said = time.monotonic() + RENAME_SECONDS, 0.05, False
    while True:
        try:
            os.rename(src, dst)
            return
        except PermissionError as e:
            if time.monotonic() >= deadline:
                raise
            if wait > 0.5 and not said:
                log.warning("Another program has a file in %s open: waiting up to %.0f s to rename it (%s)", src,
                            RENAME_SECONDS, e)
                said = True
            time.sleep(wait)
            wait = min(wait * 1.5, 2.0)


def _sweep_tmp(root: Path) -> None:
    """Remove temporary checkpoint folders of earlier processes (a save that was killed half way). A complete one is a
    checkpoint whose rename failed: it stays for a resume until a newer one is in place (_drop_superseded)."""
    mine = f"-{os.getpid()}-"
    for p in root.glob(TMP_PREFIX + "*"):
        if p.is_dir() and mine not in p.name and not is_complete(p):
            shutil.rmtree(p, ignore_errors=True)


def _drop_superseded(job_dir, step: int) -> None:
    """Remove the kept temporary checkpoints of `step` and before: step-<step> is in place."""
    for s, p in kept_tmp(job_dir):
        if s <= step:
            shutil.rmtree(p, ignore_errors=True)


def adopt(job_dir, step: int, path) -> Path:
    """A checkpoint kept under its temporary name (candidates) moved into place; one in place is returned as it is.
    CheckpointError when another program still has a file in it open."""
    path, final = Path(path), step_dir(job_dir, step)
    if path == final:
        return final
    try:
        if final.exists():  # an incomplete leftover (a damaged one was moved aside before)
            shutil.rmtree(final)
        _rename(path, final)
    except OSError as e:
        raise CheckpointError(f"checkpoint {path} is complete but cannot be moved to {final.name} ({e}): close the "
                              f"program that has a file in it open and resume again") from e
    log.info("Checkpoint step-%d, which could not be moved into place when it was saved, is in place now", step)
    return final


def set_aside(path) -> Path | None:
    """Move a damaged checkpoint out of the way (`damaged-step-N`), or the next save of its step would find it there
    and keep it. A temporary one is deleted (None)."""
    path = Path(path)
    if TMP_RE.fullmatch(path.name):
        shutil.rmtree(path, ignore_errors=True)
        return None
    dst = path.with_name(DAMAGED_PREFIX + path.name)
    if dst.exists():
        dst = path.with_name(f"{DAMAGED_PREFIX}{path.name}-{uuid.uuid4().hex[:8]}")
    try:
        _rename(path, dst)
    except OSError as e:
        raise CheckpointError(f"the damaged checkpoint {path} cannot be moved aside ({e}): delete the folder and "
                              f"resume again") from e
    return dst


def save(job_dir, step: int, *, lora_set, info, optimizer, scheduler, state: dict, keep: int | None = None,
         rng: dict | None = None, held_out: list | None = None) -> Path:
    """Write `checkpoints/step-<step>/` (see the module docstring) and, with `keep`, prune to the newest `keep`
    complete checkpoints, the pinned ones and, with `held_out` (the run's history, this step's row included), the best
    measured one. A complete `step-<step>` that is already there is kept as it is (the same step saved twice:
    a STOP or the end of the run on a save_every step) and returned. `state` is the trainer_state.json content; the
    step, format and time are added here. `rng` (an rng_state() taken earlier) is saved instead of the generators'
    state now: after an attempted step the generators have moved on, the checkpoint must hold where step `step`
    left them."""
    root = checkpoints_dir(job_dir)
    root.mkdir(parents=True, exist_ok=True)
    final = step_dir(job_dir, step)
    if is_complete(final):
        if keep:
            prune(job_dir, keep, held_out=held_out)
        return final
    _sweep_tmp(root)
    tmp = root / f"{TMP_PREFIX}{int(step)}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    written = False
    try:
        try:
            save_file(lora_set.raw_state(), str(tmp / LORA_FILE), metadata={"format": FORMAT})
            _write_json(tmp / LORA_CONFIG_FILE, _lora_config(lora_set, info))
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, tmp / OPTIMIZER_FILE)
            torch.save(rng if rng is not None else rng_state(), tmp / RNG_FILE)
            for name in (LORA_FILE, OPTIMIZER_FILE, RNG_FILE):  # (the JSON files are synced as they are written)
                _sync(tmp / name)
            _write_json(tmp / STATE_FILE, {"format": FORMAT, **state, "step": int(step), "saved": time.time()})
            _sync_dir(tmp)
        except (OSError, RuntimeError, SafetensorError) as e:
            # a full disk is a bare C++ stream error in torch.save; running out of memory stays what it is
            if isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower():
                raise
            shutil.rmtree(tmp, ignore_errors=True)
            try:
                left = shutil.disk_usage(root).free / 2 ** 30
                free = f" ({left:.1f} GiB free on that drive)"
            except OSError:
                left, free = None, ""
            do = "free some space and resume" if left is not None and left < 2 else "resume once the cause is gone"
            stands = f" The earlier checkpoints are still there: {do}." if list_steps(job_dir) else ""
            raise CheckpointError(f"checkpoint step-{int(step)} could not be written to {root}{free}: "
                                  f"{type(e).__name__}: {e}.{stands}") from e
        written = True  # from here the folder is a whole checkpoint: whatever fails, it is not deleted
        try:
            if final.exists():  # an incomplete leftover of the same step (a copy cut short): replaced
                shutil.rmtree(final)
            _rename(tmp, final)
        except OSError as e:
            raise CheckpointError(
                f"checkpoint step-{int(step)} is saved but could not be moved into place ({type(e).__name__}: {e}): "
                f"another program (a virus scan, a backup) may have a file in it open. It is complete and kept as "
                f"{tmp}; a resume (--resume) continues from it") from e
        _sync_dir(root)
    finally:
        if not written and tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    _drop_superseded(job_dir, int(step))
    if keep:
        prune(job_dir, keep, held_out=held_out)
    return final


def prune(job_dir, keep: int, *, held_out: list | None = None) -> list[Path]:
    """Delete the complete checkpoints that nothing protects (module docstring; `held_out`: also keep the best measured
    one) and the incomplete step folders older than the newest complete one. Returns the folders removed. Never raises:
    a checkpoint that stays too long is no reason to end a run."""
    removed: list[Path] = []
    try:
        _prune(job_dir, max(1, int(keep)), held_out, removed)
    except keepio.PinsUnreadable as e:
        log.warning("No old checkpoint is deleted this time: %s", e)
    except Exception as e:  # noqa: BLE001
        log.warning("Old checkpoints could not be cleaned up (%s: %s); the next save tries again", type(e).__name__, e)
    return removed


def _prune(job_dir, keep: int, held_out: list | None, removed: list[Path]) -> None:
    pins = keepio.read_pins(job_dir)
    for s in pins:
        _undo_deleting(step_dir(job_dir, s))
    steps = list_steps(job_dir)
    if not steps:
        return
    extra = {s: _is_extra(step_dir(job_dir, s)) for s in steps}
    protected = {steps[-1], *pins, *[s for s in steps if extra[s] is False][-keep:],
                 *[s for s in steps if extra[s] is None]}  # (not known: it stays until it can be read)
    if held_out is not None:
        best = keepio.best_of(held_out, steps)
        if best is not None:
            protected.add(best[0])
    old = [s for s in steps if s not in protected]
    old += [s for s in list_steps(job_dir, complete_only=False)
            if s < steps[-1] and s not in protected and s not in old and not is_complete(step_dir(job_dir, s))]
    for s in old:
        if _delete(job_dir, s):
            removed.append(step_dir(job_dir, s))


def _is_extra(path: Path) -> bool | None:
    """Whether a checkpoint was saved only because of a new best held-out loss; None when its trainer_state.json cannot
    be opened now (another program has it open). A damaged one counts as ordinary."""
    try:
        return read_state(path).get("extra") is True
    except DamagedCheckpoint:
        return False
    except CheckpointError as e:
        return None if e.__cause__ is not None else False


def _delete(job_dir, step: int) -> bool:
    """Delete one checkpoint folder unless it is pinned by now. A pin set at this very moment is not lost: the folder is
    made incomplete before the last look at the pins, and set_pin looks at the folder after it has written the pin
    (rulzllm.keep.set_pin)."""
    if step in keepio.read_pins(job_dir):
        return False
    path = step_dir(job_dir, step)
    try:
        keepio.replace(path / STATE_FILE, path / DELETING)
    except FileNotFoundError:
        pass  # incomplete already
    except OSError as e:
        log.warning("%s is not deleted this time, another program has a file in it open (%s)", path.name, e)
        return False
    try:
        pinned = step in keepio.read_pins(job_dir)
    except keepio.PinsUnreadable:
        _undo_deleting(path)
        raise
    if pinned:
        _undo_deleting(path)
        return False
    shutil.rmtree(path, ignore_errors=True)
    return True


def _undo_deleting(path: Path) -> None:
    """Make a checkpoint whose deletion had only begun (_delete) complete again."""
    if all((path / (DELETING if name == STATE_FILE else name)).is_file() for name in FILES):
        keepio.replace(path / DELETING, path / STATE_FILE)


# ------------------------------------------------------------------------------------------------ reading
@contextlib.contextmanager
def _reading(ckpt, name: str):
    """What fails while a checkpoint file is read, as an error that names the checkpoint and the file:
    DamagedCheckpoint when the content is not what a save writes, CheckpointError when the file could not be read at
    all (locked, no access, too little memory), which says nothing about the content."""
    try:
        yield
    except CheckpointError:
        raise
    except Exception as e:  # noqa: BLE001  (JSON, safetensors, pickle and zip errors share no base class)
        first = (str(e).strip().splitlines() or ["no message"])[0][:200]
        text = f"checkpoint {Path(ckpt)}: {name} cannot be read ({type(e).__name__}: {first})"
        unread = isinstance(e, (OSError, MemoryError)) or "memory" in first.lower()
        raise (CheckpointError if unread else DamagedCheckpoint)(text) from e


def _load_factors(ckpt: Path) -> dict:
    with _reading(ckpt, LORA_FILE):
        return load_file(str(ckpt / LORA_FILE))


def verify(ckpt) -> dict:
    """Read every file of a checkpoint, as a resume will, and return trainer_state.json. DamagedCheckpoint names the
    folder and the file that is not whole; anything else wrong with it is a plain CheckpointError."""
    ckpt = Path(ckpt)
    state = read_state(ckpt)
    read_lora_config(ckpt)
    with _reading(ckpt, LORA_FILE):  # the header and the length it asks for; closed again (Windows: a later rename)
        with safe_open(str(ckpt / LORA_FILE), framework="pt") as f:
            f.keys()
    for name in (OPTIMIZER_FILE, RNG_FILE):
        with _reading(ckpt, name):
            torch.load(ckpt / name, weights_only=True, map_location="cpu")
    return state


def read_state(ckpt) -> dict:
    """trainer_state.json of a checkpoint folder (refuses an incomplete folder or another format)."""
    ckpt = Path(ckpt)
    if not is_complete(ckpt):
        missing = [f for f in FILES if not (ckpt / f).is_file()]
        raise CheckpointError(f"checkpoint {ckpt} is incomplete (missing {', '.join(missing)})")
    state = _read_json(ckpt, STATE_FILE)
    if state.get("format") != FORMAT:
        raise CheckpointError(f"checkpoint {ckpt} has format {state.get('format')!r}, this trainer reads {FORMAT}")
    return state


def update_state(ckpt, **fields) -> dict:
    """Add or change fields of a complete checkpoint's trainer_state.json, written whole (temporary file, then
    replaced: the folder never lacks its completeness marker). Returns the new state."""
    from rulzllm.common.atomic import writing

    ckpt = Path(ckpt)
    state = read_state(ckpt)
    state.update(fields)
    with writing(ckpt / STATE_FILE) as tmp:
        _write_json(Path(tmp), state)
    return state


def _read_json(ckpt, name: str) -> dict:
    with _reading(ckpt, name):
        with open(Path(ckpt) / name, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    return data


def read_lora_config(ckpt) -> dict:
    return _read_json(ckpt, LORA_CONFIG_FILE)


def restore(ckpt, *, lora_set, optimizer, scheduler) -> dict:
    """Load a checkpoint into a fresh run: the LoRA factors in place (LoraSet.load_raw; the optimizer's parameters
    stay the same objects), then the optimizer and scheduler state. The adapters must match the checkpoint's module
    for module (same targets, ranks and alphas). Returns trainer_state.json. RNG is restored separately and last
    (restore_rng), after everything that draws from the generators."""
    ckpt = Path(ckpt)
    state = read_state(ckpt)
    saved = read_lora_config(ckpt)
    own = lora_set.config()
    for key in ("rank", "alpha", "rslora", "modules", "rank_per_module", "alpha_per_module"):
        if saved.get(key) != own.get(key):
            raise CheckpointError(f"checkpoint {ckpt}: LoRA {key} differs from the adapters built for this run")
    lora_set.load_raw(_load_factors(ckpt))
    # onto the CPU first: load_state_dict moves the state to its parameters' device (a resume may use another card)
    with _reading(ckpt, OPTIMIZER_FILE):
        opt = torch.load(ckpt / OPTIMIZER_FILE, weights_only=True, map_location="cpu")
    optimizer.load_state_dict(opt["optimizer"])
    scheduler.load_state_dict(opt["scheduler"])
    return state


def lora_from_checkpoint(ckpt):
    """(LoraSet, ModelInfo) rebuilt from a checkpoint alone, for the export (rulzllm.model.peft_io.save_peft): each
    adapter wraps a weightless stand-in of its base layer (meta device, the shapes read from the factors), so no model
    weights are read. The factors are the checkpoint's own, on the CPU."""
    from torch import nn

    from rulzllm.model.load import ModelInfo
    from rulzllm.model.lora import LoraEmbedding, LoraLinear, LoraSet

    ckpt = Path(ckpt)
    if not is_complete(ckpt):
        missing = [f for f in FILES if not (ckpt / f).is_file()]
        raise CheckpointError(f"checkpoint {ckpt} is incomplete (missing {', '.join(missing)})")
    cfg = read_lora_config(ckpt)
    raw = _load_factors(ckpt)
    cpu = torch.device("cpu")
    ranks, alphas, kinds = cfg.get("rank_per_module") or {}, cfg.get("alpha_per_module") or {}, cfg.get("kinds") or {}
    layers = {}
    with torch.random.fork_rng(devices=[]):  # the wrappers' init draws from the global generator: leave it alone
        for name in cfg["modules"]:
            a, b = raw.get(f"{name}.lora_A"), raw.get(f"{name}.lora_B")
            if a is None or b is None:
                raise CheckpointError(f"checkpoint {ckpt}: {LORA_FILE} has no factors for {name}")
            rank, alpha = int(ranks.get(name, cfg["rank"])), float(alphas.get(name, cfg["alpha"]))
            if kinds.get(name) == "embedding":  # A [r, vocab], B [dim, r]
                base = nn.Embedding(int(a.shape[1]), int(b.shape[0]), device="meta")
                layers[name] = LoraEmbedding(base, rank, alpha, bool(cfg["rslora"]), device=cpu)
            else:  # A [r, in], B [out, r]
                base = nn.Linear(int(a.shape[1]), int(b.shape[0]), bias=False, device="meta")
                layers[name] = LoraLinear(base, rank, alpha, bool(cfg["rslora"]), device=cpu)
    lora_set = LoraSet(layers=layers, rank=int(cfg["rank"]), alpha=float(cfg["alpha"]), rslora=bool(cfg["rslora"]),
                       targets=cfg.get("targets"), exclude=list(cfg.get("exclude") or []),
                       peft_exclude=list(cfg.get("peft_exclude") or []))
    try:
        lora_set.load_raw(raw)
    except ValueError as e:
        raise CheckpointError(f"checkpoint {ckpt}: {e}") from e
    mi = cfg.get("model_info") or {}
    info = ModelInfo(**{f.name: mi.get(f.name) for f in dataclasses.fields(ModelInfo)})
    return lora_set, info
