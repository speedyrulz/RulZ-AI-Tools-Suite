"""Start a run from a checkpoint of an earlier run (config `start.run`): the LoRA factors it begins with, and what the
earlier runs trained and held out (rulzllm.data.history), which decides the split of its data.

    start = of(cfg, job, with_lora=True)      # None without start.run; StartRefused says why it cannot be used
    build_dataset(..., **data_args(cfg, start))
    store(job, start)                         # <job>/start, before the run writes anything else
    apply(start, lora_set)                    # the factors into the fresh LoRA, bit for bit

<job>/start/ holds all a continued run needs of the earlier one, which is only read and may be deleted afterwards:

    lora.safetensors, lora_config.json   the checkpoint's own files, byte for byte
    history.json                         what all earlier runs trained and held out
    start.json                           {format, run, path, step, lora_sha256, history_sha256, base, epoch_progress,
                                         held_out, held_out_texts, training_hash, data_fingerprint, generation}

`held_out` is the checkpoint's held-out loss or null, `held_out_texts` a sha256 over the texts behind it
(history.texts_key), `generation` how many runs came before this one. The folder is written under a temporary name and
moved into place whole. A resume reads only this folder.

What the run says about it: status.json `start` (status), and in words lines, nothing_held_out and about.

No torch at import: the WebUI uses pick, read, problem, of and the texts.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import keep
from .data import history as hist

FOLDER, INFO, HISTORY = "start", "start.json", "history.json"
FORMAT = "rulzllm-start-1"
TMP_PREFIX = ".start-"
LORA, LORA_CONFIG, STATE = "lora.safetensors", "lora_config.json", "trainer_state.json"
CHECKPOINT_FORMAT = "rulzllm-checkpoint-1"  # rulzllm.checkpoint.FORMAT, which cannot be imported here (it needs torch)
SAME_LORA = ("rank", "alpha", "rslora", "modules", "rank_per_module", "alpha_per_module")  # as checkpoint.restore
COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")  # as rulzllm.train's
RENAME_SECONDS = 60.0  # as rulzllm.checkpoint's
OTHER_RUN = "Choose another run, or start from the base model."


class StartRefused(ValueError):
    """The run cannot continue from that checkpoint; the message is for the user."""


class StartUnknown(StartRefused):
    """Refused because what the earlier run trained is not known: start.unchecked lets the run go on (except with
    start.data: new)."""


@dataclass
class Start:
    info: dict                   # start.json
    lora_config: dict
    history: hist.History
    files: dict[str, bytes] = field(default_factory=dict)  # the checkpoint's files, until store()
    folder: Path | None = None   # <job>/start, once it is there

    def label(self) -> str:
        return f"{self.info['run']} step-{self.info['step']}"


# ------------------------------------------------------------------------------------------------ the earlier run
def complete_steps(job) -> list[int]:
    """The steps of a run's complete checkpoints, in order (not those kept under a temporary name or set aside)."""
    try:
        names = [p.name for p in (Path(job) / "checkpoints").iterdir()]
    except OSError:
        return []
    steps = (int(m.group(1)) for m in (re.fullmatch(r"step-(\d+)", n) for n in names) if m)
    return sorted(s for s in steps if keep.is_complete(job, s))


def can_resume(job) -> bool:
    """Whether a resume finds a checkpoint in `job`: one in place, or a complete one the trainer kept under its
    temporary name (rulzllm.checkpoint.kept_tmp)."""
    if complete_steps(job):
        return True
    try:
        kept = [p for p in (Path(job) / "checkpoints").iterdir()
                if re.fullmatch(r"\.tmp-step-\d+-\d+-[0-9a-f]+", p.name)]
    except OSError:
        return False
    return any(all((p / n).is_file() for n in keep.CHECKPOINT_FILES) for p in kept)


def _state(job, step: int) -> dict:
    state = json.loads((Path(job) / "checkpoints" / f"step-{step}" / STATE).read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{STATE} is not of a version this trainer reads")
    return state


def _unreadable(job, step: int, e: Exception) -> StartRefused:
    return StartRefused(f"Checkpoint step-{step} of {Path(job).name} cannot be read ({type(e).__name__}: {e}). It may "
                        f"have been deleted just now. Choose another checkpoint.")


def pick(job, step: int | None = None) -> int:
    """The checkpoint of the run in `job` to continue from: `step`, else the one with the lowest held-out loss of
    those on disk, else the newest."""
    name, steps = Path(job).name, complete_steps(job)
    if not steps:
        raise StartRefused(f"{name} has no complete checkpoint to continue from.")
    if step is not None:
        if int(step) not in steps:
            raise StartRefused(f"{name} has no complete checkpoint step-{step}. It has "
                               f"{', '.join(f'step-{s}' for s in steps)}.")
        return int(step)
    try:
        best = keep.best_of(_state(job, steps[-1]).get("held_out"), steps)
    except (OSError, ValueError) as e:
        raise _unreadable(job, steps[-1], e) from None
    return best[0] if best else steps[-1]


def _folder(cfg, job) -> Path:
    parent = Path(cfg.start.run)
    if not parent.is_dir():
        raise StartRefused(f"The run to continue from is not there: {parent}")
    if job is not None and Path(job).resolve() == parent.resolve():
        raise StartRefused(f"A run cannot continue from its own folder ({parent}). Give the new run another output "
                           f"folder, or resume the run to go on with it.")
    return parent


def read_parent(cfg, job=None, *, with_lora: bool = True) -> Start:
    """The earlier run's checkpoint and history, whole in memory: from here on it may be pruned or deleted. `job`: the
    new run's folder."""
    from . import config as rcfg

    parent = _folder(cfg, job)
    name, step = parent.name, pick(parent, cfg.start.step)
    folder = parent / "checkpoints" / f"step-{step}"
    try:
        files = {n: (folder / n).read_bytes() for n in ((LORA,) if with_lora else ()) + (LORA_CONFIG,)}
        state, lora_config = _state(parent, step), json.loads(files[LORA_CONFIG])
        if not isinstance(lora_config, dict):
            raise ValueError(f"{LORA_CONFIG} is damaged")
        if not keep.is_complete(parent, step):  # (a deletion makes it incomplete first: what was read before is whole)
            raise FileNotFoundError(str(folder))
        fingerprint = str(state["data_fingerprint"])
    except (OSError, ValueError, KeyError) as e:
        raise _unreadable(parent, step, e) from None
    then = rcfg.normalised(state.get("config"))
    if then is None:
        raise StartRefused(f"The settings of {name} cannot be read by this version of the trainer. {OTHER_RUN}")
    then = rcfg.from_dict(then)
    texts, unknown = None, None
    try:
        h, texts = hist.of_run(parent, fingerprint, then.data, name=name, step=step,
                               tokenizer=lambda: _tokenizer(then.model, state.get("base")))
    except hist.HistoryUnknown as e:
        unknown = str(e)
        h = hist.History(runs=[{"name": name, "step": step, "how": "unknown", "rows": 0, "tokens": False}],
                         unknown=True)
    if then.start.run:
        try:
            older = read(parent).history
        except StartRefused:
            unknown = unknown or f"it continues from an earlier run itself, and its {FOLDER} folder cannot be read"
            older = hist.History(unknown=True)
        h.merge(older)
    if h.unknown:
        why = unknown or "it was started without this check itself"
        if cfg.start.data == hist.NEW:
            raise StartRefused(f"What {name} was trained on is not known: {why}. So it is not known which rows are "
                               f"new. Set start.data to all, or choose another run.")
        if not cfg.start.unchecked:
            raise StartUnknown(f"What {name} was trained on is not known: {why}. The held-out loss may then measure "
                               f"text that was trained before, so it can look better than it is. Set start.unchecked "
                               f"to true to continue anyway, or choose another run.")
    held = dict((int(s), v) for s, v in state.get("held_out") or ())
    info = {"format": FORMAT, "run": name, "path": str(parent.resolve()), "step": step,
            "lora_sha256": hashlib.sha256(files[LORA]).hexdigest() if with_lora else None, "history_sha256": None,
            "base": state.get("base"), "epoch_progress": state.get("epoch_progress"), "held_out": held.get(step),
            "held_out_texts": texts, "training_hash": state.get("training_hash"), "data_fingerprint": fingerprint,
            "generation": len(h.runs)}
    start = Start(info, lora_config, h, files)
    if with_lora:
        _check_factors(start, files[LORA])
    return start


def _tokenizer(cfg_model, base):
    """The tokenizer the earlier run had, for the text documents of a run without a list of its data."""
    from .source import resolve_source, tokenizer_of

    revision = (base or {}).get("revision") or cfg_model.revision
    try:
        return tokenizer_of(resolve_source(cfg_model.path, weights=False, revision=revision).path)
    except Exception as e:  # noqa: BLE001  (the model's folder is gone, no internet ...)
        raise hist.HistoryUnknown(f"it was made before 0.14.0, so it has no list of its data, and the tokenizer of "
                                  f"{cfg_model.path} to find its texts again cannot be read "
                                  f"({type(e).__name__}: {e})") from None


def _check_factors(start: Start, data: bytes) -> None:
    """The file is whole and holds finite fp32 numbers only."""
    import numpy as np
    from safetensors import SafetensorError
    from safetensors.numpy import load

    try:
        if hashlib.sha256(data).hexdigest() != start.info["lora_sha256"]:
            raise ValueError("it is not the file this run started with")
        tensors = load(data)
        for k, t in tensors.items():
            if t.dtype != np.float32 or not np.isfinite(t).all():
                raise ValueError(f"{k} is not made of finite fp32 numbers")
    except (ValueError, KeyError, SafetensorError) as e:
        raise StartRefused(f"The LoRA of {start.label()} is damaged ({e}). Choose another checkpoint.") from None


# ------------------------------------------------------------------------------------------------ checks
def _same_shape(cfg, name: str, lora_config: dict) -> None:
    for key, mine in (("rank", int(cfg.lora.rank)), ("alpha", float(cfg.lora.alpha)),
                      ("rslora", bool(cfg.lora.rslora))):
        theirs = lora_config.get(key)
        if theirs != mine:
            show = (lambda v: str(v).lower() if isinstance(v, bool) or v is None else f"{v:g}")
            raise StartRefused(f"lora.{key} is {show(mine)}, but {name} was trained with {show(theirs)}. A continued "
                               f"run keeps the LoRA settings of the run it starts from.")


def check_lora(cfg, start: Start) -> None:
    """rank, alpha and rslora against the config. Which modules carry the LoRA is compared by the trainer."""
    _same_shape(cfg, start.info["run"], start.lora_config)


def same_targets(cfg, start: Start) -> bool:
    """Whether lora.targets and lora.exclude are written as in the earlier run (then they pick the same modules)."""
    c, mine = start.lora_config, cfg.lora
    return c.get("targets") == mine.targets and list(c.get("exclude") or []) == list(mine.exclude or [])


def _cheap_base(cfg, name: str, base: dict | None) -> None:
    """The base model as far as the config tells: its format, and folder or repo. The weights are compared at the
    start of the run (rulzllm.train.check_resume_base)."""
    if not base:
        return
    if base.get("base_format") != cfg.model.base_format:
        raise StartRefused(f"model.base_format is {cfg.model.base_format}, but {name} was trained on "
                           f"{base.get('base_format')}. Set it to {base.get('base_format')}, or start from the base "
                           f"model.")
    path, pin = str(cfg.model.path), cfg.model.revision
    local = Path(path).is_dir()
    if (base.get("kind") == "local") != local or (not local and base.get("repo") != path):
        theirs = base.get("path") if base.get("kind") == "local" else base.get("repo")
        raise StartRefused(f"{name} was trained on another base model ({theirs}) than this run ({path}). Choose that "
                           f"model, or start from the base model.")
    commit = str(base.get("revision") or "")
    if not local and commit and pin and COMMIT_RE.fullmatch(pin) and not commit.startswith(pin):
        raise StartRefused(f"model.revision {pin} is another commit than the {commit[:12]} {name} trained on. Set "
                           f"model.revision to {commit} (or remove it), or start from the base model.")


def problem(cfg, job=None) -> str | None:
    """What keeps this config from continuing from start.run, as far as it shows without reading the data or the
    weights; None when nothing does, or without start.run. `job`: the new run's folder (default cfg.output_dir)."""
    if not cfg.start.run:
        return None
    try:
        parent = _folder(cfg, job or cfg.output_dir)
        step = pick(parent, cfg.start.step)
        try:
            state = _state(parent, step)
            lora_config = json.loads((parent / "checkpoints" / f"step-{step}" / LORA_CONFIG)
                                     .read_text(encoding="utf-8"))
            if not isinstance(lora_config, dict):
                raise ValueError(f"{LORA_CONFIG} is damaged")
        except (OSError, ValueError) as e:
            raise _unreadable(parent, step, e) from None
        _same_shape(cfg, parent.name, lora_config)
        _cheap_base(cfg, parent.name, state.get("base"))
    except StartRefused as e:
        return str(e)
    return None


# ------------------------------------------------------------------------------------------------ <job>/start
def store(job, start: Start) -> None:
    """Write <job>/start whole, in place of a leftover one."""
    job = Path(job)
    final, tmp = job / FOLDER, job / f"{TMP_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}"
    history = json.dumps(start.history.to_dict(), separators=(",", ":")).encode("utf-8")
    start.info["history_sha256"] = hashlib.sha256(history).hexdigest()
    clear(job)
    if final.exists():
        raise StartRefused(f"{final} is in the way: this trainer did not make it. Move it, or give the new run another "
                           f"output folder.")
    try:
        tmp.mkdir()
        for name, data in {**start.files, HISTORY: history,
                           INFO: json.dumps(start.info, indent=1).encode("utf-8")}.items():
            with open(tmp / name, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        _rename(tmp, final)
    except OSError as e:
        raise StartRefused(f"{final} cannot be written ({type(e).__name__}: {e}).") from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    start.folder, start.files = final, {}


def _rename(src: Path, dst: Path) -> None:
    """Rename a folder. On Windows that waits for whatever has a new file in it open (a virus scan, a backup)."""
    deadline = time.monotonic() + RENAME_SECONDS
    while True:
        try:
            return os.rename(src, dst)
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def clear(job) -> None:
    """Remove what an earlier start left in a folder without checkpoints (a `start` folder that is not one stays)."""
    job = Path(job)
    for p in [job / FOLDER, *job.glob(TMP_PREFIX + "*")]:
        if (p / INFO).is_file() or (p.name != FOLDER and p.is_dir()):
            try:
                shutil.rmtree(p)
            except OSError as e:
                if p.name == FOLDER:
                    raise StartRefused(f"{p}, left by an earlier start, cannot be removed ({type(e).__name__}: {e}). "
                                       f"Close the program that has a file in it open.") from None


def read(job) -> Start:
    """<job>/start of a run that has started. The LoRA itself is only read when it is needed (factors)."""
    folder = Path(job) / FOLDER
    try:
        info = json.loads((folder / INFO).read_text(encoding="utf-8"))
        raw = (folder / HISTORY).read_bytes()
        if info["format"] != FORMAT:
            raise ValueError(f"{INFO} is not of a version this trainer reads")
        if hashlib.sha256(raw).hexdigest() != info["history_sha256"]:
            raise ValueError(f"{HISTORY} is not the one this run started with")
        lora_config = json.loads((folder / LORA_CONFIG).read_text(encoding="utf-8"))
        return Start(info, lora_config, hist.History.from_dict(json.loads(raw)), folder=folder)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise StartRefused(f"{folder} is missing or damaged ({type(e).__name__}: {e}). This run continues from an "
                           f"earlier run and cannot split its data without that folder. Put it back from a copy, or "
                           f"start a new run in another output folder.") from None


def of(cfg, job, *, with_lora: bool = False) -> Start | None:
    """What the run of this config starts from, or None: a run that can be resumed has its own copy, any other reads
    the earlier run (StartRefused when it cannot be used)."""
    if not cfg.start.run:
        return None
    if job is not None and can_resume(job):
        if not (Path(job) / FOLDER).exists():
            _folder(cfg, job)  # (says it when the folder is the earlier run's)
            raise StartRefused(f"{job} already has checkpoints, but no {FOLDER} folder: it holds another run, or lost it. Give the "
                               f"new run another output folder.")
        return read(job)
    start = read_parent(cfg, job, with_lora=with_lora)
    check_lora(cfg, start)
    _cheap_base(cfg, start.info["run"], start.info["base"])
    return start


def data_args(cfg, start: Start | None) -> dict:
    """The arguments of rulzllm.data.build_dataset (and _build) that a continued run adds."""
    return {} if start is None else {"history": start.history, "only_new": cfg.start.data == hist.NEW}


def model_of(cfg_model, start: Start | None):
    """The model config with the Hugging Face commit the earlier run trained on, when a branch, a tag or nothing is
    asked for: a continued run uses that commit wherever the branch points now."""
    base = (start.info.get("base") or {}) if start is not None else {}
    pin = cfg_model.revision
    if (base.get("kind") != "hub" or not base.get("revision") or base.get("repo") != str(cfg_model.path)
            or Path(cfg_model.path).is_dir() or (pin and COMMIT_RE.fullmatch(pin))):
        return cfg_model
    return dataclasses.replace(cfg_model, revision=base["revision"])


# ------------------------------------------------------------------------------------------------ in words
def status(start: Start, cfg, build) -> dict:
    """status.json's `start` (also in the answers of `--check` and of Check data): {run, path, step, held_out,
    same_held_out, data, unknown, generation, epoch_progress}. `held_out` is the checkpoint's held-out loss or None;
    `same_held_out` whether it was measured on the texts this run holds out, None when that is not known."""
    info, loss = start.info, start.info.get("held_out")
    texts = info.get("held_out_texts")
    same = None if not texts else texts == hist.texts_key(hist.tokens_key(s.input_ids) for s in build.held_out)
    return {"run": info["run"], "path": info["path"], "step": info["step"],
            "held_out": loss if isinstance(loss, (int, float)) and math.isfinite(loss) else None,
            "same_held_out": same, "data": cfg.start.data, "unknown": start.history.unknown,
            "generation": info["generation"], "epoch_progress": info.get("epoch_progress")}


def lines(start: dict, split: dict) -> list[str]:
    """What the data of a continued run is made of, for the log and Check data. `start`: status(); `split`: the data
    report's `held_out` (or the `held_out_split` of prepare.summary)."""
    n, run, step = split["start"], start["run"], start["step"]
    by = run if start["generation"] == 1 else f"{run} or a run before it"
    out = [f"Continues from {run}, step {step}. Trained before: {n['trained_before']} rows. Held out before: "
           f"{n['held_out_before']}. New: {n['new_train'] + n['new_held_out']} ({n['new_train']} to train, "
           f"{n['new_held_out']} held out)."]
    if n["data"] == hist.NEW and n["trained_before"]:
        out.append(f"Only new rows: what {by} already trained is left out of the {n['trained_before']} rows that were "
                   f"trained before.")
    if n["mixed"]:
        out.append(f"{n['mixed']} rows are left out because {by} had rows of the same group both in training and "
                   f"held out." + (" If you turned on \"Keep chats together\" for this run, turn it off to use them."
                              if split.get("by_chat") else ""))
    if n["samples_left_out"] and n["data"] != hist.NEW:
        out.append(f"{n['samples_left_out']} later parts of long sessions are left out because {by} held out the same "
                   f"text.")
    done = start.get("epoch_progress")
    if n["trained_before"] and isinstance(done, (int, float)) and 0 < done < 1:
        out.append(f"Step {step} is {max(1, int(done * 100))}% of the way through the first epoch of {run}, so some "
                   f"rows counted as trained were not seen yet.")
    if n["ids_trained"]:
        ids = n["ids_trained"]
        out.append(f"These held-out ids were trained before and stay in training: {', '.join(ids[:8])}"
                   f"{' ...' if len(ids) > 8 else ''}.")
    return out


def nothing_held_out(split: dict) -> str | None:
    """Why a continued run holds nothing out, None when it does (`split` as in lines)."""
    n = split["start"]
    if n["held_out_before"] or n["new_held_out"]:
        return None
    why = (f"what was held out before is among the {n['mixed']} rows that are left out" if n["mixed"] else
           "no row was held out before, and \"Hold out one in\" is 0" if not split.get("every") else
           "the new rows are all needed for training" if n["new_train"] else "every row was already trained")
    return f"Nothing is held out: {why}. There will be no held-out loss."


UNKNOWN = "The held-out loss may measure text that was trained before, so it can look better than it is."


def about(start: dict, measures: bool = True) -> list[str]:
    """Where a run started, for the Monitor (status.json `start`). `measures`: whether the run holds anything out."""
    out, loss = [f"Continues from {start['run']}, step {start['step']}."], start.get("held_out")
    if loss is not None:
        same = start.get("same_held_out")
        out.append(f"Its held-out loss there was {loss:.4f}" + (
            "." if not measures else ", on the same held-out data." if same else
            f", {'on other' if same is False else 'maybe on other'} held-out data, so compare with step 0 of this run "
            f"instead."))
    if start.get("unknown"):
        out.append(f"What the earlier runs trained is not fully known. {UNKNOWN}")
    return out


# ------------------------------------------------------------------------------------------------ the LoRA
def factors(start: Start) -> dict:
    """The LoRA factors as fp32 CPU tensors. StartRefused when the file is gone or damaged."""
    from safetensors.torch import load

    try:
        data = start.files[LORA] if LORA in start.files else (start.folder / LORA).read_bytes()
    except (OSError, TypeError) as e:
        raise StartRefused(f"The LoRA of {start.label()} is not there any more ({e}).") from None
    _check_factors(start, data)
    return load(data)


def same_modules(start: Start, own: dict) -> None:
    """Refused unless the LoRA settings `own` (LoraSet.config(), or its modules alone) are the checkpoint's."""
    for key in SAME_LORA if len(own) > 1 else own:
        theirs, mine = start.lora_config.get(key), own.get(key)
        if theirs != mine:
            what = ""
            if key == "modules":
                diff = sorted(set(theirs or ()) ^ set(mine or ()))
                what = f" ({', '.join(diff[:4])}{' ...' if len(diff) > 4 else ''})" if diff else " (their order)"
            raise StartRefused(f"The LoRA of {start.label()} covers other {key.replace('_', ' ')} than this "
                               f"run{what}. Set lora.targets and lora.exclude as in {start.info['run']}, or start from "
                               f"the base model.")


def apply(start: Start, lora_set) -> None:
    """Put the earlier LoRA into a run's fresh one: the same modules, ranks and scales, exact fp32 copies in place."""
    same_modules(start, lora_set.config())
    try:
        lora_set.load_raw(factors(start))
    except StartRefused:
        raise
    except ValueError as e:
        raise StartRefused(f"The LoRA of {start.label()} does not fit this model ({e}). {OTHER_RUN}") from None
