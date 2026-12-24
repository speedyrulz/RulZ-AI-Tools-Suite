"""The run config: one YAML file, read into dataclasses (M1 contract section 3).

    cfg = load("run.yaml")        # or from_dict({...})

Unknown keys are refused with their dotted name, so a typo never silently falls back to a default. Paths stay
strings (a Hugging Face repo id is a valid `model.path`). `training_hash(cfg)` covers the keys that change what a
step computes; resume refuses a checkpoint whose hash differs.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
BASE_FORMATS = ("bf16", "int8", "4bit")
SOURCE_KINDS = ("auto", "re", "chat", "sharegpt", "alpaca", "writing", "text")
LONG_SESSIONS = ("cut", "drop", "middle", "parts")  # as rulzllm.data.cutting has them
DETECT_RULES = ("head", "all")
DUPLICATE_RULES = ("keep", "drop")  # as rulzllm.data.rows has them
START_DATA = ("all", "new")  # as rulzllm.data.history has them
SCHEDULES = ("cosine", "linear", "constant")
LOSSES = ("liger", "chunked")
GPU_MODES = ("one", "two_copies", "split", "train_helper")
GPU_BALANCE = ("auto", "even")


class ConfigError(ValueError):
    """A config the trainer refuses, with the dotted key in the message."""


@dataclass
class ModelConfig:
    path: str = ""
    base_format: str = "int8"
    prepared_dir: str | None = None
    revision: str | None = None  # a Hugging Face repo's branch, tag or commit to pin (None = its main branch)


@dataclass
class SourceConfig:
    path: str = ""
    kind: str = "auto"


@dataclass
class HeldOutConfig:
    every: int = 8
    ids: list[str] = field(default_factory=list)
    # Hold out whole chats, sessions and texts by what they are instead of by their line in a file, so a newer export
    # keeps every row on its side. Off is the rule of every run made before 0.14.0; left out of configs like `detect`.
    stable: bool = False


@dataclass
class DataConfig:
    sources: list[SourceConfig] = field(default_factory=list)
    max_tokens: int = 16384
    long_sessions: str = "cut"
    held_out: HeldOutConfig = field(default_factory=HeldOutConfig)
    text_window: int = 4096
    text_overlap: int = 256
    # How `kind: auto` tells an RE export (rows with task ids) from plain chat: "head" by a file's first rows, "all" by
    # searching the whole file for a task id. Runs made before 0.12.0 have no such key, so the default is their rule
    # and "head" is left out wherever configs are written, hashed or compared; the WebUI writes "all" for new runs.
    detect: str = "head"
    # Samples that repeat an earlier one word for word: "keep" trains them all and only reports them, as every version
    # before 0.14.0 did; "drop" leaves them out. Left out of configs at its default like `detect`.
    duplicates: str = "keep"


@dataclass
class LoraConfig:
    rank: int = 16
    alpha: float = 32.0
    rslora: bool = False
    targets: Any = "all-linear"  # "all-linear" or a list of module-name suffixes (q_proj, ...)
    exclude: list[str] = field(default_factory=list)


@dataclass
class TrainConfig:
    epochs: float = 2.0
    max_steps: int | None = None
    tokens_per_step: int = 16384
    lr: float = 1e-4
    warmup_steps: int = 10
    schedule: str = "cosine"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 1234
    eval_every: int = 25
    save_every: int = 25
    keep_checkpoints: int = 3
    keep_best: bool = False  # also keep the checkpoint with the lowest held-out loss
    early_stop: int = 0  # end the run after this many held-out measurements without a new best (0 = off)


@dataclass
class MemoryConfig:
    tile_mlp: int = 2048
    activation_offload: bool = True
    keep_blocks: Any = "auto"  # "auto" or an int >= 0
    block_swap: int = 0
    loss: str = "liger"
    ce_chunk: int = 1024
    vram_limit_gb: float | None = None  # cap on the card's usable memory (GiB); None = what the card has free


@dataclass
class ExportConfig:
    gguf: bool = True
    llama_cpp_dir: str | None = None
    logits_check: bool = True
    best: bool = False  # a finished run also exports its best checkpoint, into exports/


@dataclass
class GpusConfig:
    """Which cards train and how (M3 contract section 1). `devices` are nvidia-smi indices (the trainer sets
    CUDA_DEVICE_ORDER=PCI_BUS_ID, so they are torch's too); devices[0] is the primary card. one: one card, one model
    copy. two_copies: a whole model copy on each of two cards, each training its share of every step's samples (by
    measured tokens/s with balance auto, equal shares with even). split: one model whose decoder layers are divided
    over two cards (split_plan "cuda:0=0-17;cuda:1=18-39", or by free memory when empty). train_helper (M4): devices[0]
    trains as one card, devices[1] runs the evaluation helper (probes and preference pairs at each checkpoint).
    Outside training_hash: every mode trains the same samples with the same N per step."""
    mode: str = "one"
    devices: list[int] = field(default_factory=lambda: [0])
    balance: str = "auto"
    split_plan: str = ""


@dataclass
class EvalConfig:
    """What the run measures besides the held-out loss (M4 contract section 1). probes: a JSONL file of fixed prompts
    ({"id", "messages" or "prompt", "max_new_tokens"?, "tools"?}) answered with greedy decoding by the base once and
    then at every probe_every-th checkpoint; pairs: preference pairs files (LLM Suite Writing pairs.jsonl rows {prompt,
    chosen, rejected, meta}) scored as preference accuracy every pairs_every steps (0 = with the held-out loss).
    Outside training_hash: evaluation never changes what a step computes."""
    probes: str = ""
    probe_every: int = 1
    max_new_tokens: int = 256
    pairs: list[str] = field(default_factory=list)
    pairs_every: int = 0


@dataclass
class StartConfig:
    """Start from the LoRA of an earlier run instead of from nothing (rulzllm.starting). The section is only written for
    such a run, so every other config and its hash stay as they were."""
    run: str = ""            # the folder of the earlier run; empty: a normal run
    step: int | None = None  # its checkpoint; empty: its best one (else its newest), set to its number at the start
    data: str = "all"        # "new" leaves out the samples an earlier run trained
    unchecked: bool = False  # start although it is not known what the earlier run trained and held out


@dataclass
class RunConfig:
    name: str = "run"
    output_dir: str = ""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    gpus: GpusConfig = field(default_factory=GpusConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    start: StartConfig = field(default_factory=StartConfig)


def _number(kind: str, val: Any, key: str):
    """`val` of a field declared as a number (`kind`: int, float, or one of them | None). Text that is a number becomes
    one: YAML reads 1e-4 (no dot) as text, and 0.0001 must be the same setting. Booleans stay as they are. A whole
    number written 2.0 becomes 2 (training_hash reads both alike); 4.7 for a whole number, NaN and infinity are refused
    (rank 4.7 would quietly train rank 4). Infinity stays allowed for train.max_grad_norm: it means no clipping."""
    if isinstance(val, bool):
        return val
    whole = kind.startswith("int")
    try:
        if not isinstance(val, (int, float, str)):
            raise ValueError
        if isinstance(val, str):
            try:
                val = int(val) if whole else float(val)
            except ValueError:
                val = float(val)
        if isinstance(val, float):
            if not math.isfinite(val) and not (val == math.inf and key == "train.max_grad_norm"):
                raise ValueError
            if whole:
                if not val.is_integer():
                    raise ValueError
                val = int(val)
        return val
    except ValueError:
        what = "a whole number" if whole else "a number"
        raise ConfigError(f"{key} must be {what}, got {val!r}") from None


_SWITCH_WORDS = {"true": True, "yes": True, "on": True, "false": False, "no": False, "off": False}


def _switch(val: Any, key: str):
    """`val` of an on/off field: quoted text ("false") becomes the boolean it says, where any text would count as on."""
    if isinstance(val, bool) or val in (0, 1):
        return val
    word = _SWITCH_WORDS.get(val.strip().lower()) if isinstance(val, str) else None
    if word is None:
        raise ConfigError(f"{key} must be true or false, got {val!r}")
    return word


# Fields left blank in the YAML (null) that then mean their default. Not every null does: train.max_grad_norm (no
# clipping), lora.exclude and the switches (off) had a meaning of their own before, which existing runs rely on.
_BLANK_IS_DEFAULT = {(EvalConfig, "probes"), (EvalConfig, "pairs"), (GpusConfig, "split_plan"),
                     (TrainConfig, "keep_best"), (ExportConfig, "best"), (DataConfig, "detect"),
                     (DataConfig, "duplicates"), (HeldOutConfig, "stable"), (StartConfig, "run"),
                     (StartConfig, "data"), (StartConfig, "unchecked")}


def _blank(cls, f, raw: dict):
    """What a field given as null is read as."""
    if cls is TrainConfig and f.name == "epochs" and raw.get("max_steps"):
        return 0  # max_steps alone sets the length
    number = f.type in ("int", "float") and not (cls is TrainConfig and f.name == "max_grad_norm")
    if number or (cls, f.name) in _BLANK_IS_DEFAULT:
        return f.default if f.default is not dataclasses.MISSING else f.default_factory()
    return None


def _build(cls, raw: Any, where: str):
    """Fill dataclass `cls` from a dict, refusing unknown keys; nested dataclasses and lists of them recurse."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {type(raw).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ConfigError(f"unknown key {where + '.' if where else ''}{unknown[0]}")
    kwargs = {}
    for name, f in fields.items():
        if name not in raw:
            continue
        val, key = raw[name], f"{where}.{name}" if where else name
        sub = _nested_type(cls, name)
        if sub is not None:
            val = _build(sub, val, key)
        elif name == "sources":
            if not isinstance(val, list):
                raise ConfigError(f"{key}: expected a list")
            val = [_build(SourceConfig, v if isinstance(v, dict) else {"path": v}, f"{key}[{i}]")
                   for i, v in enumerate(val)]
        elif val is None:
            val = _blank(cls, f, raw)
        elif f.type in ("int", "float", "int | None", "float | None"):
            val = _number(f.type, val, key)
        elif f.type == "bool":
            val = _switch(val, key)
        elif (cls, name) in _NAME_LISTS and isinstance(val, str):
            val = [val] if val.strip() else []  # one name without the list's brackets (list("q_proj") is letters)
        kwargs[name] = val
    return cls(**kwargs)


_NAME_LISTS = {(HeldOutConfig, "ids"), (LoraConfig, "exclude")}
_NESTED = {
    (RunConfig, "model"): ModelConfig, (RunConfig, "data"): DataConfig, (RunConfig, "lora"): LoraConfig,
    (RunConfig, "train"): TrainConfig, (RunConfig, "memory"): MemoryConfig, (RunConfig, "export"): ExportConfig,
    (RunConfig, "gpus"): GpusConfig, (RunConfig, "eval"): EvalConfig, (DataConfig, "held_out"): HeldOutConfig,
    (RunConfig, "start"): StartConfig,
}


def _nested_type(cls, name):
    return _NESTED.get((cls, name))


def _check(cfg: RunConfig) -> None:
    def need(ok: bool, msg: str) -> None:
        if not ok:
            raise ConfigError(msg)

    # name goes into file names (exports): a plain name only, never a path (no / \ : or ..)
    need(isinstance(cfg.name, str) and bool(NAME_RE.fullmatch(cfg.name)) and ".." not in cfg.name,
         "name must be 1-64 letters, digits, dot, dash or underscore, starting with a letter or digit")
    def need_text(value, key: str) -> None:
        # YAML reads 2024 as a number; a Path (a caller in Python) is fine
        need(isinstance(value, (str, os.PathLike)), f"{key} must be text (put a number in quotes), got {value!r}")

    need(cfg.output_dir not in (None, ""), "output_dir is required")
    need_text(cfg.output_dir, "output_dir")
    need(cfg.model.path not in (None, ""), "model.path is required")
    need_text(cfg.model.path, "model.path")
    for value, key in ((cfg.model.prepared_dir, "model.prepared_dir"),
                       (cfg.export.llama_cpp_dir, "export.llama_cpp_dir")):
        if value is not None:
            need_text(value, key)
    need(cfg.model.base_format in BASE_FORMATS, f"model.base_format must be one of {', '.join(BASE_FORMATS)}")
    need(cfg.model.revision is None or (isinstance(cfg.model.revision, str) and bool(cfg.model.revision.strip())),
         "model.revision must be empty or a branch, tag or commit hash in quotes (YAML reads 1234567 as a number)")
    need(bool(cfg.data.sources), "data.sources needs at least one source")
    for i, s in enumerate(cfg.data.sources):
        need(s.path not in (None, ""), f"data.sources[{i}].path is required")
        need_text(s.path, f"data.sources[{i}].path")
        need(s.kind in SOURCE_KINDS, f"data.sources[{i}].kind must be one of {', '.join(SOURCE_KINDS)}")
    need(int(cfg.data.max_tokens) >= 256, "data.max_tokens must be at least 256")
    need(cfg.data.long_sessions in LONG_SESSIONS, f"data.long_sessions must be one of {', '.join(LONG_SESSIONS)}")
    need(cfg.data.detect in DETECT_RULES, f"data.detect must be one of {', '.join(DETECT_RULES)}")
    need(cfg.data.duplicates in DUPLICATE_RULES, f"data.duplicates must be one of {', '.join(DUPLICATE_RULES)}")
    need(isinstance(cfg.data.held_out.stable, bool), "data.held_out.stable must be true or false")
    need(int(cfg.data.held_out.every) >= 0, "data.held_out.every must be 0 (none) or more")
    need(cfg.data.held_out.ids is None or isinstance(cfg.data.held_out.ids, (list, tuple)),
         "data.held_out.ids must be a list of sample ids, task ids or document names")
    need(0 <= int(cfg.data.text_overlap) < int(cfg.data.text_window), "data.text_overlap must be below text_window")
    need(int(cfg.lora.rank) >= 1, "lora.rank must be at least 1")
    need(float(cfg.lora.alpha) > 0, "lora.alpha must be positive")
    need(cfg.lora.targets == "all-linear" or (isinstance(cfg.lora.targets, list) and bool(cfg.lora.targets)),
         'lora.targets must be "all-linear" or a non-empty list of module names')
    need(cfg.lora.exclude is None or isinstance(cfg.lora.exclude, (list, tuple)),
         "lora.exclude must be a list of module names")
    need(float(cfg.train.epochs) > 0 or bool(cfg.train.max_steps), "train.epochs or train.max_steps must be set")
    need(cfg.train.max_steps is None or int(cfg.train.max_steps) >= 1, "train.max_steps must be at least 1")
    need(int(cfg.train.tokens_per_step) >= 1, "train.tokens_per_step must be at least 1")
    need(float(cfg.train.lr) > 0, "train.lr must be positive")
    need(int(cfg.train.warmup_steps) >= 0, "train.warmup_steps must be 0 (none) or more")
    need(float(cfg.train.weight_decay) >= 0, "train.weight_decay must be 0 (none) or more")
    need(-2 ** 63 <= int(cfg.train.seed) < 2 ** 64, "train.seed is too large (at most 64 bits)")
    need(cfg.train.schedule in SCHEDULES, f"train.schedule must be one of {', '.join(SCHEDULES)}")
    need(int(cfg.train.eval_every) >= 0 and int(cfg.train.save_every) >= 0, "eval_every / save_every must be >= 0")
    need(int(cfg.train.keep_checkpoints) >= 1, "train.keep_checkpoints must be at least 1")
    need(isinstance(cfg.train.keep_best, bool), "train.keep_best must be true or false")
    need(isinstance(cfg.train.early_stop, int) and not isinstance(cfg.train.early_stop, bool)
         and cfg.train.early_stop >= 0, "train.early_stop must be 0 (off) or a whole number of held-out measurements")
    need(cfg.train.early_stop == 0 or int(cfg.train.eval_every) > 0,
         "train.early_stop needs the held-out loss: set train.eval_every above 0")
    need(isinstance(cfg.export.best, bool), "export.best must be true or false")
    need(int(cfg.memory.tile_mlp) >= 0, "memory.tile_mlp must be 0 (off) or more")
    need(cfg.memory.keep_blocks == "auto" or (isinstance(cfg.memory.keep_blocks, int) and cfg.memory.keep_blocks >= 0),
         'memory.keep_blocks must be "auto" or a number >= 0')
    need(int(cfg.memory.block_swap) >= 0, "memory.block_swap must be 0 or more")
    need(cfg.memory.loss in LOSSES, f"memory.loss must be one of {', '.join(LOSSES)}")
    need(int(cfg.memory.ce_chunk) >= 1, "memory.ce_chunk must be at least 1")
    need(cfg.memory.vram_limit_gb is None or float(cfg.memory.vram_limit_gb) >= 2,
         "memory.vram_limit_gb must be empty or at least 2")
    g = cfg.gpus
    need(g.mode in GPU_MODES, f"gpus.mode must be one of {', '.join(GPU_MODES)}")
    need(isinstance(g.devices, list) and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0
                                             for d in g.devices),
         "gpus.devices must be a list of card numbers (0, 1, ...) as nvidia-smi shows them")
    need(len(set(g.devices)) == len(g.devices), "gpus.devices lists a card twice")
    want = 1 if g.mode == "one" else 2
    need(len(g.devices) == want, f"gpus.mode {g.mode} needs {'one card' if want == 1 else 'two cards'} in "
                                 f"gpus.devices, got {len(g.devices)}")
    need(g.balance in GPU_BALANCE, f"gpus.balance must be one of {', '.join(GPU_BALANCE)}")
    need(isinstance(g.split_plan, str), "gpus.split_plan must be text (\"cuda:0=0-17;cuda:1=18-39\") or empty")
    need(not g.split_plan.strip() or g.mode == "split", "gpus.split_plan is only used with gpus.mode split")
    need(not (g.mode == "split" and int(cfg.memory.block_swap) > 0),
         "gpus.mode split does not combine with memory.block_swap yet (planned for M5): set block_swap 0")
    e = cfg.eval
    need(isinstance(e.probes, str), "eval.probes must be a file path (text) or empty")
    need(isinstance(e.probe_every, int) and not isinstance(e.probe_every, bool) and e.probe_every >= 1,
         "eval.probe_every must be 1 or more (every Nth checkpoint)")
    need(isinstance(e.max_new_tokens, int) and not isinstance(e.max_new_tokens, bool) and 1 <= e.max_new_tokens <= 8192,
         "eval.max_new_tokens must be from 1 to 8192")
    need(isinstance(e.pairs, list) and all(isinstance(p, str) and p for p in e.pairs),
         "eval.pairs must be a list of pairs.jsonl file paths")
    need(isinstance(e.pairs_every, int) and not isinstance(e.pairs_every, bool) and e.pairs_every >= 0,
         "eval.pairs_every must be 0 (with the held-out loss) or more")
    s = cfg.start
    need_text(s.run, "start.run")
    need(s.step is None or (isinstance(s.step, int) and not isinstance(s.step, bool) and s.step >= 1),
         "start.step must be empty (the best checkpoint) or the number of a checkpoint")
    need(s.data in START_DATA, f"start.data must be one of {', '.join(START_DATA)}")
    need(isinstance(s.unchecked, bool), "start.unchecked must be true or false")
    need(bool(str(s.run)) or s == StartConfig(run=s.run), "the other start settings need start.run, the folder of the "
                                                          "run to continue from")


def keeps_best(cfg: RunConfig) -> bool:
    """Whether the run keeps its best measured checkpoint: train.keep_best, or export.best, which needs that checkpoint
    to be there when the run ends."""
    return bool(cfg.train.keep_best or cfg.export.best)


def held_out_warning(cfg: RunConfig, held_out_samples: int) -> str | None:
    """What a run without held-out samples cannot do although the config asks for it, or None."""
    wants = (("train.early_stop", cfg.train.early_stop > 0), ("train.keep_best", cfg.train.keep_best),
             ("export.best", cfg.export.best))
    asked = [key for key, on in wants if on]
    if held_out_samples or not asked:
        return None
    return (f"{' and '.join(asked)} can do nothing in this run: there are no held-out samples, so no held-out loss is "
            f"measured (data.held_out)")


def two_copies_warning(cfg: RunConfig) -> str | None:
    """The `two_copies` step-size warning (M3 contract section 1), or None: with tokens_per_step under twice
    max_tokens most steps hold one sample, so the second card has nothing to do."""
    if cfg.gpus.mode != "two_copies" or int(cfg.train.tokens_per_step) >= 2 * int(cfg.data.max_tokens):
        return None
    return (f"gpus.mode two_copies with train.tokens_per_step {cfg.train.tokens_per_step} under twice "
            f"data.max_tokens ({cfg.data.max_tokens}): most steps hold one sample, so the second card waits. For a new "
            f"run, {2 * int(cfg.data.max_tokens)} or {4 * int(cfg.data.max_tokens)} tokens per step (an even number of "
            f"samples) lets both cards work.")


def from_dict(raw: dict) -> RunConfig:
    cfg = _build(RunConfig, raw, "")
    _check(cfg)
    return cfg


def load(path: str | Path) -> RunConfig:
    import yaml

    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML (a Windows path needs single quotes or none): {e}") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{path} is not UTF-8 text: save it as UTF-8") from None
    return from_dict(raw)


def task_ids_warning(cfg: RunConfig, sources: list[dict]) -> str | None:
    """Files of a data report's `sources` whose task ids the "head" rule missed, or None."""
    missed = [f"{Path(str(s.get('file') or '')).name} (from row {s['first_task_row']})" for s in sources
              if s.get("first_task_row") and s.get("kind") != "re"]
    if not missed or cfg.data.detect != "head":
        return None
    return (f"The task ids in {', '.join(missed)} are not used, so tasks are not kept together when samples are held "
            f"out. Start a new run with data.detect: all to use them.")


def without_defaults(data: dict) -> dict:
    """A `data` section as a new dict without the settings that came later (`detect`, `duplicates`, `held_out.stable`)
    when they are at their default: a config of a run made before them then reads, hashes and compares as it always
    did, and those versions can still read it."""
    late = {"detect": DataConfig.detect, "duplicates": DataConfig.duplicates}
    data = {k: v for k, v in data.items() if k not in late or v != late[k]}
    if isinstance(data.get("held_out"), dict) and not data["held_out"].get("stable"):
        data["held_out"] = {k: v for k, v in data["held_out"].items() if k != "stable"}
    return data


def to_dict(cfg: RunConfig) -> dict:
    d = dataclasses.asdict(cfg)
    d["data"] = without_defaults(d["data"])
    if not d["start"]["run"]:
        del d["start"]
    return d


# Keys that do not change what a training step computes (where files go, how often things are saved or exported).
# memory.block_swap / keep_blocks / activation_offload / tile_mlp / vram_limit_gb only change where tensors live and
# what is recomputed, not what a step computes, so a resume may change them (the out-of-memory advice relies on it).
# memory.loss (liger vs chunked) and ce_chunk stay in: they change the arithmetic of the loss.
# model.revision is left out like model.path: a run resolves the hub revision to one commit at its start and records
# it in the base identity; a resume loads exactly that recorded commit (it does not look a branch up again), so a run
# whose branch moved on still resumes on its own commit, and a model.revision naming another commit is refused.
# train.early_stop only ends a run sooner: every step up to there is the one the longer run takes, and the learning rate
# follows the planned steps either way. train.keep_best only decides which checkpoints stay on disk.
# start.run, start.step and start.unchecked only say where the run's own copy (<job>/start) came from: a resume reads
# that copy. start.data stays in: it decides which samples are trained.
# gpus (M3) is out as a whole: one card, two copies and a split model train the same samples with the same N per step
# (only the float summation order differs), so a resume may change the mode or the cards; leaving it out keeps every
# 0.1.0 config's hash as it was (tests/test_scaffold.py pins one).
_NOT_TRAINING = {"name", "output_dir", "export", "gpus", "eval", ("train", "eval_every"), ("train", "save_every"),
                 ("train", "keep_checkpoints"), ("train", "keep_best"), ("train", "early_stop"),
                 ("model", "prepared_dir"), ("model", "path"), ("model", "revision"),
                 ("memory", "block_swap"), ("memory", "keep_blocks"), ("memory", "activation_offload"),
                 ("memory", "tile_mlp"), ("memory", "vram_limit_gb"),
                 ("start", "run"), ("start", "step"), ("start", "unchecked")}


def _numbers_as_floats(v):
    """2 and 2.0 hash the same (a YAML edit must not refuse a resume); booleans stay booleans."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        return {k: _numbers_as_floats(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_numbers_as_floats(x) for x in v]
    return v


def training_hash(cfg: RunConfig) -> str:
    """sha256 of the training-relevant config; a resume with another hash is refused.

    The data files' paths are left out: the data fingerprint (rulzllm.data) already covers their content, so the same
    data in another folder (copied to a rental, say) resumes, and changed data never does. model.path is left out for
    the same reason: the trainer's base identity check compares the model's config and weights by sha256."""
    d = to_dict(cfg)
    for k in list(d):
        if k in _NOT_TRAINING:
            d.pop(k)
    for sec, key in [x for x in _NOT_TRAINING if isinstance(x, tuple)]:
        d.get(sec, {}).pop(key, None)
    d["data"]["sources"] = [{"kind": s["kind"]} for s in d["data"]["sources"]]
    d = _numbers_as_floats(d)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def normalised(raw: Any) -> dict | None:
    """A config saved by an earlier version (a checkpoint's), read as this version reads one: numbers kept as text
    become numbers, missing keys get their default. None when it is not one this version accepts."""
    try:
        return to_dict(from_dict(raw))
    except (ConfigError, TypeError, ValueError, OverflowError):
        return None


def same_training(state_hash: Any, saved: Any, cfg: RunConfig) -> bool:
    """Whether a checkpoint (its recorded training_hash and config) was trained with the training settings of `cfg`.
    A hash written while numbers given as text were hashed as text (lr: 1e-4) differs for the same settings: then the
    recorded config decides, read the way `cfg` was."""
    now = training_hash(cfg)
    if state_hash == now:
        return True
    then = normalised(saved)
    return then is not None and training_hash(from_dict(then)) == now
