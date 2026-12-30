"""The Data and Train pages' form <-> the run config YAML that `rulzllm.config` reads. No NiceGUI in here.

    form = form_defaults(output_root)
    result = build(form, job_dir)            # ConfigResult: .raw (dict), .cfg (RunConfig), .problem (or None)
    yaml_text = to_yaml(result.raw)

Every config is validated with `rulzllm.config.from_dict` before it is written. A refusal (`ConfigError`) is turned
into a `ConfigProblem`: the trainer's message and the form key it names (`problem.field`), so the page can show it
next to that field.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rulzllm import config as rcfg
from rulzllm import starting

DEFAULT_VRAM_LIMIT_GB = 14.8  # what a 16 GB card here has free for a run (the display and a browser take the rest)
VRAM_LIMIT_NOTE = ("A 16 GB card has about 14.8 GiB free for a run; the desktop keeps the rest. The trainer treats "
                   "the limit as the size of the card: going past it is an out-of-memory step, as on a smaller card. "
                   "Empty: use whatever the card has free.")
TARGET_CHOICES = {"all-linear": "All linear layers (attention and MLP)", "custom": "Only the modules I list"}
BASE_FORMAT_CHOICES = {"bf16": "bf16 (full precision, 2 bytes a weight)", "int8": "int8 (8 bit, prepared once on the CPU)",
                       "4bit": "4 bit (smallest, prepared once on the CPU)"}
SCHEDULE_CHOICES = {"cosine": "Cosine", "linear": "Linear", "constant": "Constant"}
LONG_SESSION_CHOICES = {"cut": "Cut at the last answer that fits", "drop": "Drop the session",
                        "middle": "Drop middle turns (loses context)",
                        "parts": "Split into parts (trains the later turns too)"}
LOSS_CHOICES = {"liger": "Liger (fused, fastest)", "chunked": "Chunked (fallback)"}
KIND_CHOICES = {k: k for k in rcfg.SOURCE_KINDS}
GPU_MODE_CHOICES = {"one": "One card", "two_copies": "Two copies", "split": "Split model",
                    "train_helper": "Train + helper"}
GPU_MODE_NOTES = {
    "one": "One card trains the whole model.",
    "two_copies": "Each card holds the whole model and trains its share of every step.",
    "split": "The model is divided over the two cards, so a model too big for one card can train; the cards take "
             "turns, so a step is about as slow as one card running every layer.",
    "train_helper": "The training card trains the whole model while the helper card answers probes and scores "
                    "preference pairs at checkpoints.",
}
BALANCE_CHOICES = {"auto": "Auto (more samples to the faster card)", "even": "Even (equal shares)"}
START_DATA_CHOICES = {"all": "All rows (recommended)", "new": "Only new rows"}  # as config.START_DATA
# what a run that continues from an earlier one takes over from it and cannot change: the LoRA's shape and base format
START_LOCKED = ("base_format", "rank", "alpha", "rslora", "targets", "target_list", "exclude")
_START_WORDS = (  # rulzllm.starting names config keys; the pages name what is on them
    ("Set start.unchecked to true to continue anyway, or choose another run.",
     "To go on anyway, press Continue without this check on the Train page, or choose another run."),
    ("Set start.data to all, or choose another run.",
     "Set Rows to train to All rows on the Train page, or choose another run."),
    ("Set lora.targets and lora.exclude as in", "Set Layers and Leave out as in"),
    ("lora.rank is", "Rank is"), ("lora.alpha is", "Alpha is"), ("lora.rslora is", "rsLoRA is"),
    ("model.base_format is", "Base weights is"), ("Set model.revision to", "Set Revision to"),
    ("model.revision ", "Revision "), ("model.path is", "Model is"),
    ("Give the new run another output folder", "Give the new run another name"),
)


@dataclass
class ConfigProblem:
    """What the trainer's config check refused: the message, and the form key it is about (None when it names none)."""

    message: str
    field: str | None = None


@dataclass
class ConfigResult:
    raw: dict | None = None
    cfg: Any = None
    problem: ConfigProblem | None = None

    @property
    def ok(self) -> bool:
        return self.problem is None


# dotted config key -> form key (a prefix match covers the nested ones: data.sources[0].path, data.held_out.every)
FIELD_OF = {
    "output_dir": "name", "name": "name",
    "model.path": "model_path", "model.base_format": "base_format", "model.revision": "model_revision",
    "model.prepared_dir": "model_path",
    "data.sources": "sources", "data.max_tokens": "max_tokens", "data.long_sessions": "long_sessions",
    "data.held_out": "held_out_every", "data.held_out.every": "held_out_every", "data.held_out.ids": "held_out_ids",
    "data.text_window": "text_window", "data.text_overlap": "text_overlap",
    "data.duplicates": "drop_duplicates", "data.held_out.stable": "held_out_stable",
    "lora.rank": "rank", "lora.alpha": "alpha", "lora.rslora": "rslora", "lora.targets": "targets",
    "lora.exclude": "exclude",
    "train.epochs": "epochs", "train.max_steps": "max_steps", "train.tokens_per_step": "tokens_per_step",
    "train.lr": "lr", "train.warmup_steps": "warmup_steps", "train.schedule": "schedule",
    "train.weight_decay": "weight_decay", "train.max_grad_norm": "max_grad_norm", "train.seed": "seed",
    "train.eval_every": "eval_every", "train.save_every": "save_every", "train.keep_checkpoints": "keep_checkpoints",
    "train.keep_best": "keep_best", "train.early_stop": "early_stop", "export.best": "export_best",
    "memory.tile_mlp": "tile_mlp", "memory.activation_offload": "activation_offload",
    "memory.keep_blocks": "keep_blocks", "memory.block_swap": "block_swap", "memory.loss": "loss",
    "memory.ce_chunk": "ce_chunk", "memory.vram_limit_gb": "vram_limit_gb",
    "gpus.mode": "gpu_mode", "gpus.devices": "gpu_second", "gpus.balance": "gpu_balance",
    "gpus.split_plan": "gpu_split_plan",
    "eval.probes": "eval_probes", "eval.probe_every": "eval_probe_every", "eval.max_new_tokens": "eval_max_new_tokens",
    "eval.pairs": "eval_pairs", "eval.pairs_every": "eval_pairs_every",
    "export.gguf": "export_gguf", "export.logits_check": "logits_check", "export.llama_cpp_dir": None,
    "start.run": "start_run", "start.step": "start_step", "start.data": "start_data",
    "start.unchecked": "start_unchecked",
}
_KEY_RE = re.compile(r"\b((?:model|data|lora|train|memory|export|gpus|eval|start)\.[a-z_]+(?:\[\d+\])?(?:\.[a-z_]+)?|output_dir|name)\b")


def problem_field(message: str) -> str | None:
    """The form key a ConfigError message names, or None. Messages start with a dotted key ("lora.rank must be ...",
    "unknown key train.lrr"); the longest known prefix of that key wins."""
    text = message or ""
    if "gpus.devices" in text:  # the second card is the one that is missing, repeated or refused
        return "gpu_primary" if "must be a list" in text else "gpu_second"
    if "memory.block_swap" in text and "gpus." in text:
        return "block_swap"
    m = _KEY_RE.search(text)
    if not m:
        return None
    key = re.sub(r"\[\d+\]", "", m.group(1))
    parts = key.split(".")
    while parts:
        cand = ".".join(parts)
        if cand in FIELD_OF:
            return FIELD_OF[cand]
        parts.pop()
    return None


def plain_start(text: Any) -> str:
    """A trainer message about the run it continues from, in the pages' words."""
    text = str(text or "")
    for theirs, ours in _START_WORDS:
        text = text.replace(theirs, ours)
    return text


# form key -> the field as the pages call it
_LABELS = {
    "name": "Run name", "model_path": "Model", "base_format": "Base weights", "model_revision": "Revision",
    "sources": "Data sources", "max_tokens": "Longest sample", "long_sessions": "Longer sessions",
    "held_out_every": "Hold out one in", "held_out_ids": "Held-out ids", "text_window": "Window",
    "text_overlap": "Overlap", "drop_duplicates": "Leave out exact copies", "held_out_stable": "Keep chats together",
    "rank": "Rank", "alpha": "Alpha", "rslora": "rsLoRA", "targets": "Layers", "exclude": "Leave out",
    "epochs": "Epochs", "max_steps": "Maximum steps", "tokens_per_step": "Tokens per step", "lr": "Learning rate",
    "warmup_steps": "Warmup steps", "schedule": "Schedule", "weight_decay": "Weight decay",
    "max_grad_norm": "Gradient clip", "seed": "Seed", "eval_every": "Held-out loss every",
    "save_every": "Save every", "keep_checkpoints": "Checkpoints kept", "keep_best": "Keep the best checkpoint",
    "early_stop": "Stop early after", "export_best": "Also export the best checkpoint", "tile_mlp": "MLP tile",
    "activation_offload": "Activation offload", "keep_blocks": "Layers that keep activations",
    "block_swap": "Block swap", "loss": "Loss kernel", "ce_chunk": "Loss chunk", "vram_limit_gb": "Memory limit",
    "gpu_mode": "Mode", "gpu_second": "Second card", "gpu_balance": "Balance", "gpu_split_plan": "Split plan",
    "eval_probes": "Probes file", "eval_probe_every": "Probe every", "eval_max_new_tokens": "Max answer tokens",
    "eval_pairs": "Preference pairs files", "eval_pairs_every": "Preference pairs every",
    "start_run": "Continue from", "start_step": "Checkpoint step", "start_data": "Rows to train",
    "start_unchecked": "Continue without this check",
}
# whole messages that read badly with only the names swapped, then the bare words the config's messages use
_PLAIN = (
    (r"model\.path is required", "Choose a model."),
    (r"data\.sources needs at least one source", "Add at least one data source."),
    (r"data\.sources\[\d+\]\.path is required", "Choose a file or folder for every data source."),
    (r"^name must be", "Run name must be"),
    (r" \(planned for M5\): set block_swap 0", ": set Block swap to 0"),
    (r"eval_every / save_every", "Held-out loss every and Save every"),
    (r"\btext_window\b", "Window"),
    (r"gpus\.mode \w+ needs (one card|two cards) in gpus\.devices, got \d+", r"This mode needs \1."),
    (r"gpus\.devices lists a card twice", "The same card is picked twice."),
)
_DOTTED_RE = re.compile(r"\b(?:model|data|lora|train|memory|export|gpus|eval|start)\.[a-z_]+(?:\[\d+\])?(?:\.[a-z_]+)?")


def plain_keys(text: Any) -> str:
    """A trainer message with its config keys replaced by the names of the fields on the pages."""
    text = str(text or "")
    for pattern, ours in _PLAIN:
        text = re.sub(pattern, ours, text)

    def label(m: re.Match) -> str:
        key = re.sub(r"\[\d+\]", "", m.group(0))
        if key == "gpus.devices":
            return "Cards"
        while key and key not in FIELD_OF:  # a nested key is named after its field, as in problem_field
            key = key.rpartition(".")[0]
        return _LABELS.get(FIELD_OF.get(key), m.group(0))

    return _DOTTED_RE.sub(label, text)


def _defaults() -> rcfg.RunConfig:
    return rcfg.RunConfig()


def form_defaults(output_root: str = "", name: str = "") -> dict[str, Any]:
    """The form's starting values: the trainer's own config defaults, plus vram_limit_gb 14.8 and keep_best on (the
    config's default is off so that old configs keep behaving as they did; a new run should keep its best)."""
    d = _defaults()
    return {
        "name": name, "output_root": output_root,
        "model_path": "", "model_revision": "", "base_format": d.model.base_format,
        "sources": [{"path": "", "kind": "auto"}],
        "max_tokens": d.data.max_tokens, "long_sessions": d.data.long_sessions,
        "held_out_every": d.data.held_out.every, "held_out_ids": "",
        "text_window": d.data.text_window, "text_overlap": d.data.text_overlap,
        "drop_duplicates": d.data.duplicates == "drop", "held_out_stable": d.data.held_out.stable,
        "rank": d.lora.rank, "alpha": d.lora.alpha, "rslora": d.lora.rslora, "targets": "all-linear",
        "target_list": "", "exclude": "",
        "epochs": d.train.epochs, "max_steps": None, "tokens_per_step": d.train.tokens_per_step, "lr": d.train.lr,
        "warmup_steps": d.train.warmup_steps, "schedule": d.train.schedule, "weight_decay": d.train.weight_decay,
        "max_grad_norm": d.train.max_grad_norm, "seed": d.train.seed, "eval_every": d.train.eval_every,
        "save_every": d.train.save_every, "keep_checkpoints": d.train.keep_checkpoints,
        "keep_best": True, "early_stop": d.train.early_stop, "export_best": d.export.best,
        "vram_limit_gb": DEFAULT_VRAM_LIMIT_GB, "tile_mlp": d.memory.tile_mlp,
        "activation_offload": d.memory.activation_offload, "keep_blocks": "auto", "keep_blocks_n": 0,
        "block_swap": d.memory.block_swap, "loss": d.memory.loss, "ce_chunk": d.memory.ce_chunk,
        "export_gguf": d.export.gguf, "logits_check": d.export.logits_check,
        "gpu_mode": d.gpus.mode, "gpu_primary": d.gpus.devices[0], "gpu_second": None, "gpu_balance": d.gpus.balance,
        "gpu_split_plan": d.gpus.split_plan,
        "eval_probes": d.eval.probes, "eval_probe_every": d.eval.probe_every,
        "eval_max_new_tokens": d.eval.max_new_tokens, "eval_pairs": list(d.eval.pairs),
        "eval_pairs_every": d.eval.pairs_every,
        # a run that continues from an earlier one (rulzllm.starting); start_run "" is the base model
        "start_run": d.start.run, "start_step": d.start.step, "start_data": d.start.data,
        "start_unchecked": d.start.unchecked,
    }


class FormError(ValueError):
    """A form value that is not usable at all (not a number, ...): the message and the form key."""

    def __init__(self, message: str, field: str) -> None:
        super().__init__(message)
        self.field = field


def _num(form: dict, key: str, label: str, *, integer: bool = False, optional: bool = False):
    v = form.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        if optional:
            return None
        raise FormError(f"{label} needs a number.", key)
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise FormError(f"{label} must be a number.", key) from None
    if f != f or f in (float("inf"), float("-inf")):
        raise FormError(f"{label} must be a number.", key)
    if integer:
        if f != int(f):
            raise FormError(f"{label} must be a whole number.", key)
        return int(f)
    return f


def _list(text: Any) -> list[str]:
    return [p.strip() for p in re.split(r"[,\n;]", str(text or "")) if p.strip()]


def _path_list(value: Any) -> list[str]:
    """A list of file paths from either a list of strings (or dicts with `path`) or newline-separated text."""
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            p = item.get("path") if isinstance(item, dict) else item
            text = str(p or "").strip()
            if text:
                out.append(text)
        return out
    return [line.strip() for line in str(value or "").splitlines() if line.strip()]


def _gpus_raw(form: dict[str, Any]) -> dict[str, Any]:
    """The `gpus` section from the GPU fields: one card for mode one, the primary and the second card otherwise. A
    two-card mode without a second card gives a one-card list, so the config check refuses it and the page shows
    the message next to the second-card picker. The split plan is only sent for Split (the config refuses it
    otherwise, and the field is hidden then)."""
    mode = form.get("gpu_mode") or "one"
    devices = [_num(form, "gpu_primary", "The primary card", integer=True)]
    second = _num(form, "gpu_second", "The second card", integer=True, optional=True)
    if mode != "one" and second is not None:
        devices.append(second)
    return {"mode": mode, "devices": devices, "balance": form.get("gpu_balance") or "auto",
            "split_plan": str(form.get("gpu_split_plan") or "").strip() if mode == "split" else ""}


def to_raw(form: dict[str, Any], job_dir: str | Path, *, llama_cpp_dir: str | None = None) -> dict:
    """The config as the dict `rulzllm.config.from_dict` reads. Raises FormError for a value that is no number."""
    sources = [{"path": str(s.get("path") or "").strip(), "kind": s.get("kind") or "auto"}
               for s in form.get("sources") or [] if str(s.get("path") or "").strip()]
    keep = form.get("keep_blocks", "auto")
    keep_value: Any = "auto" if keep == "auto" else _num(form, "keep_blocks_n", "Kept layers", integer=True)
    targets: Any = "all-linear" if form.get("targets", "all-linear") == "all-linear" else _list(form.get("target_list"))
    held_ids = _list(form.get("held_out_ids"))
    model: dict[str, Any] = {"path": str(form.get("model_path") or "").strip(), "base_format": form.get("base_format")}
    if str(form.get("model_revision") or "").strip():
        model["revision"] = str(form["model_revision"]).strip()  # a pinned hub revision (refused if unsupported)
    export: dict[str, Any] = {"gguf": bool(form.get("export_gguf")), "logits_check": bool(form.get("logits_check")),
                              "best": bool(form.get("export_best"))}
    if llama_cpp_dir:
        export["llama_cpp_dir"] = str(llama_cpp_dir)
    limit = _num(form, "vram_limit_gb", "The memory limit", optional=True)
    held_out: dict[str, Any] = {"every": _num(form, "held_out_every", "Hold out one in", integer=True), "ids": held_ids}
    # written only when on: at their defaults the config stays one that versions before 0.14.0 can read
    if form.get("held_out_stable"):
        held_out["stable"] = True
    duplicates = {"duplicates": "drop"} if form.get("drop_duplicates") else {}
    start = _start_raw(form)
    return {
        "gpus": _gpus_raw(form),
        "name": str(form.get("name") or "").strip() or Path(str(job_dir)).name,
        "output_dir": str(job_dir),
        "model": model,
        "data": {
            "sources": sources,
            "max_tokens": _num(form, "max_tokens", "Longest sample", integer=True),
            "long_sessions": form.get("long_sessions"),
            "held_out": held_out,
            **duplicates,
            "text_window": _num(form, "text_window", "Text window", integer=True),
            "text_overlap": _num(form, "text_overlap", "Text overlap", integer=True),
            # Not a form field: every new run searches a whole file for task ids. A resume never comes through here (it
            # uses the run's own config.yaml), so a run made with the older rule keeps it.
            "detect": "all",
        },
        "lora": {"rank": _num(form, "rank", "LoRA rank", integer=True), "alpha": _num(form, "alpha", "LoRA alpha"),
                 "rslora": bool(form.get("rslora")), "targets": targets, "exclude": _list(form.get("exclude"))},
        "train": {
            "epochs": _num(form, "epochs", "Epochs"),
            "max_steps": _num(form, "max_steps", "Maximum steps", integer=True, optional=True),
            "tokens_per_step": _num(form, "tokens_per_step", "Tokens per step", integer=True),
            "lr": _num(form, "lr", "Learning rate"),
            "warmup_steps": _num(form, "warmup_steps", "Warmup steps", integer=True),
            "schedule": form.get("schedule"),
            "weight_decay": _num(form, "weight_decay", "Weight decay"),
            "max_grad_norm": _num(form, "max_grad_norm", "Gradient clip"),
            "seed": _num(form, "seed", "Seed", integer=True),
            "eval_every": _num(form, "eval_every", "Held-out loss every", integer=True),
            "save_every": _num(form, "save_every", "Save every", integer=True),
            "keep_checkpoints": _num(form, "keep_checkpoints", "Checkpoints kept", integer=True),
            "keep_best": bool(form.get("keep_best")),
            "early_stop": _num(form, "early_stop", "Stop early after", integer=True, optional=True) or 0,  # empty: off
        },
        "memory": {
            "tile_mlp": _num(form, "tile_mlp", "MLP tile", integer=True),
            "activation_offload": bool(form.get("activation_offload")),
            "keep_blocks": keep_value,
            "block_swap": _num(form, "block_swap", "Block swap", integer=True),
            "loss": form.get("loss"),
            "ce_chunk": _num(form, "ce_chunk", "Loss chunk", integer=True),
            "vram_limit_gb": limit,
        },
        "export": export,
        "eval": {
            "probes": str(form.get("eval_probes") or "").strip(),
            "probe_every": _num(form, "eval_probe_every", "Probe every", integer=True),
            "max_new_tokens": _num(form, "eval_max_new_tokens", "Max answer tokens", integer=True),
            "pairs": _path_list(form.get("eval_pairs")),
            "pairs_every": _num(form, "eval_pairs_every", "Pairs every", integer=True),
        },
        **({"start": start} if start else {}),
    }


def _start_raw(form: dict[str, Any]) -> dict[str, Any] | None:
    """The `start` section, only for a run that continues from an earlier one: without it the config stays one that
    versions before 0.15.0 can read."""
    parent = str(form.get("start_run") or "").strip()
    if not parent:
        return None
    step = _num(form, "start_step", "The checkpoint step", integer=True, optional=True)
    out: dict[str, Any] = {"run": parent, **({} if step is None else {"step": step}),
                           "data": form.get("start_data") or "all"}
    if form.get("start_unchecked"):
        out["unchecked"] = True
    return out


def build(form: dict[str, Any], job_dir: str | Path, *, llama_cpp_dir: str | None = None) -> ConfigResult:
    """Form -> validated config. Never raises: a refusal comes back as `.problem` with the key it names."""
    try:
        raw = to_raw(form, job_dir, llama_cpp_dir=llama_cpp_dir)
    except FormError as e:
        return ConfigResult(problem=ConfigProblem(str(e), e.field))
    try:
        cfg = rcfg.from_dict(raw)
    except rcfg.ConfigError as e:
        return ConfigResult(raw=raw, problem=ConfigProblem(plain_keys(e), problem_field(str(e))))
    return ConfigResult(raw=raw, cfg=cfg)


def eval_file_problem(form: dict[str, Any], cwd: str | Path | None = None) -> ConfigProblem | None:
    """The first evaluation file the trainer would refuse before it starts (`eval.probes` or one of `eval.pairs` is not a
    file: it raises ProbeFileError / PairsError before the run folder is touched), as a problem naming the form field.
    A relative path is looked for where the trainer runs (`cwd`) as well. None when every named file is there."""
    def there(name: str) -> bool:
        path = Path(name)
        return path.is_file() or (not path.is_absolute() and cwd is not None and (Path(cwd) / path).is_file())

    probes = str(form.get("eval_probes") or "").strip()
    if probes and not there(probes):
        return ConfigProblem(f"The probes file {probes} is not a file. Pick it again or clear the field.", "eval_probes")
    for name in _path_list(form.get("eval_pairs")):
        if not there(name):
            return ConfigProblem(f"The preference pairs file {name} is not a file. Pick it again or remove it.",
                                 "eval_pairs")
    return None


def config_of(folder: str | Path) -> rcfg.RunConfig | None:
    """The config of a run or a check folder, or None."""
    import yaml

    try:
        return rcfg.from_dict(yaml.safe_load((Path(folder) / "config.yaml").read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, TypeError, AttributeError, RecursionError, yaml.YAMLError):
        return None  # (ConfigError is a ValueError)


def _form_config(form: dict[str, Any], job_dir: str | Path) -> rcfg.RunConfig:
    """Only what starting.problem reads, so a mistake elsewhere in the form does not hide a problem here."""
    cfg = rcfg.RunConfig()
    step = form.get("start_step")
    cfg.start = rcfg.StartConfig(run=str(form.get("start_run") or "").strip(),
                                 step=int(step) if isinstance(step, (int, float)) else None)
    for key, kind in (("rank", int), ("alpha", float)):
        try:
            setattr(cfg.lora, key, kind(float(form.get(key))))
        except (TypeError, ValueError, OverflowError):
            pass  # an empty or half-typed field: its own check says it
    cfg.lora.rslora = bool(form.get("rslora"))
    cfg.model.path = str(form.get("model_path") or "").strip()
    cfg.model.base_format = form.get("base_format")
    cfg.model.revision = str(form.get("model_revision") or "").strip() or None
    cfg.output_dir = str(job_dir)
    return cfg


def start_problem(form: dict[str, Any], job_dir: str | Path) -> str | None:
    """What keeps the form's run from continuing from the run it names, as far as it shows without reading the data
    (starting.problem); None without a start."""
    if not str(form.get("start_run") or "").strip():
        return None
    cfg = _form_config(form, job_dir)
    if not cfg.model.path:  # nothing to compare yet: the model field says it at Start
        cfg.model.path = _parent_model(cfg.start.run) or ""
    return starting.problem(cfg, job_dir)


def _parent_model(parent: str) -> str | None:
    cfg = config_of(parent)
    return cfg.model.path if cfg else None


def to_yaml(raw: dict) -> str:
    import yaml

    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _no_clipping(cfg) -> bool:
    """Whether a run's gradient clipping is off in a way the form's number field cannot say (null or .inf)."""
    return cfg.train.max_grad_norm is None or math.isinf(cfg.train.max_grad_norm)


def form_from_dict(raw: dict, output_root: str = "") -> dict[str, Any]:
    """The reverse: a config dict (a run's config.yaml) -> form values, so an earlier run's settings can be reused. Keys
    the form has no field for are ignored. `output_root` is the folder above the run folder."""
    form = form_defaults(output_root)
    cfg = rcfg.from_dict(raw)
    form["name"] = cfg.name
    form["model_path"], form["base_format"] = cfg.model.path, cfg.model.base_format
    form["model_revision"] = str(getattr(cfg.model, "revision", None) or "")
    form["sources"] = [{"path": s.path, "kind": s.kind} for s in cfg.data.sources] or form["sources"]
    d = cfg.data
    form.update(max_tokens=d.max_tokens, long_sessions=d.long_sessions, held_out_every=d.held_out.every,
                held_out_ids=", ".join(str(i) for i in d.held_out.ids or []), text_window=d.text_window,
                text_overlap=d.text_overlap, drop_duplicates=d.duplicates == "drop",
                held_out_stable=d.held_out.stable)
    lo = cfg.lora
    form.update(rank=lo.rank, alpha=lo.alpha, rslora=lo.rslora, exclude=", ".join(lo.exclude or []),
                targets="all-linear" if lo.targets == "all-linear" else "custom",
                target_list="" if lo.targets == "all-linear" else ", ".join(lo.targets))
    form.update({k: getattr(cfg.train, k) for k in (
        "epochs", "max_steps", "tokens_per_step", "lr", "warmup_steps", "schedule", "weight_decay", "max_grad_norm",
        "seed", "eval_every", "save_every", "keep_checkpoints", "early_stop")})
    # a config from before the switch (or with the key left blank) gets the form's default; one that says false stays so
    if (raw.get("train") or {}).get("keep_best") is not None:
        form["keep_best"] = cfg.train.keep_best
    if _no_clipping(cfg):  # the field needs a number (see dropped_settings)
        form["max_grad_norm"] = _defaults().train.max_grad_norm
    m = cfg.memory
    form.update(vram_limit_gb=m.vram_limit_gb, tile_mlp=m.tile_mlp, activation_offload=m.activation_offload,
                block_swap=m.block_swap, loss=m.loss, ce_chunk=m.ce_chunk,
                keep_blocks="auto" if m.keep_blocks == "auto" else "n",
                keep_blocks_n=0 if m.keep_blocks == "auto" else int(m.keep_blocks))
    form.update(export_gguf=cfg.export.gguf, logits_check=cfg.export.logits_check, export_best=cfg.export.best)
    g = cfg.gpus
    form.update(gpu_mode=g.mode, gpu_primary=g.devices[0], gpu_second=g.devices[1] if len(g.devices) > 1 else None,
                gpu_balance=g.balance, gpu_split_plan=g.split_plan)
    ev = cfg.eval
    form.update(eval_probes=ev.probes, eval_probe_every=ev.probe_every, eval_max_new_tokens=ev.max_new_tokens,
                eval_pairs=list(ev.pairs), eval_pairs_every=ev.pairs_every)
    s = cfg.start
    form.update(start_run=s.run, start_step=s.step, start_data=s.data, start_unchecked=s.unchecked)
    return form


def dropped_settings(cfg: rcfg.RunConfig, *, llama_cpp_dir: str | None = None) -> list[str]:
    """What `cfg` sets that the form cannot carry, so `form_from_dict` leaves it behind, as sentences for the user.
    `llama_cpp_dir` is what a new run gets from Settings: the same folder is no loss."""
    out = []
    if cfg.model.prepared_dir:
        out.append(f"Not carried over: its prepared base folder (model.prepared_dir: {cfg.model.prepared_dir}). "
                   "The new run uses the default folder.")
    used = cfg.export.llama_cpp_dir
    if used and (not llama_cpp_dir or Path(used) != Path(llama_cpp_dir)):
        out.append(f"Not carried over: its llama.cpp folder (export.llama_cpp_dir: {used}). The new run uses the one "
                   "from Settings.")
    if _no_clipping(cfg):
        out.append("Not carried over: gradient clipping was off (train.max_grad_norm: null or .inf). The form has it "
                   f"at {_defaults().train.max_grad_norm}.")
    ids = [str(i) for i in cfg.data.held_out.ids or []]
    if _list(", ".join(ids)) != ids:
        out.append("Some held-out ids hold a comma, semicolon, line break or outer spaces: check them on the Data "
                   "page.")
    return out


def check_config_text(form: dict[str, Any], work_dir: str | Path, *, llama_cpp_dir: str | None = None) \
        -> tuple[str | None, ConfigProblem | None]:
    """The YAML a check (data check, fit plan, fit check) runs on: the form's config with `output_dir` pointing at the
    check's own folder, so nothing a check does can touch a run folder."""
    res = build(form, work_dir, llama_cpp_dir=llama_cpp_dir)
    return (to_yaml(res.raw), None) if res.ok else (None, res.problem)


__all__ = ["BALANCE_CHOICES", "BASE_FORMAT_CHOICES", "ConfigProblem", "ConfigResult", "DEFAULT_VRAM_LIMIT_GB", "FIELD_OF", "FormError",
           "GPU_MODE_CHOICES", "GPU_MODE_NOTES", "START_DATA_CHOICES", "START_LOCKED", "VRAM_LIMIT_NOTE", "build",
           "check_config_text", "config_of", "dropped_settings", "eval_file_problem", "form_defaults", "form_from_dict", "plain_start",
           "problem_field", "start_problem", "to_raw", "to_yaml"]
