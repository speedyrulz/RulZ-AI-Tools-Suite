"""Where a base model's files are: a local folder or a Hugging Face repo's snapshot (moved here from rulzllm.model.load
and rulzllm.model.prepared, which still export these names).

A module of its own, without torch: the data check and `--check` only need the tokenizer's folder, and importing
rulzllm.model for it loads the quantizer and torch's compiler (about two seconds).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

META_PATTERNS = ["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "tokenizer*"]


class LoadError(RuntimeError):
    """A base model the trainer refuses to train on (missing weights, kernels swapped in, ...)."""


@dataclass
class Source:
    """Where the original weights are: a local folder, or a Hugging Face repo resolved to its cache snapshot."""
    path: Path  # folder with config.json, tokenizer files and the safetensors shards
    repo_id: str | None = None
    revision: str | None = None  # the snapshot's commit hash (hub only)
    cache_root: Path | None = None  # the repo's folder in the HF cache (models--org--name), hub only

    @property
    def is_hub(self) -> bool:
        return self.repo_id is not None


def folder_like(path: str) -> bool:
    """Whether `path` can only mean a folder, never a Hugging Face repo id (owner/name): absolute, a drive letter, a
    backslash, a leading . or ~, or more than one slash."""
    path = str(path)
    return bool(path.startswith(("/", ".", "~")) or "\\" in path or re.match(r"[A-Za-z]:", path)
                or path.count("/") > 1)


def no_folder(path: str) -> str:
    return (f"model.path {path}: this folder does not exist (and it is not a Hugging Face repo id such as "
            f"Qwen/Qwen3-8B). Check the spelling and that its drive is connected.")


def quantized_already(config) -> str | None:
    """Why a checkpoint's config (config.json) cannot be the base to train on, or
    None. A checkpoint that is already quantized (FP8, GPTQ, AWQ, bitsandbytes ...) holds codes, not weights: the
    trainer's own int8 / 4 bit step would quantize the raw FP8 codes again and train on a broken base."""
    for c in (config, config.get("text_config") if isinstance(config, dict) else None):
        q = c.get("quantization_config") if isinstance(c, dict) else None
        if isinstance(q, dict) and q.get("quant_method") == "bitsandbytes" and not (
                q.get("load_in_4bit") or q.get("load_in_8bit")):
            continue  # switched off: plain weights, and transformers loads them as such
        if q:
            method = q.get("quant_method") if isinstance(q, dict) else None
            return (f"it is already quantized ({method or 'unknown method'}). Choose the original, unquantized model: "
                    f"the trainer makes its own int8 or 4 bit base from it")
    return None


def _refuse_quantized(folder: Path, path) -> None:
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return  # what reads it next says what is wrong with it
    why = quantized_already(config)
    if why:
        raise LoadError(f"model.path {path}: {why}")


def tokenizer_of(folder):
    """AutoTokenizer.from_pretrained, refusing a folder without usable tokenizer files: transformers then builds an
    empty tokenizer without a word, and every row of the data would be refused for reasons that blame the data."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(folder)
    if not tok("Hello world 123", add_special_tokens=False)["input_ids"]:
        raise LoadError(f"{folder} has no usable tokenizer files (tokenizer.json, or vocab.json and merges.txt): copy "
                        f"them from the model's original repo")
    return tok


def _missing_weights(snap: Path) -> bool:
    """Whether a snapshot lacks the shards its index names (no index: any .safetensors file will do)."""
    try:
        names = set(json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
                    .values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return not any(snap.glob("*.safetensors"))
    return any(not (snap / n).is_file() for n in names)


def resolve_source(path: str, *, weights: bool, revision: str | None = None) -> Source:
    """A local folder (config.json inside) or a Hugging Face repo id, resolved to its cache snapshot. With `weights`
    the safetensors shards are fetched too (only needed when no usable prepared base exists). `revision`
    (model.revision: a branch, tag or commit) pins the repo's snapshot; None is the repo's main branch. Source.revision
    is the commit the snapshot resolved to, whatever was asked. A local folder has no revisions: `revision` is
    ignored there (load logs it)."""
    p = Path(path)
    if p.is_dir():
        if not (p / "config.json").is_file():
            raise LoadError(f"{p} has no config.json: not a model folder")
        _refuse_quantized(p, path)
        return Source(p.resolve())
    if p.exists():
        raise LoadError(f"model.path {path} is a file; give the model folder or a Hugging Face repo id")
    if folder_like(path):
        raise LoadError(no_folder(path))
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError, RepositoryNotFoundError

    patterns = META_PATTERNS + (["*.safetensors"] if weights else [])
    kw = {"revision": str(revision)} if revision else {}
    if weights:  # Mistral repos hold the whole model a second time as consolidated.safetensors
        kw["ignore_patterns"] = ["consolidated*.safetensors"]
    try:
        snap = Path(snapshot_download(repo_id=str(path), allow_patterns=patterns, **kw))
    except HFValidationError:
        raise LoadError(no_folder(path)) from None
    except (RepositoryNotFoundError, LocalEntryNotFoundError) as e:
        why = " ".join(str(e).split()) or type(e).__name__  # (a gated repo says here how to get access)
        raise LoadError(f"model.path {path}: there is no such folder here, and the Hugging Face repo could not be "
                        f"found or reached ({why})") from e
    if weights and _missing_weights(snap):  # offline, snapshot_download returns what an earlier call fetched
        raise LoadError(f"the weights of {path} are not on this computer and were not downloaded: check the internet "
                        f"connection and the free disk space and start again (or the repo has no .safetensors weights)")
    _refuse_quantized(snap, path)
    return Source(snap, repo_id=str(path), revision=snap.name, cache_root=snap.parents[1])
