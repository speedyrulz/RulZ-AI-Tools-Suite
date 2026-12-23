"""Where a base model's files are: a local folder or a Hugging Face repo's snapshot (moved here from rulzllm.model.load
and rulzllm.model.prepared, which still export these names).

A module of its own, without torch: the data check and `--check` only need the tokenizer's folder, and importing
rulzllm.model for it loads the quantizer and torch's compiler (about two seconds).
"""
from __future__ import annotations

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
        return Source(p.resolve())
    if p.exists():
        raise LoadError(f"model.path {path} is a file; give the model folder or a Hugging Face repo id")
    from huggingface_hub import snapshot_download

    patterns = META_PATTERNS + (["*.safetensors"] if weights else [])
    kw = {"revision": str(revision)} if revision else {}
    snap = Path(snapshot_download(repo_id=str(path), allow_patterns=patterns, **kw))
    return Source(snap, repo_id=str(path), revision=snap.name, cache_root=snap.parents[1])
