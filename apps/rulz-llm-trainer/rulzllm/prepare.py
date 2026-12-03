"""`python -m rulzllm.prepare config.yaml [--out report.json]`: the data report of a run config, nothing else.

Reads the sources, renders and labels them with the model's tokenizer and chat template, cuts, splits train / held out
and prints the report as JSON (rulzllm.data.report; plus the data fingerprint a resume checks). Only the tokenizer
files are read: no model weights are loaded and no GPU is touched. The trainer uses the same functions for its
`preparing` state and for `--check`.

    tokenizer = load_tokenizer(cfg.model)
    build = build_data(cfg, tokenizer)          # rulzllm.data.DatasetBuild
    summary(build)                              # the short form status.json and --check carry
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_tokenizer(cfg_model):
    """The tokenizer of `model.path` (a local folder or a Hugging Face repo id; for a repo only its small metadata
    files are fetched, never the weights)."""
    from transformers import AutoTokenizer

    from rulzllm.model.load import resolve_source

    src = resolve_source(cfg_model.path, weights=False, revision=getattr(cfg_model, "revision", None))
    return AutoTokenizer.from_pretrained(src.path)


def build_data(cfg, tokenizer):
    """rulzllm.data.build_dataset for a RunConfig, at `data.max_tokens`."""
    from rulzllm.data import build_dataset

    return build_dataset(cfg.data, tokenizer, max_tokens=int(cfg.data.max_tokens))


def summary(build) -> dict:
    """The data report in short (no histograms): totals, per-source counts and refusals, the held-out split, the
    fingerprint. What status.json's `data` and `--check` carry; the whole report is `python -m rulzllm.prepare`."""
    rep = build.report
    tot = rep.get("total", {})
    keys = ("read", "kept", "samples", "cut", "middle_dropped", "dropped", "train", "held_out")
    held = rep.get("held_out", {})
    return {
        "train": len(build.train), "held_out": len(build.held_out),
        "totals": {k: tot.get(k) for k in keys},
        "refused": tot.get("refused", {}),
        "turns": tot.get("turns", {}),
        "tokens": tot.get("tokens", {}),
        "lengths": tot.get("lengths", {}),
        "over_limit": (tot.get("histogram") or {}).get("over_limit"),
        "sources": [{"file": s.get("file"), "kind": s.get("kind"), **{k: s.get(k) for k in keys},
                     "refused": s.get("refused", {})} for s in rep.get("sources", [])],
        "held_out_split": {k: held.get(k) for k in ("every", "groups", "groups_held_out", "ids_unmatched")},
        "settings": rep.get("settings", {}),
        "fingerprint": build.fingerprint,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzllm.prepare", description=(__doc__ or "").splitlines()[0])
    ap.add_argument("config", type=Path, help="run config (YAML)")
    ap.add_argument("--out", type=Path, default=None, help="also write the report to this JSON file")
    a = ap.parse_args(argv)
    from rulzllm import config as rcfg
    from rulzllm.data import DataError
    from rulzllm.model.load import LoadError

    try:
        cfg = rcfg.load(a.config)
        build = build_data(cfg, load_tokenizer(cfg.model))
    except (rcfg.ConfigError, DataError, LoadError, OSError, ValueError) as e:
        print(f"prepare failed: {e}", file=sys.stderr)
        return 1
    report = {**build.report, "fingerprint": build.fingerprint}
    if a.out is not None:
        from rulzllm.common.atomic import writing

        a.out.parent.mkdir(parents=True, exist_ok=True)
        with writing(a.out) as tmp:
            Path(tmp).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))  # ASCII escapes: a Windows console's code page cannot print everything
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
