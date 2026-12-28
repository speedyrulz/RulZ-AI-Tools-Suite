"""`python -m rulzllm.prepare config.yaml [--out report.json] [--inspect DIR]`: the data report of a run config.

Reads the sources, renders and labels them with the model's tokenizer and chat template, cuts, splits train / held out
and prints the report as JSON (rulzllm.data.report; plus the data fingerprint a resume checks). Only the tokenizer
files are read: no model weights are loaded and no GPU is touched. The trainer uses the same functions for its
`preparing` state and for `--check`. With `--inspect` the same build's samples are also written to DIR, as text that
the Data page can show (rulzllm.datainspect); what is printed stays the report. The prepared data goes into the folder
all runs share (rulzllm.data.cache), so the run that follows does not prepare it again.

    tokenizer = load_tokenizer(cfg.model)
    build = build_data(cfg, tokenizer)          # rulzllm.data.DatasetBuild
    summary(build)                              # the short form status.json and --check carry
    step_shape(lengths, 32768, "two_copies")    # samples per step, from the real step plan (the data check adds it;
                                                # "train_helper" counts as one training card)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import re
import sys
import time
from pathlib import Path


def load_tokenizer(cfg_model):
    """The tokenizer of `model.path` (a local folder or a Hugging Face repo id; for a repo only its small metadata
    files are fetched, never the weights)."""
    from rulzllm.source import resolve_source, tokenizer_of

    src = resolve_source(cfg_model.path, weights=False, revision=getattr(cfg_model, "revision", None))
    return tokenizer_of(src.path)


def build_data(cfg, tokenizer, *, start=None, shared_dir=None):
    """rulzllm.data.build_dataset for a RunConfig, at `data.max_tokens`. With start.run the split follows the earlier
    runs (`start`: rulzllm.starting.of, read here when it is not given). `shared_dir`: the folder of the prepared data
    that all runs share (rulzllm.data.cache.shared_folder)."""
    from rulzllm import starting
    from rulzllm.data import build_dataset

    start = start or starting.of(cfg, cfg.output_dir)
    return build_dataset(cfg.data, tokenizer, max_tokens=int(cfg.data.max_tokens), shared_dir=shared_dir,
                         **starting.data_args(cfg, start))


def step_shape(lengths: list[int], tokens_per_step: int, mode: str, *, seed: int = 0) -> dict:
    """How many samples an optimizer step holds, from the real step plan of epoch 0 (rulzllm.data.batching.step_plan)
    for samples of these input lengths: {steps, samples_per_step_mean, one_sample_steps, warning}. A step with one
    sample leaves the second card idle in two_copies, so `warning` (text) is set only for mode two_copies when over
    half the steps hold one sample, with the tokens_per_step that would give two or more (for a new run: it changes
    the training). The single home of this figure: the data check, the Fit planner's hint and the WebUI read it."""
    from types import SimpleNamespace

    from rulzllm.data.batching import step_plan

    if mode == "train_helper":  # Train + helper trains on one card; the second card only evaluates (rulzllm.helper)
        mode = "one"
    samples = [SimpleNamespace(input_ids=range(int(n))) for n in lengths]
    steps = step_plan(samples, tokens_per_step=int(tokens_per_step), seed=int(seed), epoch=0) if samples else []
    one = sum(1 for s in steps if len(s) == 1)
    mean = round(len(samples) / len(steps), 2) if steps else 0.0
    warning = None
    if mode == "two_copies" and steps and one * 2 > len(steps):
        want = 2 * max(int(n) for n in lengths)
        warning = (f"{one} of {len(steps)} steps hold one sample, so with two copies the second card waits during "
                   f"them (about {mean} samples a step). For a new run, train.tokens_per_step {want} (two samples of "
                   f"the longest length) lets both cards work; it changes the training, so it is your choice.")
    return {"steps": len(steps), "samples_per_step_mean": mean, "one_sample_steps": one, "warning": warning}


def build_shape(build, cfg) -> dict:
    """step_shape of a build's training samples. With later parts (data.long_sessions: parts) also what they add to an
    epoch: `tokens` and, for the same data without them, `steps_without_parts` and `tokens_without_parts`. Those are
    exactly a `cut` run's: without its later parts the sample list is the same."""
    from rulzllm.data.cutting import LATER_PART

    def shape(lengths: list[int]) -> dict:
        return step_shape(lengths, cfg.train.tokens_per_step, cfg.gpus.mode, seed=cfg.train.seed)

    every = [len(s.input_ids) for s in build.train]
    first = [len(s.input_ids) for s in build.train if s.cut != LATER_PART]
    out = shape(every)
    if len(first) < len(every):
        out.update(steps_without_parts=shape(first)["steps"], tokens=sum(every), tokens_without_parts=sum(first))
    return out


def full_report(build, cfg, start=None) -> dict:
    """The data report as this command prints it: the build's own, its fingerprint, the samples per step and, with a
    `start` (rulzllm.starting.Start), status.json's `start`."""
    from rulzllm import starting

    report = {k: v for k, v in build.report.items() if k not in ("cache", "cache_key")}
    return {**report, "fingerprint": build.fingerprint, "step_shape": build_shape(build, cfg),
            **({"start": starting.status(start, cfg, build)} if start is not None else {})}


def unmatched_ids(report: dict) -> str | None:
    """What to say when ids in data.held_out.ids hold nothing out (a typo): those samples are trained on."""
    ids = [str(x) for x in (report.get("held_out") or {}).get("ids_unmatched") or []]
    if not ids:
        return None
    return (f"data.held_out.ids: no kept sample matches {', '.join(ids[:8])}{' ...' if len(ids) > 8 else ''}, so "
            f"nothing is held out for {'it' if len(ids) == 1 else 'them'}. Check the spelling")


def summary(build, cfg=None) -> dict:
    """The data report in short (no histograms): totals, per-source counts and refusals, the held-out split, the
    repeated samples (rulzllm.data.report's `duplicates` without its examples), the fingerprint and held_out_key
    (rulzllm.data; None when nothing is held out). What status.json's `data` and `--check` carry; the
    whole report is `python -m rulzllm.prepare`."""
    from rulzllm.data import held_out_key

    rep = build.report
    tot = rep.get("total", {})
    shape = build_shape(build, cfg) if cfg is not None else None
    keys = ("read", "kept", "samples", "cut", "middle_dropped", "dropped", "train", "held_out")
    held = rep.get("held_out", {})
    return {
        "train": len(build.train), "held_out": len(build.held_out),
        "totals": {**{k: tot.get(k) for k in keys}, **({"parts": tot["parts"]} if "parts" in tot else {})},
        "refused": tot.get("refused", {}),
        "turns": tot.get("turns", {}),
        "tokens": tot.get("tokens", {}),
        "lengths": tot.get("lengths", {}),
        "over_limit": (tot.get("histogram") or {}).get("over_limit"),
        "sources": [{"file": s.get("file"), "kind": s.get("kind"), **{k: s.get(k) for k in keys},
                     "refused": s.get("refused", {}),
                     **({"first_task_row": s["first_task_row"]} if "first_task_row" in s else {})}
                    for s in rep.get("sources", [])],
        "held_out_split": {k: held.get(k) for k in ("every", "groups", "groups_held_out", "ids_unmatched",
                                                    *(k for k in ("copies_held_out", "by_chat", "start") if k in held))
                           },
        **({"duplicates": {k: v for k, v in rep["duplicates"].items() if k != "examples"}} if "duplicates" in rep
           else {}),
        "settings": rep.get("settings", {}),
        "fingerprint": build.fingerprint,
        "held_out_key": held_out_key(build.held_out),
        **({"step_shape": shape} if shape is not None else {}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzllm.prepare", description=(__doc__ or "").splitlines()[0])
    ap.add_argument("config", type=Path, help="run config (YAML)")
    ap.add_argument("--out", type=Path, default=None, help="also write the report to this JSON file")
    ap.add_argument("--inspect", type=Path, default=None, metavar="DIR",
                    help="also write every sample as text into this folder, for the Data page")
    a = ap.parse_args(argv)
    from rulzllm import config as rcfg
    from rulzllm import datainspect, starting
    from rulzllm.data import DataError
    from rulzllm.data.cache import shared_folder
    from rulzllm.source import LoadError

    try:
        cfg = rcfg.load(a.config)
        start = starting.of(cfg, cfg.output_dir)
        tokenizer = load_tokenizer(starting.model_of(cfg.model, start))
        seen = None
        if a.inspect is None:
            build = build_data(cfg, tokenizer, start=start, shared_dir=shared_folder())
        else:
            build, seen = datainspect.collect(cfg, tokenizer, start=start, shared_dir=shared_folder())
    except (rcfg.ConfigError, DataError, LoadError, OSError, ValueError) as e:
        print(f"prepare failed: {e}", file=sys.stderr)
        return 1
    report = full_report(build, cfg, start)
    print(json.dumps(report, indent=2), flush=True)  # ASCII escapes: a Windows console's code page cannot print all
    code = 0
    if a.out is not None:  # after the print: a path that cannot be written must not cost the answer
        from rulzllm.data.cache import _replace, _tmp  # (rulzllm.common.atomic loads torch)

        tmp = _tmp(a.out)
        try:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            _sweep(a.out)
            try:
                tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                _replace(tmp, a.out)
            finally:
                with contextlib.suppress(OSError):
                    tmp.unlink(missing_ok=True)
        except OSError as e:
            print(f"prepare: could not write {a.out}: {e}", file=sys.stderr)
            code = 1
    if seen is not None:  # after the report: the Data page takes an inspection older than the report for another check's
        try:
            datainspect.write(a.inspect, build, seen, report, tokenizer)
        except (datainspect.InspectError, OSError, ValueError) as e:  # the report is right without it
            print(f"The samples could not be saved for viewing: {e}", file=sys.stderr)
    return code


def _sweep(out: Path) -> None:
    """Delete the temporary files that killed checks left beside `out` (as rulzllm.common.atomic does)."""
    name = re.compile(re.escape(out.name) + r"(\.\d+-[0-9a-f]{8})?\.tmp")
    found = []
    with contextlib.suppress(OSError):  # the folder cannot be listed: the report can still be written
        found = [p for p in out.parent.iterdir() if name.fullmatch(p.name)]
    for old in found:
        with contextlib.suppress(OSError):  # another check deleted it first, or another program has it open
            if time.time() - old.stat().st_mtime > 600:
                old.unlink()


def _without_torch() -> None:
    """Make PyTorch look not installed in this process. Nothing here uses it, but transformers loads it wherever it
    finds it (over a second), also for a tokenizer alone. Its note that only tokenizers will work is left out."""
    sys.modules.setdefault("torch", None)  # type: ignore[arg-type]
    logging.getLogger("transformers").addFilter(lambda r: not r.getMessage().startswith("PyTorch was not found"))


def _command() -> int:
    """main() without PyTorch. A tokenizer with code of its own can ask for it: then the check runs again, with it."""
    _without_torch()
    try:
        return main()
    except ImportError:
        if sys.modules.get("torch") is not None:
            raise
    import subprocess

    again = "from rulzllm.prepare import main; raise SystemExit(main())"
    return subprocess.run([sys.executable, "-c", again, *sys.argv[1:]]).returncode


if __name__ == "__main__":
    raise SystemExit(_command())
