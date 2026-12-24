"""Extract LoRA files from a full fine-tune's delta file, without loading any model weights.

    python -m rulzmusic.extract_finetune <delta> --rank 32 64 [--out DIR] [--config CFG]

`<delta>` is the `finetune-delta.safetensors` a full fine-tune run writes in its run folder. The file names its family,
variant and the run's name; the family's stage is built from that (or from `--config`, a run config of the same
family and variant) without loading the model, the delta is turned into one LoRA per rank with an SVD per layer, and
the stage writes the files through the family's own export (ComfyUI file, notice and licence as for a trained LoRA).
Files are written to `--out` (default: the delta's folder) as `<name>-ft-r<rank>...`; their names are printed.

A LoRA extracted from a fine-tune is the best rank-r approximation of the weight change, not a trained LoRA: how it
compares with a LoRA trained directly on the same songs has not been measured here.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Callable

from .common.finetune import FineTuneError, extract_delta_file, read_delta_metadata
from .common.machine import cap_cpu_threads
from .runsettings import RunConfig

log = logging.getLogger("rulzmusic")
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")  # the WebUI's job-name rule: a file stem, never a path

StageFactory = Callable[[RunConfig], tuple[Any, Any]]


def build_offline(cfg: RunConfig) -> tuple[Any, Any]:
    """The family's export-only stage: no model file is resolved, downloaded or loaded."""
    from .families import family_module

    build = getattr(family_module(cfg.family), "build_offline", None)
    if build is None:
        raise FineTuneError(f"{cfg.family} has no full fine-tune")
    return build(cfg)


def _meta_json(meta: dict[str, str], key: str) -> Any:
    try:
        return json.loads(meta[key]) if key in meta else None
    except ValueError:
        return None


def _run_model(run_dir: Path | None, family: str, variant: str) -> dict[str, Any]:
    """The model section of the run's own run_config.json beside the delta (it keeps the local model_dir / hf_cache_dir
    the delta's metadata leaves out), or {} when there is none, it cannot be read, or it is another family's or
    variant's (a delta moved next to a foreign run_config.json must not borrow its model)."""
    if run_dir is None:
        return {}
    try:
        raw = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("family") != family or not isinstance(raw.get("model"), dict):
        return {}
    model = dict(raw["model"])
    have = model.get("variant")
    if have is not None and variant and str(have) != variant:
        return {}
    return model


def config_for(meta: dict[str, str], out: Path, config_path: str | Path | None = None,
               delta: str | Path | None = None) -> RunConfig:
    """The RunConfig the stage is built from: `config_path`'s (its family and variant must be the delta's), else one
    made from the delta's own metadata (family, variant, the run's name and model settings) with the model section of
    the run_config.json next to the delta laid over it (that one holds a local model folder). No dataset is read."""
    family, variant = meta.get("family", ""), meta.get("variant", "")
    if config_path is not None:
        cfg = RunConfig.from_yaml(config_path)
        if cfg.family != family:
            raise FineTuneError(f"the config is for family {cfg.family!r}, the delta is {family!r}'s")
        have = (cfg.model or {}).get("variant")
        if have is not None and variant and str(have) != variant:
            raise FineTuneError(f"the config's variant is {have!r}, the delta's is {variant!r}")
        return cfg
    model = _meta_json(meta, "model")
    model = dict(model) if isinstance(model, dict) else {}
    model.update(_run_model(Path(delta).parent if delta is not None else None, family, variant))
    if variant:
        model["variant"] = variant
    name = str(meta.get("name") or "lora")
    if not SAFE_NAME.match(name):  # the delta may come from someone else: its name never becomes a path
        log.warning("the delta's run name %r is not a plain file name; using 'lora'", name)
        name = "lora"
    return RunConfig(family=family, dataset="-", output_dir=str(out), name=name, model=model)


def extract(delta: str | Path, ranks: list[int], out: str | Path | None = None, config: str | Path | None = None,
            name: str | None = None, stage_factory: StageFactory = build_offline) -> list[Path]:
    """Extract `ranks` from `delta` and write the LoRA files through the family's stage; returns the paths written.
    Raises FineTuneError (a ValueError) for a delta that cannot be used."""
    delta = Path(delta)
    if name is not None and not SAFE_NAME.match(str(name)):
        raise FineTuneError(f"--name {name!r} must be a plain file name (letters, digits, '.', '_', '-'; up to 64)")
    try:
        meta = read_delta_metadata(delta) if delta.is_file() else {}
    except Exception as e:  # SafetensorError is not a ValueError
        raise FineTuneError(f"{delta}: not a readable safetensors file ({e})") from e
    if delta.is_file() and not meta.get("family"):
        raise FineTuneError(f"{delta}: not a RulZ Music Trainer fine-tune delta file")
    out_dir = Path(out) if out else delta.parent
    df, factors = extract_delta_file(delta, ranks)
    meta = {**meta, "family": df.identity.family, "variant": df.identity.variant}
    cfg = config_for(meta, out_dir, config, delta)
    _family, stage = stage_factory(cfg)
    if not (callable(getattr(stage, "finetune_supported", None)) and stage.finetune_supported()):
        raise FineTuneError(f"{cfg.family} has no full fine-tune")
    adopt = getattr(stage, "use_delta_metadata", None)
    if callable(adopt):  # what the delta stored for an export without model files (Stable Audio 3: the licence)
        adopt(meta)
    progress = df.progress if isinstance(df.progress, dict) else {}
    partial = progress.get("complete") is False
    raw_step = str(meta.get("step") or "0").strip()
    step = int(raw_step) if raw_step.isdigit() else 0
    out_dir.mkdir(parents=True, exist_ok=True)
    export_meta = {"trainer": "RulZ Music Trainer", "steps": step, "full_fine_tune": True,
                   "rights_source": meta.get("rights_source", "unknown"), "rights_note": meta.get("rights_note", "")}
    written = stage.finetune_export(factors, out_dir, name or cfg.name, step=step, final=True, partial=partial,
                                    meta=export_meta)
    return [Path(p) for p in written]


def main(argv: list[str] | None = None, stage_factory: StageFactory = build_offline) -> int:
    parser = argparse.ArgumentParser(prog="python -m rulzmusic.extract_finetune",
                                     description=(__doc__ or "").splitlines()[0])
    parser.add_argument("delta", help="a finetune-delta.safetensors written by a full fine-tune run")
    parser.add_argument("--rank", type=int, nargs="+", default=[64], metavar="N",
                        help="the LoRA ranks to extract (default 64)")
    parser.add_argument("--out", help="folder for the LoRA files (default: the delta's folder)")
    parser.add_argument("--config", help="a run config (YAML) of the same family and variant, to build the stage from")
    parser.add_argument("--name", help="file name stem (default: the run's name in the delta)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cap_cpu_threads()
    try:
        paths = extract(args.delta, args.rank, args.out, args.config, args.name, stage_factory)
    except (ValueError, FileNotFoundError, OSError) as e:
        log.error("%s", e)
        return 1
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
