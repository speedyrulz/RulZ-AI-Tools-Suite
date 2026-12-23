"""Try it: render your own prompts with a run's LoRA, at one or several strengths, next to the base model.

    python -m rulzmusic.tryit <job folder>          (the folder holds request.json; the WebUI's Try it page writes it)

request.json:

    {"run": "<run folder>", "step": 300,             # a checkpoint of the run (its weight average when it has one)
     "prompts": [{"name": "a", "caption": "...", "lyrics": "..."}],
     "strengths": [0.5, 0.75, 1.0, 1.25],           # 1 to 6 strengths (ComfyUI's LoRA strength), 0 to 2
     "base": true,                                  # also render without the LoRA (strength 0)
     "seconds": 30, "seed": 42, "steps": 50, "guidance": 7.0, "device": "cuda", "hf_cache_dir": ""}

The model is the run's own (family, variant, base precision and adapter settings from its run_config.json); model
folders that do not exist on this computer (a run trained on vast.ai) are left out, so the weights come from the
Hugging Face cache as for a run here. Every song of one prompt and seed starts from the same noise, so the strengths
differ only by the LoRA. The files go to `<job>/<strength label>/<name>.wav` and are listed in `status.json`
({"state", "done", "total", "renders": [{"name", "strength", "label", "path"}], "error"}) as they are written. A STOP
file in the job folder ends the job between songs.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any

log = logging.getLogger("rulzmusic")

MAX_PROMPTS = 8
MAX_STRENGTHS = 6
MAX_STRENGTH = 2.0
MODEL_DIR_KEYS = ("dit_dir", "vae_dir", "text_encoder_dir", "model_dir")
REQUEST_FILE = "request.json"
STATUS_FILE = "status.json"
STOP_FILE = "STOP"


def strength_label(value: float | None) -> str:
    """The folder (and column) name of a strength: "base" for none, else "s0.75"."""
    return "base" if value is None else f"s{value:g}"


def check_request(req: Any) -> dict[str, Any]:
    """The request with every field checked and defaults filled in (ValueError with a sentence otherwise)."""
    if not isinstance(req, dict):
        raise ValueError("the request must be a JSON object")
    run = str(req.get("run") or "").strip()
    if not run:
        raise ValueError("no run folder given")
    step = req.get("step")
    if step is not None and (not isinstance(step, int) or isinstance(step, bool) or step < 1):
        raise ValueError("step must be a whole number above 0")
    prompts = req.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("give at least one prompt")
    if len(prompts) > MAX_PROMPTS:
        raise ValueError(f"at most {MAX_PROMPTS} prompts at a time")
    clean, names = [], set()
    for i, p in enumerate(prompts):
        if not isinstance(p, dict):
            raise ValueError("each prompt must be an object with a caption and lyrics")
        name = "".join(c for c in str(p.get("name") or f"prompt{i + 1}") if c.isalnum() or c in "-_")[:40] or f"prompt{i + 1}"
        while name in names:
            name += "_"
        names.add(name)
        caption = str(p.get("caption") or "").strip()
        if not caption:
            raise ValueError(f"prompt {i + 1} has no caption")
        clean.append({"name": name, "caption": caption, "lyrics": str(p.get("lyrics") or "")})
    strengths = req.get("strengths", [1.0])
    if not isinstance(strengths, list) or not strengths:
        raise ValueError("give at least one strength")
    values: list[float] = []
    for s in strengths:
        try:
            v = float(s)
        except (TypeError, ValueError):
            raise ValueError(f"{s!r} is not a strength (a number from 0 to {MAX_STRENGTH:g})") from None
        if not 0.0 < v <= MAX_STRENGTH:
            raise ValueError(f"a strength must be above 0 and at most {MAX_STRENGTH:g} (use the base switch for 0)")
        if v not in values:
            values.append(v)
    if len(values) > MAX_STRENGTHS:
        raise ValueError(f"at most {MAX_STRENGTHS} strengths at a time")

    def number(key: str, default: float, lo: float, hi: float, whole: bool = False) -> float:
        raw = req.get(key, default)
        try:
            v = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number") from None
        if not lo <= v <= hi or (whole and v != int(v)):
            raise ValueError(f"{key} must be {'a whole number ' if whole else ''}from {lo:g} to {hi:g}")
        return int(v) if whole else v

    return {"run": run, "step": step, "prompts": clean, "strengths": values, "base": bool(req.get("base", True)),
            "seconds": number("seconds", 30.0, 1.0, 380.0), "seed": number("seed", 42, 0, 2**31 - 1, True),
            "steps": number("steps", 50, 1, 200, True), "guidance": number("guidance", 7.0, 0.0, 30.0),
            "device": str(req.get("device") or "cuda"), "hf_cache_dir": str(req.get("hf_cache_dir") or "")}


def run_config(run: Path):
    from .runsettings import RunConfig

    path = run / "run_config.json"
    if path.is_file():
        return RunConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    if (run / "config.yaml").is_file():
        return RunConfig.from_yaml(run / "config.yaml")
    raise FileNotFoundError(f"{run} is not a run folder (no run_config.json or config.yaml)")


def checkpoints(run: str | Path) -> list[int]:
    """The steps of a run's complete checkpoints, oldest first."""
    folder = Path(run) / "checkpoints"
    steps = []
    for p in folder.glob("checkpoint-*") if folder.is_dir() else []:
        try:
            step = int(p.name.split("-", 1)[1])
        except ValueError:
            continue
        if (p / "state.json").is_file():
            steps.append(step)
    return sorted(steps)


def local_model(model: dict, device: str, hf_cache_dir: str) -> dict:
    """The run's model section for this computer: the device, and model folders only where they exist here."""
    out = dict(model or {})
    for key in MODEL_DIR_KEYS:
        if out.get(key) and not Path(str(out[key])).is_dir():
            out.pop(key)
    out["device"] = device
    if "gradient_checkpointing" in out:  # Stable Audio 3 has no such setting; without gradients it does nothing anyway
        out["gradient_checkpointing"] = False
    if hf_cache_dir:
        out["hf_cache_dir"] = hf_cache_dir
    return out


class _Status:
    def __init__(self, job: Path, total: int):
        self.path = job / STATUS_FILE
        self.data: dict[str, Any] = {"state": "loading", "done": 0, "total": total, "renders": [], "error": None,
                                     "started": time.time()}
        self.write()

    def write(self, **kw: Any) -> None:
        from .prep.store import atomic_write

        self.data.update(kw)
        atomic_write(self.path, json.dumps(self.data, indent=1).encode("utf-8"))


def render_job(job: str | Path, build=None) -> dict:
    """Run the request of `job` (see the module text). `build(run_cfg, model) -> (stage, nets)` is for tests: by
    default the family's stage is built as a run builds it."""
    import torch
    from safetensors.torch import load_file

    from .core.ema import checkpoint_weights_file
    from .core.loop import eval_mode
    from .renderhelper import apply_adapter_state

    job = Path(job)
    req = check_request(json.loads((job / REQUEST_FILE).read_text(encoding="utf-8")))
    run = Path(req["run"])
    order: list[float | None] = ([None] if req["base"] else []) + list(req["strengths"])
    status = _Status(job, len(order) * len(req["prompts"]))
    try:
        cfg = run_config(run)
        if getattr(cfg, "finetune", None) and (cfg.finetune or {}).get("enabled"):
            raise ValueError("a full fine-tune has no checkpoints to try: load one of its extracted LoRAs in ComfyUI")
        steps = checkpoints(run)
        if not steps:
            raise FileNotFoundError("this run has no checkpoints on this computer (a vast.ai run: download them on "
                                    "the Fleet tab first)")
        step = req["step"] if req["step"] is not None else steps[-1]
        if step not in steps:
            raise FileNotFoundError(f"checkpoint {step} is not in this run (it has {', '.join(map(str, steps))})")
        weights = checkpoint_weights_file(run / "checkpoints" / f"checkpoint-{step:06d}")
        model = local_model(cfg.model, req["device"], req["hf_cache_dir"])
        if build is None:
            from .train import RunConfig, build_family

            local = RunConfig.from_dict({"family": cfg.family, "dataset": "-", "output_dir": "-", "model": model})
            if str(req["device"]).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.set_device(req["device"])
            _, stage = build_family(local)
            nets = stage.load_trainable(local.model)
        else:
            stage, nets = build(cfg, model)
        apply_adapter_state(nets, load_file(str(weights), device="cpu"))
        status.write(state="rendering", step=step, ema=weights.name == "ema.safetensors", family=cfg.family)
        tmp = job / ".render"
        with eval_mode(nets):
            for value in order:
                if (job / STOP_FILE).exists():
                    status.write(state="stopped")
                    return status.data
                stage.set_strength(0.0 if value is None else value)
                label = strength_label(value)
                folder = job / label
                folder.mkdir(parents=True, exist_ok=True)
                gen = stage.render(nets, req["prompts"], req["seconds"], req["seed"], req["steps"], req["guidance"],
                                   tmp, step)
                try:
                    for prompt, made in zip(req["prompts"], gen):
                        final = folder / f"{prompt['name']}.wav"
                        Path(made["path"]).replace(final)
                        renders = status.data["renders"] + [{"name": prompt["name"], "strength": value, "label": label,
                                                              "path": final.relative_to(job).as_posix()}]
                        status.write(renders=renders, done=len(renders))
                        if (job / STOP_FILE).exists():
                            break
                finally:
                    close = getattr(gen, "close", None)
                    if callable(close):
                        close()
        stage.set_strength(1.0)
        cut = (job / STOP_FILE).exists() and len(status.data["renders"]) < status.data["total"]
        status.write(state="stopped" if cut else "done", finished=time.time())
    except Exception as e:  # noqa: BLE001
        log.error("Try it failed: %s", e)
        log.debug("%s", traceback.format_exc())
        status.write(state="failed", error=f"{type(e).__name__}: {e}")
    return status.data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzmusic.tryit", description=__doc__.split("\n")[0])
    ap.add_argument("job", help="the job folder holding request.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = render_job(args.job)
    return 0 if result.get("state") in ("done", "stopped") else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
