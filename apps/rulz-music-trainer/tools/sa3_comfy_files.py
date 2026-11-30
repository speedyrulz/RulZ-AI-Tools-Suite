"""Files for the ComfyUI check of the Stable Audio 3 exports (runs on Windows, CPU, tiny random model).

    python tools/sa3_comfy_files.py <out folder> [--seed 0]

For a tiny model with the real module names (the official model_config.json structure, small widths), and for each
adapter (lora, dora-rows), this:

- randomises the base weights, adds the adapter with this app's injection and gives it random non-zero values
  (rounded to float16, which the export stores, so the files hold exactly the live adapter);
- exports with `StableAudio3Stage.export_run` into `<out>/<adapter>/` (`sa3.safetensors` in the ComfyUI layout,
  `sa3_sa3.safetensors` official, the Notice and licence files);
- saves `<out>/<adapter>/base.safetensors` (the DiT's state dict, keys `diffusion_model.<module path>`, as ComfyUI
  holds a Stable Audio 3 checkpoint's DiT) and `<out>/<adapter>/merged.safetensors` (this app's adapted weight of
  every adapted DiT layer, same keys).

Then, in the WSL ComfyUI fork's venv: python tools/sa3_comfy_check.py <out folder>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

DIT = "model.model."  # the DiT inside the official ConditionedDiffusionModelWrapper's state dict
COMFY = "diffusion_model."


def make(out: Path, adapter: str, seed: int) -> dict:
    from rulzmusic.families.stableaudio3 import stage as st

    cfg = st.tiny_model_config(medium_like=adapter == "dora-rows")
    gen = torch.Generator().manual_seed(seed)
    model = st.build_model(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.1)
    base = {COMFY + k[len(DIT):]: v.detach().clone().contiguous() for k, v in model.state_dict().items()
            if k.startswith(DIT)}
    settings = st.SA3Settings(variant="medium-base" if adapter == "dora-rows" else "small-music-base",
                              adapter=adapter, model_dtype="float32", device="cpu")
    folder = out / adapter
    folder.mkdir(parents=True, exist_ok=True)
    licence = folder / "LICENSE.source.md"
    licence.write_text("placeholder licence text for the ComfyUI check\n", encoding="utf-8")
    stage = st.StableAudio3Stage(settings, model_factory=lambda: model, model_config=cfg, license_path=licence)
    stage.load_trainable({})
    with torch.no_grad():
        for _, p in stage.lora_layers:
            p.lora_A.copy_((torch.randn(p.lora_A.shape, generator=gen) * 0.1).half().float())
            p.lora_B.copy_((torch.randn(p.lora_B.shape, generator=gen) * 0.1).half().float())
            if hasattr(p, "magnitude"):
                p.magnitude.copy_((p.magnitude * (1 + 0.2 * torch.randn(p.magnitude.shape, generator=gen)))
                                  .half().float())
    paths = stage.export_run(folder, "sa3", {"trainer": "RulZ Music Trainer", "steps": 1})
    merged = {}
    with torch.no_grad():
        for name, module in model.model.named_modules():
            params = getattr(module, "parametrizations", None)
            if params is not None and hasattr(params, "weight") and name.startswith("model."):
                merged[COMFY + name[len("model."):] + ".weight"] = module.weight.detach().clone().contiguous()
    save_file(base, str(folder / "base.safetensors"))
    save_file(merged, str(folder / "merged.safetensors"))
    (folder / "model_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return {"adapter": adapter, "layers": len(merged), **{k: str(v) for k, v in paths.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", help="folder to write (one subfolder per adapter)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    for i, adapter in enumerate(("lora", "dora-rows")):
        print(json.dumps(make(out, adapter, args.seed + i)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
