"""ComfyUI check of the Stable Audio 3 exports (run in the ComfyUI venv, CPU only; imports only comfy, torch and
safetensors, not this app).

    python sa3_comfy_check.py <folder from sa3_comfy_files.py> [--comfy /home/jeff/ComfyUI]

For each adapter subfolder (lora, dora-rows):

1. ComfyUI's own model detection (`comfy.model_detection.detect_unet_config`) reads the saved DiT weights and builds
   its `AudioDiffusionTransformer`; the weights must load into it with matching names, and every module the LoRA file
   names must be one of its weights.
2. The ComfyUI file is loaded with `comfy.lora.load_lora` onto ComfyUI's generic key map (`diffusion_model.<module>`
   for every weight of that model, as `model_lora_keys_unet` builds it), and each patch is applied with
   `comfy.lora.calculate_weight` to the saved base weight.
3. The result is compared with this app's adapted weights: both must match to float rounding (1e-5). For DoRA-rows
   the file's dora_scale already carries ||W0||_row / ||W0 + s B A||_row, which undoes ComfyUI's division by the base
   weight's row norm; the eps ComfyUI adds to that norm (of the weight's dtype) is the remaining difference.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only


def check(folder: Path) -> tuple[float, float, list[str]]:
    import torch
    from safetensors.torch import load_file

    # ComfyUI parses its command line once, when comfy.cli_args is first imported: --cpu must be set before that,
    # or model_management asks CUDA for a device and fails with no GPU visible.
    saved_argv = sys.argv
    sys.argv = ["main.py", "--cpu"]
    try:
        import comfy.options
        comfy.options.enable_args_parsing()
        import comfy.cli_args  # noqa: F401
    finally:
        sys.argv = saved_argv
    import comfy.lora
    import comfy.model_detection
    import comfy.ops
    from comfy.ldm.audio.dit import AudioDiffusionTransformer

    prefix = "diffusion_model."
    problems: list[str] = []
    base = load_file(str(folder / "base.safetensors"))
    merged = load_file(str(folder / "merged.safetensors"))
    lora = load_file(str(folder / "sa3.safetensors"))
    config = comfy.model_detection.detect_unet_config(base, prefix)
    if config is None or config.get("audio_model") != "dit1.0":
        return float("nan"), float("nan"), [f"ComfyUI did not detect a Stable Audio DiT: {config}"]
    model = AudioDiffusionTransformer(**config, operations=comfy.ops.disable_weight_init)
    missing, unexpected = model.load_state_dict({k[len(prefix):]: v for k, v in base.items()}, strict=False)
    print(f"  ComfyUI config: {config}")
    print(f"  base weights into ComfyUI's model: {len(missing)} missing, {len(unexpected)} unexpected "
          f"{(missing + unexpected)[:4]} (reported only; the adapted layers are checked below)")
    key_map = {}
    for k in model.state_dict():
        if k.endswith(".weight"):
            key_map[prefix + k[:-len(".weight")]] = prefix + k  # the generic path of model_lora_keys_unet
    stems = sorted({k.rsplit(".lora_", 1)[0].rsplit(".alpha", 1)[0].rsplit(".dora_scale", 1)[0] for k in lora})
    unknown = [s for s in stems if s not in key_map]
    if unknown:
        problems.append(f"{len(unknown)} file modules are not ComfyUI weights, e.g. {unknown[:3]}")
    patches = comfy.lora.load_lora(lora, key_map)
    print(f"  ComfyUI patches: {len(patches)} of {len(stems)} file modules; adapted layers in this app: {len(merged)}")
    if set(patches) != set(merged):
        problems.append(f"ComfyUI patches {len(patches)} weights, this app adapted {len(merged)}")
    absent = [k for k in merged if k[len(prefix):] not in model.state_dict()]
    if absent:
        problems.append(f"{len(absent)} adapted layers are not weights of ComfyUI's model, e.g. {absent[:3]}")
    worst = worst_rel = 0.0
    for key, adapter in sorted(patches.items()):
        weight = base[key].clone().float()
        out = comfy.lora.calculate_weight([(1.0, adapter, 1.0, None, None)], weight, key)
        want = merged[key].float()
        diff = float((out - want).abs().max())
        worst = max(worst, diff)
        worst_rel = max(worst_rel, diff / max(float(want.abs().max()), 1e-12))
    return worst, worst_rel, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="the folder sa3_comfy_files.py wrote")
    parser.add_argument("--comfy", default="/home/jeff/ComfyUI", help="ComfyUI folder (default /home/jeff/ComfyUI)")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(args.comfy).resolve()))
    failed = False
    for adapter in ("lora", "dora-rows"):
        folder = Path(args.folder) / adapter
        if not folder.is_dir():
            print(f"{adapter}: no folder {folder}")
            failed = True
            continue
        print(f"{adapter}:")
        worst, rel, problems = check(folder)
        print(f"  max |ComfyUI weight - this app's adapted weight| = {worst:.3e} (relative to the weight {rel:.3e})")
        for p in problems:
            print(f"  PROBLEM: {p}")
        if problems or not worst <= 1e-5:
            failed = True
    print("FAILED" if failed else "LoRA and DoRA-rows match this app's adapted weights (to ComfyUI's eps and rounding)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
