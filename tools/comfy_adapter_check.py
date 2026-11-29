"""Proof of the adapter exports against ComfyUI's real code: LoRA, LoRA + DoRA, LoKr and LoKr + DoRA.

Run it with the ComfyUI fork's own Python, on the CPU, from the ComfyUI folder (or pass --comfy). No model is
downloaded and nothing is trained:

    cd /home/jeff/ComfyUI
    venv/bin/python <app>/tools/comfy_adapter_check.py --app <app> [--xl-index <model.safetensors.index.json>]

For each combination it builds a tiny decoder with the ACE-Step decoder's module names, sets non-zero adapter tensors
by hand, writes the file with this app's own export (`save_ace_peft`) and reads it back. ComfyUI then loads the file
with `comfy.lora.load_lora` through the key map `comfy.lora.model_lora_keys_unet` builds for its ACEStep15 model (the
real model built on the meta device when that works, else a stand-in ACEStep15 object with the same decoder names),
and patches each weight with `comfy.lora.calculate_weight` and its own weight adapters. The patched weight is compared
with this app's merged weight (the adapter module's forward on an identity input). One line per combination with the
largest difference; exit 1 on a mismatch, on a key ComfyUI did not load, or when an adapter does not change a weight
(a check that passes because nothing moved is no check).

With --xl-index the decoder module names the XL model would export (its vendored decoder built on the meta device from
the config.json next to the index, or the --xl-config file) are checked against the keys of the index, and against
ComfyUI's key map built over the index's keys.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

TOLERANCE = 1e-4  # absolute, on weights of about 0.3 in float32 (DoRA's norm is computed two ways)
MIN_EFFECT = 1e-3  # the adapter must move a weight at least this much
COMBINATIONS = (("lora", "lora", False), ("lora+dora", "lora", True), ("lokr", "lokr", False),
                ("lokr+dora", "lokr", True))
COMFY_DECODER = "diffusion_model.decoder."
# (leaf name, in, out): tiny shapes with composite sizes, so LoKr's factorization is not trivial (factor 4)
PROJECTIONS = (("q_proj", 24, 16), ("k_proj", 24, 12), ("v_proj", 24, 12), ("o_proj", 16, 24))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--app", required=True, help="the app folder (apps/rulz-music-trainer)")
    parser.add_argument("--comfy", help="the ComfyUI folder (default: the current folder)")
    parser.add_argument("--xl-index", help="an XL repo's model.safetensors.index.json: also check the module names")
    parser.add_argument("--xl-config", help="the XL config.json (default: the one next to the index)")
    parser.add_argument("--xl-variant", default="xl-base", help="xl-base, xl-sft or xl-turbo (default xl-base)")
    return parser.parse_args(argv)


def import_comfy(comfy_dir: Path):
    """ComfyUI's lora module on the CPU: arguments parsed once as `--cpu` (as tools/check_comfy_keys.py does)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # no GPU, whatever the machine has
    sys.path.insert(0, str(comfy_dir))
    own = sys.argv
    sys.argv = ["main.py", "--cpu"]
    try:
        import comfy.options

        comfy.options.enable_args_parsing()
        import comfy.lora
        import comfy.model_base
    finally:
        sys.argv = own
    return comfy.lora, comfy.model_base


def build_tree(keys):
    """A module tree whose state_dict has exactly `keys` (each an empty parameter)."""
    import torch
    from torch import nn

    root = nn.Module()
    for key in keys:
        *path, leaf = key.split(".")
        node = root
        for part in path:
            if part not in node._modules:
                node.add_module(part, nn.Module())
            node = node._modules[part]
        node.register_parameter(leaf, nn.Parameter(torch.empty(0), requires_grad=False))
    return root


def stand_in_model(model_base, keys):
    """An ACEStep15 object without its constructor: `diffusion_model` holds `keys` (full ComfyUI names), and the config
    is empty (model_lora_keys_unet only reads it for the SD / SDXL layouts)."""
    import torch

    model = object.__new__(model_base.ACEStep15)
    torch.nn.Module.__init__(model)
    model.diffusion_model = build_tree([k[len("diffusion_model."):] for k in keys])
    model.model_config = SimpleNamespace(unet_config={})
    return model


def real_comfy_model(comfy_dir: Path):
    """ComfyUI's ACEStep15 model on the meta device, as tools/check_comfy_keys.py builds it (the audio tokenizer's FSQ
    cannot be built on meta and holds no LoRA targets)."""
    import torch

    import comfy.ldm.ace.ace_step15 as ace
    import comfy.supported_models as sm

    ace.AceStepAudioTokenizer = lambda *a, **k: torch.nn.Identity()
    with torch.device("meta"):
        return sm.ACEStep15({"audio_model": "ace1.5"}).get_model({})


def tiny_decoder_names(layers: int = 2) -> list[str]:
    return [f"layers.{i}.{attn}.{leaf}" for i in range(layers) for attn in ("self_attn", "cross_attn")
            for leaf, _, _ in PROJECTIONS]


def tiny_decoder(layers: int = 2):
    """A decoder-like module with the ACE-Step decoder's names (layers.<i>.self_attn / cross_attn .q/k/v/o_proj)."""
    import torch
    from torch import nn

    shapes = {leaf: (i, o) for leaf, i, o in PROJECTIONS}

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            for leaf, (i, o) in shapes.items():
                setattr(self, leaf, nn.Linear(i, o, bias=False))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.cross_attn = Attn(), Attn()

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(Layer() for _ in range(layers))

    torch.manual_seed(0)
    return Decoder()


def set_adapters(injected) -> None:
    """Non-zero adapter tensors by hand (a fresh adapter has a zero delta, which would prove nothing)."""
    import torch

    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for module in injected.values():
            for part, param in module.adapter_params().items():
                if part != "dora_scale":
                    param.copy_(torch.randn(param.shape, generator=gen) * 0.3)
            if module.dora:  # a magnitude that differs from the starting one, by up to about 40 %
                module.dora_scale.copy_(module.weight_col_norm() * (1.0 + 0.2 * torch.randn(
                    module.dora_scale.shape, generator=gen)))


def check_combination(label, kind, dora, comfy_lora, key_map, tmp: Path) -> tuple[bool, str]:
    import torch
    from safetensors.torch import load_file

    from rulzmusic.common.lora import inject_lora
    from rulzmusic.families.acestep15 import export as ace_export
    from rulzmusic.families.acestep15.stage import DEFAULT_TARGETS

    decoder = tiny_decoder()
    base_weights = {n: m.weight.detach().clone() for n, m in decoder.named_modules() if hasattr(m, "in_features")}
    injected = inject_lora(decoder, 4, 8.0, DEFAULT_TARGETS, kind=kind, factor=4, dora=dora)
    set_adapters(injected)
    path = ace_export.save_ace_peft(injected, tmp / f"{label}.safetensors", variant="base", dtype=torch.float32)
    state = load_file(str(path))

    problems = []
    handler = _Collect()
    logging.getLogger().addHandler(handler)
    try:
        patches = comfy_lora.load_lora(state, key_map, log_missing=True)
    finally:
        logging.getLogger().removeHandler(handler)
    unloaded = [m for m in handler.messages if "lora key not loaded" in m]
    if unloaded:
        problems.append(f"{len(unloaded)} keys not loaded, for example {unloaded[0]}")
    if len(patches) != len(injected):
        problems.append(f"{len(patches)} patches for {len(injected)} modules")

    worst = effect = 0.0
    for weight_key, adapter in patches.items():
        name = weight_key[len(COMFY_DECODER):-len(".weight")]
        if name not in injected:
            problems.append(f"patch for unknown weight {weight_key}")
            continue
        theirs = comfy_lora.calculate_weight([(1.0, adapter, 1.0, None, None)], base_weights[name].clone(),
                                             weight_key)
        module = injected[name]
        with torch.no_grad():
            ours = module(torch.eye(module.in_features)).t()  # W' x for x = each basis vector: W' itself
        worst = max(worst, float((theirs - ours).abs().max()))
        effect = max(effect, float((ours - base_weights[name]).abs().max()))
    if worst > TOLERANCE:
        problems.append(f"difference {worst:.2e} is above {TOLERANCE:g}")
    if effect < MIN_EFFECT:
        problems.append(f"the adapter moves no weight (largest change {effect:.2e}): nothing was proved")
    status = "OK" if not problems else "MISMATCH: " + "; ".join(problems)
    return not problems, (f"{label:<10} max difference {worst:.2e} over {len(patches)} modules "
                          f"(the adapter moves a weight by up to {effect:.2f})  {status}")


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def check_xl_index(args, comfy_lora, model_base) -> bool:
    """Every decoder module the XL model would export maps onto a key of its index, through ComfyUI's key map."""
    import torch

    from rulzmusic.common.lora import inject_lora
    from rulzmusic.families.acestep15 import stage as ace_stage

    index = Path(args.xl_index)
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    config_dir = Path(args.xl_config).parent if args.xl_config else index.parent
    if not (Path(args.xl_config) if args.xl_config else config_dir / "config.json").is_file():
        print(f"xl index: no config.json beside {index} (pass --xl-config)")
        return False
    cls = ace_stage.model_class(args.xl_variant)
    config = cls.config_class.from_pretrained(str(config_dir))
    decoder_cls = sys.modules[cls.__module__].AceStepDiTModel
    with torch.device("meta"):
        decoder = decoder_cls(config)
    names = sorted(inject_lora(decoder, 4, 8.0, ace_stage.DEFAULT_TARGETS))
    model = stand_in_model(model_base, ["diffusion_model." + k for k in weight_map if k.endswith(".weight")])
    key_map = comfy_lora.model_lora_keys_unet(model, {})
    absent, unmapped = [], []
    for name in names:
        if f"decoder.{name}.weight" not in weight_map:
            absent.append(name)
        target = f"{COMFY_DECODER}{name}.weight"
        for stem in (f"base_model.model.{name}", f"lycoris_{name.replace('.', '_')}"):
            if key_map.get(stem) != target:
                unmapped.append(stem)
    ok = bool(names) and not absent and not unmapped
    print(f"xl index  {len(names)} decoder modules from the {args.xl_variant} decoder ({config.num_hidden_layers} "
          f"layers): {len(absent)} not in the index, {len(unmapped)} keys ComfyUI does not map  "
          f"{'OK' if ok else 'MISMATCH ' + str((absent + unmapped)[:3])}")
    return ok


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sys.path.insert(0, str(Path(args.app).resolve()))
    comfy_dir = Path(args.comfy).resolve() if args.comfy else Path.cwd()
    comfy_lora, model_base = import_comfy(comfy_dir)
    try:
        import rulzmusic  # noqa: F401  (the app folder is on sys.path)
    except ImportError as exc:
        print(f"cannot import the app from {args.app}: {exc}")
        return 1

    names = [f"{COMFY_DECODER}{n}.weight" for n in tiny_decoder_names()]
    try:
        model = real_comfy_model(comfy_dir)
        source = "ComfyUI's ACEStep15 model on the meta device"
        missing = [k for k in names if k not in model.state_dict()]
        if missing:
            print(f"the real ComfyUI decoder has no {missing[:3]}: this app's module names are wrong")
            return 1
    except Exception as exc:  # the model could not be built here: a stand-in with the same decoder names
        model = stand_in_model(model_base, names)
        source = f"a stand-in ACEStep15 object ({type(exc).__name__}: {exc})"
    print(f"key map from {source}")
    key_map = comfy_lora.model_lora_keys_unet(model, {})

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for label, kind, dora in COMBINATIONS:
            passed, line = check_combination(label, kind, dora, comfy_lora, key_map, Path(tmp))
            print(line)
            ok = ok and passed
    if args.xl_index:
        ok = check_xl_index(args, comfy_lora, model_base) and ok
    print("all combinations match ComfyUI" if ok else "MISMATCH: see the lines above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
