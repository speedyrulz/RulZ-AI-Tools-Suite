"""Real-weight check of the vendored ACE-Step 1.5 XL model code, for a rented GPU.

    python tools/xl_golden.py <xl dit folder> [--device cuda] [--variant xl-base|xl-sft|xl-turbo] [--dtype bfloat16]

<xl dit folder> is a download of one XL repository (`ACE-Step/acestep-v15-xl-base`, `-xl-sft` or `-xl-turbo`): its
config.json, the safetensors shards and index, and the official code files the repository ships
(`modeling_acestep_v15_xl_*.py`, `configuration_acestep_v15.py`, and `apg_guidance.py` where there is one).

What it reports:
1. the shard dtypes and tensor counts (read from the file headers, no weights loaded);
2. a strict load of the vendored model, shard by shard into the model's own dtype: missing and unexpected keys (expect
   0 and 0), the parameter counts of the decoder, the condition encoder and the whole model, and the peak RAM;
3. the same inputs through the vendored model and through the official remote code of the folder (imported from its
   files, the weights shared with the vendored model): the condition encoder output, the decoder output and the
   training loss, each as a maximum relative difference.
Exit code 0 only when nothing is missing or unexpected and every difference is below 1e-2.

It uses the GPU it is told to (`--device`, default cuda when there is one): run it only where that is allowed. The
official import and the vendored model together need RAM for about two copies of the model (about 25 GB for XL in
bfloat16) while they are built.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import types
from pathlib import Path

import torch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

TOLERANCE = 1e-2
SEED = 1234


def peak_ram_gb() -> float | None:
    """The process's peak resident memory in GB (None when the platform gives no way to read it)."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform != "darwin" else peak / 2**30  # Linux reports KB, macOS bytes
    except ImportError:
        pass
    try:
        import psutil

        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / 2**30
    except ImportError:
        return None


def shard_report(folder: Path) -> tuple[list[str], int]:
    """Shard names, with their dtypes and tensor counts printed from the safetensors headers."""
    from safetensors import safe_open

    index = folder / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        names = ["model.safetensors"]
    total = 0
    for name in names:
        with safe_open(str(folder / name), framework="pt") as f:
            keys = list(f.keys())
            dtypes: dict[str, int] = {}
            for key in keys:
                dtype = str(f.get_slice(key).get_dtype())
                dtypes[dtype] = dtypes.get(dtype, 0) + 1
        total += len(keys)
        print(f"  {name}: {len(keys)} tensors, dtypes {dtypes}")
    return names, total


def pick_variant(folder: Path, config: dict, given: str | None) -> str:
    if given:
        return given
    if config.get("is_turbo") or config.get("model_version") == "turbo":
        return "xl-turbo"
    return "xl-sft" if "sft" in folder.name.lower() else "xl-base"


def import_official(folder: Path, config: dict):
    """The official remote code of the folder: its own modeling file, imported with the folder as a package so its
    relative imports (configuration_acestep_v15, apg_guidance) find the files next to it."""
    auto = config.get("auto_map", {}).get("AutoModel", "")
    module_name = auto.split(".")[0] if auto else ""
    if not module_name or not (folder / f"{module_name}.py").exists():
        found = sorted(p.stem for p in folder.glob("modeling_acestep_v15*.py"))
        if not found:
            raise FileNotFoundError(f"no modeling_acestep_v15*.py in {folder}: download the repository's .py files")
        module_name = found[0]
    package = types.ModuleType("xl_official")
    package.__path__ = [str(folder)]
    sys.modules["xl_official"] = package
    return importlib.import_module(f"xl_official.{module_name}")


def build(cls, config_obj, dtype: torch.dtype):
    """The model on the CPU in `dtype`, without random weight init (the checkpoint overwrites it)."""
    try:
        from transformers.initialization import no_init_weights
    except ImportError:
        from contextlib import nullcontext as no_init_weights
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with no_init_weights():
            return cls(config_obj)
    finally:
        torch.set_default_dtype(previous)


def count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return ((a - b).abs().max() / (b.abs().max() + 1e-8)).item()


def make_inputs(config, device, dtype, frames: int = 250, text_len: int = 30, lyric_len: int = 40) -> dict:
    g = torch.Generator().manual_seed(SEED)
    text_dim = config.text_hidden_dim

    def rnd(*shape, scale=0.5):
        return (torch.randn(*shape, generator=g) * scale).to(device, dtype)

    return dict(
        text_hidden_states=rnd(1, text_len, text_dim), text_attention_mask=torch.ones(1, text_len, device=device, dtype=dtype),
        lyric_hidden_states=rnd(1, lyric_len, text_dim), lyric_attention_mask=torch.ones(1, lyric_len, device=device, dtype=dtype),
        refer_audio_acoustic_hidden_states_packed=torch.zeros(1, 1, 64, device=device, dtype=dtype),
        refer_audio_order_mask=torch.zeros(1, device=device, dtype=torch.long),
        latents=rnd(1, frames, 64, scale=1.0), src=rnd(1, frames, 64, scale=1.0), noise=rnd(1, frames, 64, scale=1.0),
        silence=rnd(1, 750, 64, scale=0.1))


def run_model(model, module, inp: dict, device, dtype) -> dict:
    """Condition encoder output, decoder output and training loss of `model` (code from `module`) on `inp`."""
    frames = inp["latents"].shape[1]
    out: dict[str, torch.Tensor] = {}
    cond_args = {k: inp[k] for k in ("text_hidden_states", "text_attention_mask", "lyric_hidden_states",
                                     "lyric_attention_mask", "refer_audio_acoustic_hidden_states_packed",
                                     "refer_audio_order_mask")}
    with torch.no_grad():
        enc, enc_mask = model.encoder(**cond_args)
        out["condition_encoder"] = enc
        context = torch.cat([inp["src"], torch.ones(1, frames, 64, device=device, dtype=dtype)], dim=-1)
        t = torch.full((1,), 0.5, device=device, dtype=dtype)
        out["decoder"] = model.decoder(
            hidden_states=inp["noise"], timestep=t, timestep_r=t, attention_mask=torch.ones(1, frames, device=device, dtype=dtype),
            encoder_hidden_states=enc, encoder_attention_mask=enc_mask.to(dtype), context_latents=context)[0]
        real_randn_like, real_sample = torch.randn_like, getattr(module, "sample_t_r", None)
        torch.randn_like = lambda x, **k: inp["noise"].clone()
        if real_sample is not None:
            module.sample_t_r = lambda *a, **k: (t, t)
        try:
            out["training_loss"] = model(
                hidden_states=inp["latents"], attention_mask=torch.ones(1, frames, device=device, dtype=dtype),
                src_latents=inp["src"], chunk_masks=torch.ones(1, frames, 64, device=device, dtype=dtype),
                is_covers=torch.zeros(1, device=device, dtype=dtype), silence_latent=inp["silence"], cfg_ratio=0.0,
                **cond_args)["diffusion_loss"].reshape(1)
        finally:
            torch.randn_like = real_randn_like
            if real_sample is not None:
                module.sample_t_r = real_sample
    return {k: v.float().cpu() for k, v in out.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", help="downloaded XL repository folder")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--variant", choices=("xl-base", "xl-sft", "xl-turbo"), default=None)
    parser.add_argument("--no-official", action="store_true", help="only the strict load and counts")
    args = parser.parse_args()

    folder = Path(args.folder)
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    config_dict = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    variant = pick_variant(folder, config_dict, args.variant)
    print(f"folder: {folder}\nvariant: {variant}   device: {device}   dtype: {args.dtype}")
    print(f"config: hidden {config_dict.get('hidden_size')}, layers {config_dict.get('num_hidden_layers')}, "
          f"encoder_hidden_size {config_dict.get('encoder_hidden_size')}, config dtype {config_dict.get('dtype')}")

    print("shards:")
    shard_names, tensors = shard_report(folder)

    from safetensors.torch import load_file

    from rulzmusic.families.acestep15.stage import model_class

    cls = model_class(variant)
    config = cls.config_class.from_pretrained(str(folder))
    config._attn_implementation = "sdpa"
    t0 = time.time()
    model = build(cls, config, dtype)
    keys = set(model.state_dict())
    seen: set[str] = set()
    unexpected: list[str] = []
    for name in shard_names:
        shard = load_file(str(folder / name))
        _, extra = model.load_state_dict(shard, strict=False)
        seen.update(shard)
        unexpected.extend(extra)
        del shard
    missing = sorted(keys - seen)
    model = model.to(dtype).eval()
    print(f"strict load ({time.time() - t0:.0f}s): {tensors} tensors in shards, {len(keys)} in the model; "
          f"missing {len(missing)}, unexpected {len(unexpected)}")
    for label, names in (("missing", missing), ("unexpected", unexpected)):
        if names:
            print(f"  {label}, for example: {names[:5]}")
    decoder_n, encoder_n, total_n = count(model.decoder), count(model.encoder), count(model)
    print(f"parameters: decoder {decoder_n:,}, condition encoder {encoder_n:,}, whole model {total_n:,} "
          f"({total_n / 1e9:.3f} B)")
    print(f"null_condition_emb {tuple(model.null_condition_emb.shape)}; condition_embedder "
          f"{model.decoder.condition_embedder.in_features} -> {model.decoder.condition_embedder.out_features}")
    ram = peak_ram_gb()
    print(f"peak RAM so far: {'n/a' if ram is None else f'{ram:.1f} GB'}")

    ok = not missing and not unexpected
    if not args.no_official:
        official_module = import_official(folder, config_dict)
        official_cls = official_module.AceStepConditionGenerationModel
        official_config = official_cls.config_class.from_pretrained(str(folder))
        official_config._attn_implementation = "sdpa"
        official = build(official_cls, official_config, dtype)
        official.load_state_dict(model.state_dict(), strict=True, assign=True)  # shares the weights, no second copy
        official.eval()
        vendored_module = sys.modules[cls.__module__]
        inputs = make_inputs(config, device, dtype)
        model.to(device)
        ours = run_model(model, vendored_module, inputs, device, dtype)
        model.to("meta")  # only the official copy of the weights is needed from here
        official.to(device)
        theirs = run_model(official, official_module, inputs, device, dtype)
        print("vendored against official remote code, same inputs and weights:")
        for key in ours:
            diff = rel_diff(ours[key], theirs[key])
            finite = bool(torch.isfinite(ours[key]).all() and torch.isfinite(theirs[key]).all())
            flag = "ok" if diff < TOLERANCE and finite else "FAIL"
            ok = ok and flag == "ok"
            print(f"  {key}: max relative difference {diff:.2e}, finite {finite} -> {flag}")
        if device.type == "cuda":
            print(f"peak GPU: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        ram = peak_ram_gb()
        print(f"peak RAM: {'n/a' if ram is None else f'{ram:.1f} GB'}")
    print("XL GOLDEN", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
