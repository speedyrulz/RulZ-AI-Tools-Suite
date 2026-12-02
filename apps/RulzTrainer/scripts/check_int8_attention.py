"""Does INT8 attention (sample_int8_attention) bring a MiniMax-H3-Image render closer to ComfyUI's? Renders one picture
twice from the same seed, once with normal attention and once with the comfy-kitchen INT8 attention, and, given
ComfyUI's render of the same model, LoRA, prompt, seed and size, prints the PSNR of each against it.

    python scripts/check_int8_attention.py MODEL.safetensors --text-encoder-file TE.safetensors --vae-file VAE.safetensors \\
        --prompt "a photo of ..." --seed 42 --width 2048 --height 2048 [--lora my_lora.safetensors] \\
        [--comfy-image comfy_render.png] [--out check_int8_out] [--device cuda:0]

MODEL is a ComfyUI MiniMax-H3-Image diffusion model whose blocks carry `comfy_attention.config` (the int8 file). The
text encoder, VAE and any other TrainConfig field can also come from a saved run's config: `--config run.json` (the
flags override it). Needs a GPU (it loads the whole model) and, for the INT8 render, `pip install comfy-kitchen` on an
NVIDIA GPU of compute 7.5 or newer; without them the second render is the same as the first and the script says so.

Nothing runs at import. Fizgig measured 22 dB against ComfyUI without INT8 attention and 27 dB with it (2048 px)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def psnr(a, b) -> float:
    """PSNR in dB between two uint8 images of one shape (inf for identical pictures)."""
    import numpy as np

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"the pictures differ in size: {a.shape} against {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10.0 * float(np.log10(255.0 ** 2 / mse))


def load_png(path):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model", help="MiniMax-H3-Image diffusion model file (ComfyUI layout, the int8 file)")
    p.add_argument("--text-encoder-file", default="", help="text_encoders/*.safetensors (MiniMax H3's Qwen3-VL)")
    p.add_argument("--vae-file", default="", help="vae/*.safetensors (MiniMax-H3-Image's)")
    p.add_argument("--tokenizer-path", default="", help="folder with the tokenizer (empty: downloaded)")
    p.add_argument("--config", default="", help="a TrainConfig JSON (a run's config.json) to start from")
    p.add_argument("--lora", default="", help="a ComfyUI-format LoRA to render with (optional)")
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--steps", type=int, default=6, help="sampling steps (the model's own grid is 6)")
    p.add_argument("--comfy-image", default="", help="ComfyUI's render of the same model, LoRA, prompt, seed and size")
    p.add_argument("--out", default="check_int8_out", help="folder for the two renders (PNG)")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


def build_config(args):
    from rulztrainer.config import TrainConfig

    base = json.loads(Path(args.config).read_text("utf-8")) if args.config else {}
    base.update(model_arch="minimax_h3_image", model_source="files", transformer_file=str(args.model),
                device=args.device, text_encoder_device=args.device, sample_int8_attention=False)
    for key, value in (("text_encoder_file", args.text_encoder_file), ("vae_file", args.vae_file),
                       ("tokenizer_path", args.tokenizer_path)):
        if value:
            base[key] = value
    return TrainConfig.from_dict(base)


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    from PIL import Image

    from rulztrainer import int8_attention, lora as lora_mod
    from rulztrainer.archs import get_arch

    if not torch.cuda.is_available():
        print("No CUDA GPU is visible: the model needs one.", file=sys.stderr)
        return 2
    cfg = build_config(args)
    arch = get_arch(cfg)
    mdir = arch.resolve_for_config(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device

    with torch.no_grad():
        print("Encoding the prompt ...", flush=True)
        te, tok = arch.get_text_encoder(cfg, mdir)
        rows = arch.encode_prompts(te, tok, [args.prompt], cfg.max_token_length)
        pos_e, pos_m = arch.pad_embeds(rows)
        del te, tok
        import gc

        gc.collect()
        torch.cuda.empty_cache()

        print("Loading the transformer ...", flush=True)
        model = arch.get_transformer(cfg, mdir, device=device)
        asks = sorted(getattr(model, "comfy_int8_attention", ()) or ())
        print(f"The file asks for INT8 attention in {len(asks)} attention layers"
              + ("" if asks else " - none: the two renders will be the same (this is not an int8 file)"))
        if args.lora:
            n = lora_mod.attach_extra_lora(model, args.lora, args.lora_strength,
                                           rename=getattr(arch, "lora_module_name", None),
                                           convert=getattr(arch, "extra_lora_converter", None))
            print(f"LoRA {Path(args.lora).name}: matched {n} modules (strength {args.lora_strength:g})")
            if not n:
                print("The LoRA matches no layer of this model.", file=sys.stderr)
                return 2
            lora_mod.set_extras_enabled(model, True)  # attached extras start switched off, as in the trainer
        model.eval()
        vae = arch.get_vae(cfg, mdir)

        paths = {}
        for label, on in (("normal", False), ("int8", True)):
            int8_attention.configure(on)
            t0 = time.time()
            lat = arch.sample(model, pos_e, pos_m, None, None, width=args.width, height=args.height,
                              steps=args.steps, cfg=1.0, seed=args.seed, device=device)
            torch.cuda.synchronize()
            took = time.time() - t0
            img = arch.decode_latents(vae, lat)[0]
            arr = ((img.permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype("uint8")
            paths[label] = out / f"{label}_attention_seed{args.seed}.png"
            Image.fromarray(arr).save(paths[label])
            print(f"{label:>6} attention: {took:.1f} s -> {paths[label]}")
        int8_attention.configure(False)

    normal, int8 = load_png(paths["normal"]), load_png(paths["int8"])
    print(f"normal against INT8 render: {psnr(normal, int8):.2f} dB"
          + (" (identical: the INT8 kernel did not run - see the warning above)" if (normal == int8).all() else ""))
    if args.comfy_image:
        comfy = load_png(args.comfy_image)
        if comfy.shape != normal.shape:
            print(f"The ComfyUI picture is {comfy.shape[1]}x{comfy.shape[0]}, the renders {normal.shape[1]}x"
                  f"{normal.shape[0]}: PSNR needs the same size.", file=sys.stderr)
            return 2
        a, b = psnr(normal, comfy), psnr(int8, comfy)
        print(f"PSNR against ComfyUI: normal attention {a:.2f} dB, INT8 attention {b:.2f} dB "
              f"({'INT8 is closer' if b > a else 'INT8 is not closer'}; Fizgig measured 22 dB and 27 dB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
