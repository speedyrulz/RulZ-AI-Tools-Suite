"""Does a MiniMax H3 (Ref2VA) sample clip on reference pictures match ComfyUI's? Renders one clip the way RulZ AI
Trainer's samples do with sample_reference_images (rulztrainer/h3/reference.py: the prompt read with the pictures by
Qwen3-VL's vision tower; rulztrainer/h3/keyframes.py: the pictures packed as reference rows), saves its frames as
PNGs and an animated WebP, and, given ComfyUI's frames of the same render, prints the PSNR of each frame against them.

    python scripts/check_h3_reference.py MODEL_REF2VA.safetensors --text-encoder-file TE.safetensors \\
        --vae-file VAE.safetensors --ref subject.png [--ref second.png] --prompt "<Picture 1> walks ..." \\
        --seed 42 --width 768 --height 768 --frames 39 --steps 30 [--lora my_lora.safetensors[:1.0]] \\
        [--comfy-frames comfy_frames_folder] [--out check_h3_reference_out] [--device cuda:0]

MODEL is MiniMax H3's Ref2VA diffusion model (a ComfyUI single file named *ref2va*, or `--model-path
MiniMaxAI/MiniMax-H3#ref2va`); TE is one of Comfy-Org/MiniMax-H3's text encoder files (all three carry the vision
tower). `--config run.json` starts from a saved run's config (the flags override it). Needs a GPU: it loads the whole
model (the text encoder and its vision tower first, freed before the transformer).

The comparable ComfyUI workflow: "MiniMax H3 Reference to Video" (ref_image_size "match", the reference images in
the same order, the same width / height / length, its vae input connected) feeding the positive conditioning and the
latent, sampled with the same seed, steps, CFG 1 and LoRAs; save its frames as PNGs into one folder (sorted by name).
The samplers still differ (ComfyUI's noise draw and its sampler), so the PSNR is a guide, not a pass mark.

Nothing runs at import."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MIN_FRAMES = 5  # ComfyUI's MiniMaxH3ReferenceToVideo: length 5 and up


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


def lora_arg(text: str) -> tuple[str, float]:
    """"path[:strength]" -> (path, strength); a Windows drive letter's colon is not a strength."""
    head, sep, tail = text.rpartition(":")
    if sep and head and not head.endswith(("\\", "/")) and len(head) > 1:
        try:
            return head, float(tail)
        except ValueError:
            pass
    return text, 1.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model", nargs="?", default="", help="MiniMax H3 Ref2VA diffusion model file (ComfyUI layout)")
    p.add_argument("--model-path", default="", help="instead of a file: the diffusers repo / folder (#ref2va)")
    p.add_argument("--text-encoder-file", default="", help="text_encoders/*.safetensors (with the vision tower)")
    p.add_argument("--vae-file", default="", help="vae/*.safetensors (MiniMax H3's video VAE)")
    p.add_argument("--tokenizer-path", default="", help="folder with the tokenizer (empty: downloaded)")
    p.add_argument("--config", default="", help="a TrainConfig JSON (a run's config.json) to start from")
    p.add_argument("--lora", action="append", default=[], type=lora_arg, help="path[:strength]; may repeat")
    p.add_argument("--ref", action="append", default=[], required=True, help="a reference picture; up to 2")
    p.add_argument("--prompt", required=True, help="name the pictures as <Picture 1> / <Picture 2>")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--frames", type=int, default=39, help="clip length, snapped up to 17n + 5")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--comfy-frames", default="", help="folder of ComfyUI's frames of the same render (PNG)")
    p.add_argument("--out", default="check_h3_reference_out", help="folder for the frames and the WebP")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


def build_config(args):
    from rulztrainer.config import TrainConfig
    from rulztrainer.h3.model import snap_frames

    if int(args.frames) < MIN_FRAMES:
        raise SystemExit(f"--frames must be {MIN_FRAMES} or more: the Ref2VA model makes clips (ComfyUI's Reference "
                         "to Video node starts at 5 frames; the length is snapped up to 17n + 5)")
    if args.model and args.model_path:
        raise SystemExit("Name the model once: a diffusion model file, or --model-path, not both")
    if args.model_path and (args.text_encoder_file or args.vae_file):
        raise SystemExit("--text-encoder-file / --vae-file go with a diffusion model file; with --model-path the "
                         "folder / repo's own text encoder and VAE are used")
    base = json.loads(Path(args.config).read_text("utf-8")) if args.config else {}
    base.update(model_arch="minimax_h3", device=args.device, text_encoder_device=args.device,
                sample_frames=snap_frames(args.frames), sample_width=int(args.width),
                sample_height=int(args.height), sample_prompts=[args.prompt],
                sample_reference_images=[";".join(str(r) for r in args.ref)],
                sample_start_images=[], sample_end_images=[])
    if args.model:
        base.update(model_source="files", transformer_file=str(args.model))
    if args.model_path:  # (over a single-file --config too: the folder / repo is the model)
        base.update(model_path=args.model_path, model_source="hf", transformer_file="")
    for key, value in (("text_encoder_file", args.text_encoder_file), ("vae_file", args.vae_file),
                       ("tokenizer_path", args.tokenizer_path)):
        if value:
            base[key] = value
    cfg = TrainConfig.from_dict(base)
    cfg.validate_h3_references()  # (at most 2 pictures)
    if not cfg.h3_references_on():
        raise SystemExit(f"No reference pictures for this model: {cfg.h3_references_ignored()}")
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    import gc

    import torch
    from PIL import Image

    from rulztrainer import clips, lora as lora_mod
    from rulztrainer.archs import get_arch
    from rulztrainer.h3 import reference as R
    from rulztrainer.h3.model import VIDEO_TAG

    if not torch.cuda.is_available():
        print("No CUDA GPU is visible: the model needs one.", file=sys.stderr)
        return 2
    if not (args.model or args.model_path or args.config):
        print("Name the model: a file, --model-path or --config.", file=sys.stderr)
        return 2
    cfg = build_config(args)
    arch = get_arch(cfg)
    mdir = arch.resolve_for_config(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device
    frames = cfg.sample_frames  # (17n + 5, from build_config)

    with torch.no_grad():
        R.ensure_vision_weights(cfg, mdir)
        print("Encoding the prompt with the pictures (text encoder + vision tower) ...", flush=True)
        te, tok = arch.get_text_encoder(cfg, mdir)
        pictures = [R.load_reference(r, args.width, args.height) for r in args.ref]  # (read once: both see these)
        tdev = R.tower_device(te.get_input_embeddings().weight.device, [device], cfg.text_encoder_device)
        tower = R.load_vision_tower(cfg, mdir, tdev)
        feats = R.vision_features(tower, pictures)
        del tower
        gc.collect()
        torch.cuda.empty_cache()
        emb, tags = R.encode_with_features(te, tok, args.prompt, feats, cfg.max_token_length)
        print(f"{emb.shape[0]} text rows, {int((tags == VIDEO_TAG).sum())} of them vision; pictures at "
              + ", ".join(f"{p.width}x{p.height}" for p in pictures))
        pos_e, pos_m = arch.pad_embeds([emb])
        del te, tok, feats
        gc.collect()
        torch.cuda.empty_cache()

        print("Loading the transformer ...", flush=True)
        model = arch.get_transformer(cfg, mdir, device=device)
        for path, strength in args.lora:
            n = lora_mod.attach_extra_lora(model, path, strength, rename=getattr(arch, "lora_module_name", None),
                                           convert=getattr(arch, "extra_lora_converter", None))
            print(f"LoRA {Path(path).name}: matched {n} modules (strength {strength:g})")
            if not n:
                print("The LoRA matches no layer of this model.", file=sys.stderr)
                return 2
        lora_mod.set_extras_enabled(model, True)  # extra LoRAs act only when switched on (as the trainer's renders)
        model.eval()
        vae = arch.get_vae(cfg, mdir)
        refs = [arch.encode_reference(vae, R.picture_tensor(p)) for p in pictures]

        t0 = time.time()
        lat = arch.sample(model, pos_e, pos_m, None, None, width=args.width, height=args.height, steps=args.steps,
                          cfg=1.0, seed=args.seed, device=device, frames=frames, refs=refs, pos_tags=tags)
        torch.cuda.synchronize()
        print(f"{frames} frames rendered in {time.time() - t0:.1f} s")
        video = clips.to_uint8(arch.decode_video(vae, lat))

    names = []
    for i, f in enumerate(video):
        names.append(out / f"frame_{i:04d}.png")
        Image.fromarray(f).save(names[-1])
    clips.save_clip(out / f"clip_seed{args.seed}.webp", video, arch.video_fps)
    print(f"Frames in {out} ({len(names)} PNGs and clip_seed{args.seed}.webp)")
    if args.comfy_frames:
        theirs = sorted(Path(args.comfy_frames).glob("*.png"))
        if len(theirs) != len(names):
            print(f"ComfyUI's folder holds {len(theirs)} PNG frames, this render {len(names)}: compare the same "
                  "length.", file=sys.stderr)
            return 2
        scores = [psnr(load_png(a), load_png(b)) for a, b in zip(names, theirs)]
        finite = [s for s in scores if s != float("inf")] or [float("inf")]
        print(f"PSNR against ComfyUI: first frame {scores[0]:.2f} dB, last {scores[-1]:.2f} dB, "
              f"mean {sum(finite) / len(finite):.2f} dB, lowest {min(scores):.2f} dB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
