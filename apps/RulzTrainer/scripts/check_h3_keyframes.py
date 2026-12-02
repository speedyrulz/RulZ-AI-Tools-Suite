"""Does a MiniMax H3 (FL2VA) sample clip on its first (and last) frame match ComfyUI's? Renders one clip with RulZ AI
Trainer's keyframe sampler (rulztrainer/h3/keyframes.py, what sample_start_images / sample_end_images do to the
training samples), saves its frames as PNGs and an animated WebP, and, given ComfyUI's frames of the same render,
prints the PSNR of each frame against them.

    python scripts/check_h3_keyframes.py MODEL.safetensors --text-encoder-file TE.safetensors \\
        --vae-file VAE.safetensors --start first.png [--end last.png] --prompt "a woman turns ..." --seed 42 \\
        --width 768 --height 768 --frames 39 --steps 30 [--lora my_lora.safetensors[:1.0]] \\
        [--comfy-frames comfy_frames_folder] [--out check_h3_keyframes_out] [--device cuda:0]

MODEL is MiniMax H3's FL2VA diffusion model (a ComfyUI single file, or `--model-path MiniMaxAI/MiniMax-H3` for the
diffusers folder); the text encoder, VAE and any other TrainConfig field can also come from a saved run's config:
`--config run.json` (the flags override it). --lora may be given more than once (a trained LoRA, the FL2VA Turbo LoRA
with --steps 8). Needs a GPU: it loads the whole model.

The comparable ComfyUI workflow is NOT the "MiniMax H3 Image to Video" node: that node also shows the pictures to the
text encoder (Qwen3-VL's vision tower, "<Picture 1>: ..."), which RulZ AI Trainer does not load. Compare against the
text-only form: a plain CLIP Text Encode of the prompt, "Empty MiniMax H3 AV Latent" of the same size and length, and
"Add Guide for MiniMax H3" with the start picture at frame_idx 0 (and the end picture at frame_idx -1), sampled with
the same seed, steps, CFG 1 and LoRAs; save its frames as PNGs into one folder (sorted by name). The guides are
centre-cropped to the canvas there and here. The two samplers still differ (ComfyUI's noise, its sampler and the
keyframes' noise draw), so the PSNR is a guide, not a pass mark; the start frame should come out close to the start
picture in both.

Nothing runs at import."""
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
    p.add_argument("model", nargs="?", default="", help="MiniMax H3 FL2VA diffusion model file (ComfyUI layout)")
    p.add_argument("--model-path", default="", help="instead of a file: the diffusers repo / folder")
    p.add_argument("--text-encoder-file", default="", help="text_encoders/*.safetensors (MiniMax H3's Qwen3-VL)")
    p.add_argument("--vae-file", default="", help="vae/*.safetensors (MiniMax H3's video VAE)")
    p.add_argument("--tokenizer-path", default="", help="folder with the tokenizer (empty: downloaded)")
    p.add_argument("--config", default="", help="a TrainConfig JSON (a run's config.json) to start from")
    p.add_argument("--lora", action="append", default=[], type=lora_arg, help="path[:strength]; may repeat")
    p.add_argument("--start", required=True, help="the first frame (a picture, or a video's first frame)")
    p.add_argument("--end", default="", help="the last frame (optional)")
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--frames", type=int, default=39, help="clip length, snapped up to 17n + 5")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--comfy-frames", default="", help="folder of ComfyUI's frames of the same render (PNG)")
    p.add_argument("--out", default="check_h3_keyframes_out", help="folder for the frames and the WebP")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


def build_config(args):
    from rulztrainer.config import TrainConfig

    from rulztrainer.h3.model import snap_frames

    if int(args.frames) <= 1:
        raise SystemExit("--frames must be above 1: keyframes condition a clip (it is snapped up to 17n + 5)")
    if args.model and args.model_path:
        raise SystemExit("Name the model once: a diffusion model file, or --model-path, not both")
    base = json.loads(Path(args.config).read_text("utf-8")) if args.config else {}
    base.update(model_arch="minimax_h3", device=args.device, text_encoder_device=args.device,
                sample_frames=snap_frames(args.frames), sample_start_images=[str(args.start)],
                sample_end_images=[str(args.end)] if args.end else [])
    if args.model:
        base.update(model_source="files", transformer_file=str(args.model))
    if args.model_path:  # (over a single-file --config too: the folder / repo is the model)
        base.update(model_path=args.model_path, model_source="hf", transformer_file="")
    for key, value in (("text_encoder_file", args.text_encoder_file), ("vae_file", args.vae_file),
                       ("tokenizer_path", args.tokenizer_path)):
        if value:
            base[key] = value
    cfg = TrainConfig.from_dict(base)
    cfg.validate_h3_keyframes()  # (an end only with a start)
    if not cfg.h3_keyframes_on():
        raise SystemExit(f"No keyframes for this model: {cfg.h3_keyframes_ignored() or 'not MiniMax H3'}")
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    from PIL import Image

    from rulztrainer import clips, lora as lora_mod
    from rulztrainer.archs import get_arch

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
        print("Encoding the prompt (text only) ...", flush=True)
        te, tok = arch.get_text_encoder(cfg, mdir)
        rows = arch.encode_prompts(te, tok, [args.prompt], cfg.max_token_length)
        pos_e, pos_m = arch.pad_embeds(rows)
        del te, tok
        import gc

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
        keyframes = [(0, arch.encode_keyframe(vae, args.start, args.width, args.height))]
        if args.end:
            keyframes.append((-1, arch.encode_keyframe(vae, args.end, args.width, args.height)))

        t0 = time.time()
        lat = arch.sample(model, pos_e, pos_m, None, None, width=args.width, height=args.height, steps=args.steps,
                          cfg=1.0, seed=args.seed, device=device, frames=frames, keyframes=keyframes)
        torch.cuda.synchronize()
        print(f"{frames} frames rendered in {time.time() - t0:.1f} s")
        video = clips.to_uint8(arch.decode_video(vae, lat))

    names = []
    for i, f in enumerate(video):
        names.append(out / f"frame_{i:04d}.png")
        Image.fromarray(f).save(names[-1])
    clips.save_clip(out / f"clip_seed{args.seed}.webp", video, arch.video_fps)
    print(f"Frames in {out} ({len(names)} PNGs and clip_seed{args.seed}.webp)")
    first = load_png(names[0])
    start = arch_fit(args.start, first.shape[1], first.shape[0])
    print(f"first frame against the start picture: {psnr(first, start):.2f} dB")
    if args.end:
        print(f"last frame against the end picture: "
              f"{psnr(load_png(names[-1]), arch_fit(args.end, first.shape[1], first.shape[0])):.2f} dB")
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


def arch_fit(path, width: int, height: int):
    """The picture as the keyframe saw it (centre-cropped to the clip's size), uint8 [H, W, 3]."""
    import numpy as np
    from PIL import Image, ImageOps

    from rulztrainer import clips
    from rulztrainer.config import VIDEO_EXTS
    from rulztrainer.dataset import load_image_fit

    if Path(path).suffix.lower() in VIDEO_EXTS:
        img = ImageOps.fit(clips.first_frame(path), (width, height), method=Image.Resampling.LANCZOS,
                           centering=(0.5, 0.5))
    else:
        img = load_image_fit(Path(path), width, height)
    return np.asarray(img.convert("RGB"))


if __name__ == "__main__":
    sys.exit(main())
