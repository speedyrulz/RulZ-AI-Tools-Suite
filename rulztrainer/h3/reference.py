"""MiniMax H3 Ref2VA clip samples on up to two reference pictures: inference only.

The Ref2VA checkpoint renders a clip of what reference pictures show. Each picture conditions the clip twice, as
ComfyUI's MiniMaxH3ReferenceToVideo node and diffusers' ref2va blocks (MiniMaxH3Ref2VATextEncoderStep,
MiniMaxH3Ref2VAReferenceEncoderStep, MiniMaxH3Ref2VAPrepareLayoutStep) build it:

  - sized to the clip: scaled (keeping its aspect, down only) to the clip's pixel area and each side rounded to a
    multiple of 32 (ComfyUI's ref_image_size "match", its default; diffusers' own default is a 2048 px short edge,
    ComfyUI's "max"), lanczos;
  - the text encoder sees it: the prompt becomes "<Picture 1>: " <|vision_start|> <|image_pad|> x n <|vision_end|>
    ["<Picture 2>: " ...] then the prompt itself, no chat template, no special tokens. Qwen3-VL's vision tower (27
    blocks, DeepStack at blocks 8 / 16 / 24) turns the picture into the n embeddings that replace the pads, its
    DeepStack features are added to those rows after decoder layers 0-2, and the rows take Qwen3-VL's 3D rotary
    positions (multimodal RoPE). The conditioning is the state after decoder layer 50, as for a plain prompt. The rows
    of each vision block (its start / end tokens too) carry the DiT's video tag instead of the text tag
    (text_token_tags);
  - the DiT sees it: its normalized VAE latent, one frame on its own grid, rides as condition rows after the text
    (h3/keyframes.py: forward_keyframes' refs) at t = max(1 - sigma, 0.999) with the video tag, rotary time L + i,
    and each picture moves the clip's own clock on by 1.

The vision tower is Qwen3-VL-32B's, in the text encoder file RulZ AI Trainer already reads: Comfy-Org's
qwen3vl_32b_minimax_h3_{bf16,int8_convrot,nvfp4_awq} files all hold it as 351 bf16 "visual.*" tensors (1.19 GB),
MiniMaxAI/MiniMax-H3's text_encoder/ holds it as "model.visual.*" in model-00014-of-00014.safetensors (3.27 GB, the
one shard the trainer does not otherwise download). It is loaded only when reference samples are set, at start-up
while the text encoder is loaded for caching, runs fp32 (about 2.4 GB), and is freed once the prompts are encoded:
the embeddings are cached on disk (reference_cache_path), so training never holds it.

Written from transformers' Qwen3-VL (image processor patch order, get_rope_index, the DeepStack splice) and diffusers'
ref2va blocks, both Apache 2.0; the picture preprocessing follows ComfyUI's rule (facts only: smart_resize to a
multiple of 32 within 3136 to 12845056 pixels, bilinear, mean / std 0.5, the frame repeated over the temporal patch).
For a picture already sized as above smart_resize leaves it as it is, so ComfyUI's bilinear and the HF processor's
bicubic resize never run and both give these pixels."""
from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

import torch

from .model import TEXT_TAG, VIDEO_TAG

log = logging.getLogger("rulztrainer")

MAX_REFERENCES = 2  # pictures per sample prompt (ComfyUI's node takes up to 9; two is what this trainer offers)
CANVAS = 32  # a reference's sides: multiples of 32 (the VAE's 16 x the DiT's 2 x 2 patch)
PATCH, TEMPORAL, MERGE = 16, 2, 2  # Qwen3-VL's vision patch, temporal patch and spatial merge
MIN_PIXELS, MAX_PIXELS = 3136, 12845056  # ComfyUI's process_qwen2vl_images bounds
VISION_START, IMAGE_PAD, VISION_END = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
PICTURE_LABEL = "<Picture {}>: "
# Qwen3-VL-32B's vision tower (MiniMaxAI/MiniMax-H3 text_encoder/config.json, vision_config)
VISION_CONFIG = {
    "deepstack_visual_indexes": [8, 16, 24], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
    "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4304, "num_heads": 16,
    "num_position_embeddings": 2304, "out_hidden_size": 5120, "patch_size": 16, "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}
VISION_PREFIXES = ("model.visual.", "visual.")


# ---------------------------------------------------------------- the pictures


def reference_size(width: int, height: int, gen_width: int, gen_height: int) -> tuple[int, int]:
    """(w, h) a reference picture of width x height takes beside a gen_width x gen_height clip: scaled to the clip's
    pixel area keeping its aspect, never up, each side rounded to a multiple of 32 (at least 32)."""
    scale = min(1.0, math.sqrt((gen_width * gen_height) / (width * height)))
    tw = max(CANVAS, round(width * scale / CANVAS) * CANVAS)
    th = max(CANVAS, round(height * scale / CANVAS) * CANVAS)
    return tw, th


def open_picture(path):
    """A reference file as an upright RGB PIL picture (a video: its first frame)."""
    from PIL import Image, ImageOps

    from ..config import VIDEO_EXTS

    if Path(path).suffix.lower() in VIDEO_EXTS:
        from .. import clips

        return clips.first_frame(path).convert("RGB")
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def load_reference(path, gen_width: int, gen_height: int):
    """The reference picture at reference_size for this clip size (lanczos), RGB PIL. The clip's size is the one the
    sampler renders: each side rounded down to whole 32 px."""
    from PIL import Image

    img = open_picture(path)
    gw, gh = max(CANVAS, int(gen_width) // CANVAS * CANVAS), max(CANVAS, int(gen_height) // CANVAS * CANVAS)
    size = reference_size(img.width, img.height, gw, gh)
    return img if img.size == size else img.resize(size, Image.Resampling.LANCZOS)


def picture_pixels(img) -> torch.Tensor:
    """RGB PIL -> [3, H, W] fp32 in [0, 1]."""
    import numpy as np

    return torch.from_numpy(np.asarray(img.convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0


def smart_resize(height: int, width: int, factor: int = PATCH * MERGE, min_pixels: int = MIN_PIXELS,
                 max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """Qwen2-VL's processor size: each side a multiple of factor, the pixel count within [min_pixels, max_pixels]."""
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def vision_patches(pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[3, H, W] in [0, 1] -> (patches [gh * gw, 3 * 2 * 16 * 16] fp32, grid_thw [1, 3]) in the order Qwen3-VL's
    vision tower reads them: the picture at smart_resize's size, normalized to [-1, 1], repeated over the temporal
    patch, cut into 16 px patches grouped by 2 x 2 merge window (transformers' Qwen2VLImageProcessor layout)."""
    import torch.nn.functional as F

    _, height, width = pixels.shape
    h_bar, w_bar = smart_resize(height, width)
    x = pixels.float()
    if (h_bar, w_bar) != (height, width):
        x = F.interpolate(x[None], size=(h_bar, w_bar), mode="bilinear", align_corners=False)[0]
    x = (x - 0.5) / 0.5
    frames = x[None].repeat(TEMPORAL, 1, 1, 1)  # [2, 3, H, W]
    gh, gw = h_bar // PATCH, w_bar // PATCH
    p = frames.reshape(1, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    p = p.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return p.reshape(gh * gw, 3 * TEMPORAL * PATCH * PATCH), torch.tensor([[1, gh, gw]], dtype=torch.long)


def vision_tokens(grid_thw: torch.Tensor) -> int:
    """Embeddings (image pads) one picture takes in the text: its patches over the 2 x 2 merge."""
    return int(grid_thw.prod()) // (MERGE * MERGE)


# ---------------------------------------------------------------- the prompt presentation


def presentation(tokenizer, prompt: str, token_counts, max_length: int = 1024) -> tuple[list[int], list[int]]:
    """(token ids, DiT row tags) of a Ref2VA prompt: per picture "<Picture i>: " (text) and its vision block
    <|vision_start|> + n <|image_pad|> + <|vision_end|> (video tag), then the prompt verbatim (text; cut to
    max_length tokens, the pictures never). An empty prompt adds nothing, as the node and the pipeline do."""
    ids: list[int] = []
    tags: list[int] = []
    vs, pad, ve = (tokenizer.convert_tokens_to_ids(t) for t in (VISION_START, IMAGE_PAD, VISION_END))
    for i, n in enumerate(token_counts):
        label = tokenizer(PICTURE_LABEL.format(i + 1), add_special_tokens=False)["input_ids"]
        ids += list(label)
        tags += [TEXT_TAG] * len(label)
        block = [vs] + [pad] * int(n) + [ve]
        ids += block
        tags += [VIDEO_TAG] * len(block)
    if prompt:
        text = tokenizer(prompt, add_special_tokens=False)["input_ids"][: max(8, int(max_length))]
        ids += list(text)
        tags += [TEXT_TAG] * len(text)
    return ids, tags


def mrope_positions(ids: list[int], image_pad: int, grids) -> torch.Tensor:
    """[3, S] (t, h, w) multimodal rotary positions of a presentation (transformers' Qwen3VLModel.get_rope_index for
    pictures): text counts on from where the last run ended on all three axes; a picture's pads sit at the run's
    start in t and at start + row / start + column (on the merged grid) in h / w, and the text after it resumes
    max(rows, columns) further on."""
    out = torch.zeros(3, len(ids), dtype=torch.long)
    grids = iter(grids)
    cur = i = 0
    n = len(ids)
    while i < n:
        j = i
        is_pad = ids[i] == image_pad
        while j < n and (ids[j] == image_pad) == is_pad:
            j += 1
        if not is_pad:
            out[:, i:j] = torch.arange(cur, cur + (j - i)).view(1, -1)
            cur += j - i
        else:
            _, gh, gw = (int(v) for v in next(grids).reshape(-1))
            h, w = gh // MERGE, gw // MERGE
            if h * w != j - i:
                raise ValueError(f"a vision block of {j - i} pads does not match its {h} x {w} grid")
            out[0, i:j] = cur
            out[1, i:j] = (torch.arange(h).repeat_interleave(w) + cur)
            out[2, i:j] = (torch.arange(w).repeat(h) + cur)
            cur += max(h, w)
        i = j
    return out


# ---------------------------------------------------------------- the vision tower


def build_vision_tower(state: dict | None = None, config: dict | None = None, dtype=torch.float32):
    """transformers' Qwen3VLVisionModel (Qwen3-VL-32B's unless config says otherwise), its weights from `state`
    (the file's keys with "visual." / "model.visual." stripped, consumed), in `dtype`, CPU, eval. state None: random
    weights (tests)."""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    cfg = Qwen3VLVisionConfig(**(config or VISION_CONFIG))
    cfg._attn_implementation = "sdpa"
    if state is None:
        model = Qwen3VLVisionModel(cfg)
    else:
        with torch.device("meta"):
            model = Qwen3VLVisionModel(cfg)
        want = set(model.state_dict())
        missing = sorted(want - set(state))
        if missing:
            raise ValueError(f"the vision tower's weights are incomplete (missing {missing[:3]})")
        model.load_state_dict({k: state[k].to(dtype) for k in want}, strict=True, assign=True)
        if hasattr(model.rotary_pos_emb, "inv_freq") and model.rotary_pos_emb.inv_freq.device.type == "meta":
            rot = type(model.rotary_pos_emb)
            dim = model.config.hidden_size // model.config.num_heads // 2
            model.rotary_pos_emb = rot(dim)
    return model.to(dtype).eval().requires_grad_(False)


def strip_vision_keys(keys) -> dict:
    """{file key: tower key} of a text encoder file's vision tensors."""
    out = {}
    for k in keys:
        for p in VISION_PREFIXES:
            if k.startswith(p):
                out[k] = k[len(p):]
                break
    return out


def file_has_vision(path) -> bool:
    """True when a single text encoder file holds the vision tower ("visual.*" keys); reads the header only."""
    from safetensors import safe_open

    with safe_open(str(path), "pt") as h:
        return any(strip_vision_keys(h.keys()))


def read_vision_file(path) -> dict:
    """The vision tower's tensors of a single text encoder file (Comfy-Org's), keys stripped."""
    from safetensors import safe_open

    state = {}
    with safe_open(str(path), "pt") as h:
        for k, v in strip_vision_keys(h.keys()).items():
            state[v] = h.get_tensor(k)
    if not state:
        raise ValueError(f"{Path(path).name} holds no vision tower (no visual.* tensors): reference pictures need "
                         "one of Comfy-Org/MiniMax-H3's text encoder files, which carry it")
    return state


def vision_shards(te_dir: Path) -> list[str]:
    """The shard files of an HF text_encoder/ folder that hold the vision tower (model-00014-of-00014.safetensors)."""
    index = json.loads((Path(te_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    return sorted({f for k, f in index.items() if strip_vision_keys([k])})


def read_vision_dir(te_dir: Path) -> dict:
    from safetensors import safe_open

    te_dir = Path(te_dir)
    index = json.loads((te_dir / "model.safetensors.index.json").read_text())["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k, f in index.items():
        if strip_vision_keys([k]):
            by_file.setdefault(f, []).append(k)
    state = {}
    for f, keys in sorted(by_file.items()):
        with safe_open(str(te_dir / f), "pt") as h:
            for k in keys:
                state[strip_vision_keys([k])[k]] = h.get_tensor(k)
    return state


def vision_config_of(te_dir: Path | None) -> dict:
    if te_dir is not None and (Path(te_dir) / "config.json").is_file():
        vc = json.loads((Path(te_dir) / "config.json").read_text()).get("vision_config")
        if vc:
            return {k: vc[k] for k in VISION_CONFIG if k in vc}
    return dict(VISION_CONFIG)


def ensure_vision_weights(cfg, model_dir: Path | None) -> None:
    """Make sure the vision tower can be read before training starts: a single text encoder file must hold it; an
    HF folder downloaded by the trainer gets its one missing shard (3.27 GB) fetched now."""
    from ..moss import loading as moss_loading

    if moss_loading._use_file(cfg, "text_encoder_file"):
        if not file_has_vision(cfg.text_encoder_file):
            raise ValueError(f"sample_reference_images: {Path(cfg.text_encoder_file).name} holds no vision tower "
                             "(visual.* tensors); use one of Comfy-Org/MiniMax-H3's text_encoders files, which carry "
                             "it, or clear sample_reference_images")
        return
    if model_dir is None:
        raise ValueError("sample_reference_images needs the text encoder's vision tower: no text encoder source")
    te_dir = Path(model_dir) / "text_encoder"
    missing = [f for f in vision_shards(te_dir) if not (te_dir / f).is_file()]
    if not missing:
        return
    from .loading import REPO, split_model_path

    repo, _ = split_model_path(cfg.model_path)
    if Path(repo).expanduser().is_dir() or repo != REPO:
        raise FileNotFoundError(f"sample_reference_images: the vision tower's shard {', '.join(missing)} is missing "
                                f"from {te_dir}")
    from huggingface_hub import snapshot_download

    log.info("Reference pictures: downloading the text encoder's vision tower shard (%s, about 3.3 GB) to %s",
             ", ".join(missing), te_dir)
    snapshot_download(REPO, local_dir=str(model_dir), allow_patterns=[f"text_encoder/{f}" for f in missing])


def load_vision_tower(cfg, model_dir: Path | None, device="cpu"):
    """The vision tower for this run's text encoder source, fp32 on `device`."""
    from ..moss import loading as moss_loading

    if moss_loading._use_file(cfg, "text_encoder_file"):
        state, config = read_vision_file(cfg.text_encoder_file), dict(VISION_CONFIG)
    else:
        te_dir = Path(model_dir) / "text_encoder"
        state, config = read_vision_dir(te_dir), vision_config_of(te_dir)
    tower = build_vision_tower(state, config, torch.float32)
    n = sum(p.numel() for p in tower.parameters())
    log.info("Reference pictures: Qwen3-VL vision tower loaded (%.2fB parameters, fp32) on %s", n / 1e9, device)
    return tower.to(device)


# ---------------------------------------------------------------- encoding


def _first_device(module) -> torch.device:
    return module.get_input_embeddings().weight.device


@torch.no_grad()
def encode_reference_prompt(text_encoder, tokenizer, vision, prompt: str, pictures,
                            max_length: int = 1024, out_dtype=torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    """A Ref2VA prompt's conditioning: ([S, 5120] bf16 CPU, the state after decoder layer 50, unnormed) and its DiT
    row tags [S] long. pictures: RGB PIL pictures already at reference_size. text_encoder: the trainer's 50-layer
    Qwen3VLTextModel (h3.single_file.build_text_model); vision: build_vision_tower's."""
    patches, grids = zip(*(vision_patches(picture_pixels(p)) for p in pictures)) if pictures else ((), ())
    counts = [vision_tokens(g) for g in grids]
    ids, tags = presentation(tokenizer, prompt, counts, max_length)
    if not ids:
        raise ValueError("a reference prompt with no picture and no text")
    image_pad = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    device = _first_device(text_encoder)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    embeds = text_encoder.get_input_embeddings()(input_ids)
    kwargs = {}
    if pictures:
        vdev = next(vision.parameters()).device
        vdtype = next(vision.parameters()).dtype
        out = vision(torch.cat(patches).to(vdev, vdtype), grid_thw=torch.cat(grids).to(vdev), return_dict=True)
        mask = input_ids == image_pad
        if int(mask.sum()) != out.pooler_output.shape[0]:
            raise ValueError("the vision tower's embeddings do not match the image pads")
        embeds = embeds.clone()
        embeds[mask] = out.pooler_output.to(embeds.device, embeds.dtype)
        kwargs = {"visual_pos_masks": mask,
                  "deepstack_visual_embeds": [d.to(embeds.device, embeds.dtype) for d in out.deepstack_features]}
    position_ids = mrope_positions(ids, image_pad, grids)[:, None, :].to(device)
    norm = getattr(text_encoder, "norm", None) or text_encoder.language_model.norm
    handle = norm.register_forward_hook(lambda module, args, output: args[0])  # the state after layer 50, unnormed
    try:
        out = text_encoder(inputs_embeds=embeds, attention_mask=torch.ones_like(input_ids),
                           position_ids=position_ids, **kwargs)
    finally:
        handle.remove()
    return out.last_hidden_state[0].to(out_dtype).cpu(), torch.tensor(tags, dtype=torch.long)


# ---------------------------------------------------------------- the cache


def file_key(path) -> str:
    p = Path(path)
    st = p.stat()
    return f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"


def reference_cache_path(cfg, prompt: str, paths, width: int, height: int) -> Path:
    """Where a Ref2VA sample prompt's conditioning is cached: beside the plain text caches, named after the prompt,
    each picture file (path, size, time), the clip size (the pictures' size follows it) and the token length."""
    from ..dataset import text_cache_path

    plain = text_cache_path(cfg, prompt)
    key = "ref2va|" + prompt + "|" + "|".join(file_key(p) for p in paths) + f"|{int(width)}x{int(height)}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return plain.with_name(f"{digest}_{plain.name.split('_', 1)[1]}")


def parse_reference_entry(entry: str) -> list[str]:
    """One sample prompt's references: up to MAX_REFERENCES paths separated by ';' ("" = none)."""
    return [p.strip() for p in str(entry or "").split(";") if p.strip()]


TOWER_GB = 2.4 + 1.5  # the fp32 tower (0.6B parameters) and room for a 1-2 MP picture's activations


def tower_device(text_device) -> str:
    """Where the vision tower runs: the text encoder's GPU when it has room, else the GPU with the most free memory
    that has, else the CPU (slow but sure)."""
    if not torch.cuda.is_available():
        return "cpu"
    need = TOWER_GB * 2**30
    order = list(range(torch.cuda.device_count()))
    if getattr(text_device, "type", "") == "cuda":
        first = text_device.index or 0
        order = [first] + [i for i in order if i != first]
        if torch.cuda.mem_get_info(first)[0] > need:
            return f"cuda:{first}"
    free = [(torch.cuda.mem_get_info(i)[0], i) for i in order]
    best = max(free) if free else (0, None)
    if best[0] > need:
        return f"cuda:{best[1]}"
    log.info("Reference pictures: no GPU has %.1f GB free for the vision tower: it runs on the CPU", TOWER_GB)
    return "cpu"


def cache_reference_prompts(cfg, model_dir, text_encoder, tokenizer, jobs, progress=None) -> int:
    """Encode and save the missing Ref2VA prompts. jobs: [(prompt, [picture paths]), ...]. Loads the vision tower
    only when something is missing, frees it after. Returns how many were encoded."""
    from ..atomic import save_safetensors

    todo = [(p, refs) for p, refs in jobs
            if cfg.recache or not reference_cache_path(cfg, p, refs, cfg.sample_width, cfg.sample_height).exists()]
    if not todo:
        return 0
    tower = load_vision_tower(cfg, model_dir, tower_device(_first_device(text_encoder)))
    try:
        for i, (prompt, refs) in enumerate(todo):
            pictures = [load_reference(r, cfg.sample_width, cfg.sample_height) for r in refs]
            emb, tags = encode_reference_prompt(text_encoder, tokenizer, tower, prompt, pictures,
                                                cfg.max_token_length)
            path = reference_cache_path(cfg, prompt, refs, cfg.sample_width, cfg.sample_height)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_safetensors({"embeds": emb.contiguous(), "tags": tags.contiguous()}, path,
                             metadata={"prompt": prompt[:2000], "references": json.dumps([str(r) for r in refs]),
                                       "sizes": json.dumps([list(p.size) for p in pictures])})
            log.info("Reference pictures: encoded sample prompt %d of %d with %s (%d rows, %d of them vision)",
                     i + 1, len(todo), ", ".join(f"{Path(r).name} at {p.width}x{p.height}"
                                                 for r, p in zip(refs, pictures)),
                     emb.shape[0], int((tags == VIDEO_TAG).sum()))
            if progress:
                progress(i + 1, len(todo))
    finally:
        del tower
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log.info("Reference pictures: vision tower freed")
    return len(todo)


def encode_reference_latent(arch, vae, path, gen_width: int, gen_height: int) -> torch.Tensor:
    """A reference picture through the H3 VAE at its reference_size: the normalized latent [1, 24, h/16, w/16]."""
    pixels = picture_pixels(load_reference(path, gen_width, gen_height)) * 2.0 - 1.0
    return arch.encode_images(vae, pixels.unsqueeze(0)).float().cpu()
