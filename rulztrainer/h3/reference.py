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
    """A reference file as training reads a picture (pictures.upright: turned upright, transparency on white, sRGB; a
    video: its first frame)."""
    from ..config import VIDEO_EXTS
    from ..pictures import upright

    if Path(path).suffix.lower() in VIDEO_EXTS:
        from .. import clips

        return clips.first_frame(path).convert("RGB")
    return upright(path)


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


def picture_tensor(img) -> torch.Tensor:
    """RGB PIL -> [H, W, 3] uint8 (what a reference cache keeps and the VAE encodes)."""
    import numpy as np

    return torch.from_numpy(np.asarray(img.convert("RGB")).copy())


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


# Qwen's vision tokens: typed into a prompt they would tokenize to the special ids and break the pads' count and
# positions (neither ComfyUI nor diffusers guard against it), so they are taken out of the prompt text
RESERVED = (VISION_START, IMAGE_PAD, VISION_END, "<|video_pad|>", "<|vision_pad|>")


def clean_prompt(prompt: str) -> str:
    """The prompt without Qwen's vision tokens (a warning when any were there)."""
    out = prompt or ""
    for tok in RESERVED:
        out = out.replace(tok, "")
    if out != (prompt or ""):
        log.warning("Reference pictures: Qwen's vision tokens (%s) were taken out of the prompt %r: only the pictures "
                    "make vision blocks", ", ".join(t for t in RESERVED if t in prompt), prompt[:80])
    return out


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
    prompt = clean_prompt(prompt)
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

FLOAT_DTYPES = ("BF16", "F16", "F32")  # what a vision tensor may be stored as (anything else is quantized codes)
QUANT_SUFFIXES = (".comfy_quant", ".weight_scale", ".weight_scale_2", ".input_scale", ".pre_quant_scale",
                  ".weight_s_rel", ".weight_s_channel", ".weight_codebook", ".weight_correction")


def _rotary_name(tower) -> str:
    """The attribute that holds the tower's rotary embedding: rotary_pos_emb, renamed in a newer transformers."""
    return "rotary_emb" if hasattr(tower, "rotary_emb") else "rotary_pos_emb"


def _rotary_donor(cfg):
    """The tower's rotary embedding module built for real (on the CPU) from a tower of the same config with no blocks:
    its inv_freq is a non-persistent buffer, so a tower built on the meta device has none, and how the module is
    constructed differs between transformers versions (a head-dim int in 5.10, the config in 5.22)."""
    import copy

    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    small = copy.deepcopy(cfg)
    small.depth, small.deepstack_visual_indexes = 0, []
    with torch.device("cpu"):
        donor = Qwen3VLVisionModel(small)
        return getattr(donor, _rotary_name(donor))


def build_vision_tower(state: dict | None = None, config: dict | None = None, dtype=torch.float32, device="cpu"):
    """transformers' Qwen3VLVisionModel (Qwen3-VL-32B's unless config says otherwise), its weights from `state`
    (the file's keys with "visual." / "model.visual." stripped; consumed: emptied as it is installed), cast to `dtype`
    on `device` one tensor at a time (no full fp32 copy on the CPU), eval. state None: random weights (tests)."""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    cfg = Qwen3VLVisionConfig(**(config or VISION_CONFIG))
    cfg._attn_implementation = "sdpa"
    if state is None:
        return Qwen3VLVisionModel(cfg).to(device, dtype).eval().requires_grad_(False)
    with torch.device("meta"):
        model = Qwen3VLVisionModel(cfg)
    want = set(model.state_dict())
    missing = sorted(want - set(state))
    if missing:
        raise ValueError(f"the vision tower's weights are incomplete (missing {missing[:3]})")
    for name in sorted(want):  # each tensor in place of its meta parameter, then let go of the file's copy
        mod_name, _, leaf = name.rpartition(".")
        mod = model.get_submodule(mod_name) if mod_name else model
        t = state.pop(name).to(device=device, dtype=dtype)
        if leaf in mod._parameters:
            mod._parameters[leaf] = torch.nn.Parameter(t, requires_grad=False)
        else:
            mod._buffers[leaf] = t
    state.clear()
    for mod_name, mod in model.named_modules():  # the non-persistent buffers (the rotary inv_freq) built for real
        if any(b is not None and b.device.type == "meta" for b in mod._buffers.values()):
            if mod is not getattr(model, _rotary_name(model)):
                raise ValueError(f"the vision tower's {mod_name} has buffers this loader cannot rebuild")
            setattr(model, _rotary_name(model), _rotary_donor(cfg).to(device))
    left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if left:
        raise ValueError(f"the vision tower's {left[:3]} were not loaded")
    return model.eval().requires_grad_(False)


def strip_vision_keys(keys) -> dict:
    """{file key: tower key} of a text encoder file's vision tensors."""
    out = {}
    for k in keys:
        for p in VISION_PREFIXES:
            if k.startswith(p):
                out[k] = k[len(p):]
                break
    return out


def vision_problem(name: str, dtypes: dict) -> str:
    """Why the vision tensors of a file (their stored dtypes by key) cannot be read as plain weights ("" when they
    can): quantized codes are never cast to floats silently."""
    keys = strip_vision_keys(dtypes)
    if not keys:
        return (f"{name} holds no vision tower (no visual.* tensors): reference pictures need one of "
                "Comfy-Org/MiniMax-H3's text encoder files, which carry it in bf16")
    quant = sorted(k for k in keys if k.endswith(QUANT_SUFFIXES))
    odd = sorted(k for k in keys if str(dtypes[k]).upper() not in FLOAT_DTYPES)
    if quant or odd:
        return (f"{name} stores its vision tower quantized ({(quant or odd)[0]}: "
                f"{dtypes[(quant or odd)[0]]}); reference pictures need a bf16 / fp16 / fp32 vision tower, as "
                "Comfy-Org/MiniMax-H3's three text encoder files carry")
    return ""


def _file_dtypes(path) -> dict:
    from safetensors import safe_open

    with safe_open(str(path), "pt") as h:
        return {k: h.get_slice(k).get_dtype() for k in h.keys() if strip_vision_keys([k])}


def file_has_vision(path) -> bool:
    """True when a single text encoder file holds a readable vision tower ("visual.*" float tensors); header only."""
    return not vision_problem(Path(path).name, _file_dtypes(path))


def read_vision_file(path) -> dict:
    """The vision tower's tensors of a single text encoder file (Comfy-Org's), keys stripped."""
    from safetensors import safe_open

    why = vision_problem(Path(path).name, _file_dtypes(path))
    if why:
        raise ValueError(why)
    state = {}
    with safe_open(str(path), "pt") as h:
        for k, v in strip_vision_keys(h.keys()).items():
            state[v] = h.get_tensor(k)
    return state


def _dir_files(te_dir: Path) -> dict[str, list[str]]:
    """{file: [vision keys]} of an HF text_encoder/ folder: from its index, or its one unsharded model.safetensors."""
    from ..moss.loading import shard_path

    te_dir = Path(te_dir)
    index = te_dir / "model.safetensors.index.json"
    if index.is_file():
        by_file: dict[str, list[str]] = {}
        for k, f in json.loads(index.read_text())["weight_map"].items():
            if strip_vision_keys([k]):
                shard_path(te_dir, f)  # (refuses a name that leaves the folder)
                by_file.setdefault(f, []).append(k)
        return by_file
    single = te_dir / "model.safetensors"
    if single.is_file():
        keys = list(_file_dtypes(single))
        return {"model.safetensors": keys} if keys else {}
    raise FileNotFoundError(f"{te_dir} has neither model.safetensors.index.json nor model.safetensors")


def vision_shards(te_dir: Path) -> list[str]:
    """The files of an HF text_encoder/ folder that hold the vision tower (MiniMaxAI/MiniMax-H3:
    model-00014-of-00014.safetensors)."""
    return sorted(_dir_files(te_dir))


def read_vision_dir(te_dir: Path) -> dict:
    from safetensors import safe_open

    te_dir = Path(te_dir)
    state = {}
    for f, keys in sorted(_dir_files(te_dir).items()):
        why = vision_problem(f, _file_dtypes(te_dir / f))
        if why:
            raise ValueError(why)
        with safe_open(str(te_dir / f), "pt") as h:
            for k in keys:
                state[strip_vision_keys([k])[k]] = h.get_tensor(k)
    if not state:
        raise ValueError(f"{te_dir} holds no vision tower (no visual.* tensors)")
    return state


def vision_config_of(te_dir: Path | None) -> dict:
    if te_dir is not None and (Path(te_dir) / "config.json").is_file():
        vc = json.loads((Path(te_dir) / "config.json").read_text()).get("vision_config")
        if vc:
            return {k: vc[k] for k in VISION_CONFIG if k in vc}
    return dict(VISION_CONFIG)


def ensure_vision_weights(cfg, model_dir: Path | None) -> None:
    """Make sure the vision tower can be read before training starts (no text encoder is loaded yet): a single text
    encoder file must hold it in floats; an HF folder must name it, and its missing shard (3.27 GB for
    MiniMaxAI/MiniMax-H3) is fetched now from the repository model_path names."""
    from ..moss import loading as moss_loading

    if moss_loading._use_file(cfg, "text_encoder_file"):
        why = vision_problem(Path(cfg.text_encoder_file).name, _file_dtypes(cfg.text_encoder_file))
        if why:
            raise ValueError(f"sample_reference_images: {why} (or clear sample_reference_images)")
        return
    if model_dir is None:
        raise ValueError("sample_reference_images needs the text encoder's vision tower: no text encoder source")
    te_dir = Path(model_dir) / "text_encoder"
    shards = vision_shards(te_dir)
    if not shards:
        raise ValueError(f"sample_reference_images: {te_dir} names no vision tower (no visual.* tensors in its "
                         "index or model.safetensors)")
    missing = [f for f in shards if not (te_dir / f).is_file()]
    if missing:
        from .loading import split_model_path

        repo, _ = split_model_path(cfg.model_path)
        if Path(repo).expanduser().is_dir() or repo.count("/") != 1:
            raise FileNotFoundError(f"sample_reference_images: the vision tower's shard {', '.join(missing)} is "
                                    f"missing from {te_dir}")
        from ..downloads import hf_snapshot

        log.info("Reference pictures: downloading the text encoder's vision tower shard (%s, about 3.3 GB for "
                 "MiniMaxAI/MiniMax-H3) from %s to %s", ", ".join(missing), repo, te_dir)
        hf_snapshot(repo, local_dir=str(model_dir), allow_patterns=[f"text_encoder/{f}" for f in missing])
    for f in shards:  # (header only: a quantized tower is refused now, not after the language model loaded)
        why = vision_problem(f, _file_dtypes(te_dir / f))
        if why:
            raise ValueError(f"sample_reference_images: {why}")


def load_vision_tower(cfg, model_dir: Path | None, device="cpu"):
    """The vision tower for this run's text encoder source, fp32 on `device`."""
    from ..moss import loading as moss_loading

    if moss_loading._use_file(cfg, "text_encoder_file"):
        state, config = read_vision_file(cfg.text_encoder_file), dict(VISION_CONFIG)
    else:
        te_dir = Path(model_dir) / "text_encoder"
        state, config = read_vision_dir(te_dir), vision_config_of(te_dir)
    tower = build_vision_tower(state, config, torch.float32, device)
    n = sum(p.numel() for p in tower.parameters())
    log.info("Reference pictures: Qwen3-VL vision tower loaded (%.2fB parameters, fp32) on %s", n / 1e9, device)
    return tower


# ---------------------------------------------------------------- encoding


def _first_device(module) -> torch.device:
    return module.get_input_embeddings().weight.device


@torch.no_grad()
def vision_features(vision, pictures) -> dict:
    """The vision tower's output for one prompt's pictures (RGB PIL at reference_size), on the CPU: {"grids",
    "merged" [n, 5120], "deepstack" [[n, 5120] x 3]} (empty grids without pictures)."""
    if not pictures:
        return {"grids": [], "merged": None, "deepstack": []}
    patches, grids = zip(*(vision_patches(picture_pixels(p)) for p in pictures))
    vdev = next(vision.parameters()).device
    vdtype = next(vision.parameters()).dtype
    out = vision(torch.cat(patches).to(vdev, vdtype), grid_thw=torch.cat(grids).to(vdev), return_dict=True)
    return {"grids": list(grids), "merged": out.pooler_output.float().cpu(),
            "deepstack": [d.float().cpu() for d in out.deepstack_features]}


@torch.no_grad()
def encode_with_features(text_encoder, tokenizer, prompt: str, features: dict, max_length: int = 1024,
                         out_dtype=torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    """The language model's half of encode_reference_prompt, from vision_features' output (the tower may be gone)."""
    grids = features["grids"]
    ids, tags = presentation(tokenizer, prompt, [vision_tokens(g) for g in grids], max_length)
    if not ids:
        raise ValueError("a reference prompt with no picture and no text")
    image_pad = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    input_ids = torch.tensor([ids], dtype=torch.long, device=_first_device(text_encoder))
    embeds = text_encoder.get_input_embeddings()(input_ids)
    dev = embeds.device  # (an offloaded encoder may return its embeddings elsewhere than its weights sit)
    kwargs = {}
    if grids:
        mask = (input_ids == image_pad).to(dev)
        if int(mask.sum()) != features["merged"].shape[0]:
            raise ValueError("the vision tower's embeddings do not match the image pads")
        embeds = embeds.clone()
        embeds[mask] = features["merged"].to(dev, embeds.dtype)
        kwargs = {"visual_pos_masks": mask,
                  "deepstack_visual_embeds": [d.to(dev, embeds.dtype) for d in features["deepstack"]]}
    position_ids = mrope_positions(ids, image_pad, grids)[:, None, :].to(dev)
    norm = getattr(text_encoder, "norm", None) or text_encoder.language_model.norm
    handle = norm.register_forward_hook(lambda module, args, output: args[0])  # the state after layer 50, unnormed
    try:
        out = text_encoder(inputs_embeds=embeds, attention_mask=torch.ones_like(input_ids, device=dev),
                           position_ids=position_ids, **kwargs)
    finally:
        handle.remove()
    return out.last_hidden_state[0].to(out_dtype).cpu(), torch.tensor(tags, dtype=torch.long)


def encode_reference_prompt(text_encoder, tokenizer, vision, prompt: str, pictures,
                            max_length: int = 1024, out_dtype=torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    """A Ref2VA prompt's conditioning: ([S, 5120] bf16 CPU, the state after decoder layer 50, unnormed) and its DiT
    row tags [S] long. pictures: RGB PIL pictures already at reference_size. text_encoder: the trainer's 50-layer
    Qwen3VLTextModel (h3.single_file.build_text_model); vision: build_vision_tower's."""
    return encode_with_features(text_encoder, tokenizer, prompt, vision_features(vision, pictures), max_length,
                                out_dtype)


# ---------------------------------------------------------------- the pictures frozen at start-up and the cache


def file_key(path) -> str:
    p = Path(path)
    st = p.stat()
    return f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"


def picture_key(path) -> str:
    """What a reference picture's cached features are named after: file_key, and for a picture that open_picture changes
    the colours of what it does (pictures.pixel_tag), so features cached from its black background, its white 16-bit
    scan or its unconverted colours are encoded again once. Every other picture keeps its old name, and its cache."""
    from ..config import VIDEO_EXTS
    from ..pictures import pixel_tag

    key = file_key(path)
    return key if Path(path).suffix.lower() in VIDEO_EXTS else key + pixel_tag(path)


def file_changed(path, key: str) -> bool:
    """True when the file is no longer the one `key` (picture_key) was made from, or is gone."""
    try:
        now = file_key(path)
    except OSError:
        return True
    return key != now and not key.startswith(now + "|")


def snapshot(paths, gen_width: int, gen_height: int) -> dict:
    """{path: (picture_key, RGB PIL at reference_size)} read once at start-up: the text encoder's vision tower and the
    VAE see these same pixels (they are kept in the cache), whatever happens to the files during the run."""
    out = {}
    for p in paths:
        if p not in out:
            key = picture_key(p)
            out[p] = (key, load_reference(p, gen_width, gen_height))
    return out


def reference_cache_path(cfg, prompt: str, keys, width: int, height: int) -> Path:
    """Where a Ref2VA sample prompt's conditioning is cached: beside the plain text caches, named after the prompt,
    each picture's picture_key (path, size, time, taken at start-up), the clip size (the pictures' size follows it) and
    the token length."""
    from ..dataset import text_cache_path

    plain = text_cache_path(cfg, prompt)
    key = "ref2va|" + prompt + "|" + "|".join(str(k) for k in keys) + f"|{int(width)}x{int(height)}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return plain.with_name(f"{digest}_{plain.name.split('_', 1)[1]}")


def parse_reference_entry(entry: str) -> list[str]:
    """One sample prompt's references: up to MAX_REFERENCES paths separated by ';' ("" = none)."""
    return [p.strip() for p in str(entry or "").split(";") if p.strip()]


def cached_pixels(path) -> list[torch.Tensor]:
    """The reference pictures a cache file was encoded from: [H, W, 3] uint8 each, in order."""
    from safetensors.torch import load_file

    data = load_file(str(path))
    return [data[f"pixels_{i}"] for i in range(MAX_REFERENCES) if f"pixels_{i}" in data]


TOWER_GB = 2.4 + 1.5  # the fp32 tower (0.6B parameters) and room for a 1-2 MP picture's activations


def tower_device(text_device, devices=(), text_encoder_device: str = "auto") -> str:
    """Where the vision tower runs: the CPU when the text encoder is set to it; else the text encoder's GPU when it
    has room, else the run's GPU (`devices`) with the most free memory that has, else the CPU (slow but sure). Only
    the text encoder's and the run's GPUs are looked at."""
    if str(text_encoder_device).lower() == "cpu" or not torch.cuda.is_available():
        return "cpu"
    need = TOWER_GB * 2**30
    order = []
    td = torch.device(text_device) if not isinstance(text_device, torch.device) else text_device
    if td.type == "cuda":
        order.append(td.index or 0)
    for d in devices:
        d = torch.device(d)
        if d.type == "cuda" and (d.index or 0) not in order:
            order.append(d.index or 0)
    if order and torch.cuda.mem_get_info(order[0])[0] > need:
        return f"cuda:{order[0]}"
    free = [(torch.cuda.mem_get_info(i)[0], -n, i) for n, i in enumerate(order)]
    if free and max(free)[0] > need:
        return f"cuda:{max(free)[2]}"
    log.info("Reference pictures: no GPU of the run has %.1f GB free for the vision tower: it runs on the CPU",
             TOWER_GB)
    return "cpu"


def _free(device: str) -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def cache_reference_prompts(cfg, model_dir, text_encoder, tokenizer, jobs, progress=None, devices=()) -> int:
    """Encode and save the missing Ref2VA prompts. jobs: [(prompt, [(path, file_key, PIL), ...], cache path), ...]
    (the start-up snapshot). The vision tower is loaded only when something is missing, runs over every missing
    prompt's pictures, and is freed before the language model's forwards. Each cache file holds the features, the
    row tags and the pictures' pixels (uint8, what the VAE encodes at render time). Returns how many were encoded."""
    from ..dataset import save_cache

    todo = [(p, refs, path) for p, refs, path in jobs if cfg.recache or not Path(path).exists()]
    if not todo:
        return 0
    device = tower_device(_first_device(text_encoder), devices, getattr(cfg, "text_encoder_device", "auto"))
    tower = load_vision_tower(cfg, model_dir, device)
    try:
        feats = [vision_features(tower, [pic for _, _, pic in refs]) for _, refs, _ in todo]
    finally:
        del tower
        _free(device)
    log.info("Reference pictures: vision tower freed")
    for i, ((prompt, refs, path), f) in enumerate(zip(todo, feats)):
        emb, tags = encode_with_features(text_encoder, tokenizer, prompt, f, cfg.max_token_length)
        tensors = {"embeds": emb.contiguous(), "tags": tags.contiguous()}
        for j, (_, _, pic) in enumerate(refs):
            tensors[f"pixels_{j}"] = picture_tensor(pic)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_cache(tensors, path, f"the prompt {prompt[:200]!r}", metadata={
            "prompt": prompt[:2000], "references": json.dumps([str(r) for r, _, _ in refs]),
            "file_keys": json.dumps([k for _, k, _ in refs]), "sizes": json.dumps([list(p.size) for _, _, p in refs])})
        log.info("Reference pictures: encoded sample prompt %d of %d with %s (%d rows, %d of them vision)",
                 i + 1, len(todo), ", ".join(f"{Path(r).name} at {p.width}x{p.height}" for r, _, p in refs),
                 emb.shape[0], int((tags == VIDEO_TAG).sum()))
        if progress:
            progress(i + 1, len(todo))
    return len(todo)


def encode_reference_latent(arch, vae, pixels: torch.Tensor) -> torch.Tensor:
    """A reference picture's pixels ([H, W, 3] uint8, at its reference_size) through the H3 VAE: the normalized
    latent [1, 24, H/16, W/16]."""
    x = pixels.permute(2, 0, 1).float() / 127.5 - 1.0
    return arch.encode_images(vae, x.unsqueeze(0)).float().cpu()
