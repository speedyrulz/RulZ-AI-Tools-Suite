"""Load FIBO 2.0 components from the Hugging Face / diffusers layout (briaai/Fibo-2.0-dev, -edit-turbo) and encode.

    transformer/   config.json (BriaFibo2Transformer2DModel) + sharded diffusion_pytorch_model*.safetensors
    text_encoder/  Qwen3-VL-4B-Instruct (Qwen3VLForConditionalGeneration), model.safetensors
    processor/     Qwen3VLProcessor (tokenizer)
    vae/           AutoencoderKLFlux2 (the same VAE and latent normalization as MOSS-Image)

Text features: the pipeline's _get_qwen_prompt_embeds, text only. Each prompt gives [6, S, 7680]: the Perceiver's
bundle and one per injection block, each three Qwen3-VL hidden layers scaled to unit RMS per token and concatenated.
An edit prompt is the same bundles with one control picture in the JSON, encoded the way ComfyUI's FIBO 2 tokenizer
and Qwen3-VL do it at inference (rulztrainer.fibo.prompts.edit_prompt).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch import nn

from .. import quant as Q
from ..config import TrainConfig
from ..moss import loading as moss_loading
from ..moss import single_file as sf
from .model import FiboTransformer
from .prompts import PROMPT_TEMPLATE, TEXT_ENCODER_OUT_LAYERS, clean_prompt

log = logging.getLogger("rulztrainer")

TRANSFORMER_CLASSES = ("BriaFibo2Transformer2DModel",)
# quantize the block projections (attention, feed-forward, cross-attention), the noise refiner and the Perceiver;
# keep the embedders, the timestep MLP, the adaLN modulations and the final layer in bf16
QUANT_FILTER = lambda name: name.startswith(("layers.", "noise_refiner.", "perceiver."))  # noqa: E731
AUTO_INT8_BELOW_GB = 22  # "auto" quantizes the bf16 (16 GB) transformer to int8 on GPUs with less memory


def is_fibo_dir(model_dir: Path) -> bool:
    cfg = model_dir / "transformer" / "config.json"
    if not cfg.is_file():
        return False
    try:
        return json.loads(cfg.read_text(encoding="utf-8")).get("_class_name") in TRANSFORMER_CLASSES
    except (OSError, ValueError):
        return False


def _gpu_gb(device) -> float:
    dev = torch.device(device)
    return torch.cuda.get_device_properties(dev.index or 0).total_memory / 2**30


def resolve_quant(quant: str, devices) -> str:
    """`auto`: int8 (W8A8) below 22 GB, else bf16, counting the memory of every GPU the model is split over (a list
    of devices; a model_split over two 16 GB cards runs bf16). A CPU model stays bf16."""
    if quant != "auto":
        return quant
    devices = [devices] if isinstance(devices, (str, torch.device)) else list(devices)
    gpus = [d for d in devices if torch.device(d).type == "cuda"]
    if gpus and torch.cuda.is_available():
        total = sum(_gpu_gb(d) for d in gpus)
        if total < AUTO_INT8_BELOW_GB:
            log.info("FIBO 2.0 transformer: auto quantization -> int8 (W8A8) for %.0f GB (%s)", total,
                     "+".join(str(d) for d in gpus))
            return "int8"
    return "none"


def load_transformer(model_dir: Path, device, quant: str = "auto", dtype=torch.bfloat16,
                     quant_devices=None) -> FiboTransformer:
    """quant_devices: the GPUs the model will run on, for quant "auto" (default: `device`)."""
    config = json.loads((model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
    if config.get("_class_name") not in TRANSFORMER_CLASSES:
        raise ValueError(f"Not a FIBO 2.0 transformer: {config.get('_class_name')!r}")
    quant = resolve_quant(quant, quant_devices or device)
    with torch.device("meta"):
        model = FiboTransformer.from_config(config)
    state = moss_loading._read_sharded(model_dir / "transformer", "diffusion_pytorch_model")
    state = {k: v.to(dtype) for k, v in state.items()}
    sf.install_state(model, state, quant, dtype, quant_filter=QUANT_FILTER, **sf.quant_target(device, quant_devices))
    del state
    model = model.to(device).eval().requires_grad_(False)
    log.info("Loaded FIBO 2.0 transformer from %s: %d layers (+%d refiner), dim %d, injection blocks %s, quant=%s",
             model_dir.name, config["n_layers"], config["n_refiner_layers"], config["dim"],
             config["injection_layer_ids"], quant)
    return model


def load_text_encoder(model_dir: Path, device: str = "auto", quant: str = "auto", vision: bool = False):
    """Qwen3-VL's language model + its processor: text only, from the folder's Qwen3VLForConditionalGeneration weights
    without the vision tower and the LM head (0.8 GB that prompts never use, and the LM head computed [S, 151936]
    logits per prompt that were thrown away). quant int8/int8_convrot/nvfp4 quantizes its Linear layers (run
    weight-only) so the 8.9 GB encoder takes about half the memory.

    vision=True keeps the vision tower (edit training) and still drops the LM head. The tower stays bf16; only the
    language model's Linear layers take `quant`. A folder with no vision weights raises."""
    from transformers import Qwen3VLProcessor

    from ..krea2.single_file import load_hf_text_model

    if vision:
        from .single_file import load_hf_vision_text_model

        processor = Qwen3VLProcessor.from_pretrained(str(model_dir / "processor"))
        fmt = "none" if quant == "auto" else quant
        model = load_hf_vision_text_model(model_dir / "text_encoder", fmt, device)
        if fmt != "none":
            n = sum(1 for m in model.modules() if isinstance(m, Q.QuantLinear))
            log.info("Text encoder: %d language Linear layers quantized to %s; vision tower kept in bf16", n, fmt)
        model = place_text_encoder(model, device)
        return model, processor
    processor = Qwen3VLProcessor.from_pretrained(str(model_dir / "processor"))
    fmt = "none" if quant == "auto" else quant
    model = load_hf_text_model(model_dir / "text_encoder", fmt, device)
    if fmt != "none":
        n = sum(1 for m in model.modules() if isinstance(m, Q.QuantLinear))
        log.info("Text encoder: %d Linear layers quantized to %s", n, fmt)
    model = place_text_encoder(model, device)
    return model, processor


def place_text_encoder(model: nn.Module, device: str):
    if device != "auto":
        return model.to(device)
    size = sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers())
    if torch.cuda.is_available():
        best = None
        for i in range(torch.cuda.device_count()):
            free, _ = torch.cuda.mem_get_info(i)
            if free > size * 1.1 + 1.5 * 2**30 and (best is None or free > best[0]):
                best = (free, i)
        if best is not None:
            log.info("Text encoder (%.1f GB) placed on cuda:%d", size / 2**30, best[1])
            return model.to(f"cuda:{best[1]}")
    from accelerate import dispatch_model, infer_auto_device_map

    dmap = infer_auto_device_map(model, dtype=torch.bfloat16,
                                 no_split_module_classes=["Qwen3VLTextDecoderLayer", "Qwen3VLVisionBlock"])
    log.info("Text encoder device map: %s", sorted({str(v) for v in dmap.values()}))
    return dispatch_model(model, device_map=dmap)


def _input_device(model: nn.Module) -> torch.device:
    for m in model.modules():
        if isinstance(m, nn.Embedding) and m.weight.device.type != "meta":
            return m.weight.device
    return next(model.parameters()).device


# Qwen3-VL's copy of a control picture, as ComfyUI's FIBO 2 tokenizer sizes it before the processor (do_resize=False)
VLM_MAX_SIDE = 768
VLM_FACTOR = 32  # patch_size 16 * merge_size 2
VLM_MIN_PIXELS = 3136
VLM_MAX_PIXELS = 1605632


def smart_resize(height: int, width: int, factor: int = VLM_FACTOR, min_pixels: int = VLM_MIN_PIXELS,
                 max_pixels: int = VLM_MAX_PIXELS) -> tuple[int, int]:
    """Qwen2-VL's target size: both sides multiples of `factor`, the pixel count inside [min_pixels, max_pixels].

    ComfyUI's comfy/text_encoders/qwen_vl.py (the same arithmetic as the Hugging Face processor)."""
    import math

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


def _resize_8bit(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Antialiased bicubic of a float image in 0..1, then rounded to 8 bit. image is [1, H, W, 3]."""
    image = torch.nn.functional.interpolate(image.movedim(-1, 1), size=(height, width), mode="bicubic", antialias=True)
    return image.mul(255.0).round().clamp(0, 255).div(255.0).movedim(1, -1)


def thumbnail(image: torch.Tensor, size: int = VLM_MAX_SIDE) -> torch.Tensor:
    """Shrink so the long side is at most `size`. image is [1, H, W, 3] in 0..1, ComfyUI's layout."""
    scale = size / max(image.shape[1], image.shape[2])
    if scale >= 1:
        return image
    return _resize_8bit(image, max(1, round(image.shape[1] * scale)), max(1, round(image.shape[2] * scale)))


def to_qwen_grid(image: torch.Tensor) -> torch.Tensor:
    """The processor's 32 pixel grid (min 3136, max 1605632 pixels), so its own resize is not asked to run."""
    return _resize_8bit(image, *smart_resize(image.shape[1], image.shape[2], VLM_FACTOR, VLM_MIN_PIXELS, VLM_MAX_PIXELS))


def _pil_float(image) -> torch.Tensor:
    """RGB PIL -> [1, H, W, 3] float in 0..1."""
    import numpy as np

    image = image.convert("RGB")
    return torch.tensor(np.asarray(image), dtype=torch.float32).div_(255.0).unsqueeze(0)


def prepare_vlm_image(image):
    """The control picture Qwen3-VL sees: thumbnailed to 768, then on the 32px grid, as an 8-bit RGB PIL image."""
    from PIL import Image

    tensor = to_qwen_grid(thumbnail(_pil_float(image)))
    arr = tensor[0].mul(255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    return Image.fromarray(arr, mode="RGB")


def _bundle_rows(hidden, rows: list[torch.Tensor]) -> list[torch.Tensor]:
    """hidden_states -> one [6, S_i, 7680] bf16 CPU row per token row (the same RMS bundles as the text-only path)."""
    dtype = torch.bfloat16
    normalized = {}
    for layer in sorted({layer for layers in TEXT_ENCODER_OUT_LAYERS for layer in layers}):
        states = hidden[layer].float()
        normalized[layer] = (states * torch.rsqrt(states.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(dtype)
    bundles = [torch.cat([normalized[layer] for layer in layers], dim=-1) for layers in TEXT_ENCODER_OUT_LAYERS]
    feats = torch.stack(bundles, dim=1).cpu()  # [B, 6, S, 7680]
    return [feats[i, :, : r.numel()].clone() for i, r in enumerate(rows)]


def _image_token_id(text_encoder, processor) -> int:
    cfg = getattr(text_encoder, "config", None)
    token_id = getattr(cfg, "image_token_id", None)
    if token_id is None:
        token_id = getattr(processor, "image_token_id", None)
    return 151655 if token_id is None else int(token_id)


def _vision_dtype(text_encoder) -> torch.dtype:
    visual = getattr(text_encoder, "visual", None)
    params = visual.parameters() if visual is not None else text_encoder.parameters()
    try:
        return next(params).dtype
    except StopIteration:
        return torch.bfloat16


def _encode_one_edit(text_encoder, processor, prompt: str, image, max_length: int) -> torch.Tensor:
    """One prompt and its control picture: the edit JSON, pads expanded, one Qwen3-VL forward, the six bundles.

    The picture is already on the processor's 32px grid, so the processor is called with do_resize=False (ai-toolkit).
    <|image_pad|> is repeated to the image's token count and the text is tokenized without truncation, so that run
    stays whole. max_length is only the text-only fallback (an empty prompt never reaches the image forward)."""
    from .prompts import IMAGE_PAD, NULL_CAPTION, edit_prompt

    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        raise ValueError("edit encoding needs the Qwen3-VL processor from get_processor "
                         "(this tokenizer has no image processor)")
    text, use_image = edit_prompt(prompt)
    if not use_image:  # empty prompt: the null caption, and the picture is not encoded
        return encode_prompts(text_encoder, processor, [NULL_CAPTION], max_length)[0]
    prepared = prepare_vlm_image(image)
    pixels = image_processor(images=[prepared], do_resize=False, return_tensors="pt")
    grid = pixels["image_grid_thw"]
    if not isinstance(grid, torch.Tensor):
        grid = torch.tensor(grid, dtype=torch.long)
    grid = grid.reshape(-1, 3).to(dtype=torch.long)
    merge = int(getattr(image_processor, "merge_size", 2)) ** 2
    counts = (grid.prod(-1) // merge).tolist()
    parts = text.split(IMAGE_PAD)
    if len(parts) - 1 != len(counts):
        raise ValueError(f"edit text has {len(parts) - 1} image markers but the processor returned {len(counts)} images")
    text = parts[0] + "".join(IMAGE_PAD * int(n) + part for n, part in zip(counts, parts[1:]))
    tok = getattr(processor, "tokenizer", processor)
    input_ids = tok(text, return_tensors="pt", truncation=False)["input_ids"]
    token_id = _image_token_id(text_encoder, processor)
    mm_token_type_ids = (input_ids == token_id).int()
    if int(mm_token_type_ids.sum()) != sum(int(n) for n in counts):
        raise ValueError("image placeholder count does not match the image grids")
    device = _input_device(text_encoder)
    hidden = text_encoder(
        input_ids=input_ids.to(device),
        pixel_values=pixels["pixel_values"].to(device=device, dtype=_vision_dtype(text_encoder)),
        image_grid_thw=grid.to(device),
        mm_token_type_ids=mm_token_type_ids.to(device),
        output_hidden_states=True,
        use_cache=False,
    ).hidden_states
    return _bundle_rows(hidden, [input_ids[0]])[0]


def _encode_edit_batch(text_encoder, processor, prompts: list[str], max_length: int,
                       images: list) -> list[torch.Tensor]:
    """Prompts with control pictures. A prompt with no picture, and an empty prompt, take the text-only path
    (the empty one as the null caption, picture dropped). Each real picture is its own forward. Order is kept."""
    from .prompts import NULL_CAPTION

    out: list = [None] * len(prompts)
    plain = [i for i, image in enumerate(images) if image is None]
    if plain:
        rows = encode_prompts(text_encoder, processor, [prompts[i] for i in plain], max_length)
        for i, row in zip(plain, rows):
            out[i] = row
    empties = [i for i, (prompt, image) in enumerate(zip(prompts, images))
               if image is not None and prompt.strip() == ""]
    if empties:
        rows = encode_prompts(text_encoder, processor, [NULL_CAPTION] * len(empties), max_length)
        for i, row in zip(empties, rows):
            out[i] = row
    for i, (prompt, image) in enumerate(zip(prompts, images)):
        if out[i] is None:
            out[i] = _encode_one_edit(text_encoder, processor, prompt, image, max_length)
    return out


@torch.no_grad()
def encode_prompts(text_encoder, processor, prompts: list[str], max_length: int = 4096,
                   images: list | None = None) -> list[torch.Tensor]:
    """Text features for each prompt: [6, S_i, 7680] bf16 on the CPU (the six bundles, see the module docstring).

    images: None, or one entry per prompt (None or an RGB PIL image, already fitted to the training size). A prompt
    with no image takes the text-only path below, unchanged. An empty prompt is the null caption and ignores its
    image. A prompt with an image is one Qwen3-VL forward, the picture already on the processor's grid."""
    if images is not None and len(images) != len(prompts):
        raise ValueError(f"images ({len(images)}) and prompts ({len(prompts)}) must be the same length")
    if images is not None and any(image is not None for image in images):
        return _encode_edit_batch(text_encoder, processor, prompts, max_length, images)
    extra = {"images": None} if hasattr(processor, "image_processor") else {}  # the processor, or a plain tokenizer
    rows = []
    for prompt in prompts:  # tokenized one by one (no padding), as a single prompt always was
        text = PROMPT_TEMPLATE.format(clean_prompt(prompt))
        rows.append(processor(text=[text], padding="longest", max_length=max_length, truncation=True,
                              return_tensors="pt", **extra)["input_ids"][0])
    ids, mask = moss_loading.right_pad(rows)
    device = _input_device(text_encoder)
    hidden = text_encoder(input_ids=ids.to(device), attention_mask=mask.to(device),
                          output_hidden_states=True).hidden_states
    dtype = torch.bfloat16
    normalized = {}
    for layer in sorted({layer for layers in TEXT_ENCODER_OUT_LAYERS for layer in layers}):
        states = hidden[layer].float()
        normalized[layer] = (states * torch.rsqrt(states.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(dtype)
    bundles = [torch.cat([normalized[layer] for layer in layers], dim=-1) for layers in TEXT_ENCODER_OUT_LAYERS]
    feats = torch.stack(bundles, dim=1).cpu()  # [B, 6, S, 7680]
    return [feats[i, :, : r.numel()].clone() for i, r in enumerate(rows)]


def encode_prompt(text_encoder, processor, prompt: str, max_length: int = 4096, image=None) -> torch.Tensor:
    """Text features for one prompt: [6, S, 7680] bf16 on the CPU (the six bundles, see the module docstring).

    image: the control picture (RGB PIL, already fitted to the training size), or None for the text-only path."""
    return encode_prompts(text_encoder, processor, [prompt], max_length, None if image is None else [image])[0]


def get_tokenizer(cfg: TrainConfig, model_dir: Path | None):
    from transformers import AutoTokenizer

    if moss_loading._use_file(cfg, "text_encoder_file"):
        from ..krea2 import single_file as ksf

        return AutoTokenizer.from_pretrained(str(ksf.resolve_tokenizer(cfg.tokenizer_path, cfg.models_dir)))
    return AutoTokenizer.from_pretrained(str(Path(model_dir) / "processor"))


def _edit_image_processor():
    """Qwen3-VL's image processor: mean and std 0.5, patch 16, merge 2 (the 32px grid). Encode calls it with
    do_resize=False; the picture was already thumbnailed and snapped to that grid."""
    from transformers import Qwen2VLImageProcessor

    return Qwen2VLImageProcessor(
        do_rescale=True, do_normalize=True, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
        patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=VLM_MIN_PIXELS, max_pixels=VLM_MAX_PIXELS,
        size={"shortest_edge": VLM_MIN_PIXELS, "longest_edge": VLM_MAX_PIXELS},
    )


def processor_from_tokenizer(tokenizer):
    """A Qwen3-VL processor around an existing tokenizer. The video processor is unused (edit training is one still)."""
    from transformers import Qwen3VLProcessor, Qwen3VLVideoProcessor

    return Qwen3VLProcessor(image_processor=_edit_image_processor(), tokenizer=tokenizer,
                            video_processor=Qwen3VLVideoProcessor())


def get_processor(cfg: TrainConfig, model_dir: Path | None):
    """The Qwen3-VL processor (tokenizer + image processor) that edit encoding tokenizes with.

    get_tokenizer stays a tokenizer: prompt_tokens and the trigger map only need token offsets. What
    encode_prompts receives has to process a picture, so get_text_encoder(..., vision=True) returns this processor
    in that slot. A model dir with processor/preprocessor_config.json is loaded as saved; otherwise the image
    processor is Qwen3-VL's (mean and std 0.5, patch 16) wrapped around get_tokenizer."""
    from transformers import Qwen3VLProcessor

    if model_dir is not None:
        folder = Path(model_dir) / "processor"
        if (folder / "preprocessor_config.json").is_file():
            return Qwen3VLProcessor.from_pretrained(str(folder))
    return processor_from_tokenizer(get_tokenizer(cfg, model_dir))


def prompt_tokens(tokenizer, prompt: str, max_length: int = 4096) -> tuple[str, list, int, int]:
    """encode_prompt's text (the chat template around the cleaned prompt) with its token offsets, cut where
    encode_prompt cuts at the same max_length; the cache keeps every token it encoded."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)  # a processor, or the tokenizer itself
    text = PROMPT_TEMPLATE.format(clean_prompt(prompt))
    offsets = tok(text, return_offsets_mapping=True)["offset_mapping"][: int(max_length)]
    return text, [tuple(o) for o in offsets], 0, len(offsets)


def pad_embeds(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """[6, S_i, 7680] rows -> [B, 6, S, 7680] and a [B, S] bool mask of the real tokens."""
    length = max(r.shape[1] for r in rows)
    embeds = rows[0].new_zeros(len(rows), rows[0].shape[0], length, rows[0].shape[-1])
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for i, r in enumerate(rows):
        embeds[i, :, : r.shape[1]] = r
        mask[i, : r.shape[1]] = True
    return embeds, mask


# ---------------------------------------------------------------- config-driven entry points


def resolve_for_config(cfg: TrainConfig) -> Path | None:
    """Download / locate the HF model dir when any component comes from it (single files cover the rest)."""
    if cfg.model_source == "files" and all(getattr(cfg, f) for f in ("transformer_file", "text_encoder_file", "vae_file")):
        return None
    return moss_loading.resolve_model_dir(cfg.model_path, cfg.models_dir)


def get_transformer(cfg: TrainConfig, model_dir: Path | None, device: str | None = None) -> FiboTransformer:
    from . import single_file as fsf

    use_file = moss_loading._use_file(cfg, "transformer_file")
    if use_file:
        moss_loading._check_files(cfg, "transformer_file")
    if cfg.multi_gpu == "model_split" and device is None:
        # the trainer splits it right after loading: stay on the CPU (16 GB of bf16 fit no single 16 GB card) and
        # size "auto" for all the split GPUs, as Krea 2 does
        from ..multigpu import parse_devices

        gpus = parse_devices(cfg.devices, cfg.device)
        if use_file:
            return fsf.load_transformer_file(cfg.transformer_file, "cpu", cfg.transformer_quant, quant_devices=gpus)
        return load_transformer(model_dir, "cpu", cfg.transformer_quant, quant_devices=gpus)
    with sf.quantize_staged_on(sf.staging_gpu(cfg, device)):  # block swap: quantized on the GPU, kept in RAM
        if use_file:
            return fsf.load_transformer_file(cfg.transformer_file, device or cfg.device, cfg.transformer_quant)
        return load_transformer(model_dir, device or cfg.device, cfg.transformer_quant)


def get_vae(cfg: TrainConfig, model_dir: Path | None):
    if cfg.model_source == "files" and cfg.vae_file:  # the Flux2 VAE file is shared with MOSS-Image
        return sf.load_vae_file(cfg.vae_file, cfg.device)
    return moss_loading.load_vae(model_dir, cfg.device)


def get_text_encoder(cfg: TrainConfig, model_dir: Path | None, vision: bool = False):
    """Text encoder, and the object encode_prompts tokenizes with.

    vision=False is the text-only encoder: an HF folder still returns its Qwen3VLProcessor, a single file still
    returns the tokenizer (Krea 2's loader, which drops the tower). vision=True keeps the tower in bf16 and returns
    get_processor, so that object can take a control picture."""
    if vision and moss_loading._use_file(cfg, "text_encoder_file"):
        from .single_file import load_vision_text_encoder_file

        moss_loading._check_files(cfg, "text_encoder_file")
        model = load_vision_text_encoder_file(cfg.text_encoder_file, cfg.text_encoder_device, cfg.text_encoder_quant)
        return model, get_processor(cfg, model_dir)
    if moss_loading._use_file(cfg, "text_encoder_file"):  # Comfy-Org's Qwen3-VL-4B file, the same one Krea 2 uses
        from transformers import AutoTokenizer

        from ..krea2 import single_file as ksf

        moss_loading._check_files(cfg, "text_encoder_file")
        tokenizer = AutoTokenizer.from_pretrained(str(ksf.resolve_tokenizer(cfg.tokenizer_path, cfg.models_dir)))
        model = ksf.load_text_encoder_file(cfg.text_encoder_file, cfg.text_encoder_device, cfg.text_encoder_quant)
        return model, tokenizer
    return load_text_encoder(model_dir, cfg.text_encoder_device, cfg.text_encoder_quant, vision=vision)


def load_any_transformer(path: str, device, quant: str = "auto", models_dir: str = "models") -> FiboTransformer:
    p = Path(path).expanduser()
    if p.is_file():
        from . import single_file as fsf

        return fsf.load_transformer_file(p, device, quant)
    if p.is_dir() and (p / "transformer" / "config.json").is_file():
        return load_transformer(p, device, quant)
    return load_transformer(moss_loading.resolve_model_dir(path, models_dir), device, quant)
