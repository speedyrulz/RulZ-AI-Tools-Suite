"""Text-prompted masks for Auto crop, with SAM 3.1 (Meta's Segment Anything 3.1, SAM License).

Type what to find ("face", "dog") and SAM 3.1 returns a mask of every match. The weights are Meta's
SAM 3.1 checkpoint in the Hugging Face Transformers format (huggingface.co/unsloth/sam3.1, pinned to one
revision, no sign-in needed). PyTorch, Transformers and the ~1.7 GB model are optional extras, set up from
the app on first use, like Best quality mode's FBCNN.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from . import config, imageio
from .ai_jpeg import free_gpu_memory, has_size, package_installed, pick_device, sha256_of
from .matches import Match, made_small, shapes_of

REPO = "unsloth/sam3.1"
REVISION = "cd3538905f98152ba184d2791fc5aa5d06e2ae45"
# (file, size in bytes, sha256), checked after the download
FILES = [
    ("config.json", 6517, "8c543c43a0767a6f2c79036fb846b24d1356c6d4c950c6b713072b462858b671"),
    ("processor_config.json", 613, "2dd00f49eee27c1df598273cc184acc897ff11c97d37dee0ac0ad529f6a7ac42"),
    ("special_tokens_map.json", 588, "2cdb3b8331a60c92fc1e55a13e9fd61fd2293c5a51275fdcccd62b780052530e"),
    ("tokenizer_config.json", 799, "39670ad98457fe8f14ca59f6bb74591e9fc850974380a63993e5b8ffc865baa2"),
    ("tokenizer.json", 3642073, "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35"),
    ("vocab.json", 862328, "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363"),
    ("merges.txt", 524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    ("LICENSE", 7352, "bec48f70bd37bf8280a9d1ebf01642d26086f6122ba735baa08fe03c5a6e7448"),
    ("model.safetensors", 1680935372, "28cd71c60e3034fc05ab67aa6b960d5340087fc72e456f2989b50294dd6b4dc9"),
]
# SAM works at 1008 px, so bigger pictures are shrunk to that before masking (a bigger mask would only be
# upsampled, at a high memory cost); the mask's box is scaled back to the picture for the crop.
MASK_MAX_SIDE = 1008

READY, NO_TORCH, NO_LIBS, NO_MODEL = "ready", "no_torch", "no_libs", "no_model"
LIBS = {"transformers": "transformers", "torchvision": "torchvision", "PIL": "pillow"}  # module: pip package


def file_url(name: str) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"


def model_dir() -> Path:
    return config.models_dir() / "sam3.1"


def torch_installed() -> bool:
    return package_installed("torch")


def libs_installed() -> bool:
    return all(package_installed(module, dist) for module, dist in LIBS.items())


def files_left() -> list[tuple[str, int, str]]:
    """The model files that still have to be downloaded. Writes nothing, also no folder."""
    d = model_dir()
    return [f for f in FILES if not has_size(d / f[0], f[1])]


def cuda_build() -> bool | None:
    """Whether the installed PyTorch can use a graphics card, told from its files without importing it (a few
    seconds); None when that cannot be told."""
    if sys.platform != "win32":
        return None
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None
    folders = list(spec.submodule_search_locations or []) if spec else []
    return any((Path(f) / "lib" / "torch_cuda.dll").is_file() for f in folders) if folders else None


def cuda_ready() -> bool:
    """True when PyTorch (imported here) finds a card to run on."""
    import torch

    return bool(torch.cuda.is_available())


def status() -> str:
    if not torch_installed():
        return NO_TORCH
    if not libs_installed():
        return NO_LIBS
    if files_left():
        return NO_MODEL
    return READY


def verify_download(path: Path, size: int, sha256: str) -> bool:
    return has_size(path, size) and (not sha256 or sha256_of(path) == sha256)


# ---- model ----------------------------------------------------------------------
_model = None
_lock = threading.Lock()
_release_pending = False
_releases = 0  # how many times release() was called (see warm_up_task)
# What the network answered for the last pictures, in normal memory, so that another confidence, mask threshold or
# "best match" doesn't run it again. Used with _lock held and emptied with the model.
_answers: dict = {}  # (network, words, picture) -> (answer, its bytes)
ANSWERS_MAX_BYTES = 256 << 20  # 2 MB for most pictures, 20 MB for a crowd (see _keep); 0 keeps none
LOWEST_CONFIDENCE = 0.05  # the lowest the screen offers: surer matches than this are kept
# What the text half of the network made of the last few words (a few KB each). Used and emptied like _answers.
_texts: dict = {}  # (network, words) -> (text embeddings, attention mask)
TEXTS_MAX = 8
# The text half is needed once per new words, the geometry encoder (for box prompts) never: both stay off a GPU.
TEXT_PARTS = ("text_encoder", "text_projection")
OFF_CARD = (*TEXT_PARTS, "geometry_encoder")
MATCHES_AT_ONCE = 8  # masks brought to picture size together: all of a crowd at once took up to 2 GB
_FILE_DTYPES = {"torch.bfloat16": "BF16", "torch.float16": "F16", "torch.float32": "F32"}


def _load():
    global _model
    if _model is None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        dev = pick_device(torch)
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        net = Sam3Model.from_pretrained(str(model_dir()), dtype=dtype)
        if dev.type == "cuda":
            _keep_text_off(net, dev, model_dir() / "model.safetensors")
        else:
            net.to(dev)
        net.eval()
        proc = Sam3Processor.from_pretrained(str(model_dir()))
        _model = (net, proc, dev, dtype)
    return _model


def _text_params(net) -> list[tuple[str, object]]:
    return [(f"{part}.{name}", p) for part in TEXT_PARTS for name, p in getattr(net, part).named_parameters()]


def _readable(net, path: Path) -> bool:
    """True when every text weight can be read back from the model file as it is (another Transformers version
    may rename or convert them)."""
    from safetensors import safe_open

    if any(len(list(part.named_parameters(remove_duplicate=False))) != len(list(part.parameters()))
           for part in (getattr(net, name) for name in TEXT_PARTS)):
        return False  # shared weights would come back as two
    try:
        with safe_open(path, framework="pt") as f:
            names = set(f.keys())
            for name, p in _text_params(net):
                if name not in names:
                    return False
                saved = f.get_slice(name)
                if list(saved.get_shape()) != list(p.shape) or saved.get_dtype() != _FILE_DTYPES.get(str(p.dtype)):
                    return False
    except Exception:  # noqa: BLE001 - then they are kept in memory instead
        return False
    return True


def _set_weight(net, name: str, value) -> None:
    from torch import nn

    owner, _, leaf = name.rpartition(".")
    setattr(net.get_submodule(owner), leaf, nn.Parameter(value, requires_grad=False))


def _keep_text_off(net, dev, path: Path) -> None:
    """Put the network on the card without the parts in OFF_CARD. The text weights are dropped and read from the
    file again when needed (on Windows a loaded copy is 0.7 GB of RAM), or kept in RAM when the file can't give
    them back."""
    for name, child in net.named_children():
        if name not in OFF_CARD:
            child.to(dev)
    for p in (*net.parameters(recurse=False), *net.buffers(recurse=False)):
        p.data = p.data.to(dev)
    net._text_file = path if _readable(net, path) else False
    # What stays in RAM gets memory of its own: as loaded it is a view of the whole mapped model file, which would
    # stay open (1.7 GB) as long as SAM is loaded.
    for part in ("geometry_encoder",) if net._text_file else OFF_CARD:
        for p in getattr(net, part).parameters():
            p.data = p.data.clone()
    if net._text_file:
        for part in TEXT_PARTS:  # the buffers are tiny and are not in the file: they wait on the card
            for module in getattr(net, part).modules():
                for name, buffer in module._buffers.items():
                    if buffer is not None:
                        module._buffers[name] = buffer.to(dev)
        _text_away(net)


def _text_back(net, dev) -> None:
    """The text weights onto the device, if _keep_text_off took them away."""
    path = getattr(net, "_text_file", None)
    if path:
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            for name, _ in _text_params(net):
                _set_weight(net, name, f.get_tensor(name).to(dev))
    elif path is not None:
        for part in TEXT_PARTS:
            getattr(net, part).to(dev)


def _text_away(net) -> None:
    """Take the text weights off the device again; also right after _text_back failed half way."""
    path = getattr(net, "_text_file", None)
    if path:
        import torch

        for name, p in _text_params(net):
            _set_weight(net, name, torch.empty(p.shape, dtype=p.dtype, device="meta"))
    elif path is not None:
        for part in TEXT_PARTS:
            getattr(net, part).to("cpu")


def _words(net, proc, dev, dtype, prompt: str) -> tuple:
    """The text embeddings and attention mask for these words, kept: every picture of a list is asked the same."""
    key = (net, prompt)
    if key not in _texts:
        tokens = proc(text=prompt, return_tensors="pt").to(dev)  # words alone: nothing but whole numbers
        try:
            _text_back(net, dev)
            # on the same device as the rest, never the CPU for a GPU: that rounds differently
            embeds = net.get_text_features(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"],
                                           return_dict=True).pooler_output
        finally:
            _text_away(net)
            if getattr(net, "_text_file", None) is not None and dev.type == "cuda":
                import torch

                torch.cuda.empty_cache()  # so that other programs can use it
        while len(_texts) >= TEXTS_MAX:
            del _texts[next(iter(_texts))]
        _texts[key] = embeds, tokens["attention_mask"]
    return _texts[key]


def load() -> None:
    """Load SAM now (find() does it by itself when needed), so that a failure to load is not taken for a picture's."""
    with _lock:
        _load()


def loaded() -> bool:
    """True while SAM is in memory, so a search starts straight away."""
    return _model is not None


def _drop() -> None:
    """Forget the model and hand its GPU memory back (call with _lock held)."""
    global _model, _release_pending
    _model, _release_pending = None, False
    _answers.clear()
    _texts.clear()
    free_gpu_memory()


def release() -> None:
    """Unload SAM to free its (GPU) memory; the next use loads it again. Never waits: while a picture is
    being searched, the model is dropped as soon as that finishes."""
    global _release_pending, _releases
    _releases += 1
    if not _lock.acquire(blocking=False):
        _release_pending = True
        return
    try:
        _drop()
    finally:
        _lock.release()


def _scores(out):
    """Every match's score, as post_process_instance_segmentation works it out."""
    scores = out.pred_logits.sigmoid()
    return scores if out.presence_logits is None else scores * out.presence_logits.sigmoid()


def _keep(key, out) -> None:
    """Remember the network's answer: only the matches some setting can still show, as all 200 take 33 MB."""
    if not ANSWERS_MAX_BYTES or getattr(out, "pred_logits", None) is None:
        return
    sure = _scores(out)[0] > LOWEST_CONFIDENCE
    kept = {"pred_logits": out.pred_logits[:, sure].cpu(), "pred_boxes": out.pred_boxes[:, sure].cpu(),
            "pred_masks": out.pred_masks[:, sure].cpu(),
            "presence_logits": None if out.presence_logits is None else out.presence_logits.cpu()}
    size = sum(t.numel() * t.element_size() for t in kept.values() if t is not None)
    room = ANSWERS_MAX_BYTES - size - sum(s for _, s in _answers.values())
    # When full, answers for other words go. Not those for these words: a list is searched in the same order every
    # time, so making room by dropping its oldest would drop each picture just before its turn.
    for old in [k for k in _answers if k[1] != key[1]]:
        if room >= 0:
            break
        room += _answers.pop(old)[1]
    if room >= 0:
        _answers[key] = kept, size


def _answer(rgb: np.ndarray, prompt: str, confidence: float):
    """The network's answer for this picture and these words: the one kept from last time, or a new one."""
    from PIL import Image

    net, proc, dev, dtype = _load()
    key = (net, prompt, rgb.shape, hashlib.blake2b(rgb.data).digest())
    if confidence >= LOWEST_CONFIDENCE and key in _answers:
        return SimpleNamespace(**{k: None if t is None else t.to(dev) for k, t in _answers[key][0].items()})
    image = Image.fromarray(rgb)
    if hasattr(net, "text_encoder"):
        embeds, mask = _words(net, proc, dev, dtype, prompt)
        pixels = proc(images=image, return_tensors="pt").to(dev, dtype)["pixel_values"]
        out = net(pixel_values=pixels, text_embeds=SimpleNamespace(pooler_output=embeds), attention_mask=mask)
    else:  # a stand-in without the parts (tests)
        out = net(**proc(images=image, text=prompt, return_tensors="pt").to(dev, dtype))
    _keep(key, out)
    if getattr(out, "pred_logits", None) is None:
        return out
    # only what the masks are made of: the rest (hidden states of every layer) is let go before that
    return SimpleNamespace(pred_logits=out.pred_logits, pred_boxes=out.pred_boxes, pred_masks=out.pred_masks,
                           presence_logits=out.presence_logits)


def _masks(post, out, confidence: float, mask_threshold: float, size: tuple, best_only: bool):
    """(bool masks at picture size, their scores) of the matches over the confidence, a few at a time. With
    best_only one at a time, the surest first (the earlier one on a tie)."""
    if getattr(out, "pred_logits", None) is None:  # a stand-in that only post-processes (tests)
        res = post(out, threshold=confidence, mask_threshold=mask_threshold, target_sizes=[size])[0]
        yield res["masks"].bool(), [float(s) for s in res["scores"]]
        return
    import torch

    scores = _scores(out)[0]
    order = (scores > confidence).nonzero()[:, 0]
    if best_only:
        order = order[torch.sort(scores[order], descending=True, stable=True).indices]
    at_once = 1 if best_only else MATCHES_AT_ONCE
    for i in range(0, len(order), at_once):
        ids = order[i:i + at_once]
        part = SimpleNamespace(pred_logits=out.pred_logits[:, ids], pred_boxes=out.pred_boxes[:, ids],
                               pred_masks=out.pred_masks[:, ids], presence_logits=out.presence_logits)
        # chosen above, so none is left out here
        yield (post(part, threshold=-1.0, mask_threshold=mask_threshold, target_sizes=[size])[0]["masks"].bool(),
               [float(s) for s in scores[ids]])


def _tight_boxes(masks) -> list:
    """The box (x0, y0, x1, y1) around each mask's pixels, None for an empty one."""
    rows, cols = masks.any(dim=2).cpu().numpy(), masks.any(dim=1).cpu().numpy()
    ends = [(np.flatnonzero(c), np.flatnonzero(r)) for r, c in zip(rows, cols)]
    return [(int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1) if len(x) else None for x, y in ends]


def _run(rgb: np.ndarray, prompt: str, confidence: float, mask_threshold: float, best_only: bool = False,
         each: bool = False) -> tuple[np.ndarray, list]:
    """(mask, scores) for find(), or (mask, matches) with `each`, for find_each()."""
    h, w = rgb.shape[:2]
    out = _answer(rgb, prompt.strip(), confidence)
    post = _load()[1].post_process_instance_segmentation
    union, kept = None, []
    for masks, found in _masks(post, out, confidence, mask_threshold, (h, w), best_only):
        # a match can come back with no pixel above the mask threshold: it isn't a match
        hits = [i for i, k in enumerate(masks.flatten(1).any(dim=1).tolist()) if k]
        if not hits:
            continue
        if best_only:
            best = max(hits, key=lambda i: found[i])
            return masks[best].cpu().numpy(), [found[best]]
        union = masks.any(dim=0) if union is None else union | masks.any(dim=0)
        if each:  # the box now: the masks aren't kept
            tight, shapes = _tight_boxes(masks), shapes_of(made_small(masks).cpu().numpy())
            kept += [Match(found[i], tight[i], shapes[i]) for i in hits]
        else:
            kept += [found[i] for i in hits]
    if union is None:
        return np.zeros((h, w), bool), []
    return union.cpu().numpy(), kept


def _search(img: np.ndarray, released: int | None, *settings) -> tuple[np.ndarray, list]:
    """_run() of a picture of any size and depth, with the model locked. `released`: see find()."""
    small = imageio.to_8bit(imageio.shrink(img, MASK_MAX_SIDE))
    if small.ndim == 2 or small.shape[2] == 1:
        rgb = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(small[:, :, :3], cv2.COLOR_BGR2RGB)
    # PyTorch is imported with the lock held: its first import takes seconds, and a release() then (Auto crop
    # closed straight after opening) found nothing to drop while the warm-up went on to load SAM and kept it.
    with _lock:
        try:
            if released is not None and released != _releases:
                return np.zeros(rgb.shape[:2], bool), []
            import torch

            if released is not None and released != _releases:  # released during the import: skip the load
                return np.zeros(rgb.shape[:2], bool), []
            with torch.inference_mode():
                return _run(rgb, *settings)
        finally:
            if _release_pending:
                _drop()


def find(img: np.ndarray, prompt: str, confidence: float = 0.5, mask_threshold: float = 0.5,
         best_only: bool = False, _released: int | None = None) -> tuple[np.ndarray, list[float]]:
    """Mask of what `prompt` describes in a BGR/BGRA/gray image (any depth).

    Returns (mask, scores): a bool mask at MASK_MAX_SIDE or smaller, the union of every match whose
    score is at least `confidence` (only the highest-scoring one with best_only), and the scores kept.
    An empty mask (and no scores) means nothing was found.
    _released is for warm_up(): the release count it was queued at; if release() was called since, nothing is
    run, with the lock held so a release() between the check and the lock can't be missed (empty result).
    """
    return _search(img, _released, prompt, confidence, mask_threshold, best_only)


def find_each(img: np.ndarray, prompt: str, confidence: float = 0.5, mask_threshold: float = 0.5,
              _released: int | None = None) -> tuple[np.ndarray, list[Match]]:
    """find() with every match on its own: (mask, matches), the same union mask and, in the same order as its scores,
    each match's score, the tight box around its own mask in the mask's pixels, and its shape made small. The masks
    themselves aren't kept.
    Both share the network's kept answers, so going from one to the other doesn't run it again."""
    return _search(img, _released, prompt, confidence, mask_threshold, False, True)


def warm_up_task():
    """warm_up() to hand to a thread pool now. It does nothing if release() comes before it starts (Auto crop
    closed again straight away), so it can't load SAM after the screen let it go."""
    released = _releases
    return lambda: warm_up(released)


def warm_up(released: int | None = None) -> None:
    """Load the model and run a tiny image, so the first preview doesn't pay the start-up cost."""
    if released is not None and released != _releases:
        return
    try:
        find(np.zeros((64, 64, 3), np.uint8), "object", _released=released)
    except Exception:  # noqa: BLE001 - the real call reports problems
        pass
