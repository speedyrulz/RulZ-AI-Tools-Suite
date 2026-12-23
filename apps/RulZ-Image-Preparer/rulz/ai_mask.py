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
from .ai_jpeg import free_gpu_memory, package_installed, pick_device, sha256_of

REPO = "unsloth/sam3.1"
REVISION = "cd3538905f98152ba184d2791fc5aa5d06e2ae45"
# (file, size in bytes, sha256 or "" for small files only checked by size)
FILES = [
    ("config.json", 6517, ""),
    ("processor_config.json", 613, ""),
    ("special_tokens_map.json", 588, ""),
    ("tokenizer_config.json", 799, ""),
    ("tokenizer.json", 3642073, ""),
    ("vocab.json", 862328, ""),
    ("merges.txt", 524619, ""),
    ("LICENSE", 7352, ""),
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
    path = config.models_dir() / "sam3.1"
    path.mkdir(parents=True, exist_ok=True)
    return path


def torch_installed() -> bool:
    return package_installed("torch")


def libs_installed() -> bool:
    return all(package_installed(module, dist) for module, dist in LIBS.items())


def missing_files() -> list[tuple[str, int, str]]:
    model_dir()  # made here: the download writes into it
    return files_left()


def files_left() -> list[tuple[str, int, str]]:
    """missing_files() without making the folders: for a check, which writes nothing."""
    d = config.data_path() / "models" / "sam3.1"
    return [f for f in FILES if not ((d / f[0]).is_file() and (d / f[0]).stat().st_size == f[1])]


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
    if missing_files():
        return NO_MODEL
    return READY


def verify_download(path: Path, size: int, sha256: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    return not sha256 or sha256_of(path) == sha256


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


def _load():
    global _model
    if _model is None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        dev = pick_device(torch)
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        net = Sam3Model.from_pretrained(str(model_dir()), dtype=dtype).to(dev).eval()
        proc = Sam3Processor.from_pretrained(str(model_dir()))
        _model = (net, proc, dev, dtype)
    return _model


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


def _keep(key, out) -> None:
    """Remember the network's answer: only the matches some setting can still show, as all 200 take 33 MB."""
    if not ANSWERS_MAX_BYTES or getattr(out, "pred_logits", None) is None:
        return
    scores = out.pred_logits.sigmoid()  # scored as post_process_instance_segmentation does
    if out.presence_logits is not None:
        scores = scores * out.presence_logits.sigmoid()
    sure = scores[0] > LOWEST_CONFIDENCE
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
    out = net(**proc(images=Image.fromarray(rgb), text=prompt, return_tensors="pt").to(dev, dtype))
    _keep(key, out)
    return out


def _run(rgb: np.ndarray, prompt: str, confidence: float, mask_threshold: float,
         best_only: bool) -> tuple[np.ndarray, list[float]]:
    h, w = rgb.shape[:2]
    out = _answer(rgb, prompt.strip(), confidence)
    res = _load()[1].post_process_instance_segmentation(
        out, threshold=confidence, mask_threshold=mask_threshold, target_sizes=[(h, w)])[0]
    masks = res["masks"].bool()
    scores = [float(s) for s in res["scores"]]
    # a match can come back with no pixel above the mask threshold: it isn't a match
    if len(scores):
        nonempty = masks.flatten(1).any(dim=1).tolist()
        masks = masks[[i for i, k in enumerate(nonempty) if k]]
        scores = [s for s, k in zip(scores, nonempty) if k]
    if best_only and scores:
        keep = int(np.argmax(scores))
        masks, scores = masks[keep:keep + 1], [scores[keep]]
    if not scores:
        return np.zeros((h, w), bool), []
    return masks.any(dim=0).cpu().numpy(), scores


def find(img: np.ndarray, prompt: str, confidence: float = 0.5, mask_threshold: float = 0.5,
         best_only: bool = False, _released: int | None = None) -> tuple[np.ndarray, list[float]]:
    """Mask of what `prompt` describes in a BGR/BGRA/gray image (any depth).

    Returns (mask, scores): a bool mask at MASK_MAX_SIDE or smaller, the union of every match whose
    score is at least `confidence` (only the highest-scoring one with best_only), and the scores kept.
    An empty mask (and no scores) means nothing was found.
    _released is for warm_up(): the release count it was queued at; if release() was called since, nothing is
    run, with the lock held so a release() between the check and the lock can't be missed (empty result).
    """
    small = imageio.to_8bit(imageio.shrink(img, MASK_MAX_SIDE))
    if small.ndim == 2 or small.shape[2] == 1:
        rgb = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(small[:, :, :3], cv2.COLOR_BGR2RGB)
    # PyTorch is imported with the lock held: its first import takes seconds, and a release() then (Auto crop
    # closed straight after opening) found nothing to drop while the warm-up went on to load SAM and kept it.
    with _lock:
        try:
            if _released is not None and _released != _releases:
                return np.zeros(rgb.shape[:2], bool), []
            import torch

            if _released is not None and _released != _releases:  # released during the import: skip the load
                return np.zeros(rgb.shape[:2], bool), []
            with torch.inference_mode():
                return _run(rgb, prompt, confidence, mask_threshold, best_only)
        finally:
            if _release_pending:
                _drop()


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
