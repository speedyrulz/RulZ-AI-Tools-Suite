"""AI JPEG artifact removal (the "Best quality" mode).

Uses FBCNN - "Towards Flexible Blind JPEG Artifacts Removal", Jiang et al., ICCV 2021
(https://github.com/jiaxi-jiang/FBCNN, Apache-2.0). The network below is a trimmed rebuild of
their models/network_fbcnn.py with identical layer names, so their released weights load as-is; the part that
guesses the quality (qf_pred) is left out, as the strength slider sets it here.
FBCNN takes a JPEG quality factor as a control: the lower it is, the more it cleans up; the
strength slider maps onto it.

PyTorch and the ~290 MB weights file are optional extras, set up from the app on first use.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import importlib.util
import sys
import threading
import warnings
from pathlib import Path

import numpy as np

from . import config

MODEL_URL = "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth"
MODEL_FILE = "fbcnn_color.pth"
MODEL_SIZE = 287755111
MODEL_SHA256 = "8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8"
TILE, OVERLAP = 768, 32  # both multiples of 8
MIN_TILE = 128
# Room to allow per tile pixel in half precision. A card measured ~900-1000 (~510 MB for a 768 tile) before the network
# let its skips go as it uses them, which frees ~110 of that; a lower value needs a new measurement on a card.
BYTES_PER_PIXEL = 1024

READY, NO_TORCH, NO_MODEL = "ready", "no_torch", "no_model"


class Cancelled(Exception):
    """Cancel was pressed while a picture was being cleaned up (raised between tiles)."""


def model_path() -> Path:
    return config.models_dir() / MODEL_FILE


def package_installed(module: str, dist: str | None = None) -> bool:
    """True when the package imports and pip finished installing it. Its metadata (dist-info) is unpacked
    last, so a setup cancelled halfway leaves a folder that would import but isn't counted: before, the app
    took a broken PyTorch for ready and never offered the setup again."""
    if importlib.util.find_spec(module) is None:
        return False
    try:  # None for a dist-info folder whose METADATA isn't written yet (newer Pythons: KeyError)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # "Implicit None ... will raise KeyErrors"
            return bool(importlib.metadata.version(dist or module))
    except (importlib.metadata.PackageNotFoundError, KeyError):
        return False


def torch_installed() -> bool:
    return package_installed("torch")


def has_size(path: Path, size: int) -> bool:
    """True when there is a file of this size; one that can't be looked at counts as not there."""
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def model_ok(path: Path | None = None) -> bool:
    return has_size(path or model_path(), MODEL_SIZE)


def status() -> str:
    if not torch_installed():
        return NO_TORCH
    if not model_ok():
        return NO_MODEL
    return READY


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_download(path: Path) -> bool:
    return model_ok(path) and sha256_of(path) == MODEL_SHA256


# ---- network ---------------------------------------------------------------------
def _build():
    import torch
    from torch import nn

    def res_conv(nc):
        # In place is safe: the ReLU's input is the first conv's own output, used nowhere else.
        return nn.Sequential(nn.Conv2d(nc, nc, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(nc, nc, 3, 1, 1))

    class ResBlock(nn.Module):
        def __init__(self, nc):
            super().__init__()
            self.res = res_conv(nc)

        def forward(self, x):
            return x + self.res(x)

    class QFAttention(nn.Module):
        def __init__(self, nc):
            super().__init__()
            self.res = res_conv(nc)

        def forward(self, x, gamma, beta):
            return x + gamma[..., None, None] * self.res(x) + beta[..., None, None]

    class FBCNN(nn.Module):
        def __init__(self, nc=(64, 128, 256, 512), nb=4):
            super().__init__()
            self.nb = nb
            self.m_head = nn.Conv2d(3, nc[0], 3, 1, 1)
            self.m_down1 = nn.Sequential(*[ResBlock(nc[0]) for _ in range(nb)], nn.Conv2d(nc[0], nc[1], 2, 2))
            self.m_down2 = nn.Sequential(*[ResBlock(nc[1]) for _ in range(nb)], nn.Conv2d(nc[1], nc[2], 2, 2))
            self.m_down3 = nn.Sequential(*[ResBlock(nc[2]) for _ in range(nb)], nn.Conv2d(nc[2], nc[3], 2, 2))
            self.m_body_encoder = nn.Sequential(*[ResBlock(nc[3]) for _ in range(nb)])
            self.m_body_decoder = nn.Sequential(*[ResBlock(nc[3]) for _ in range(nb)])
            self.m_up3 = nn.ModuleList([nn.ConvTranspose2d(nc[3], nc[2], 2, 2), *[QFAttention(nc[2]) for _ in range(nb)]])
            self.m_up2 = nn.ModuleList([nn.ConvTranspose2d(nc[2], nc[1], 2, 2), *[QFAttention(nc[1]) for _ in range(nb)]])
            self.m_up1 = nn.ModuleList([nn.ConvTranspose2d(nc[1], nc[0], 2, 2), *[QFAttention(nc[0]) for _ in range(nb)]])
            self.m_tail = nn.Conv2d(nc[0], 3, 3, 1, 1)
            self.qf_embed = nn.Sequential(
                nn.Linear(1, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
            )
            for i, n in ((3, nc[2]), (2, nc[1]), (1, nc[0])):
                setattr(self, f"to_gamma_{i}", nn.Sequential(nn.Linear(512, n), nn.Sigmoid()))
                setattr(self, f"to_beta_{i}", nn.Sequential(nn.Linear(512, n), nn.Tanh()))

        def forward(self, x, qf):
            # x: (1,3,H,W) RGB 0..1 with H, W multiples of 8; qf: (1,1) quality 0..1
            x1 = self.m_head(x)
            x2 = self.m_down1(x1)
            x3 = self.m_down2(x2)
            x4 = self.m_down3(x3)
            x = self.m_body_decoder(self.m_body_encoder(x4))
            emb = self.qf_embed(qf)
            # each skip is let go once it is added in: still held at full size, they made the memory peak
            skips = [x2, x3, x4]
            del x2, x3, x4
            for level in (3, 2, 1):
                up = getattr(self, f"m_up{level}")
                gamma = getattr(self, f"to_gamma_{level}")(emb)
                beta = getattr(self, f"to_beta_{level}")(emb)
                x = x + skips.pop()
                x = up[0](x)
                for blk in up[1:]:
                    x = blk(x, gamma, beta)
            x = x + x1
            del x1
            return self.m_tail(x)

    return torch, FBCNN


_model = None
_lock = threading.Lock()
_release_pending = False
_releases = 0  # how many times release() was called (see warm_up_task)


def pick_device(torch):
    """The graphics card to run on (the newest architecture, then the most memory), or the CPU without one."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best = max(range(torch.cuda.device_count()), key=lambda i: (
        torch.cuda.get_device_capability(i), torch.cuda.get_device_properties(i).total_memory))
    return torch.device(f"cuda:{best}")


def _load():
    global _model
    if _model is None:
        torch, FBCNN = _build()
        dev = pick_device(torch)
        # Built on the meta device and given the saved tensors as they are: no random start values to make and
        # then overwrite, and no copy (measured on a busy PC: 6 s of an 11.5 s load).
        with torch.device("meta"):
            net = FBCNN()
        # For a GPU the file is mapped, not read into memory of our own. On the CPU it is read: the network keeps the
        # tensors it is given, so a mapped file would stay open as long as the model.
        state = torch.load(model_path(), map_location="cpu", weights_only=True, mmap=dev.type == "cuda")
        for k in list(state):
            if k.startswith("qf_pred."):  # not built (see above): 19 M weights that were never used
                del state[k]
            elif dev.type == "cuda":
                # one tensor at a time, made half size on the GPU: on the CPU that took ~5.5 s, here 0.2 s
                state[k] = state[k].to(dev).half()
        net.load_state_dict(state, assign=True)
        del state
        net.eval().to(dev)
        if dev.type == "cuda":
            net.to(memory_format=torch.channels_last)  # ~1.3x faster half-precision convs (measured)
        _model = (net, dev)
    return _model


def free_gpu_memory() -> None:
    """Hand the GPU memory of a model that was just let go (or that failed to load) back to the system."""
    if "torch" not in sys.modules:
        return  # no model was ever made: a collection took 15 ms on the GUI thread, after every Save all
    gc.collect()
    # A release() while a warm-up is in its first `import torch` finds the module only half set up (no `cuda`
    # yet): nothing has reached the GPU then, so there is nothing to hand back.
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    try:
        if cuda is not None and cuda.is_available() and cuda.is_initialized():
            cuda.empty_cache()
    except AttributeError:
        pass


def _drop() -> None:
    """Forget the model and hand its GPU memory back (call with _lock held)."""
    global _model, _release_pending
    _model, _release_pending = None, False
    free_gpu_memory()


def release() -> None:
    """Unload the model to free its (GPU) memory; the next use loads it again. Never waits: while a picture
    is being cleaned up, the model is dropped as soon as that finishes."""
    global _release_pending, _releases
    _releases += 1
    if not _lock.acquire(blocking=False):
        _release_pending = True
        return
    try:
        _drop()
    finally:
        _lock.release()


def _tile_size(torch, dev) -> int:
    """Biggest tile (up to TILE) whose activations fit in the GPU memory that is free now."""
    if dev.type != "cuda":
        return TILE
    free = torch.cuda.mem_get_info(dev)[0]
    side = int((free * 0.5 / BYTES_PER_PIXEL) ** 0.5) // 64 * 64
    return max(MIN_TILE, min(TILE, side))


def _run(rgb: np.ndarray, damage: float, tile: int | None = None, cancel=None) -> np.ndarray:
    """cancel: a callable that returns True once Cancel was pressed, or None; checked before each tile, as one
    picture takes seconds on a GPU and minutes on the CPU."""
    import torch

    net, dev = _load()
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    qf = torch.tensor([[damage]], device=dev, dtype=dtype)
    h, w = rgb.shape[:2]
    out = np.empty(rgb.shape, np.float32)
    tile = tile or _tile_size(torch, dev)
    step = tile - 2 * OVERLAP
    # Every tile starts on the 8x8 grid, so JPEG blocks line up. Neighbours share 2 * OVERLAP pixels and each gives up
    # OVERLAP of them; at the picture's own edges there is nothing to share, so a picture that fits in a tile is one.
    for y0 in range(0, max(1, h - 2 * OVERLAP), step):
        for x0 in range(0, max(1, w - 2 * OVERLAP), step):
            if cancel is not None and cancel():
                raise Cancelled()
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            t_ = rgb[y0:y1, x0:x1]
            if t_.dtype.kind == "u":  # whole numbers are scaled here, a tile at a time, not as a whole float picture
                t_ = t_.astype(np.float32) / np.float32(np.iinfo(t_.dtype).max)
            th, tw = t_.shape[:2]
            ph, pw = -th % 8, -tw % 8
            if ph or pw:
                t_ = np.pad(t_, ((0, ph), (0, pw), (0, 0)), mode="edge")
            t = torch.from_numpy(np.ascontiguousarray(t_.transpose(2, 0, 1)))[None].to(dev, dtype)
            if dev.type == "cuda":
                t = t.contiguous(memory_format=torch.channels_last)
            res = net(t, qf)[0, :, :th, :tw].float().clamp_(0, 1).cpu().numpy().transpose(1, 2, 0)
            cy0, cx0 = y0 + OVERLAP if y0 else 0, x0 + OVERLAP if x0 else 0
            cy1, cx1 = y1 if y1 == h else y1 - OVERLAP, x1 if x1 == w else x1 - OVERLAP
            out[cy0:cy1, cx0:cx1] = res[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return out


def remove_artifacts(rgb: np.ndarray, strength: float, _released: int | None = None, *,
                     cancel=None) -> np.ndarray | None:
    """rgb: HxWx3, float32 in 0..1, or uint8 / uint16. Returns a new float32 image in 0..1, cleaned, same shape.
    cancel: a callable that returns True once Cancel was pressed (Save all, Crop), or None; then Cancelled is
    raised before the next tile.
    _released is for warm_up(): the release count it was queued at; if release() was called since, nothing is run
    (None comes back). It is checked with the lock held, so a release() between the check and the lock can't be missed."""
    # FBCNN control = 1 - JPEG quality: higher cleans harder. 100 treats it like a quality-10 JPEG.
    damage = 0.9 * min(max(strength, 0.0), 100.0) / 100.0
    # PyTorch is imported with the lock held, so a release() during its slow first import (Best quality
    # switched off right after being picked) waits for this run instead of being missed by the warm-up.
    with _lock:
        try:
            if _released is not None and _released != _releases:
                return None
            import torch

            if _released is not None and _released != _releases:  # released during the import: skip the load
                return None
            with torch.inference_mode():
                tile = None
                while True:
                    try:
                        return _run(rgb, damage, tile, cancel)
                    except torch.cuda.OutOfMemoryError:
                        if _model is None:  # not even the model fits
                            raise
                        # something else took the memory meanwhile: try again with smaller tiles
                        tile = (tile or _tile_size(torch, _model[1])) // 2 // 8 * 8
                        if tile < MIN_TILE:
                            raise
                    torch.cuda.empty_cache()  # out here the failed attempt's tensors are gone
        finally:
            if _release_pending:
                _drop()


def device() -> str | None:
    """Device type of the model in memory ('cuda' or 'cpu'), None when none is loaded."""
    model = _model
    return None if model is None else model[1].type


def warm_up_task():
    """warm_up() to hand to a thread pool now. It does nothing if release() comes before it starts (Best
    quality switched off again straight away), so it can't load the model after it was let go."""
    released = _releases
    return lambda: warm_up(released)


def warm_up(released: int | None = None) -> None:
    """Load the model and run a tiny image so the first real preview doesn't pay the start-up cost."""
    if released is not None and released != _releases:
        return
    try:
        remove_artifacts(np.zeros((64, 64, 3), np.float32), 50, released)
    except Exception:  # noqa: BLE001 - the real call reports problems
        pass
