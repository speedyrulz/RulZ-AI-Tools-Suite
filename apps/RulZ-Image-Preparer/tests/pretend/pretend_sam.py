"""A pretend SAM for the tests of the job command (tests/test_jobs.py): "what the words describe" is a pure red area.
The test program puts this folder on PYTHONPATH, so `sitecustomize` installs it in the command's own process; the
command itself is the shipped one, started with -m. Nothing here is ever on the path of an installed app.

Environment: PRETEND_SAM_LOG (a file; every search adds a line "pid prompt hash"), PRETEND_SAM_DELAY (seconds a search
takes), PRETEND_SAM_STATE: ready (default), no_torch, no_model, cpu_build (PyTorch without CUDA files), no_cuda
(PyTorch finds no card)."""
import hashlib
import os
import time

import numpy as np


def find(img, prompt, confidence=0.5, mask_threshold=0.5, best_only=False, _released=None):
    log = os.environ.get("PRETEND_SAM_LOG")
    if log:
        digest = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()[:12]
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {prompt} {digest}\n")
    time.sleep(float(os.environ.get("PRETEND_SAM_DELAY", "0")))
    red = (img[..., 2] > 200) & (img[..., 1] < 60) & (img[..., 0] < 60)  # BGR
    if not red.any():
        return np.zeros(img.shape[:2], bool), []
    return red, [0.9]


def install():
    from rulz import ai_mask

    state = os.environ.get("PRETEND_SAM_STATE", "ready")
    ai_mask.find = find
    ai_mask.load = lambda: None
    ai_mask.torch_installed = lambda: state != "no_torch"
    ai_mask.libs_installed = lambda: True
    ai_mask.files_left = lambda: [("model.safetensors", 1, "")] if state == "no_model" else []
    ai_mask.cuda_build = lambda: state != "cpu_build"
    ai_mask.cuda_ready = lambda: state != "no_cuda"
