"""Open a TorchScript file (SSCD's copy detector, NLF's body shape) on every PyTorch the trainer runs on. PyTorch 2.16
took torch.jit.load away and kept the function itself in torch.jit._serialization; both files exist as TorchScript only."""
from __future__ import annotations

import warnings


def load_torchscript(path, device: str = "cpu"):
    """The file's module on `device`, in eval mode."""
    import torch

    load = getattr(torch.jit, "load", None)
    if load is None:
        try:
            from torch.jit._serialization import load
        except ImportError as e:
            raise RuntimeError(f"PyTorch {torch.__version__} can no longer open TorchScript files such as {path}; "
                               "install PyTorch 2.16 or older") from e
    with warnings.catch_warnings():  # deprecated in favour of torch.export, which cannot read these files
        warnings.simplefilter("ignore", FutureWarning)
        return load(str(path), map_location=device).eval()
