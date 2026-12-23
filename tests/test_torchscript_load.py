"""TorchScript files open with and without torch.jit.load (gone since PyTorch 2.16), for SSCD and NLF alike."""
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rulztrainer import bodyshape, copycheck
from rulztrainer.torchscript import load_torchscript


class Twice(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2.0]))

    def forward(self, x):
        return x * self.weight


@pytest.fixture
def script(tmp_path):
    from torch.jit._script import script as compile_script  # (torch.jit.script went the same way)

    p = tmp_path / "sscd" / copycheck.SSCD_URL.rsplit("/", 1)[-1]
    p.parent.mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compile_script(Twice()).save(str(p))
    return p


@pytest.fixture(params=["with torch.jit.load", "without"])
def either_torch(request, monkeypatch):
    if request.param == "without":
        monkeypatch.delattr(torch.jit, "load", raising=False)


def test_a_file_opens_on_both(script, either_torch):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        m = load_torchscript(script)
    assert not m.training and m(torch.tensor([3.0])).item() == 6.0


def test_the_copy_check_opens_its_model(script, either_torch):
    c = copycheck.CopyChecker(script.parents[1], "cpu")
    c._load()
    assert c.model(torch.tensor([1.5])).item() == 3.0


def test_the_body_shape_opens_its_model(script, either_torch, monkeypatch):
    monkeypatch.setitem(sys.modules, "torchvision", SimpleNamespace())
    monkeypatch.setattr(bodyshape, "find_nlf", lambda *a: script)
    opened = []

    def load(path, device="cpu"):
        opened.append((load_torchscript(path, device), device))
        return SimpleNamespace(body_models=SimpleNamespace(smplx=SimpleNamespace(weights=torch.eye(3))))

    monkeypatch.setattr("rulztrainer.torchscript.load_torchscript", load)
    s = bodyshape.SMPLXScorer(str(script), device="cpu")
    assert len(opened) == 1 and opened[0][1] == "cpu" and np.array_equal(s.parts, [0, 1, 2])


def test_a_torch_without_either_says_what_to_do(script, monkeypatch):
    monkeypatch.delattr(torch.jit, "load", raising=False)
    monkeypatch.setitem(sys.modules, "torch.jit._serialization", None)
    with pytest.raises(RuntimeError, match="install PyTorch 2.16 or older"):
        load_torchscript(script)
