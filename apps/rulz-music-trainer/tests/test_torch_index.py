"""scripts/torch_index.py: the PyTorch build the installers take for the NVIDIA driver."""
import importlib.util
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("music_torch_index", APP / "scripts" / "torch_index.py")
torch_index = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(torch_index)


# "CUDA UMD Version" is the label newer drivers print. It comes from OneTrainer's fix (its commit cb08c51), not from a
# real driver's output.
@pytest.mark.parametrize("smi, driver", [
    ("| NVIDIA-SMI 576.80   Driver Version: 576.80   CUDA Version: 12.9 |", (12, 9)),
    ("CUDA Version: 12.9", (12, 9)),
    ("CUDA UMD Version: 13.2", (13, 2)),
    ("| CUDA UMD Version: 12.6 |", (12, 6)),
    ("no header here", None),
    ("", None),
])
def test_driver_cuda_reads_both_labels(smi, driver):
    assert torch_index.driver_cuda(smi) == driver


@pytest.mark.parametrize("smi, default, build, warns", [
    ("CUDA Version: 13.0", "cu130", "cu130", False),
    ("CUDA UMD Version: 13.2", "cu130", "cu130", False),
    ("CUDA UMD Version: 13.2", "cu128", "cu128", False),  # never newer than the default
    ("CUDA Version: 12.9", "cu130", "cu128", True),
    ("CUDA UMD Version: 12.9", "cu130", "cu128", True),
    ("CUDA Version: 12.4", "cu130", "cu126", True),  # older than any build: the oldest, with a warning
    ("", "cu128", "cu128", False),
])
def test_the_build_follows_the_driver(monkeypatch, capsys, smi, default, build, warns):
    monkeypatch.setattr(torch_index, "smi_output", lambda: smi)
    assert torch_index.main(["--default", default]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == torch_index.BASE + build
    assert bool(err) is warns
