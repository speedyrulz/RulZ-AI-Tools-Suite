"""Guards for every test run: no test reaches a GPU by accident."""

import os

# Guard 1: unless the GPU tests are switched on, hide every card from this process before any
# test (or torch) can start CUDA. Also holds when someone runs plain `python -m pytest`.
if os.environ.get("POSEMATCH_GPU_TESTS") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest  # noqa: E402

_GUARDED = ("_nvidia_smi_csv", "_load_cuda_driver", "_driver_card_uuids")
_ENV_NAMES = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")


def _not_gpu(request) -> bool:
    return request.node.get_closest_marker("gpu") is None


@pytest.fixture(autouse=True)
def _no_real_gpu_helpers(request, monkeypatch):
    """Guard 2: the helpers of posematch.gpu that touch the real card raise in every test that
    is not marked `gpu`. A test that needs one puts its own stand-in over it with monkeypatch,
    so a test that forgets a stand-in fails loudly instead of reaching a real card."""
    if not _not_gpu(request):
        yield
        return
    from posematch import gpu

    def make(name):
        def blocked(*args, **kwargs):
            raise AssertionError(f"posematch.gpu.{name} was called without a test stand-in")

        return blocked

    for name in _GUARDED:
        monkeypatch.setattr(gpu, name, make(name))
    yield


@pytest.fixture(autouse=True)
def _no_default_data_dir(monkeypatch):
    """Guard 4: posematch.library.datadir.default_data_dir raises in every test, so a test that
    forgets `--data-dir` (or a data folder argument) fails loudly instead of reading or writing
    the real data folder under %LOCALAPPDATA%."""
    from posematch.library import datadir

    def blocked(*args, **kwargs):
        raise AssertionError(
            "posematch.library.datadir.default_data_dir was called without a test data folder"
        )

    monkeypatch.setattr(datadir, "default_data_dir", blocked)
    yield


@pytest.fixture(autouse=True)
def _restore_cuda_environment(request):
    """Guard 3: put CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER back after every non-gpu test.
    `use_only` writes os.environ directly, and monkeypatch.delenv(name, raising=False) on a
    variable that is not set records nothing, so monkeypatch alone would not undo it."""
    if not _not_gpu(request):
        yield
        return
    before = {name: os.environ.get(name) for name in _ENV_NAMES}
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _not_background(monkeypatch):
    """Claude's shell sets RULZ_BACKGROUND=1; the app's window tests expect the normal show/raise."""
    monkeypatch.delenv("RULZ_BACKGROUND", raising=False)
