"""Regression tests for the core audit findings B1-B5."""
from __future__ import annotations

import json
from unittest import mock

import pytest
from PySide6.QtWidgets import QApplication

from rulz_comfy_launcher import command, gpus, model, wsl
from rulz_comfy_launcher.model import GPU_SELECT, ConfigStore, GpuRef, Profile
from rulz_comfy_launcher.options import Catalog, OptionSpec

_APP = None


# -- B1: unreadable config that cannot be moved aside is never overwritten ----
def test_b1_save_does_not_overwrite_unreadable_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"profiles": []}', encoding="utf-8")
    store = ConfigStore(path)
    with mock.patch.object(type(path), "read_text", side_effect=PermissionError("locked")), \
            mock.patch.object(model.os, "replace", side_effect=PermissionError("locked")):
        store.load()
    assert "not be saved" in store.load_error
    with mock.patch.object(model.os, "replace", side_effect=PermissionError("locked")):
        with pytest.raises(OSError, match="not overwritten"):
            store.save()
    assert path.read_text(encoding="utf-8") == '{"profiles": []}'
    # Once the file can be set aside, saving works and the old file is kept.
    store.save()
    assert json.loads(path.read_text(encoding="utf-8"))["profiles"]
    assert list(tmp_path.glob("config.unreadable-*.json"))


# -- B2: valid JSON of the wrong shape ----------------------------------------
@pytest.mark.parametrize("bad", [42, "text", {"a": 1}, None])
def test_b2_wrong_profiles_shape(tmp_path, bad):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"profiles": bad}), encoding="utf-8")
    store = ConfigStore(path)
    store.load()
    assert len(store.profiles) == 1
    assert "could not be read" in store.load_error
    assert list(tmp_path.glob("config.unreadable-*.json"))


# -- B3: BOM in wsl.exe output -------------------------------------------------
def test_b3_decode_strips_bom():
    BOM = chr(0xFEFF)
    data = (BOM + "Ubuntu\r\nDebian\r\n").encode("utf-16-le")
    assert wsl.parse_distros(wsl.decode(data)) == ["Ubuntu", "Debian"]
    assert wsl.parse_distros(BOM + "Ubuntu\n") == ["Ubuntu"]


# -- B4: GpuMonitor does not wait for the process on the UI thread -------------
def test_b4_start_does_not_wait_for_started():
    global _APP
    _APP = QApplication.instance() or QApplication([])   # kept alive for later tests
    job = mock.Mock()
    with mock.patch.object(gpus, "find_nvidia_smi", return_value="nvidia-smi"), \
            mock.patch.object(gpus, "QProcess") as qprocess:
        proc = qprocess.return_value
        proc.processId.return_value = 1234
        monitor = gpus.GpuMonitor(job=job)
        monitor.start()
        assert not proc.waitForStarted.called
        slot = proc.started.connect.call_args.args[0]
        slot()
        job.assign.assert_called_once_with(1234)
        monitor._proc = None   # nothing real to stop


# -- B5: several GPUs with an int-typed --cuda-device --------------------------
def _profile_with_gpus(n):
    profile = Profile()
    profile.gpu_mode = GPU_SELECT
    profile.gpus = [GpuRef(f"GPU-{i}") for i in range(n)]
    return profile


def _catalog(type_):
    return Catalog(options=[OptionSpec(name="--cuda-device", kind="value", type=type_)])


def _errors(profile, catalog):
    return [i for i in command.validate(profile, catalog) if i.level == "error"
            and "--cuda-device" in i.message]


def test_b5_int_cuda_device_with_several_gpus_is_an_error():
    assert _errors(_profile_with_gpus(2), _catalog("int"))
    assert not _errors(_profile_with_gpus(1), _catalog("int"))
    assert not _errors(_profile_with_gpus(2), _catalog("str"))
    assert not _errors(_profile_with_gpus(2), Catalog())
