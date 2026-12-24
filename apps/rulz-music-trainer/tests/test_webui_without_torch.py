"""The WebUI starts and draws its pages without importing torch (seconds and a few hundred MB). Each check runs in a
fresh interpreter: the other tests have torch loaded."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]

START = """
import sys
sys.path[:0] = [{app!r}, {vast!r}]
def clean(where):
    heavy = [m for m in ("torch", "transformers", "librosa") if m in sys.modules]
    assert not heavy, (where, heavy)
"""


def run(code: str, tmp_path: Path, **env) -> str:
    start = START.format(app=str(APP), vast=str(APP / "scripts" / "vast"))
    done = subprocess.run([sys.executable, "-c", start + code], capture_output=True, text=True, timeout=300,
                          cwd=str(tmp_path), env={**os.environ, "RULZMUSIC_APP_DIR": str(tmp_path), **env})
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def test_the_webui_its_pages_and_the_config_checks_do_not_import_torch(tmp_path):
    pytest.importorskip("nicegui")
    run("""
import rulzmusic.webui.app as app
clean("import")
app.register_pages()
clean("pages")
from rulzmusic.webui import license_dialog, runconfig
assert license_dialog.license_info()["notice_text"]
assert runconfig.sa3_variants()
for family in runconfig.FAMILIES:
    form = runconfig.form_defaults("out", "songs")
    form["family"] = family
    runconfig.validate(form)
    clean(family)
import music_plan
music_plan.plan_send({"family": "acestep15", "dataset": "songs", "output_dir": "output/a"}, ".", None)
clean("music_plan")
""", tmp_path)


@pytest.mark.parametrize("module", ["prepare", "prep.health", "race_plan", "estimate", "probes", "publish", "tryit", "lorafile", "renderhelper",
                                    "runfolder", "resume", "webui.runqueue", "webui.formstore", "webui.bulkedit",
                                    "runreport", "status",
                                    "webui.knockout"])
def test_jobs_that_may_not_need_torch_do_not_import_it(tmp_path, module):
    run(f"import rulzmusic.{module}\nclean({module!r})\n", tmp_path)


def test_keep_does_not_load_the_training_code(tmp_path):
    run("""
import rulzmusic.export_checkpoint
loaded = [m for m in ("rulzmusic.train", "rulzmusic.families.acestep15.stage", "rulzmusic.common.quant") if m in sys.modules]
assert not loaded, loaded
""", tmp_path)


def test_names_loaded_on_first_use_are_the_same_objects():
    from rulzmusic import core, families, runsettings, train

    for package in (core, *(__import__(f"rulzmusic.families.{f}", fromlist=["x"]) for f in
                            ("acestep15", "stableaudio3", "yue2", "heartmula"))):
        for name in package.__all__:
            assert getattr(package, name) is not None
        with pytest.raises(AttributeError, match="no attribute 'nothing'"):
            package.nothing
    assert families.FAMILIES is not None
    assert train.RunConfig is runsettings.RunConfig and train.scan_dataset is runsettings.scan_dataset


@pytest.mark.parametrize("torch_module, says", [
    ("raise ImportError('broken')\n", None),
    ("class cuda:\n    is_available = staticmethod(lambda: False)\n", None),
    ("class cuda:\n    is_available = staticmethod(lambda: True)\n"
     "    @staticmethod\n    def get_device_properties(i):\n        class P:\n"
     "            name, total_memory = 'Card', 16 * 1024 ** 3\n        return P\n", {"name": "Card", "gb": 16.0}),
])
def test_the_gpu_probe_answers_none_without_a_gpu_or_a_working_torch(tmp_path, torch_module, says):
    from rulzmusic.webui import state

    (tmp_path / "torch.py").write_text(torch_module, encoding="utf-8")
    done = subprocess.run([sys.executable, "-c", state._GPU_PROBE], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=True)
    assert json.loads(done.stdout) == says


def test_no_gpu_in_the_child_does_not_ask_nvidia_smi(monkeypatch):
    from types import SimpleNamespace

    from rulzmusic.webui import state

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(state.shutil, "which", lambda name: pytest.fail("nvidia-smi must not be asked"))
    monkeypatch.setattr(state.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="null\n"))
    assert state.detect_gpu() is None
