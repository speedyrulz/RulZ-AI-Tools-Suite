"""What the WebUI loads and does before its page answers. Nothing here is timed: the tests look at which modules an
import brought in, how often a route is built, and how often the garbage collector ran."""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def fresh(code: str, cwd, **env) -> dict:
    """What `code` prints as its last line (JSON), in a Python process of its own."""
    done = subprocess.run([sys.executable, "-c", f"import json, sys; sys.path.insert(0, {str(ROOT)!r})\n" + code],
                          cwd=str(cwd), capture_output=True, text=True, timeout=300,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1", **env})
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- PyTorch: loaded while the page already answers


def test_the_webui_and_its_routes_load_no_pytorch(tmp_path):
    out = fresh("import webui\n"
                "from nicegui import app\n"
                "from rulztrainer.app import api\n"
                "api.mount(app, webui.new_ui_hooks(), classic='/classic')\n"
                "heavy = [m for m in ('torch', 'safetensors.torch', 'huggingface_hub.hf_api') if m in sys.modules]\n"
                "from rulztrainer.config import TrainConfig\n"
                "arch = webui.get_arch(TrainConfig())\n"
                "from rulztrainer import archs\n"
                "same = arch is archs.get_arch(TrainConfig()) and webui.wizard_guide.get_arch is webui.get_arch\n"
                "print(json.dumps({'heavy': heavy, 'same': same, 'after': 'torch' in sys.modules}))\n", tmp_path)
    assert out == {"heavy": [], "same": True, "after": True}


def test_the_runs_list_needs_no_pytorch(tmp_path):
    """The records of every family, listed (and their live revision) in a process that has not loaded it."""
    history = tmp_path / "history"
    history.mkdir()
    from rulztrainer.archs import ARCH_NAMES, arch_by_name

    for i, family in enumerate([*ARCH_NAMES, ""]):
        record = {"version": 1, "id": f"run{i}-2026", "job": f"run{i}", "arch": family, "state": "finished", "step": 5,
                  "total": 5, "started": 1.0 + i, "updated": 9.0, "config": {}, "identity": {}, "probes": {},
                  "job_dir": str(tmp_path / f"run{i}")}
        (history / f"run{i}-2026.json").write_text(json.dumps(record), encoding="utf-8")
    out = fresh("from pathlib import Path\n"
                "import webui\n"
                "from fastapi import FastAPI\n"
                "from fastapi.testclient import TestClient\n"
                "from rulztrainer.app import api\n"
                "h = webui.new_ui_hooks()\n"
                f"h.history_root = lambda: Path({str(history)!r})\n"
                "h.runs_folders = lambda: []\n"
                "app = FastAPI()\n"
                "ui = api.mount(app, h, names={'testserver'})\n"
                "rows = TestClient(app).get('/api/v1/runs').json()['runs']\n"
                "rev = ui.cache.compute['runs']()['rev']\n"
                "print(json.dumps({'models': {r['job']: r['model'] for r in rows}, 'rev': bool(rev),\n"
                "                  'torch': 'torch' in sys.modules}))\n", tmp_path)
    assert out["torch"] is False and out["rev"]
    for i, family in enumerate(ARCH_NAMES):
        assert out["models"][f"run{i}"] == arch_by_name(family).label


def test_every_familys_name_is_its_models_label():
    from rulztrainer import capabilities
    from rulztrainer.archs import ARCH_NAMES, arch_by_name

    assert capabilities._NAMES == {f: arch_by_name(f).label for f in ARCH_NAMES}
    assert capabilities.display_name("no_such_family") == "no_such_family" and capabilities.display_name("") == ""


def test_the_moved_names_are_the_same_ones():
    import webui

    from rulztrainer import dataset, pictures

    assert webui.dataset_skipped is dataset.skipped is pictures.skipped
    assert webui.SKIP_DIRS is dataset.SKIP_DIRS


def test_saved_tensors_are_written_as_before(tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    from rulztrainer import atomic

    tensors = {"a": torch.arange(6.0).reshape(2, 3), "ü": torch.ones(1, dtype=torch.int8)}
    atomic.save_safetensors(tensors, tmp_path / "new.safetensors", {"name": "Zoë"})
    save_file(tensors, str(tmp_path / "plain.safetensors"), metadata={"name": "Zoë"})
    assert set(load_file(str(tmp_path / "new.safetensors"))) == set(tensors)
    # (the header lists the tensors in no fixed order)
    assert (tmp_path / "new.safetensors").stat().st_size == (tmp_path / "plain.safetensors").stat().st_size
    atomic.save_safetensors({}, tmp_path / "empty.safetensors")
    assert load_file(str(tmp_path / "empty.safetensors")) == {}


@pytest.fixture
def loader(monkeypatch):
    import webui
    from rulztrainer import compiling

    seen = {"asked": [], "ended": 0, "LAZY": compiling.LAZY}
    monkeypatch.setattr(compiling, "LAZY", False)
    monkeypatch.setattr(webui, "LOAD_ERROR", [])
    monkeypatch.setattr(webui, "adapter_extra_gb", lambda cfg: seen["asked"].append((cfg.job_name, compiling.LAZY)))
    monkeypatch.setattr(webui, "app", types.SimpleNamespace(shutdown=lambda: seen.update(ended=seen["ended"] + 1)))
    yield webui, seen
    gc.enable()


def test_the_loader_counts_without_torch_compile_and_wakes_the_collector(loader):
    webui, seen = loader
    gc.disable()
    webui.load_model_code()
    assert gc.isenabled() and seen["ended"] == 0 and webui.LOAD_ERROR == []
    assert [lazy for _, lazy in seen["asked"]] == [True]


def test_a_broken_pytorch_still_ends_the_webui_with_its_error(loader, monkeypatch):
    webui, seen = loader
    monkeypatch.setitem(sys.modules, "rulztrainer.compiling", None)  # (importing it raises ImportError)
    monkeypatch.delattr("rulztrainer.compiling", raising=False)
    gc.disable()
    webui.load_model_code()
    assert gc.isenabled() and seen["ended"] == 1 and seen["asked"] == []
    assert len(webui.LOAD_ERROR) == 1 and isinstance(webui.LOAD_ERROR[0], ImportError)


def test_python_waits_for_the_loader_before_it_ends(tmp_path):
    """Ending while a thread is inside PyTorch crashes Python (a WebUI quit in its first seconds). PyTorch cleans up at
    the end of Python too, and the loader must be done before that."""
    out = fresh("import atexit, time, webui\n"
                "ran = []\n"
                "def load():\n"
                "    atexit.register(lambda: (ran.append('cleaned up'), print(json.dumps(ran))))\n"
                "    time.sleep(1)\n"
                "    ran.append('loaded')\n"
                "webui.load_model_code = load\n"
                "webui.start_model_code()\n"
                "time.sleep(0.2)\n", tmp_path)
    assert out == ["loaded", "cleaned up"]


def test_a_module_another_thread_still_imports_is_waited_for(monkeypatch):
    from rulztrainer import archs, latechecks

    half = types.ModuleType("rulztrainer.archs")
    half.__spec__ = types.SimpleNamespace(_initializing=True)
    monkeypatch.setitem(sys.modules, "rulztrainer.archs", half)
    assert latechecks._archs(None) is archs  # (`from . import archs`: the package's own, whole)
    monkeypatch.setitem(sys.modules, "rulztrainer.archs", archs)
    assert latechecks._archs(0) is archs


def test_the_face_model_waits_for_pytorch(tmp_path):
    """onnxruntime's CUDA provider needs the CUDA libraries PyTorch loads, also for a preview pressed while the WebUI
    still loads it: PyTorch comes before anything of onnxruntime, as it always did (stand-ins for the two)."""
    out = fresh("import types\n"
                "seen = []\n"
                "class FaceAnalysis:\n"
                "    def __init__(self, name, providers, allowed_modules): seen.append('torch' in sys.modules)\n"
                "    def prepare(self, ctx_id, det_size): pass\n"
                "from importlib.machinery import ModuleSpec\n"
                "class Onnxruntime:\n"
                "    def find_spec(self, name, path=None, target=None):\n"
                "        return ModuleSpec(name, self) if name == 'onnxruntime' else None\n"
                "    def create_module(self, spec): seen.append('torch' in sys.modules)\n"
                "    def exec_module(self, module): pass\n"
                "sys.meta_path.insert(0, Onnxruntime())\n"
                "for name in ('insightface', 'insightface.app'):\n"
                "    sys.modules[name] = types.ModuleType(name)\n"
                "sys.modules['insightface'].app = sys.modules['insightface.app']\n"
                "sys.modules['insightface.app'].FaceAnalysis = FaceAnalysis\n"
                "from rulztrainer import downloads, facesim\n"
                "downloads.ensure_insightface_pack = lambda *a, **k: None\n"
                "before = 'torch' in sys.modules\n"
                "facesim.FaceScorer('cuda')\n"
                "print(json.dumps([before, seen]))\n", tmp_path)
    assert out == [False, [True, True]]


# ---------------------------------------------------------------- the garbage collector


def test_no_full_collection_runs_while_the_modules_load(tmp_path):
    code = ("import gc\n"
            "full = []\n"
            "gc.callbacks.append(lambda phase, info: phase == 'start' and full.append(info['generation']))\n"
            "{before}import webui\n"
            "print(json.dumps([full.count(2), gc.isenabled()]))\n")
    assert fresh(code.format(before=""), tmp_path) == [0, True]
    assert fresh(code.format(before="gc.disable(); "), tmp_path)[1] is False  # (left as it was found)


# ---------------------------------------------------------------- the routes: each built once


def mounted(tmp_path):
    from fastapi import FastAPI

    from rulztrainer.app import api, jobs

    app = FastAPI()
    api.mount(app, api.Hooks(job=jobs.JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path),
              dist_dir=tmp_path, names={"testserver"})
    return app


def test_every_route_is_built_once(tmp_path, monkeypatch):
    from fastapi.routing import APIRoute

    built, real = [], APIRoute.__init__
    monkeypatch.setattr(APIRoute, "__init__",
                        lambda self, path, *a, **k: (built.append((path, tuple(sorted(k.get("methods") or ())))),
                                                     real(self, path, *a, **k))[1])
    app = mounted(tmp_path)
    ours = [r for r in built if r[0] == "/app" or r[0].startswith(("/app/", "/api/v1/"))]
    assert len(ours) > 100 and len(ours) == len(set(ours)) == len(built)
    # (a router included whole is one entry, worked out again whenever the app's routes change)
    assert not [r for r in app.routes if hasattr(r, "original_router")]


def test_the_routes_keep_their_checks_and_their_order(tmp_path):
    from fastapi.testclient import TestClient

    c = TestClient(mounted(tmp_path))
    assert c.get("/api/v1/state").status_code == 200
    r = c.get("/api/v1/nothing/here")
    assert (r.status_code, r.json()["error"]) == (404, "not_found")
    assert c.get("/api/v1/state", headers={"host": "evil.example"}).json()["error"] == "host"
    assert c.get("/app/train", headers={"host": "evil.example"}).status_code == 403
    for method in ("post", "put", "patch", "delete"):
        assert getattr(c, method)("/api/v1/draft").json()["error"] == "token"
    r = c.get("/api/v1/runs/fleet:31337-elena/maps")
    assert (r.status_code, r.json()["error"]) == (404, "run")


# ---------------------------------------------------------------- huggingface_hub: with the first upload


def test_the_model_card_names_of_the_hub(monkeypatch):
    import huggingface_hub

    from rulztrainer import modelcard

    assert modelcard.HfApi is huggingface_hub.HfApi
    assert modelcard.CommitOperationAdd is huggingface_hub.CommitOperationAdd
    with pytest.raises(AttributeError):
        modelcard.no_such_name  # noqa: B018
    monkeypatch.setattr(modelcard, "HfApi", lambda token=None: ("replaced", token))
    assert modelcard._api("t", None) == ("replaced", "t") and modelcard._api("", None) == ("replaced", None)
    monkeypatch.setattr(modelcard, "HfApi", None)
    with pytest.raises(modelcard.CardError, match="not installed"):
        modelcard._api("t", None)


def test_without_huggingface_hub_the_names_are_none(monkeypatch):
    from rulztrainer import modelcard

    for name in ("HfApi", "CommitOperationAdd"):
        monkeypatch.setattr(modelcard, name, None)  # (kept, so that it comes back)
        monkeypatch.delitem(vars(modelcard), name)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert modelcard.HfApi is None and modelcard.CommitOperationAdd is None
    with pytest.raises(modelcard.CardError, match="not installed"):
        modelcard.upload_card("card", "user/name", None, True, "m", {})


def test_two_threads_ask_for_the_hub_at_once(monkeypatch):
    from rulztrainer import modelcard

    monkeypatch.setattr(modelcard, "HfApi", modelcard.HfApi)
    monkeypatch.delitem(vars(modelcard), "HfApi")
    got = []
    threads = [threading.Thread(target=lambda: got.append(modelcard.HfApi)) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(got) == 8 and len({id(x) for x in got}) == 1


# ---- how the start scripts run it

@pytest.mark.skipif(sys.platform == "win32", reason="run_webui.sh is the Linux start (the .bat has its own test)")
@pytest.mark.parametrize("args, want", [([], ["--port", "7870", "--host", "127.0.0.1"]),
                                        (["7999", "0.0.0.0", "tailscale"],
                                         ["--port", "7999", "--host", "0.0.0.0", "--tailscale"])])
def test_run_webui_sh_starts_the_webui_module(tmp_path, args, want):
    """`-m webui` (its compiled form is kept), with the app's folder as the working folder."""
    python = tmp_path / "app" / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\npwd > "$OUT"\nfor a in "$@"; do echo "$a" >> "$OUT"; done\n', encoding="utf-8")
    python.chmod(0o755)
    script = tmp_path / "app" / "run_webui.sh"
    script.write_bytes((ROOT / "run_webui.sh").read_bytes())
    out = tmp_path / "out.txt"
    subprocess.run(["bash", str(script), *args], cwd=tmp_path, env={**os.environ, "OUT": str(out)}, check=True, timeout=60)
    where, *got = out.read_text(encoding="utf-8").split("\n")[:-1]
    assert got == ["-m", "webui", *want] and Path(where).resolve() == (tmp_path / "app").resolve()


@pytest.mark.parametrize("cmdline, running", [
    (["/opt/venv/bin/python", "-m", "webui", "--port", "7870"], True), (["python", "webui.py", "--port", "1"], True),
    (["python", "/workspace/RulzTrainer/webui.py"], True), (["python", "-m", "webuix"], False),
    (["python", "webui", "-m"], False), (["vim", "webui.txt"], False), ([], False), (None, False)])
def test_the_instance_agent_sees_a_webui_started_either_way(monkeypatch, cmdline, running):
    import psutil

    vast = str(ROOT / "scripts" / "vast")
    monkeypatch.syspath_prepend(vast)
    import rulz_agent

    procs = [types.SimpleNamespace(info={"cmdline": c}) for c in (["bash"], cmdline)]
    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: iter(procs))
    assert rulz_agent.webui_running() is running
