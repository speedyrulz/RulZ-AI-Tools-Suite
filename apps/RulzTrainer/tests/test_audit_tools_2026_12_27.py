"""Regression tests for the command-line helpers in scripts/, the ComfyUI likeness node's scoring loop and
the Fleet screenshot script (audit 2026-12-27). No model, no GPU, no download."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "comfyui", ROOT / "scripts", ROOT / "scripts" / "pan2"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from rulztrainer import bodysim  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.lora import save_lora  # noqa: E402
from rulztrainer_likeness import core, nodes  # noqa: E402


def run(args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=300, **kw)


# ---------------------------------------------------------------- scripts/check_lora.py


def test_check_lora_reads_the_layer_names_without_memory_for_the_model(tmp_path, monkeypatch, capsys):
    """The 5-billion-parameter model was built in fp32 (20 GB) for its layer names."""
    import check_lora

    devices = []

    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            devices.append(self.proj.weight.device.type)

    monkeypatch.setattr(check_lora, "MOSSImageTransformer", Small)
    for name, code in (("proj", 0), ("other", 1)):
        save_file({f"diffusion_model.{name}.lora_down.weight": torch.zeros(2, 4),
                   f"diffusion_model.{name}.lora_up.weight": torch.zeros(4, 2)}, str(tmp_path / f"{name}.safetensors"))
        assert check_lora.main(str(tmp_path / f"{name}.safetensors")) == code
    assert devices == ["meta", "meta"] and "OK: every key maps" in capsys.readouterr().out


def test_the_real_moss_model_has_its_names_on_the_meta_device():
    from rulztrainer.moss.model import MOSSImageTransformer

    with torch.device("meta"):
        model = MOSSImageTransformer()
    assert all(p.is_meta for p in model.parameters()) and len(model.state_dict()) > 400


# ---------------------------------------------------------------- the check_* scripts' --config


@pytest.mark.parametrize("script, arch, flags", [
    ("check_h3_keyframes", "minimax_h3", ["m.safetensors", "--start", "a.png"]),
    ("check_h3_reference", "minimax_h3", ["m_ref2va.safetensors", "--ref", "a.png"]),
    ("check_int8_attention", "minimax_h3_image", ["m.safetensors"])])
def test_a_check_script_starts_from_the_config_a_run_saves(tmp_path, script, arch, flags):
    """A run's folder holds config.yaml; the scripts read JSON only."""
    mod = __import__(script)
    saved = TrainConfig(model_arch=arch, vae_file="/m/vae.safetensors", learning_rate=1e-5)
    saved.save(tmp_path / "config.yaml")
    (tmp_path / "run.json").write_text(json.dumps({"vae_file": "/m/vae.safetensors", "learning_rate": 1e-5}), "utf-8")
    for name in ("config.yaml", "run.json"):  # (a JSON file goes on working)
        cfg = mod.build_config(mod.parse_args([*flags, "--config", str(tmp_path / name), "--prompt", "x"]))
        assert (cfg.vae_file, cfg.learning_rate, cfg.model_source) == ("/m/vae.safetensors", 1e-5, "files")


# ---------------------------------------------------------------- wildcards (cmd and PowerShell do not expand them)


def checkpoint(path, step):
    gen = torch.Generator().manual_seed(step)
    parts = {"lora_down": torch.randn(2, 8, generator=gen), "lora_up": torch.randn(8, 2, generator=gen)}
    stub = types.SimpleNamespace(kind="lora", alpha=2.0, rank=2, factor=4, trainable=True, adapter_params=lambda: parts)
    save_lora({"layers.0.attn.q": stub}, path, metadata={"ss_steps": str(step)}, dtype=torch.float32, fmt="comfy")


def test_posthoc_ema_and_soup_expand_a_wildcard_themselves(tmp_path, capsys):
    import posthoc_ema
    import soup

    folder = tmp_path / "cat [v1]"  # brackets are ordinary characters in a Windows path
    folder.mkdir()
    for step in (100, 200, 300):
        checkpoint(folder / f"cat_{step:06d}.safetensors", step)
    out = tmp_path / "o.safetensors"
    assert posthoc_ema.main([str(folder / "cat_*.safetensors"), "--out", str(out), "--beta", "0.5"]) == 0
    assert "cat_000300.safetensors" in capsys.readouterr().out and out.is_file()
    assert soup.main([str(folder / "cat_000?00.safetensors"), "--out", str(tmp_path / "s.safetensors"),
                      "--rank", "2"]) == 0
    capsys.readouterr()
    for cli in (posthoc_ema, soup):
        with pytest.raises(SystemExit, match="No file matches .*dog_"):
            cli.main([str(folder / "dog_*.safetensors"), "--out", str(out)])
        # one file: a message and exit code 1, no traceback
        assert cli.main([str(folder / "cat_000100.safetensors"), "--out", str(out)]) == 1
        assert "2 or more" in capsys.readouterr().err


# ---------------------------------------------------------------- scripts/pan2


def test_convert_pan2_downloads_only_what_the_missing_files_need(tmp_path, monkeypatch, capsys):
    import convert_pan2 as C
    import huggingface_hub

    asked, made = [], []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo, allow_patterns: asked.append(allow_patterns) or str(tmp_path / "src"))
    monkeypatch.setattr(C, "convert_vae", lambda src, dst, **k: made.append(Path(dst).name))
    monkeypatch.setattr(C, "convert_quantized", lambda src, dst, *a, **k: made.append(Path(dst).name))
    outs = {n: tmp_path / "out" / t["out"] for n, t in C.TARGETS.items()}
    for p in outs.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    monkeypatch.setattr(sys, "argv", ["convert_pan2.py", "--out", str(tmp_path / "out")])
    C.main()
    assert asked == [] and made == [] and capsys.readouterr().out.count("exists, skipped") == len(outs)
    outs["vae_fp16"].unlink()
    C.main()
    assert asked == [["vae/*"]] and made == ["PAN2_vae_fp16.safetensors"]
    made.clear()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--overwrite"])
    C.main()
    assert len(made) == len(outs) and asked[-1] == ["text_encoder/*", "transformer/*", "vae/*"]


def test_verify_pan2_exits_with_1_for_a_damaged_file(tmp_path):
    (tmp_path / "src").mkdir()
    tensors = {"a.weight": torch.ones(4, 4), "b.weight": torch.zeros(4)}
    save_file(tensors, str(tmp_path / "src" / "m.safetensors"))
    save_file(tensors, str(tmp_path / "good.safetensors"))
    save_file({**tensors, "b.weight": torch.ones(4)}, str(tmp_path / "bad.safetensors"))
    for name, code, text in (("good", 0, "OK"), ("bad", 1, "PROBLEMS FOUND")):
        r = run([sys.executable, ROOT / "scripts" / "pan2" / "verify_pan2.py", tmp_path / "src",
                 tmp_path / f"{name}.safetensors"])
        assert r.returncode == code and r.stdout.strip().endswith(text), r.stdout + r.stderr


# ---------------------------------------------------------------- the ComfyUI likeness node


class CountedModel:
    def __init__(self):
        self.where, self.moves = "cpu", 0

    def to(self, device, *_a):
        self.moves += device != self.where
        self.where = device
        return self


def test_the_likeness_node_keeps_sam3_on_the_gpu_for_a_batch(tmp_path, monkeypatch):
    """SAM 3 (1.7 GB) went to the GPU and back for every image, although SilhouetteScorer.hold() exists."""
    sil = object.__new__(bodysim.SilhouetteScorer)  # the real person_mask and hold, without the weights
    sil.torch, sil.device, sil.held, sil.model = torch, "cuda:0", False, CountedModel()
    sil._segment = lambda image, device, h, w: sil.model.to(device) and {"masks": []}
    body = object.__new__(bodysim.BodyScorer)
    body.silhouette, body.profile, body.min_visibility = sil, {}, 0.5
    body.landmarks = lambda path: None
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(core, "body_model", lambda *a, **k: body)
    pics = []
    for i in range(4):
        pics.append(tmp_path / f"{i}.png")
        Image.new("RGB", (8, 8)).save(pics[-1])
    core.build_references([], pics, body_kind="proportions")
    assert (sil.model.moves, sil.model.where) == (2, "cpu")  # there and back once
    body.profile = {"hip/shoulder": 1.0}
    refs = core.RefSet(body=body, body_kind="proportions")
    sil.model.moves = 0
    assert len(core.score_rows(refs, [(p.name, p) for p in pics])) == 4
    assert (sil.model.moves, sil.model.where) == (2, "cpu")

    def stop():
        if sil.model.where != "cpu":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        core.score_rows(refs, [(p.name, p) for p in pics], interrupted=stop)
    assert sil.model.where == "cpu" and not sil.held  # an interrupted run gives the GPU memory back


def test_the_likeness_nodes_temporary_pngs_are_exact_and_written_fast(tmp_path, monkeypatch):
    levels, save = [], Image.Image.save
    monkeypatch.setattr(Image.Image, "save", lambda self, fp, *a, **k: levels.append(k.get("compress_level"))
                        or save(self, fp, *a, **k))
    pixels = np.random.default_rng(0).integers(0, 256, (2, 16, 16, 3), dtype=np.uint8)
    rows = nodes._save_batch(torch.from_numpy(pixels.astype(np.float32) / 255.0), str(tmp_path), "image", "image")
    assert levels == [1, 1]
    for want, (_label, path) in zip(pixels, rows):
        with Image.open(path) as im:
            assert np.array_equal(np.asarray(im), want)


# ---------------------------------------------------------------- the screenshot script


FAKE_FLEET = ROOT.parents[1] / "tools" / "screenshots" / "rulz_trainer_fake_fleet.py"


@pytest.mark.skipif(not FAKE_FLEET.is_file(), reason="needs the whole repository")
def test_the_fleet_screenshot_script_reaches_the_webui(tmp_path):
    """It builds test_vast_fleet.py's World: a new attribute there (files) made it stop at its start."""
    code = ("import runpy, sys\n"
            "real = runpy.run_path\n"
            "def webui(path, run_name=None):\n"
            "    import rulz_fleet\n"
            "    fleet = rulz_fleet.Fleet()\n"
            "    print('WEBUI', sorted(fleet.read()['instances']), sorted(r['state'] for r in fleet.runs()))\n"
            "runpy.run_path = webui\n"
            "script = sys.argv[1]\n"
            "sys.argv = sys.argv[1:]\n"
            "real(script, run_name='__main__')\n")
    r = run([sys.executable, "-B", "-c", code, FAKE_FLEET, ROOT, "7899"], cwd=tmp_path,
            env={**os.environ, "RULZ_VAST_HOME": str(tmp_path / "home"), "PYTHONIOENCODING": "utf-8"})
    assert "WEBUI ['61204417', '61207733']" in r.stdout and "running" in r.stdout, r.stdout + r.stderr
