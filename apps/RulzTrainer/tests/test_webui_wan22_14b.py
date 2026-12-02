"""WebUI wiring for Wan 2.2 A14B (wan22_14b and wan22_14b_i2v): choices, cards, memory, visibility, Form round trip, JobFiles pair grouping, tools gating, wizard, help."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import archs, capabilities  # noqa: E402
from rulztrainer.config import MODEL_PRESETS, WAN22_14B_MEMORY_GB, TrainConfig  # noqa: E402

T2V_PRESET = "Wan 2.2 T2V-A14B"
T2V_REPO = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
I2V_PRESET = "Wan 2.2 I2V-A14B"
I2V_REPO = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"


@pytest.mark.parametrize(("preset", "repo", "fam", "boundary"), [
    (T2V_PRESET, T2V_REPO, "wan22_14b", "0.875"),
    (I2V_PRESET, I2V_REPO, "wan22_14b_i2v", "0.9"),
])
def test_model_choices_and_cards(preset, repo, fam, boundary):
    assert MODEL_PRESETS[preset] == repo
    assert webui.preset_arch(preset) == fam
    assert fam in webui.VIDEO_ARCHS
    assert preset in webui.MODEL_NOTES
    badge, text = webui.MODEL_NOTES[preset]
    assert badge == "Experimental"
    assert "Apache-2.0" in text
    assert "Not yet tested on the real model" in text
    assert "high-noise" in text.lower() and "low-noise" in text.lower()
    assert boundary in text


@pytest.mark.parametrize("fam", ("wan22_14b", "wan22_14b_i2v"))
def test_memory_rows_and_block_count(fam):
    assert webui.N_BLOCKS[fam] == archs.arch_by_name(fam).n_blocks == 40
    row = webui.MODEL_GB[fam]
    assert row == WAN22_14B_MEMORY_GB["transformer"]
    assert row["bf16"] == 28.6
    assert row["int8"] == 14.3
    assert row["nvfp4"] == 8.0
    assert webui.plan_quant_of(fam, "files", "fp8_scaled", 48, "auto") == "bf16"
    assert webui.plan_quant_of(fam, "files", "fp8_scaled", 24, "auto") == "int8"
    assert webui.plan_quant_of(fam, "files", "fp8_scaled", 16, "auto") == "nvfp4"
    assert webui.model_fit_text(fam, 24) == "Fits your GPU"
    assert webui.model_fit_text(fam, 16) == "Fits in 4-bit"


@pytest.mark.parametrize("fam", ("wan22_14b", "wan22_14b_i2v"))
def test_download_choices(fam):
    assert list(webui.file_quant_options(fam, "model")) == ["bf16", "fp8_scaled"]
    assert list(webui.file_quant_options(fam, "text")) == ["bf16", "fp8_scaled", "int8_convrot"]


def test_field_visibility_and_labels():
    assert webui.transformer_file_label("wan22_14b") == "High-noise expert file (optional)"
    assert webui.transformer_file_label("wan22_14b_i2v") == "High-noise expert file (optional)"
    assert webui.transformer_file_label("wan22_5b") == "Diffusion model file (optional)"
    assert webui.transformer_file_label("moss_image") == "Diffusion model file (optional)"

    for fam in ("wan22_14b", "wan22_14b_i2v"):
        assert webui.wan22_14b_field_visible("transformer_file_2", fam) is True
        assert webui.wan22_14b_field_visible("wan_experts", fam) is True
        assert webui.wan22_14b_field_visible("expert_switch_every", fam, wan_experts="both") is True
        assert webui.wan22_14b_field_visible("expert_switch_every", fam, wan_experts="high") is False
        assert webui.wan22_14b_field_visible("turbo_lora_2", fam, turbo_mode="file") is True
        assert webui.wan22_14b_field_visible("turbo_lora_2", fam, turbo_mode="auto") is False
        assert webui.wan22_14b_field_visible("turbo_lora_2", fam, turbo_mode="none") is False
        for tool in ("soup", "posthoc_ema", "noise_check", "lora_test"):
            assert webui.wan22_14b_field_visible(tool, fam) is False

    assert webui.wan22_14b_field_visible("sample_start_images", "wan22_14b_i2v") is True
    assert webui.wan22_14b_field_visible("sample_start_images", "wan22_14b") is False
    assert webui.wan22_14b_field_visible("sample_start_images", "wan22_5b") is False

    for other in ("wan22_5b", "moss_image", "ltx2", "ltx25"):
        assert webui.wan22_14b_field_visible("transformer_file_2", other) is False
        assert webui.wan22_14b_field_visible("wan_experts", other) is False
        assert webui.wan22_14b_field_visible("expert_switch_every", other, wan_experts="both") is False
        assert webui.wan22_14b_field_visible("turbo_lora_2", other, turbo_mode="file") is False
        for tool in ("soup", "posthoc_ema", "noise_check", "lora_test"):
            assert webui.wan22_14b_field_visible(tool, other) is True


def test_form_round_trip_new_fields():
    class Box:
        def __init__(self, value=None):
            self.value = value

    class DatasetBox(Box):
        selected: list = []

    loaded = TrainConfig(
        model_path=I2V_REPO,
        transformer_file="/models/high.safetensors",
        transformer_file_2="/models/low.safetensors",
        wan_experts="both",
        expert_switch_every=12,
        sample_start_images=["/data/a.png", "/data/b.png"],
        turbo_lora="/loras/high_lightning.safetensors",
        turbo_lora_2="/loras/low_lightning.safetensors",
        datasets=[{"path": "a"}],
    )
    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.from_config(loaded)

    assert f.w["transformer_file"].value == "/models/high.safetensors"
    assert f.w["transformer_file_2"].value == "/models/low.safetensors"
    assert f.w["wan_experts"].value == "both"
    assert f.w["expert_switch_every"].value == 12
    assert f.w["sample_start_images"].value == "/data/a.png\n/data/b.png"
    assert f.w["turbo_mode"].value == "file"
    assert f.w["turbo_lora"].value == "/loras/high_lightning.safetensors"
    assert f.w["turbo_lora_2"].value == "/loras/low_lightning.safetensors"

    f.w["datasets"].value = loaded.datasets
    out = f.to_config()
    assert out.transformer_file == "/models/high.safetensors"
    assert out.transformer_file_2 == "/models/low.safetensors"
    assert out.wan_experts == "both"
    assert out.expert_switch_every == 12
    assert out.sample_start_images == ["/data/a.png", "/data/b.png"]
    assert out.turbo_lora == "/loras/high_lightning.safetensors"
    assert out.turbo_lora_2 == "/loras/low_lightning.safetensors"

    # turbo_mode auto / none propagate to both turbo_lora and turbo_lora_2
    f.w["turbo_mode"].value = "auto"
    out_auto = f.to_config()
    assert out_auto.turbo_lora == "auto" and out_auto.turbo_lora_2 == "auto"
    f.w["turbo_mode"].value = "none"
    out_none = f.to_config()
    assert out_none.turbo_lora == "" and out_none.turbo_lora_2 == ""


def test_capabilities_ui_reasons_for_wan22_14b():
    class Box:
        def __init__(self, value=None, options=None):
            self.value = value
            self.enabled = True
            if options is not None:
                self.options = options

        def disable(self):
            self.enabled = False

        def enable(self):
            self.enabled = True

        def set_options(self, options, value=None):
            self.options = options
            if value is not None:
                self.value = value

    class Note:
        def __init__(self):
            self.text = ""
            self.visible = False

    f = webui.Form()
    f.w = {
        "model_preset": Box(T2V_PRESET),
        "model_path": Box(""),
        "block_swap": Box(10),
        "finetune": Box(True),
        "region_weights": Box(True),
        "lora_ema": Box(0.98),
        "optimizer": Box("hull", ["adamw8bit", "keel", "keel_fb", "keel3_fb", "hull"]),
    }
    notes = {}
    for k in ("block_swap", "finetune", "region_weights", "lora_ema", "optimizer"):
        notes[k] = Note()
        f.add_family_note(k, notes[k])

    reset = f.apply_family_support("wan22_14b")
    assert set(reset) >= {"block_swap", "finetune", "region_weights", "optimizer"}
    assert f.w["block_swap"].value == 0 and not f.w["block_swap"].enabled
    assert f.w["finetune"].value is False and not f.w["finetune"].enabled
    assert f.w["region_weights"].value is False and not f.w["region_weights"].enabled
    assert f.w["lora_ema"].value == 0.98 and not f.w["lora_ema"].enabled  # ignored, not reset
    assert f.w["optimizer"].value == "adamw8bit"
    assert set(f.w["optimizer"].options) == {"adamw8bit", "keel"}
    for k, note in notes.items():
        assert note.visible and note.text == capabilities.reason("wan22_14b", k)


def test_job_files_pair_grouping_and_single_unchanged(tmp_path):
    hi = tmp_path / "job_000200_high_noise.safetensors"
    lo = tmp_path / "job_000200_low_noise.safetensors"
    one_exp = tmp_path / "solo_000100_high_noise.safetensors"
    single = tmp_path / "other_000100.safetensors"
    for p, n in ((hi, 1024 * 1024), (lo, 2 * 1024 * 1024), (one_exp, 1024 * 1024), (single, 3 * 1024 * 1024)):
        p.write_bytes(b"\x00" * n)

    loras = [(hi, hi.stat().st_size), (lo, lo.stat().st_size),
             (one_exp, one_exp.stat().st_size), (single, single.stat().st_size)]
    rows = webui.group_job_loras(loras)
    assert len(rows) == 3

    pair_row = rows[0]
    assert pair_row["files"] == [hi, lo]
    assert "job_000200" in pair_row["label"]
    assert "high + low" in pair_row["label"]
    assert pair_row["size"] == 3 * 1024 * 1024

    solo_row = rows[1]
    assert solo_row["files"] == [one_exp]
    assert solo_row["key"] == str(one_exp)
    assert solo_row["label"].startswith("solo_000100_high_noise.safetensors")

    single_row = rows[2]
    assert single_row["files"] == [single]
    assert single_row["key"] == str(single)
    assert single_row["label"].startswith("other_000100.safetensors")


def test_loratest_blocks_wan22_14b_runs(tmp_path):
    job = tmp_path / "wan14_run"
    job.mkdir()
    TrainConfig(model_path=T2V_REPO).save(job / "config.yaml")
    (job / "wan14_run_high_noise.safetensors").write_bytes(b"hi")
    (job / "wan14_run_low_noise.safetensors").write_bytes(b"lo")

    opts = webui.lt_run_options([], tmp_path, lambda _: None)
    assert len(opts) == 1
    assert opts[0]["files"] == []
    assert opts[0]["problem"] == webui.WAN22_14B_TOOLS_REASON


def test_wizard_recommendations_and_review():
    for repo, full_cfg in ((T2V_REPO, 4.0), (I2V_REPO, 3.5)):
        cfg = TrainConfig(model_path=repo)
        r = webui.wizard_recommendations(cfg, "character", [{"total": 24 * 1024}], None)
        assert r["transformer_quant"][0] == "auto"
        assert "estimate" in r["transformer_quant"][1].lower()
        assert r["text_encoder_quant"][0] == "auto"
        assert r["block_swap"][0] == 0
        assert r["timestep_sampling"][0] == "reference"
        assert r["timestep_shift"][0] == 1.0
        assert r["sample_steps"][0] == 4
        assert r["sample_cfg"][0] == 1.0
        assert r["probe_steps"][0] == 4
        assert r["probe_cfg"][0] == 1.0
        assert "region_weights" not in r

        no_turbo = TrainConfig(model_path=repo, turbo_lora="", turbo_lora_2="")
        r2 = webui.wizard_recommendations(no_turbo, "character", [{"total": 24 * 1024}], None)
        assert r2["sample_steps"][0] == 40
        assert r2["sample_cfg"][0] == full_cfg
        assert r2["probe_steps"][0] == 40
        assert r2["probe_cfg"][0] == full_cfg

        issues = [t for _, t in webui.review_issues(cfg, "character", None, 1)]
        assert any("Apache-2.0" in t and "15 GB" in t and "half the run's steps" in t
                   and "Not yet tested on the real model" in t for t in issues)


def test_help_mentions_wan22_14b():
    assert "## Wan 2.2 A14B" in webui.HELP
    section = webui.HELP.split("## Wan 2.2 A14B", 1)[1].split("\n## ", 1)[0]
    assert "Apache-2.0" in section
    assert "0.875" in section and "0.9" in section
    assert "wan_2.1_vae" in section
    assert "15 GB" in section
    assert "Not yet tested" in section
    assert "wan22_14b_i2v_clips" in section


# ---- review fixes

def _soup_form(loaded, monkeypatch):
    class Box:
        def __init__(self, value=None):
            self.value = value

    class DatasetBox(Box):
        selected: list = []

    notes = []
    monkeypatch.setattr(webui.ui, "notify", lambda *a, **kw: notes.append(a[0]))
    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.apply_family_support = lambda *a, **kw: []
    return f, notes


def test_hidden_soup_and_noise_switches_do_not_act_for_a14b(monkeypatch):
    loaded = TrainConfig(model_path=T2V_REPO, datasets=[{"path": "a"}], steps=500)
    f, _ = _soup_form(loaded, monkeypatch)
    f.from_config(loaded)
    f.w["datasets"].value = loaded.datasets
    f.w["soup_run"].value = True
    f.w["soup_files"].value = "a.safetensors\nb.safetensors"
    f.w["noise_run"].value = True
    f.w["noise_files"].value = "c.safetensors"
    out = f.to_config()
    assert out.soup_files == [] and out.noise_files == [] and out.steps == 500
    f.w["model_preset"].value = "MOSS-Image-Base"  # another family: unchanged
    other = f.to_config()
    assert other.soup_files == ["a.safetensors", "b.safetensors"] and other.noise_files == ["c.safetensors"]
    assert other.steps == 0


def test_loaded_a14b_config_with_soup_files_is_cleared_with_a_notice(monkeypatch):
    loaded = TrainConfig(model_path=I2V_REPO, datasets=[{"path": "a"}], soup_files=["a.safetensors"],
                         noise_files=["b.safetensors"])
    f, notes = _soup_form(loaded, monkeypatch)
    f.from_config(loaded)
    assert f.w["soup_files"].value == "" and f.w["soup_run"].value is False
    assert f.w["noise_files"].value == "" and f.w["noise_run"].value is False
    assert any("cleared" in n for n in notes)


def test_keep_both_pair_uses_one_counter_and_skips_a_same_file(tmp_path):
    src_dir, dst_dir = tmp_path / "src", tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    hi, lo = src_dir / "j_high_noise.safetensors", src_dir / "j_low_noise.safetensors"
    hi.write_bytes(b"hi")
    lo.write_bytes(b"lo")
    pairs = [(hi, dst_dir / hi.name), (lo, dst_dir / lo.name)]
    (dst_dir / hi.name).write_bytes(b"other")  # a half conflict
    (dst_dir / "j_low_noise_2.safetensors").write_bytes(b"x")  # the low one's _2 is taken, the high one's is free
    out = webui.keep_both_pair_targets(pairs)
    assert [t.name for _, t in out] == ["j_high_noise_3.safetensors", "j_low_noise_3.safetensors"]
    (dst_dir / lo.name).write_bytes(b"lo")  # the low one is already there, the same file: it is skipped
    out = webui.keep_both_pair_targets(pairs)
    assert [t.name for _, t in out] == ["j_high_noise_2.safetensors", "j_low_noise.safetensors"]


def test_failed_pair_copy_takes_the_first_file_back(tmp_path, monkeypatch):
    import asyncio

    from rulztrainer import comfycopy

    job = tmp_path / "job"
    job.mkdir()
    hi, lo = job / "j_high_noise.safetensors", job / "j_low_noise.safetensors"
    hi.write_bytes(b"hi")
    lo.write_bytes(b"lo")
    folder = tmp_path / "loras"
    folder.mkdir()
    msgs = []
    monkeypatch.setattr(webui.ui, "notify", lambda text, **kw: msgs.append(text))

    async def io_bound(fn, *a, **kw):
        return fn(*a, **kw)

    monkeypatch.setattr(webui.run, "io_bound", io_bound)
    real = comfycopy.copy_lora

    def flaky(src, dst, overwrite=False):
        if Path(src).name.endswith("low_noise.safetensors"):
            raise OSError("disk full")
        return real(src, dst, overwrite)

    monkeypatch.setattr(comfycopy, "copy_lora", flaky)
    monkeypatch.setattr(comfycopy, "load_settings",
                        lambda p: {"comfy_loras": str(folder), "comfy_subfolders": False})
    panel = webui.JobFiles.__new__(webui.JobFiles)
    panel.job_dir = job
    panel.picked_files = lambda: [hi, lo]
    panel.job_family = lambda: "wan22_14b"
    panel.comfy_settings_path = lambda: tmp_path / "settings.json"
    asyncio.run(webui.JobFiles.copy_to_comfy(panel))
    assert not list(folder.rglob("*.safetensors"))
    assert any("pair was not copied" in m and "disk full" in m for m in msgs)


def test_wizard_lightning_path_is_four_steps_cfg_one():
    for repo in (T2V_REPO, I2V_REPO):
        cfg = TrainConfig(model_path=repo, turbo_lora="/loras/high_lightning.safetensors",
                          turbo_lora_2="/loras/low_lightning.safetensors")
        r = webui.wizard_recommendations(cfg, "character", [{"total": 24 * 1024}], None)
        assert r["sample_steps"][0] == 4 and r["sample_cfg"][0] == 1.0


@pytest.mark.parametrize("fam", ("wan22_14b", "wan22_14b_i2v"))
def test_download_model_a14b(fam, tmp_path, monkeypatch):
    import shutil

    from rulztrainer.wan22 import loading

    calls = []
    folder = tmp_path / "w"
    for part in ("transformer", "transformer_2", "text_encoder", "vae"):
        (folder / part).mkdir(parents=True)
        (folder / part / "config.json").write_text("{}")
        (folder / part / "model.safetensors").write_bytes(b"x")
    (folder / "tokenizer").mkdir()
    (folder / "tokenizer" / "tokenizer_config.json").write_text("{}")

    def fake(path, models_dir="models", family="wan22_14b"):
        calls.append((path, models_dir, family))
        return folder

    monkeypatch.setattr(loading, "resolve_model_dir_14b", fake)
    msg = webui.download_model("some/repo", fam)
    assert calls == [("some/repo", "models", fam)]
    assert msg.startswith("Ready:") and "57 GB" in msg and "fp32" in msg

    (folder / "transformer_2" / "model.safetensors").unlink()  # config only: a partial download is not ready
    assert webui.download_model("some/repo", fam).startswith("Failed:")
    (folder / "transformer_2" / "model.safetensors").write_bytes(b"x")
    assert webui.download_model("some/repo", fam).startswith("Ready:")
    (folder / "tokenizer" / "tokenizer_config.json").unlink()
    assert "tokenizer/" in webui.download_model("some/repo", fam)


def test_replace_pair_leaves_comfyui_as_it_was_on_a_failure(tmp_path, monkeypatch):
    import shutil

    hi, lo = tmp_path / "j_high_noise.safetensors", tmp_path / "j_low_noise.safetensors"
    hi.write_bytes(b"new-hi")
    lo.write_bytes(b"new-lo")
    dst = tmp_path / "loras"
    dst.mkdir()
    (dst / hi.name).write_bytes(b"old-hi")
    (dst / lo.name).write_bytes(b"old-lo")
    pairs = [(hi, dst / hi.name), (lo, dst / lo.name)]
    real = shutil.copyfile

    def flaky(src, target, *a, **kw):
        if Path(src).name == lo.name:
            raise OSError("disk full")
        return real(src, target, *a, **kw)

    monkeypatch.setattr(webui.shutil, "copyfile", flaky)
    with pytest.raises(OSError):
        webui.replace_pair(pairs)
    assert (dst / hi.name).read_bytes() == b"old-hi" and (dst / lo.name).read_bytes() == b"old-lo"
    assert not list(dst.glob("*.part"))
    monkeypatch.setattr(webui.shutil, "copyfile", real)
    res = webui.replace_pair(pairs)
    assert [r for r, _ in res] == ["copied", "copied"]
    assert (dst / hi.name).read_bytes() == b"new-hi" and (dst / lo.name).read_bytes() == b"new-lo"


def test_turbo_lora_applies_counts_turbo_lora_2_for_a14b():
    low = "/loras/low_lightning.safetensors"
    assert webui.turbo_lora_applies(TrainConfig(model_path=T2V_REPO, turbo_lora="", turbo_lora_2=low))
    assert webui.turbo_lora_applies(TrainConfig(model_path=I2V_REPO, turbo_lora="", turbo_lora_2=low))
    assert not webui.turbo_lora_applies(TrainConfig(model_path=T2V_REPO, turbo_lora="", turbo_lora_2=""))
    assert not webui.turbo_lora_applies(TrainConfig(model_path=T2V_REPO, turbo_lora="", turbo_lora_2="auto"))
    assert not webui.turbo_lora_applies(TrainConfig(model_path="Wan-AI/Wan2.2-TI2V-5B-Diffusers", turbo_lora="",
                                                    turbo_lora_2=low))


def test_wizard_refresh_sets_the_family_before_the_visibility_update():
    import inspect

    src = inspect.getsource(webui.Wizard.refresh)
    assert src.index("self.family = cfg.arch_name()") < src.index("self.update_visibility()")


def test_follow_transformer_label_switches_for_a14b_and_back(monkeypatch):
    class FakeLabel:
        def __init__(self, text, classes=""):
            self.text, self.classes = text, classes

    class Box:
        def __init__(self, items):
            self.items = items

        def descendants(self):
            return self.items

    class Inp:
        label = ""

        def props(self, s):
            self.label = s

        def update(self):
            pass

    monkeypatch.setattr(webui.ui, "label", FakeLabel)
    title = FakeLabel("Diffusion model file", "rz-setting-title")
    inp = Inp()
    fam = {"v": "moss_image"}
    wiz = webui.Wizard.__new__(webui.Wizard)
    wiz.f = webui.Form()
    wiz.f.effective_family = lambda: fam["v"]
    webui.Wizard.follow_transformer_label(wiz, Box([FakeLabel("x"), title]), inp)
    assert title.text == "Diffusion model file" and 'label="Diffusion model file"' in inp.label
    wiz.f.family_callbacks[-1]("wan22_14b")
    assert title.text == "High-noise expert file" and 'label="High-noise expert file"' in inp.label
    wiz.f.family_callbacks[-1]("wan22_14b_i2v")
    assert title.text == "High-noise expert file"
    wiz.f.family_callbacks[-1]("moss_image")
    assert title.text == "Diffusion model file"