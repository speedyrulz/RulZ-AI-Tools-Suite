"""WebUI wiring for LTX-2.5 (ltx25): model choices, HF-only source, card, memory, targets, audio_loss_weight, capabilities, wizard, help."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import archs, capabilities  # noqa: E402
from rulztrainer.config import ARCH_DEFAULT_TARGETS, MODEL_PRESETS, TrainConfig  # noqa: E402

LTX25_PRESET = "LTX-2.5"
LTX25_REPO = "Lightricks/LTX-2.5-Diffusers"


def test_model_choice_and_card():
    assert MODEL_PRESETS[LTX25_PRESET] == LTX25_REPO
    assert webui.preset_arch(LTX25_PRESET) == "ltx25"
    assert "ltx25" in webui.VIDEO_ARCHS
    assert webui.is_ltx_arch("ltx25") and webui.is_ltx_arch("ltx2") and not webui.is_ltx_arch("wan22_5b")
    assert not webui.single_file_source_allowed("ltx25")
    assert webui.single_file_source_allowed("ltx2")
    assert LTX25_PRESET in webui.MODEL_NOTES
    badge, text = webui.MODEL_NOTES[LTX25_PRESET]
    assert badge == "Experimental"
    assert "LTX-2.x Community License" in text
    assert "hf auth login" in text
    assert "5.14.1" in text
    assert "long single-paragraph" in text
    assert "Never run on the real model" in text


def test_memory_row_and_block_count():
    assert webui.N_BLOCKS["ltx25"] == archs.arch_by_name("ltx25").n_blocks == 48
    row = webui.MODEL_GB["ltx25"]
    assert row["bf16"] == 38.0
    assert row["int8"] == 19.0
    assert row["nvfp4"] == 11.0
    assert webui.plan_quant_of("ltx25", "hf", "bf16", 80, "auto") == "bf16"
    assert webui.plan_quant_of("ltx25", "hf", "bf16", 48, "auto") == "int8"
    assert webui.plan_quant_of("ltx25", "hf", "bf16", 24, "auto") == "nvfp4"
    assert webui.measured_quant("ltx25", "hf", "bf16", 48, "auto") == "int8"
    assert webui.model_fit_text("ltx25", 32) == "Fits your GPU"
    assert webui.model_fit_text("ltx25", 24) == "Fits your GPU"
    assert webui.model_fit_text("ltx25", 16) == "Fits in 4-bit"
    assert webui.model_fit_text("ltx25", 12) == "Needs block swap"


def test_target_groups():
    arch = archs.arch_by_name("ltx25")
    ltx_targets = set(webui.TARGETS) | {t for t, (fs, _) in webui.EXTRA_TARGETS.items() if "ltx25" in fs}
    assert ltx_targets == set(arch.GROUPS) == set(arch.target_groups)
    assert len(ltx_targets) == 17
    assert set(ARCH_DEFAULT_TARGETS["ltx25"]) <= ltx_targets


def test_selecting_ltx25_switches_source_to_hf_and_restores():
    class Box:
        def __init__(self, value=None):
            self.value = value

    f = webui.Form()
    f.w = {
        "model_preset": Box("MOSS-Image-Base"),
        "model_path": Box(""),
        "model_source": Box(webui.FILE_SOURCE),
        **{f"target_{t}": Box(t in ARCH_DEFAULT_TARGETS["moss_image"]) for t in webui.TARGETS + list(webui.EXTRA_TARGETS)},
    }
    f.set_quant_options = lambda *a: None
    f.apply_family_support = lambda *a, **kw: []

    # Switching to LTX-2.5 forces Hugging Face source and ticks LTX-2.5 default targets
    f.w["model_preset"].value = LTX25_PRESET
    f.follow_family_targets()
    assert f.w["model_source"].value == webui.HF_SOURCE
    assert f.ticked_targets() == set(ARCH_DEFAULT_TARGETS["ltx25"])

    # Switching back restores single files because LTX-2.5 set HF
    f.w["model_preset"].value = "MOSS-Image-Base"
    f.follow_family_targets()
    assert f.w["model_source"].value == webui.FILE_SOURCE

    # If the user already chose HF manually, leaving LTX-2.5 keeps HF
    f.w["model_source"].value = webui.HF_SOURCE
    f.w["model_preset"].value = LTX25_PRESET
    f.follow_family_targets()
    assert f.w["model_source"].value == webui.HF_SOURCE
    f.w["model_preset"].value = "MOSS-Image-Base"
    f.follow_family_targets()
    assert f.w["model_source"].value == webui.HF_SOURCE


def test_download_model_uses_loading25(monkeypatch, tmp_path):
    from rulztrainer.ltx2 import loading25

    calls = []
    monkeypatch.setattr(loading25, "resolve_model_dir",
                        lambda path, models_dir="models": (calls.append((path, models_dir)), tmp_path)[1])
    monkeypatch.setattr(loading25, "missing_parts", lambda folder: [])
    out = webui.download_model(LTX25_REPO)
    assert out == f"Ready: {tmp_path}"
    assert calls == [(LTX25_REPO, "models")]


def test_wizard_recommendations_and_review():
    cfg = TrainConfig(model_path=LTX25_REPO, model_source="hf")
    r = webui.wizard_recommendations(cfg, "character", [{"total": 32 * 1024}], None)
    assert r["transformer_quant"][0] == "auto"
    assert "estimate" in r["transformer_quant"][1].lower()
    assert "38" in r["transformer_quant"][1]
    assert r["text_encoder_quant"][0] == "auto"
    assert "Gemma 4" in r["text_encoder_quant"][1] and "5.14.1" in r["text_encoder_quant"][1]
    assert r["timestep_sampling"][0] == "reference"
    assert r["timestep_shift"][0] == 1.0
    assert r["sample_steps"][0] == 8
    assert r["sample_cfg"][0] == 1.0
    assert r["probe_steps"][0] == 8
    assert r["probe_cfg"][0] == 1.0
    assert "region_weights" not in r

    no_turbo = TrainConfig(model_path=LTX25_REPO, model_source="hf", turbo_lora="")
    r2 = webui.wizard_recommendations(no_turbo, "character", [{"total": 32 * 1024}], None)
    assert r2["sample_steps"][0] == 30
    assert r2["sample_cfg"][0] == 3.0
    assert r2["probe_steps"][0] == 30
    assert r2["probe_cfg"][0] == 3.0

    issues = webui.review_issues(cfg, "character", None, 1)
    texts = [t for _, t in issues]
    assert any("LTX-2.5" in t and "LTX-2.x Community License" in t and "hf auth login" in t
               and "5.14.1" in t and "long single-paragraph" in t for t in texts)
    assert not any(lvl == "error" and "model_source" in t for lvl, t in issues)

    bad_source = TrainConfig(model_path=LTX25_REPO, model_source="files")
    bad_issues = webui.review_issues(bad_source, "character", None, 1)
    assert any(lvl == "error" for lvl, _ in bad_issues)


def test_capabilities_ui_reasons_for_ltx25():
    """The Form applies capabilities.py rules automatically for ltx25."""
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
        "model_preset": Box(LTX25_PRESET),
        "model_path": Box(""),
        "region_weights": Box(True),
        "id_loss_weight": Box(0.5),
        "training_maps": Box(True),
        "train_text_embedder": Box(True),
        "max_token_length": Box(512),
        "optimizer": Box("hull", ["adamw8bit", "keel5", "keel5_fb", "keel3_fb", "hull"]),
    }
    notes = {}
    for k in ("region_weights", "id_loss_weight", "training_maps", "train_text_embedder", "max_token_length", "optimizer"):
        notes[k] = Note()
        f.add_family_note(k, notes[k])

    reset = f.apply_family_support("ltx25")
    assert set(reset) >= {"region_weights", "id_loss_weight", "training_maps", "train_text_embedder", "optimizer"}
    assert f.w["region_weights"].value is False and not f.w["region_weights"].enabled
    assert f.w["id_loss_weight"].value == 0.0 and not f.w["id_loss_weight"].enabled
    assert f.w["training_maps"].value is False and not f.w["training_maps"].enabled
    assert f.w["train_text_embedder"].value is False and not f.w["train_text_embedder"].enabled
    assert f.w["max_token_length"].value == 512 and not f.w["max_token_length"].enabled  # ignored, not reset
    assert f.w["optimizer"].value == "adamw8bit"
    assert set(f.w["optimizer"].options) == {"adamw8bit", "keel5"}
    for k, note in notes.items():
        assert note.visible and note.text == capabilities.reason("ltx25", k)


def test_audio_loss_weight_and_hf_source_round_trip_through_form():
    class Box:
        def __init__(self, value=None):
            self.value = value

    class DatasetBox(Box):
        selected: list = []

    loaded = TrainConfig(model_path=LTX25_REPO, model_source="hf", audio_loss_weight=0.5, datasets=[{"path": "a"}])
    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.from_config(loaded)
    assert f.w["model_preset"].value == LTX25_PRESET
    assert f.w["model_source"].value == webui.HF_SOURCE
    assert f.w["audio_loss_weight"].value == 0.5
    f.w["datasets"].value = loaded.datasets
    out = f.to_config()
    assert out.model_source == "hf"
    assert out.audio_loss_weight == 0.5
    f.w["audio_loss_weight"].value = 0.0
    assert f.to_config().audio_loss_weight == 0.0


def test_help_mentions_ltx25():
    assert "## LTX-2.5" in webui.HELP
    section = webui.HELP.split("## LTX-2.5", 1)[1].split("\n## ", 1)[0]
    assert "LTX-2.x Community License" in section
    assert "Gemma 4" in section
    assert "5.14.1" in section
    assert "transformer_full" in section
    assert "8k + 1" in section
    assert "Audio loss weight" in section
    assert "long single-paragraph" in section
    assert "ltx25_stills" in section
    assert "Never run on the real model" in section


def test_loading_a_files_config_of_ltx25_shows_the_hf_source(monkeypatch):
    class Box:
        def __init__(self, value=None):
            self.value = value

    class DatasetBox(Box):
        selected: list = []

    notes = []
    monkeypatch.setattr(webui.ui, "notify", lambda msg, **kw: notes.append(msg))
    loaded = TrainConfig(model_path=LTX25_REPO, model_source="files", datasets=[{"path": "a"}])
    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.apply_family_support = lambda *a, **kw: []
    f.from_config(loaded)
    assert f.w["model_source"].value == webui.HF_SOURCE
    assert len(notes) == 1 and "Hugging Face" in notes[0]
    f.w["datasets"].value = loaded.datasets
    assert f.to_config().model_source == "hf"
    # a family that reads single files keeps the files source, silently
    notes.clear()
    f.from_config(TrainConfig(model_path="Lightricks/LTX-2.3", model_source="files", datasets=[{"path": "a"}]))
    assert f.w["model_source"].value == webui.FILE_SOURCE and not notes


def test_download_model_routes_by_the_chosen_family_and_applies_the_refusals(monkeypatch, tmp_path):
    from rulztrainer.ltx2 import loading25
    from rulztrainer.moss import loading as moss_loading

    seen = []
    monkeypatch.setattr(loading25, "resolve_model_dir",
                        lambda path, models_dir="models": (seen.append(("25", path)), tmp_path)[1])
    monkeypatch.setattr(moss_loading, "resolve_model_dir",
                        lambda path, models_dir="models": (seen.append(("moss", path)), tmp_path)[1])
    monkeypatch.setattr(loading25, "missing_parts", lambda folder: [])
    # a renamed mirror: the form's family says ltx25, so the 2.5 patterns are used, never the whole-repo download
    assert webui.download_model("someone/mirror-of-the-model", "ltx25") == f"Ready: {tmp_path}"
    assert seen == [("25", "someone/mirror-of-the-model")]
    # the split pack and single files are refused, nothing is downloaded
    seen.clear()
    for bad in ("Lightricks/LTX-2.5", "C:/m/ltx-2.5-22b-dev.safetensors"):
        out = webui.download_model(bad, "ltx25")
        assert out.startswith("Failed:") and "diffusers" in out.lower(), out
    assert not seen
    # another family is not routed to LTX-2.5
    webui.download_model("Lightricks/LTX-2.3", "ltx2")
    assert seen == [("moss", "Lightricks/LTX-2.3")]


def test_download_model_says_ready_only_for_a_complete_folder(monkeypatch, tmp_path):
    from rulztrainer.ltx2 import loading25

    monkeypatch.setattr(loading25, "resolve_model_dir", lambda path, models_dir="models": tmp_path)
    out = webui.download_model(LTX25_REPO, "ltx25")
    assert out.startswith("Failed:") and "transformer_full" in out and "tokenizer/tokenizer.json" in out
    for d in loading25.TRAIN_PARTS:
        (tmp_path / d).mkdir()
    monkeypatch.setattr(loading25, "component_ready", lambda folder: True)
    assert "vae" in webui.download_model(LTX25_REPO, "ltx25")  # (no weights file of the name diffusers saves)
    for d in loading25.TRAIN_PARTS:
        name = "model.safetensors" if d == "text_encoder" else "diffusion_pytorch_model.safetensors"
        (tmp_path / d / name).write_bytes(b"x")
    (tmp_path / "tokenizer").mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / "tokenizer" / name).write_text("{}", encoding="utf-8")
    assert webui.download_model(LTX25_REPO, "ltx25") == f"Ready: {tmp_path}"


def test_the_source_radio_follows_the_effective_family_preset_or_typed_path():
    def files_allowed(preset, path=""):  # (what the radio asks of the family the form works out)
        return webui.single_file_source_allowed(webui.preset_arch(preset, path))

    assert not files_allowed(LTX25_PRESET)
    assert not files_allowed(webui.CUSTOM, LTX25_REPO)  # Custom with a typed LTX-2.5 path
    assert files_allowed(webui.CUSTOM, "")
    assert files_allowed(webui.CUSTOM, "Lightricks/LTX-2.3")
    assert files_allowed("MOSS-Image-Base")
    # the page re-evaluates it when the path changes too, not only the preset (the radio would stay visible): the
    # radio and the single-file fields follow the page's model source, which the path's changes move
    import inspect

    src = inspect.getsource(webui.build_page)
    assert 'w["model_path"].on_value_change(follow_model_state)' in src
    assert src.count("single_file_source_allowed(m.effective)") >= 2


def _form_with(loaded, monkeypatch):
    class Box:
        def __init__(self, value=None):
            self.value = value

    class DatasetBox(Box):
        selected: list = []

    monkeypatch.setattr(webui.ui, "notify", lambda *a, **kw: None)
    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.apply_family_support = lambda *a, **kw: []
    return f


def test_the_effective_family_ignores_a_hidden_single_file_name(monkeypatch):
    loaded = TrainConfig(model_path=LTX25_REPO, model_source="hf", datasets=[{"path": "a"}])
    f = _form_with(loaded, monkeypatch)
    f.from_config(loaded)
    f.w["transformer_file"].value = "qwen_image_2.1_bf16.safetensors"  # kept after the field was hidden
    assert f.effective_family() == "ltx25"
    assert f.to_config().arch_name() != "ltx25"  # what the download button used to pass
    f.w["model_preset"].value = "MOSS-Image-Base"
    assert f.effective_family() == "moss_image"


def test_an_explicit_model_arch_of_a_loaded_config_keeps_a_renamed_folder_ltx25(monkeypatch):
    loaded = TrainConfig(model_arch="ltx25", model_path="D:/models/my_video_model", model_source="files",
                         datasets=[{"path": "a"}])
    f = _form_with(loaded, monkeypatch)
    f.from_config(loaded)
    assert f.w["model_source"].value == webui.HF_SOURCE
    assert f.effective_family() == "ltx25"
    # the model is changed by hand: the explicit family no longer applies
    f.w["model_path"].value = "D:/models/another"
    assert f.effective_family() == "moss_image"
