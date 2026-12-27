"""WebUI wiring for LTX-2.3 (ltx2): model choices, card, memory, targets, audio_loss_weight, capabilities, samples MP4, wizard, help."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import archs, capabilities  # noqa: E402
from rulztrainer.config import ARCH_DEFAULT_TARGETS, MODEL_PRESETS, TrainConfig  # noqa: E402

LTX2_PRESET = "LTX-2.3"
LTX2_REPO = "Lightricks/LTX-2.3"


def test_model_choice_and_card():
    assert MODEL_PRESETS[LTX2_PRESET] == LTX2_REPO
    assert webui.preset_arch(LTX2_PRESET) == "ltx2"
    assert "ltx2" in webui.VIDEO_ARCHS
    assert LTX2_PRESET in webui.MODEL_NOTES
    badge, text = webui.MODEL_NOTES[LTX2_PRESET]
    assert badge == "Experimental"
    assert "LTX-2 Community License" in text
    assert "Not yet tested on the real model" in text
    assert "2.5" not in text


def test_memory_row_and_block_count():
    assert webui.N_BLOCKS["ltx2"] == archs.arch_by_name("ltx2").n_blocks == 48
    row = webui.MODEL_GB["ltx2"]
    assert row["bf16"] == 38.0
    assert row["int8"] == 19.0
    assert row["nvfp4"] == 11.0
    assert webui.plan_quant_of("ltx2", "files", "bf16", 80, "auto") == "bf16"
    assert webui.plan_quant_of("ltx2", "files", "bf16", 48, "auto") == "int8"
    assert webui.plan_quant_of("ltx2", "files", "bf16", 24, "auto") == "nvfp4"
    assert webui.model_fit_text("ltx2", 32) == "Fits your GPU"
    assert webui.model_fit_text("ltx2", 24) == "Fits your GPU"  # int8 19 GB (transformer without the 4 GB connectors)
    assert webui.model_fit_text("ltx2", 16) == "Fits in 4-bit"  # nvfp4 11 GB


def test_download_choices_and_target_groups():
    assert list(webui.file_quant_options("ltx2", "model")) == ["bf16", "fp8"]
    assert list(webui.file_quant_options("ltx2", "text")) == ["fp8_scaled", "bf16", "fp4_mixed"]
    arch = archs.arch_by_name("ltx2")
    ltx_targets = set(webui.TARGETS) | {t for t, (fs, _) in webui.EXTRA_TARGETS.items() if "ltx2" in fs}
    assert ltx_targets == set(arch.GROUPS) == set(arch.target_groups)
    assert len(ltx_targets) == 17
    assert set(ARCH_DEFAULT_TARGETS["ltx2"]) <= ltx_targets


def test_wizard_recommendations_and_review():
    cfg = TrainConfig(model_path=LTX2_REPO)
    r = webui.wizard_recommendations(cfg, "character", [{"total": 32 * 1024}], None)
    assert r["transformer_quant"][0] == "auto"
    assert "estimate" in r["transformer_quant"][1].lower()
    assert r["text_encoder_quant"][0] == "auto"
    assert r["timestep_sampling"][0] == "reference"
    assert r["timestep_shift"][0] == 1.0
    assert r["sample_steps"][0] == 8
    assert r["sample_cfg"][0] == 1.0
    assert r["probe_steps"][0] == 8
    assert r["probe_cfg"][0] == 1.0
    assert "region_weights" not in r

    no_turbo = TrainConfig(model_path=LTX2_REPO, turbo_lora="")
    r2 = webui.wizard_recommendations(no_turbo, "character", [{"total": 32 * 1024}], None)
    assert r2["sample_steps"][0] == 30
    assert r2["sample_cfg"][0] == 3.0
    assert r2["probe_steps"][0] == 30
    assert r2["probe_cfg"][0] == 3.0

    issues = [t for _, t in webui.review_issues(cfg, "character", None, 1)]
    assert any("LTX-2.3" in t and "LTX-2 Community License" in t for t in issues)
    assert all("2.5" not in t for t in issues)


def test_capabilities_ui_reasons_for_ltx2():
    """The Form applies capabilities.py rules automatically for ltx2."""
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
        "model_preset": Box(LTX2_PRESET),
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

    reset = f.apply_family_support("ltx2")
    assert set(reset) >= {"region_weights", "id_loss_weight", "training_maps", "train_text_embedder", "optimizer"}
    assert f.w["region_weights"].value is False and not f.w["region_weights"].enabled
    assert f.w["id_loss_weight"].value == 0.0 and not f.w["id_loss_weight"].enabled
    assert f.w["training_maps"].value is False and not f.w["training_maps"].enabled
    assert f.w["train_text_embedder"].value is False and not f.w["train_text_embedder"].enabled
    assert f.w["max_token_length"].value == 512 and not f.w["max_token_length"].enabled  # ignored, not reset
    assert f.w["optimizer"].value == "adamw8bit"
    assert set(f.w["optimizer"].options) == {"adamw8bit", "keel5"}
    for k, note in notes.items():
        assert note.visible and note.text == capabilities.reason("ltx2", k)


def test_audio_loss_weight_round_trip_through_form():
    class Box:
        def __init__(self, value=None):
            self.value = value

    class DatasetBox(Box):
        selected: list = []

    loaded = TrainConfig(model_path=LTX2_REPO, audio_loss_weight=0.5, datasets=[{"path": "a"}])
    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.from_config(loaded)
    assert f.w["audio_loss_weight"].value == 0.5
    f.w["datasets"].value = loaded.datasets
    assert f.to_config().audio_loss_weight == 0.5
    f.w["audio_loss_weight"].value = 0.0
    assert f.to_config().audio_loss_weight == 0.0
    f.w["audio_loss_weight"].value = None  # emptied box returns default 1.0
    assert f.to_config().audio_loss_weight == 1.0


def test_samples_tab_mp4_with_sound_beside_webp(tmp_path):
    from fastapi import HTTPException

    still = tmp_path / "step000100_0.png"
    still.write_bytes(b"png")
    assert webui.sample_media(still) == ("image", still)

    # MP4 alone without a WebP keeps the PNG
    mp4 = tmp_path / "step000100_0.mp4"
    mp4.write_bytes(b"mp4")
    assert webui.sample_media(still) == ("image", still)

    # WebP + MP4 -> play the MP4 with sound
    webp = tmp_path / "step000100_0.webp"
    webp.write_bytes(b"webp")
    assert webui.sample_media(still) == ("video", mp4)
    assert webui.sample_media(webp) == ("video", mp4)
    assert webui.video_url(mp4).startswith("/rz-video?path=")

    # WebP without MP4 -> keep the WebP
    mp4.unlink()
    assert webui.sample_media(still) == ("image", webp)

    # /rz-video serves MP4 files only
    mp4.write_bytes(b"mp4")
    resp = webui._serve_video(str(mp4))
    assert resp.media_type == "video/mp4"
    with pytest.raises(HTTPException) as exc:
        webui._serve_video(str(still))
    assert exc.value.status_code == 404


def test_help_mentions_ltx2():
    assert "## LTX-2.3" in webui.HELP
    section = webui.HELP.split("## LTX-2.3", 1)[1]
    assert "LTX-2 Community License" in section
    assert "Gemma 3 12B" in section
    assert "8k + 1" in section
    assert "Audio loss weight" in section
    assert "Not yet tested on the real model" in section
    assert "2.5" not in section
