"""WebUI wiring for Wan 2.2 TI2V-5B (wan22_5b): model choices, card, memory table, block count, downloads, wizard, help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer.config import MODEL_PRESETS, TrainConfig  # noqa: E402

WAN22_PRESET = "Wan 2.2 TI2V-5B"
WAN22_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def test_model_choice_and_card():
    assert MODEL_PRESETS[WAN22_PRESET] == WAN22_REPO
    assert webui.preset_arch(WAN22_PRESET) == "wan22_5b"
    assert "wan22_5b" in webui.VIDEO_ARCHS
    assert WAN22_PRESET in webui.MODEL_NOTES
    badge, text = webui.MODEL_NOTES[WAN22_PRESET]
    assert badge == "Experimental"
    assert "Apache-2.0" in text
    assert "Not yet tested on the real model" in text


def test_memory_row_and_block_count():
    assert webui.N_BLOCKS["wan22_5b"] == 30
    row = webui.MODEL_GB["wan22_5b"]
    assert row["bf16"] == 10.0
    assert row["int8"] == 5.0
    assert row["nvfp4"] == 3.0
    assert webui.plan_quant_of("wan22_5b", "files", "bf16", 24, "auto") == "bf16"
    assert webui.plan_quant_of("wan22_5b", "files", "bf16", 16, "auto") == "int8"
    assert webui.plan_quant_of("wan22_5b", "files", "bf16", 8, "auto") == "nvfp4"
    assert webui.model_fit_text("wan22_5b", 16) == "Fits your GPU"


def test_comfy_download_choices():
    assert list(webui.file_quant_options("wan22_5b", "model")) == ["bf16"]
    assert list(webui.file_quant_options("wan22_5b", "text")) == ["bf16", "fp8_scaled", "int8_convrot"]


def test_wizard_recommendations_and_review():
    cfg = TrainConfig(model_path=WAN22_REPO)
    r = webui.wizard_recommendations(cfg, "character", [{"total": 16 * 1024}], None)
    assert r["transformer_quant"][0] == "auto"
    assert "estimate" in r["transformer_quant"][1].lower()
    assert r["text_encoder_quant"][0] == "auto"
    assert r["timestep_sampling"][0] == "reference"
    assert r["timestep_shift"][0] == 1.0
    assert r["sample_steps"][0] == 40
    assert r["sample_cfg"][0] == 5.0
    assert r["probe_steps"][0] == 40
    assert r["probe_cfg"][0] == 5.0
    issues = [t for _, t in webui.review_issues(cfg, "character", None, 1)]
    assert any("Wan 2.2 TI2V-5B" in t and "Apache-2.0" in t for t in issues)


def test_help_mentions_wan22():
    assert "## Wan 2.2 TI2V-5B" in webui.HELP
    section = webui.HELP.split("## Wan 2.2 TI2V-5B", 1)[1]
    assert "Apache-2.0" in section
    assert "UMT5-XXL" in section
    assert "4k + 1" in section
    assert "Not yet tested on the real model" in section
