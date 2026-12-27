"""Ostris MGIT's wiring in the places that name a model family: the config's constants and fields, the table of what the
family cannot do (rulztrainer/capabilities.py), the Wizard's recommendations, the download plan, the memory plan, the
remote-render recipe and the settings the form shows. The model itself (rulztrainer/mgit) and its training step have
their own tests; nothing here loads weights or touches a GPU."""
import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import capabilities as caps  # noqa: E402
from rulztrainer import comfy_files, modelstore, remoterender  # noqa: E402
from rulztrainer import config as C  # noqa: E402
from rulztrainer.app import guide, rules  # noqa: E402
from rulztrainer.config import ARCH_NAMES, MGIT_FIELDS, TrainConfig, family_named_in  # noqa: E402

REPO = "ostris/ostris_mgit_preview"
FIELDS = {f.name for f in dataclasses.fields(TrainConfig)}


def mgit(**kw) -> TrainConfig:
    kw.setdefault("model_arch", "ostris_mgit")
    kw.setdefault("model_source", "hf")
    kw.setdefault("model_path", REPO)
    kw.setdefault("timestep_sampling", "reference")
    return TrainConfig(**kw)


# ---------------------------------------------------------------- config: the family, its constants and its fields


@pytest.mark.parametrize("hint", [REPO, "ostris_mgit_preview.safetensors", "ostris-mgit", "Ostris MGIT", "ostris_mgit",
                                  "D:/models/ostris__ostris_mgit_preview", "C:\\models\\ostris_mgit_preview.safetensors"])
def test_the_family_is_found_by_its_names(hint):
    assert family_named_in(hint) == "ostris_mgit"


@pytest.mark.parametrize("hint", ["Anima-2.9B", "krea/Krea-2-Raw", "ostris/Z-Image-De-Turbo", "mgit", "ostris_mgitx", ""])
def test_other_names_are_not_taken_for_it(hint):
    assert family_named_in(hint) != "ostris_mgit"


def test_the_constants_of_the_family():
    assert "ostris_mgit" in ARCH_NAMES and C.ARCH_DEFAULT_TARGETS["ostris_mgit"] == ("q", "k", "v", "o", "ffn_up_gate",
                                                                                      "ffn_down")
    assert C.MODEL_PRESETS["Ostris-MGIT-Preview"] == REPO == C.MGIT_REPO
    assert C.ARCH_FULL_SAMPLE["ostris_mgit"] == (30, 3.5)
    assert (C.MGIT_FILE, C.MGIT_TOKENIZER_FOLDER, C.MGIT_MAX_TEXT_TOKENS) == (
        "ostris_mgit_preview.safetensors", "tokenizer", 256)
    assert "ostris_mgit" not in C.ARCH_TURBO and "ostris_mgit" not in C.ARCH_TRAINING_ADAPTER
    assert TrainConfig(model_path=REPO).arch_name() == "ostris_mgit"
    assert TrainConfig(model_path="D:/x/ostris_mgit_preview.safetensors").arch_name() == "ostris_mgit"


def test_the_fields_and_their_defaults():
    assert MGIT_FIELDS == ("mgit_first_step_chance", "mgit_feature_weight", "mgit_feature_cutoff", "mgit_temperature",
                           "mgit_temperature_end")
    d = TrainConfig()
    assert [getattr(d, k) for k in MGIT_FIELDS] == [0.1, 1.0, 0.2, 1.0, 0.2]
    mgit().validate()
    mgit(mgit_feature_weight=0.0, mgit_temperature_end=0.0, mgit_first_step_chance=1.0, mgit_feature_cutoff=1.0).validate()


@pytest.mark.parametrize("key,bad", [("mgit_first_step_chance", -0.1), ("mgit_first_step_chance", 1.5),
                                     ("mgit_feature_weight", -1.0), ("mgit_feature_cutoff", 1.1),
                                     ("mgit_feature_cutoff", -0.2), ("mgit_temperature", 0.0), ("mgit_temperature", -1.0),
                                     ("mgit_temperature_end", -0.5), ("mgit_temperature", float("nan")),
                                     ("mgit_first_step_chance", float("inf"))])
def test_a_bad_number_is_refused_naming_the_field(key, bad):
    with pytest.raises(ValueError, match=key):
        mgit(**{key: bad}).validate()


def test_the_fields_are_checked_on_every_family():
    """A saved config of another family with a nonsense value stops at the start rather than being carried along."""
    with pytest.raises(ValueError, match="mgit_temperature"):
        TrainConfig(model_arch="krea2", mgit_temperature=-1.0).validate()


# ---------------------------------------------------------------- capabilities


# every Ostris MGIT refusal: (field, a refused value, the config's fields to set along with it)
MGIT_BAD = [
    ("dop_weight", 2.0, {"isolation": True}), ("region_prior_weight", 0.5, {}), ("id_loss_weight", 0.5, {}),
    ("reward_steps", 10, {}), ("attn_localize", True, {"trigger_word": "sks"}), ("id_align", True, {}),
    ("body_align", True, {}), ("optimizer", "keel5_fb", {}), ("optimizer", "keel3_fb", {}),
    ("optimizer", "hull", {"hull_rho": 0.01}), ("keel_face_gain", 0.5, {"optimizer": "keel5"}), ("loss_type", "band", {}),
    ("sample_sigmas", "1, 0.5", {}), ("signal_correction_noise", 0.1, {}),
    ("loss_weighting", "min_snr", {}), ("loss_weighting", "sigma_sqrt", {}),
    ("turbo_lora", "x.safetensors", {}), ("sample_lora", "x.safetensors", {}), ("training_adapter", "x.safetensors", {}),
    ("finetune", True, {}), ("race_parallel", True, {}), ("region_watch", True, {}), ("region_steer", True, {}),
    ("region_class_weights", "person:2", {}), ("element_boost", True, {}),
    ("holdout_track_best", True, {"holdout_images": 2}), ("holdout_patience", 3, {"holdout_images": 2}),
    ("keel_lookahead_holdout", True, {"keel_lookahead": True, "optimizer": "keel5", "holdout_images": 2}),
    ("step_up_holdout", True, {"resolution_step_up": True, "resolutions": [0.25, 1.0], "probe_every": 50,
                               "face_refs": ["face.png"]}),
    ("lora_init", "eva", {}), ("train_text_embedder", True, {}),
    ("sample_frames", 4, {}), ("probe_frames", 4, {}), ("train_frames", 4, {}), ("background_kept", "half", {}),
]
MGIT_IGNORED = {"resolution_shift", "text_encoder_quant"}


def test_the_cases_cover_the_table():
    table = caps.rules_for("ostris_mgit")
    refused = {k for k, r in table.items() if not r.ignored}
    assert {k for k, _, _ in MGIT_BAD} == refused
    ignored = {k for k, r in table.items() if r.ignored}
    assert MGIT_IGNORED <= ignored  # (besides the settings every picture family ignores: sample shift, video modes, ...)
    assert not set(MGIT_FIELDS) & set(table)  # the family's own settings are never restricted on it


@pytest.mark.parametrize("key,bad,extra", MGIT_BAD, ids=[f"{k}={b}" for k, b, _ in MGIT_BAD])
def test_each_refusal_trips_and_the_reset_value_passes(key, bad, extra):
    with pytest.raises(ValueError, match=key) as err:
        mgit(**{**extra, key: bad}).validate()
    assert "Ostris MGIT" in str(err.value) or key.endswith("_frames")
    rule = caps.rules_for("ostris_mgit")[key]
    mgit(**{**extra, key: rule.default}).validate()  # what the WebUI puts the setting back to is accepted
    assert key in caps.violations("ostris_mgit", {**extra, key: bad}, ignore_when=True)
    assert key not in caps.violations("ostris_mgit", {**extra, key: rule.default})


def test_the_defaults_trip_nothing():
    cfg = mgit()
    assert caps.violations("ostris_mgit", cfg) == {}
    cfg.validate()


@pytest.mark.parametrize("goal", ["character", "style", "object"])
@pytest.mark.parametrize("gb", [8, 12, 16, 24])
def test_the_wizards_picks_trip_nothing(goal, gb):
    """Whatever the card (small ones add block swap and smaller pictures) and the goal, what the Wizard sets is accepted
    by the run-start check and breaks no rule of the family."""
    r = guide.wizard_recommendations(mgit(), goal, [{"total": gb * 1024}], None)
    picks = {k: v[0] for k, v in r.items() if k in FIELDS and k not in ("face_refs", "body_refs")}
    cfg = mgit(**picks)
    assert caps.violations("ostris_mgit", cfg) == {}
    cfg.validate()


def test_the_dop_weight_is_refused_only_with_isolation():
    mgit(dop_weight=2.0, isolation=False).validate()  # the trainer's default weight with isolation off: nothing runs it
    with pytest.raises(ValueError, match="dop_weight"):
        mgit(dop_weight=2.0, isolation=True).validate()
    mgit(dop_weight=0.0, isolation=True).validate()


def test_what_stays_on():
    on = {"region_weights": True, "caption_dropout": 0.1, "flip_augment": True, "batch_size": 2, "gradient_accumulation": 2,
          "lora_ema": 0.98, "weight_noise": 0.01, "per_image_lr": True, "probe_every": 50, "sample_every": 100,
          "timestep_sampling": "reference", "optimizer": "adamw8bit", "transformer_quant": "int8_convrot"}
    on = {k: v for k, v in on.items() if k in FIELDS}
    assert caps.violations("ostris_mgit", on, ignore_when=True) == {}
    for sampling in C.TIMESTEP_SAMPLINGS:
        assert caps.violations("ostris_mgit", {"timestep_sampling": sampling}, ignore_when=True) == {}
    assert "region_weights" not in caps.rules_for("ostris_mgit")


def test_the_other_families_see_the_family_settings_as_ignored():
    for family in ARCH_NAMES:
        if family == "ostris_mgit":
            continue
        table = caps.rules_for(family)
        for key in MGIT_FIELDS:
            rule = table[key]
            assert rule.ignored and rule.allows(getattr(TrainConfig(), key)), (family, key)
        assert caps.violations(family, TrainConfig(model_arch=family)).keys().isdisjoint(MGIT_FIELDS)


def test_the_defaults_of_the_other_families_still_pass():
    """The new table rows and fields leave every other family's default config as it was: nothing is refused."""
    for family in ARCH_NAMES:
        if family == "ostris_mgit":
            continue
        assert caps.violations(family, TrainConfig(model_arch=family)) == {}, family


def test_the_reasons_are_short_and_plain():
    for key, rule in caps.rules_for("ostris_mgit").items():
        assert rule.reason and len(rule.reason) < 300, key
        assert "Ostris MGIT" in caps.message("ostris_mgit", rule, rule.default) or rule.ignored


# ---------------------------------------------------------------- the form's tables


def test_the_block_count_and_the_visibility_of_the_settings():
    assert rules.N_BLOCKS["ostris_mgit"] == 36
    for key in MGIT_FIELDS:
        assert rules.VISIBLE[key] == {"family": ["ostris_mgit"]}


def test_the_memory_rows_and_what_auto_picks_fit_the_card():
    row = guide.MODEL_GB["ostris_mgit"]
    assert row["bf16"] > row["int8"] > row["nvfp4"] > 0
    assert 13.5 <= row["bf16"] <= 15 and 6.5 <= row["int8"] <= 8 and 3.5 <= row["nvfp4"] <= 5
    assert guide.model_gb_row(mgit()) == row
    assert "ostris_mgit" in guide.AUTO_QUANT_BY_CARD
    for vram, want in ((24, "bf16"), (22, "bf16"), (16, "int8"), (12, "nvfp4"), (10, "nvfp4")):
        assert row[want] + guide.STEP_HEADROOM_GB <= vram, vram  # what auto picks fits (int8 peaked at 12.2 GB)
        assert guide.plan_quant_of("ostris_mgit", "hf", "int8_convrot", vram, "auto") == want, vram
        # a repackaged file does not exist: the single file is bf16 and quantized as it loads, from either source
        assert guide.plan_quant_of("ostris_mgit", "files", "int8_convrot", vram, "auto") == want, vram
    assert guide.measured_quant("ostris_mgit", "files", "int8_convrot", None, "auto") is None  # a card unknown: no claim
    assert guide.plan_quant_of("ostris_mgit", "hf", "int8_convrot", 16, "nvfp4") == "nvfp4"


def test_the_settings_schema_names_the_family_options():
    import json

    schema = json.loads((Path(rules.__file__).parent / "settings_schema.json").read_text(encoding="utf-8"))
    by_key = {e["key"]: e for e in schema["settings"]}
    for key in MGIT_FIELDS:
        entry = by_key[key]
        assert entry["family_note"] == "ostris_mgit only" and entry["subgroup"] == "Family options"
        assert entry["type"] == "float" and entry["hint"] and entry["label"]
    help_texts = json.loads((Path(rules.__file__).parent / "help" / "settings.json").read_text(encoding="utf-8"))
    for key in MGIT_FIELDS:
        assert "experimental" in help_texts[key]["long"].lower() and help_texts[key]["topics"] == ["ostris-mgit"]


# ---------------------------------------------------------------- the Wizard


GPU = [{"total": 24 * 1024}]


def recs(goal="character", gpus=GPU, **kw):
    return guide.wizard_recommendations(mgit(**kw), goal, gpus, None)


@pytest.mark.parametrize("goal", ["character", "style", "object"])
def test_the_wizard_defaults(goal):
    r = recs(goal)
    assert r["timestep_sampling"][0] == "reference" and r["timestep_shift"][0] == 1.0
    assert r["lora_rank"][0] == 16 and r["lora_alpha"][0] == 16.0
    assert r["optimizer"][0] == "adamw8bit" and r["learning_rate"][0] == 1e-4
    assert (r["sample_steps"][0], r["sample_cfg"][0]) == (30, 3.5)
    assert r["transformer_quant"][0] == "auto" and r["text_encoder_quant"][0] == "auto"
    assert r["turbo_mode"][0] == "none"
    assert "sample_model_path" not in r and "adapter_mode" not in r
    assert "not measured" in r["lora_rank"][1]  # ai-toolkit's values, not tuned here: the reasons say so
    if goal == "character":
        assert r["isolation"][0] is False  # its trigger-free pass has no noise level to hold against
        assert (r["probe_steps"][0], r["probe_cfg"][0]) == (30, 3.5)  # probes render on the model itself
        assert r["region_weights"][0] is True


def test_the_wizard_follows_the_card_for_the_precision():
    for vram in (24, 16, 8):
        r = recs(gpus=[{"total": vram * 1024}])
        assert r["transformer_quant"][0] == "auto" and "22 GB" in r["transformer_quant"][1]
    assert recs(model_source="files")["transformer_quant"][0] == "auto"


def test_the_family_values_the_wizard_puts_in_the_form():
    keys = guide.MODEL_WIZARD_AUTO["ostris_mgit"]
    assert {"timestep_sampling", "timestep_shift", "lora_rank", "lora_alpha", "optimizer", "learning_rate"} == set(keys)
    assert set(keys) <= set(guide.MODEL_AUTO_OFF)  # each one has a plain value to go back to after leaving the family


def test_the_wizard_leaves_other_families_alone():
    r = guide.wizard_recommendations(TrainConfig(model_path="Tongyi-MAI/Z-Image"), "character", GPU, None)
    assert r["lora_rank"][0] == 16 and "Ostris" not in " ".join(str(v[1]) for v in r.values())
    assert r["isolation"][0] in (True, False)


# ---------------------------------------------------------------- downloads and disk


def test_the_download_plan_is_the_one_file():
    cfg = TrainConfig(model_path=REPO)  # the default "files" source
    assert cfg.model_source == "files"
    plan = comfy_files.planned_downloads(cfg)
    assert [(f, r, p) for f, r, p in plan if f == "transformer_file"] == [
        ("transformer_file", REPO, "ostris_mgit_preview.safetensors")]
    got = {f for f, _, _ in comfy_files.planned_downloads(cfg)}
    assert got.isdisjoint({"text_encoder_file", "vae_file"})  # they are inside the one file
    own = TrainConfig(model_path=REPO, transformer_file="C:/x/ostris_mgit_preview.safetensors")
    assert "transformer_file" not in {f for f, _, _ in comfy_files.planned_downloads(own)}
    hf = TrainConfig(model_path=REPO, model_source="hf")
    assert "transformer_file" not in {f for f, _, _ in comfy_files.planned_downloads(hf)}  # mgit/loading.py downloads it


def test_the_helper_repos_hold_the_picture_feature_model():
    assert "google/siglip2-base-patch16-naflex" in modelstore.HELPER_REPOS


def test_the_run_plan_builds_the_model_on_the_meta_device():
    from rulztrainer import runplan

    shapes = runplan.target_shapes("ostris_mgit", C.ARCH_DEFAULT_TARGETS["ostris_mgit"], "", False)
    assert len(shapes) == 36 * 7
    assert sorted(set(shapes)) == [(1024, 4096), (4096, 4096), (4096, 12288), (12288, 4096)]


# ---------------------------------------------------------------- the render recipe on another machine


def test_the_recipe_hash_counts_the_temperature_for_this_family_only():
    base = {"model_arch": "ostris_mgit", "model_path": REPO, "sample_steps": 30}
    h = remoterender.recipe_hash({**base, "mgit_temperature": 1.0, "mgit_temperature_end": 0.2}, {})
    assert h != remoterender.recipe_hash({**base, "mgit_temperature": 0.5, "mgit_temperature_end": 0.2}, {})
    assert h != remoterender.recipe_hash({**base, "mgit_temperature": 1.0, "mgit_temperature_end": 0.0}, {})
    # a family that never reads them keeps the hash it had, whatever the fields hold
    other = {"model_arch": "krea2", "model_path": "krea/Krea-2-Raw", "sample_steps": 8}
    assert remoterender.recipe_hash(other, {}) == remoterender.recipe_hash(
        {**other, "mgit_temperature": 0.5, "mgit_temperature_end": 0.0}, {})
    # a config left on auto is found by the model's name
    auto = {"model_arch": "auto", "model_path": REPO}
    assert remoterender.recipe_hash({**auto, "mgit_temperature": 1.0}, {}) != remoterender.recipe_hash(
        {**auto, "mgit_temperature": 0.7}, {})
    assert remoterender.FAMILY_DIRS["ostris_mgit"] == "mgit"
