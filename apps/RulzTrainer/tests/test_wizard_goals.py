"""The wizard's Style and Object goals (4.19.0): no likeness probes, references or probe-dependent options, the object's
mirrored copies, the review's lines and the sample prompts. The character goal is covered by the other wizard tests."""
import sys
from dataclasses import fields
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.config import PRESETS, TrainConfig, apply_preset  # noqa: E402

MODELS = {"krea2": "krea/Krea-2-Raw", "qwen_image21": "Qwen/Qwen-Image-2.1", "sdxl": "stabilityai/stable-diffusion-xl-base-1.0"}
GPU24 = [{"total": 24000}]
PROBE_ONLY = ("probe_checks", "likeness_best_min_kept", "race_drop_drift", "block_audit_every", "resolution_step_up",
              "race", "likeness_lr_control", "likeness_patience", "reward_steps", "selftrain")
FIELDS = {f.name for f in fields(TrainConfig)}
INFO = ("Style and object runs have no likeness score: pick the best checkpoint by eye from the samples, Test LoRAs, "
        "or Blind compare on Previous Runs.")


def _recs(family, goal):
    return webui.wizard_recommendations(TrainConfig(model_path=MODELS[family]), goal, GPU24, None)


@pytest.mark.parametrize("goal", ["style", "object"])
@pytest.mark.parametrize("family", sorted(MODELS))
def test_no_references_probes_or_probe_options(family, goal):
    r = _recs(family, goal)
    for key in ("face_refs", "body_refs", "probe_every", "probe_face_prompt", "probe_body_prompt", "probe_steps",
                "probe_cfg", "region_weights", "crop_augment", "isolation", *PROBE_ONLY):
        assert key not in r, key
    assert r["sample_every"][0] > 0  # previews are what the checkpoints are judged by
    # the recommendations laid over a config of the family still validate (with the probes off)
    values = {k: v[0] for k, v in r.items() if k in FIELDS and k not in ("resolutions", "multi_gpu")}
    cfg = TrainConfig(model_path=MODELS[family], **values)
    assert cfg.probe_every == 0 and not cfg.face_refs and not cfg.body_refs
    cfg.validate()


def test_flip_augment_by_goal():
    for family in MODELS:
        on, why = _recs(family, "object")["flip_augment"]
        assert on is True and "not symmetric" in why and "text" in why and "logo" in why and "starting value" in why
        assert _recs(family, "style")["flip_augment"][0] is True
        assert _recs(family, "character")["flip_augment"][0] is False


def test_object_uses_the_concept_values_and_style_its_own():
    r = _recs("krea2", "object")
    assert (r["lora_rank"][0], r["learning_rate"][0], r["timestep_sampling"][0]) == (16, 1e-4, "logit_normal")
    s = _recs("krea2", "style")
    assert (s["lora_rank"][0], s["timestep_sampling"][0]) == (32, "logsnr")
    q = _recs("qwen_image21", "object")  # Fizgig's person recipe, said to be unmeasured on objects
    assert (q["lora_rank"][0], q["learning_rate"][0]) == (8, 2e-4)
    assert "not measured on objects" in q["lora_rank"][1] and "not measured on objects" in q["learning_rate"][1]


def test_dropping_the_identity_recipe_leaves_a_valid_config():
    """What the wizard's set-up does to a form that had the identity recipe on (NO_LIKENESS_OFF over the preset's keys
    at their defaults): probes off, nothing left that needs them."""
    data = apply_preset({"model_path": MODELS["krea2"], "face_refs": ["a.png"], "body_refs": ["b.png"],
                         "probe_checks": ["face_front"], "likeness_best_min_kept": 0.5}, "identity")
    defaults = TrainConfig()
    for key in PRESETS["identity"]:
        data[key] = getattr(defaults, key)
    for key, value in webui.NO_LIKENESS_OFF.items():
        data[key] = [] if key in ("face_refs", "body_refs", "probe_checks") else value
    data["preset"] = ""
    cfg = TrainConfig.from_dict(data)
    cfg.validate()
    assert cfg.probe_every == 0 and not cfg.face_refs and not cfg.body_refs and not cfg.probe_checks
    assert webui.GOAL_KIND == {"style": "style", "object": "thing"}  # the dataset Kinds the wizard picks


@pytest.mark.parametrize("goal", ["style", "object"])
def test_review_has_no_character_warnings_and_one_info_line(goal):
    cfg = TrainConfig(model_path=MODELS["krea2"], sample_every=250, sample_prompts=["a photo of zxq"])
    issues = webui.review_issues(cfg, goal, None, 1)
    texts = [t for _, t in issues]
    assert ("info", INFO) in issues
    assert not any("references" in t or "likeness" in t.lower() and t != INFO or "Probes render" in t for t in texts)
    assert not any("No sample prompts" in t for t in texts)
    # the same config under the character goal does warn about its missing references
    assert any("No face or body references" in t for _, t in webui.review_issues(cfg, "character", None, 1))
    # an identity preset on the config does not bring the character warnings back for these goals
    with_preset = TrainConfig.from_dict(apply_preset({"model_path": MODELS["krea2"]}, "identity"))
    assert not any("No face or body references" in t for _, t in webui.review_issues(with_preset, goal, None, 1))


@pytest.mark.parametrize("goal", ["style", "object"])
def test_review_warns_without_samples(goal):
    for kw in ({"sample_every": 0, "sample_prompts": ["x"]}, {"sample_every": 100, "sample_prompts": []}):
        issues = webui.review_issues(TrainConfig(model_path=MODELS["krea2"], **kw), goal, None, 1)
        assert any(level == "warning" and "No sample prompts" in t for level, t in issues)


def test_suggested_prompts_for_an_object_use_the_trigger():
    prompts = webui.suggested_prompts("object", "zxq dog")
    assert len(prompts) == 3 and all("zxq dog" in p for p in prompts)
    assert all("{" not in p for p in prompts)
    assert all("the subject" in p for p in webui.suggested_prompts("object", ""))
    assert all("zxq style" in p for p in webui.suggested_prompts("style", "zxq"))


def test_goal_constants():
    assert list(webui.WIZARD_GOALS) == ["character", "style", "object"]
    assert webui.NO_LIKENESS_GOALS == ("style", "object")
    assert set(webui.GOAL_START) == set(webui.GOAL_WIZARD_TITLE) == set(webui.GOAL_PHOTOS) == set(webui.WIZARD_GOALS)
