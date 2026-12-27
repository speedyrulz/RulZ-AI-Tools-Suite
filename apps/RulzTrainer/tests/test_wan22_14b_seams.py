"""Wan 2.2 A14B across the seams: every config a user can arrive at (TrainConfig defaults with the model picked, the
WebUI form's defaults, the wizard's recommendations per goal, the Optimizer's recommendation, the check run's cases)
passes both the run-start checks (validate: capabilities.py's table) and the trainer's own (runplan's expert-pair
settings); and every setting the trainer refuses or switches off for the pair is in capabilities.py's table, so the
WebUI greys it out instead of the run dying at its start."""
import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulztrainer import capabilities, runplan  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

FAMILIES = {"wan22_14b": "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "wan22_14b_i2v": "Wan-AI/Wan2.2-I2V-A14B-Diffusers"}
FILES = {"wan22_14b": ("wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
                       "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"),
         "wan22_14b_i2v": ("wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                           "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors")}


def both_checks(cfg: TrainConfig) -> TrainConfig:
    """validate() (the capabilities table, as at the run's start) and the trainer's expert-pair settings: the run
    switches lora_ema / remote_render off itself, then refuses what it cannot do."""
    cfg = dataclasses.replace(cfg)
    runplan.expert_pair_settings(cfg)  # (the trainer runs it ahead of validate)
    cfg.validate()
    runplan.check_expert_pair_settings(cfg)
    return cfg


def sources(fam: str, tmp_path: Path) -> list[TrainConfig]:
    """The ways a user names the model: the diffusers repo (hf), Comfy-Org's files left to the download, and both
    expert files set."""
    high, low = (tmp_path / n for n in FILES[fam])
    for p in (high, low):
        p.write_bytes(b"x")
    common = dict(model_arch=fam, datasets=[{"path": str(tmp_path)}])
    return [TrainConfig(model_path=FAMILIES[fam], model_source="hf", **common),
            TrainConfig(model_path=FAMILIES[fam], model_source="files", **common),
            TrainConfig(model_path=FAMILIES[fam], model_source="files", transformer_file=str(high),
                        transformer_file_2=str(low), **common)]


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_defaults_with_the_model_picked_pass(fam, tmp_path):
    for cfg in sources(fam, tmp_path):
        out = both_checks(cfg)
        assert out.lora_ema == 0.0 and out.remote_render == "off"


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_webui_form_defaults_pass(fam, tmp_path):
    webui = pytest.importorskip("webui")

    class Box:
        def __init__(self, value=None):
            self.value = value

    class DatasetBox(Box):
        selected: list = []

    loaded = TrainConfig(model_path=FAMILIES[fam], datasets=[{"path": str(tmp_path)}])
    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.from_config(loaded)
    f.w["datasets"].value = loaded.datasets
    out = both_checks(f.to_config())
    assert out.arch_name() == fam


@pytest.mark.parametrize("fam", list(FAMILIES))
@pytest.mark.parametrize("goal", ["character", "style", "object"])
def test_wizard_recommendations_pass(fam, goal, tmp_path):
    webui = pytest.importorskip("webui")
    for cfg in sources(fam, tmp_path):
        for vram in (16, 24, 32, 48, 96):
            rec = webui.wizard_recommendations(cfg, goal, [{"total": vram * 1024}], None)
            known = {f.name for f in dataclasses.fields(TrainConfig)}
            applied = dataclasses.replace(cfg, **{k: v for k, (v, _) in rec.items() if k in known})
            both_checks(applied)


def _optimizer():
    opt_root = ROOT.parent / "RulZ-AI-Trainer-Optimizer"
    if not (opt_root / "rulz_optimizer").is_dir():
        pytest.skip("the Optimizer is not beside the trainer")
    sys.path.insert(0, str(opt_root))
    from rulz_optimizer.knowledge import load
    from rulz_optimizer.recommend import Goals, recommend

    return load(), Goals, recommend


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_optimizer_recommendation_passes(fam, tmp_path):
    knowledge, Goals, recommend = _optimizer()
    if fam not in knowledge.models:
        pytest.skip(f"the Optimizer has no {fam} model")
    for goal in ("balanced", "likeness", "style"):
        for vram in (None, 16.0, 24.0, 48.0):
            try:
                rec = recommend(knowledge, fam, None, Goals(goal=goal, vram_gb=vram))
            except ValueError:  # (a goal name this Optimizer does not know)
                continue
            data = {**rec.config(), "datasets": [{"path": str(tmp_path)}]}
            cfg = TrainConfig.from_dict(data)
            assert cfg.arch_name() == fam
            both_checks(cfg)


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_check_run_cases_pass(fam, tmp_path):
    from rulztrainer import checkrun

    cases = [c for c in checkrun.CASES if fam in c.families]
    assert cases
    for case in cases:
        for cfg in sources(fam, tmp_path):
            over = {k: v for k, v in case.overrides.items() if not (isinstance(v, str) and v.startswith("<"))}
            both_checks(dataclasses.replace(cfg, **over))


# every setting check_expert_pair_settings refuses, with a value it refuses, and what expert_pair_settings switches off
REFUSED = {"block_swap": 4, "compile_model": True, "checkpoint_keep_blocks": 3, "multi_gpu": "data_parallel",
           "finetune": True, "race": True, "race_follow": True, "race_configs": [{"name": "a"}, {"name": "b"}],
           "probe_async": True, "sample_async": True, "maps_async": True, "sweep_async": True,
           "sample_model_path": "x.safetensors", "block_audit_every": 2, "isolation": True, "selftrain": True,
           "reward_steps": 10, "soup_files": ["a.safetensors"], "noise_files": ["a.safetensors"],
           "activation_offload": True}


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_every_runplan_refusal_and_switch_off_has_a_capabilities_rule(fam):
    rules = capabilities.rules_for(fam)
    for key, value in REFUSED.items():
        with pytest.raises(ValueError):  # (the list is runplan's own: each one is refused there)
            runplan.check_expert_pair_settings(TrainConfig(model_arch=fam, **{key: value}))
        assert key in rules, f"{key}: refused by runplan, not in capabilities.py (the WebUI would leave it on)"
        assert not rules[key].allows(value), key
        assert rules[key].allows(getattr(TrainConfig(), key)), f"{key}: the default must pass"
    for key, value in runplan.EXPERT_PAIR_OFF.items():
        assert key in rules and rules[key].allows(value), key
    # and every key the start check reads is in REFUSED (a key added there without a rule fails here)
    import inspect

    source = inspect.getsource(runplan.check_expert_pair_settings)
    read = set(__import__("re").findall(r'g\("([a-z_]+)"', source))
    assert read <= set(REFUSED), sorted(read - set(REFUSED))
