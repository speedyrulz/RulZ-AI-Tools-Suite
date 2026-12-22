"""Bugs found reading the Guide's recommendations and the Train tab's number boxes: what the set-up puts in the form and
what 0 in a box does."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.app import guide as G  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

RAW = "krea/Krea-2-Raw"


def _set_up(goal: str, vram_mb: int = 24000, **values):
    """A form after the Guide's set-up for `goal` on one card."""
    form = webui.headless_form()
    for key, value in values.items():
        form.w[key].value = value
    g = G.Guide(form.w, form)
    g.recommend = lambda cfg: G.wizard_recommendations(cfg, g.goal, g.smi, g.data, g.focus)
    g.smi, g.data, g.goal = [{"total": vram_mb}], {"images": 100}, goal
    g.set_up_identity(True)
    return form, g


def test_an_interval_in_epochs_is_not_counted_as_steps_for_the_checkpoints_kept():
    cfg = TrainConfig(model_path=RAW, steps=2000, save_every=2, save_every_unit="epochs")
    for model in (RAW, "ideogram-ai/ideogram-4"):
        cfg.model_path = model
        assert "keep_checkpoints" not in G.wizard_recommendations(cfg, "character", [], {"images": 100})
    form, _ = _set_up("character", model_preset="Krea-2-Raw", save_every_unit="epochs", save_every=2,
                      keep_checkpoints=0)
    assert form.w["keep_checkpoints"].value == 0  # it was set to 8: the older checkpoints were deleted


def test_the_set_up_swaps_the_blocks_its_own_rank_needs():
    # a style on LTX-2.3 trains rank 64: the swap was counted before the rank was in and stayed 0 on 16 GB
    form, g = _set_up("style", 16384, model_preset="LTX-2.3")
    assert form.w["lora_rank"].value == 64
    assert g.recs["block_swap"][0] > 0
    assert form.w["block_swap"].value == g.recs["block_swap"][0]


@pytest.mark.parametrize("model,finetune", [("Wan-AI/Wan2.2-T2V-A14B-Diffusers", False), (RAW, True)])
def test_isolation_is_not_suggested_where_the_start_refuses_it(model, finetune):
    cfg = TrainConfig(model_path=model, finetune=finetune, trigger_word="gwelt")
    assert "isolation" not in G.wizard_recommendations(cfg, "character", [], None)
    lora = TrainConfig(model_path=RAW, trigger_word="gwelt")
    assert G.wizard_recommendations(lora, "character", [], None)["isolation"][0] is True


def test_a_parallel_race_with_save_every_0_saves_the_final_file_only():
    from rulztrainer.race_parallel import RaceParallelMixin

    lane = SimpleNamespace(name="a", state={"step": 3}, cfg=TrainConfig(steps=10, save_every=0, sample_every=0))
    assert RaceParallelMixin._rp_events(SimpleNamespace(), lane) is False  # it divided by zero after the first step


@pytest.mark.parametrize("values", [{"timestep_shift": 0.0}, {"timestep_shift": -1.0},
                                    {"content_power": 0.0, "timestep_sampling": "content"},
                                    {"content_power": 0.0, "timestep_sampling": "style"}])
def test_a_timestep_setting_that_trains_one_noise_level_only_is_refused(values):
    # shift 0 put every draw of the run at sigma 0.001 (nothing to learn there), without a word
    with pytest.raises(ValueError, match=next(iter(values))):
        TrainConfig(dataset_dir="x", **values).validate()
    TrainConfig(dataset_dir="x", timestep_shift=0.5, content_power=0.0).validate()  # (not read by logit_normal)
