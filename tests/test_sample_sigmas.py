"""sample_sigmas: the exact noise levels the training samples visit (rulztrainer/samplesigmas.py). The list is read by
ai-toolkit's rules, every supported family's sampler calls the model at exactly those levels and ends at 0, and nothing
but the training samples uses it. Models here are stand-ins that note the noise level they are told."""
import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rulztrainer import capabilities, comfycard, remoterender, samplesigmas
from rulztrainer.archs import ARCH_NAMES, get_arch
from rulztrainer.config import TrainConfig
from rulztrainer.trainer import RenderJob, SampleSlot, Trainer, _Board

torch.set_num_threads(1)
REFUSED = {"sdxl", "ostris_mgit", "minimax_h3_image"}
SUPPORTED = sorted(set(ARCH_NAMES) - REFUSED)
LEVELS = (1.0, 0.9, 0.55, 0.25, 0.0)


# ---------------------------------------------------------------- the text
@pytest.mark.parametrize("given, want", [
    ("", ()), ("   ", ()), ("[]", ()), (None, ()), ([], ()),
    ("1.0, 0.75, 0.5, 0.25", (1.0, 0.75, 0.5, 0.25, 0.0)),
    ("1 0.75\t0.5 , 0.25,", (1.0, 0.75, 0.5, 0.25, 0.0)),
    ("[1.0, 0.5]", (1.0, 0.5, 0.0)), ([1.0, 0.5], (1.0, 0.5, 0.0)), ((1, "0.5"), (1.0, 0.5, 0.0)),
    ("0.25, 1, 0.5, 0.5, 0", (1.0, 0.5, 0.25, 0.0)),  # any order, duplicates and zeros go, the 0 is added
    ("1000, 750, 500, 250", (1.0, 0.75, 0.5, 0.25, 0.0)),  # above 1: the 0-1000 scale
    ("1000, 1, 0.5", (1.0, 0.001, 0.0005, 0.0)),  # one value above 1 decides for the whole list, as in ai-toolkit
    ("1500, 500, -3", (1.0, 0.5, 0.0)),  # held to 0..1
    ("1", (1.0, 0.0)), (1, (1.0, 0.0)), (999, (0.999, 0.0)), ("1e-1", (0.1, 0.0)),
])
def test_parse_follows_ai_toolkits_rules(given, want):
    assert samplesigmas.parse(given) == pytest.approx(want)


@pytest.mark.parametrize("bad", ["fast", "1.0; 0.5", "1.0, x", "nan", "1, inf", "[1, 0.5", "1.0 -> 0.5", ",", "0",
                                 "0, -1", [0.0], [1.0, None], [[1.0], 0.5], True])
def test_text_that_is_no_list_of_noise_levels_is_refused_at_config_time(bad):
    with pytest.raises(ValueError, match="^sample_sigmas"):
        TrainConfig(sample_sigmas=bad).validate()


@pytest.mark.parametrize("text", [
    "1,0, 0,75, 0,5, 0,25", "1,0, 0,75", "0,9 0,5", "0,9, 0,5", "1,0 0,75", "1, 0,75, 0,5", "1,0;0,75;0,5",
    "1,0,0,75,0,5,0,25", "0,9,0,5", "[1,0, 0,75]", ["1,0", "0,75"], "1.0, 0,75", "0,05 0,5", "0,75"])
def test_decimal_commas_are_refused_and_told_to_be_points(text):
    """The usual way to write 0.75 on a German Windows. "1,0, 0,75" was read as 1, 0, 0 and 75: a list of timesteps."""
    with pytest.raises(ValueError, match=r"^sample_sigmas .*decimal comma.*point"):
        TrainConfig(sample_sigmas=text).validate()


@pytest.mark.parametrize("text, want", [
    ("1, 0.75, 0.5", (1.0, 0.75, 0.5, 0.0)), ("1,0.75,0.5", (1.0, 0.75, 0.5, 0.0)),
    ("1.0,0.75,0.5,0", (1.0, 0.75, 0.5, 0.0)), ("1000, 750, 500", (1.0, 0.75, 0.5, 0.0)),
    ("1000,750,500", (1.0, 0.75, 0.5, 0.0)), ("1000,750,500,0", (1.0, 0.75, 0.5, 0.0)),
    ("0,250,500,750,1000", (1.0, 0.75, 0.5, 0.25, 0.0)), ("0, 250, 500", (0.5, 0.25, 0.0)),
    ("0,0.5,1", (1.0, 0.5, 0.0)), ("1,0", (1.0, 0.0)), ("0,1", (1.0, 0.0)), ("1000,0, 500,0", (1.0, 0.5, 0.0)),
    ([0, 250, 1000], (1.0, 0.25, 0.0)), ("1, 0, 0.5", (1.0, 0.5, 0.0))])
def test_a_list_with_commas_and_no_spaces_is_still_a_list(text, want):
    assert samplesigmas.parse(text) == pytest.approx(want)


def test_the_config_reads_text_a_yaml_list_a_number_and_nothing(tmp_path):
    f = tmp_path / "c.yaml"
    for line, text in (("sample_sigmas: 1.0, 0.75", "1.0, 0.75"), ("sample_sigmas: [1.0, 0.75]", "1.0, 0.75"),
                       ("sample_sigmas:\n  - 1000\n  - 500", "1000, 500"), ("sample_sigmas: 1", "1"),
                       ("sample_sigmas:", ""), ("sample_sigmas: []", ""), ("steps: 10", "")):
        f.write_text(line + "\n", encoding="utf-8")
        cfg = TrainConfig.load(f)
        assert cfg.sample_sigmas == text, line  # (one line of text, which is what both forms edit)
        cfg.validate()
        assert TrainConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))).sample_sigmas == text
    cfg = TrainConfig(sample_sigmas=[1.0, 0.5])  # (a config made in code)
    cfg.validate()
    assert cfg.sample_sigmas == "1.0, 0.5" and cfg.sample_levels() == (1.0, 0.5, 0.0)
    assert TrainConfig().sample_levels() == ()


# ---------------------------------------------------------------- the families
def test_three_families_refuse_it_by_name_and_all_the_others_take_it():
    for family in ARCH_NAMES:
        cfg = TrainConfig(model_arch=family, sample_sigmas="1.0, 0.5")
        found = capabilities.violations(family, cfg).get("sample_sigmas", "")
        assert bool(found) == (family in REFUSED), family
        if found:
            assert f"not available for {capabilities.display_name(family)}" in found
            with pytest.raises(ValueError, match="sample_sigmas '1.0, 0.5': not available for"):
                TrainConfig(model_arch=family, sample_sigmas="1.0, 0.5", timestep_sampling="reference").validate()
        assert "sample_sigmas" not in capabilities.violations(family, TrainConfig(model_arch=family)), family


class Flow:
    """Any family's model: the k-th step's velocity is k + 1 everywhere, and each call's noise level is noted."""

    audio_channels, shift, shift_video, shift_audio = 8, 5.0, 12.0, 3.0
    turbo_lora_attached, is_distilled, variant = False, False, "base"

    def modules(self):  # (Ideogram 4's guidance LoRA looks for its layers: none here)
        return []

    def __init__(self, channels, speed=1.0):
        self.latent_channels, self.speed, self.calls, self.targets = channels, speed, [], []

    def audio_frames_for(self, latent_frames):
        return 4

    def __call__(self, x, t, embeds, mask, **kw):
        self.calls.append(float(torch.as_tensor(t).reshape(-1)[0]) / 1000.0)
        self.targets.append(kw.get("target_timestep"))
        out = torch.full(tuple(x.shape), self.speed * len(dict.fromkeys(self.calls)))
        if kw.get("return_audio"):
            return out, torch.zeros_like(kw["audio_states"])
        if kw.get("audio") is not None:
            return out, torch.zeros_like(kw["audio"])
        return out


CHANNELS = {"moss_image": 128, "fibo2": 128, "krea2": 64, "qwen_image21": 64, "flux3_klein": 128, "flux2_klein": 128,
            "flux2_klein4b": 128, "ideogram4": 128, "ideogram46": 128, "minimax_h3": 24, "p_h3_image": 24, "pan2": 48,
            "wan22_5b": 48, "wan22_14b": 16, "wan22_14b_i2v": 16, "ltx2": 128, "ltx25": 128, "zimage": 64, "anima": 16}


def run(family, sigmas, steps=None, speed=1.0, **kw):
    model = Flow(CHANNELS[family], speed)
    text = torch.zeros(1, 3, 4), torch.ones(1, 3, dtype=torch.bool)
    if sigmas is not None:
        kw["sigmas"] = torch.tensor(sigmas, dtype=torch.float32)
    done = []
    out = get_arch(TrainConfig(model_arch=family)).sample(
        model, *text, *text, width=64, height=64, steps=steps or len(sigmas) - 1, seed=3, device="cpu",
        progress=lambda i, n: done.append((i, n)), **{"cfg": 1.0, "shift": 5.0, "skip_layer": -1, **kw})
    return model, out, done


def assert_visits(family, levels, **kw):
    """The model is called once a step at exactly `levels` (all but the final 0), each step goes from one level to the
    next, and the last one to 0."""
    model, out, done = run(family, levels, **kw)
    assert model.calls == pytest.approx(levels[:-1], abs=1e-6), family
    assert done == [(i + 1, len(levels) - 1) for i in range(len(levels) - 1)]
    _, noise, _ = run(family, levels, speed=0.0, **kw)
    moved = sum((b - a) * (k + 1) for k, (a, b) in enumerate(zip(levels[:-1], levels[1:], strict=True)))
    assert torch.allclose(out - noise, torch.full_like(out, moved), atol=1e-4), family
    return model


def test_every_supported_family_is_tested():
    assert set(CHANNELS) == set(SUPPORTED)


@pytest.mark.parametrize("family", SUPPORTED)
@pytest.mark.parametrize("levels", [LEVELS, (1.0, 0.0), (0.95, 0.875, 0.3, 0.0)])
def test_the_sampler_calls_the_model_at_exactly_the_given_levels(family, levels):
    assert_visits(family, levels)


@pytest.mark.parametrize("family", ["pan2", "wan22_5b", "wan22_14b", "ltx2", "ltx25", "minimax_h3"])
def test_a_clip_visits_the_same_levels(family):
    frames = {"minimax_h3": 22, "ltx2": 9, "ltx25": 9}.get(family, 5)
    assert_visits(family, LEVELS, frames=frames)


@pytest.mark.parametrize("family", SUPPORTED)
def test_guided_steps_call_both_passes_at_the_given_level(family):
    model, _, _ = run(family, LEVELS, cfg=3.0)
    assert list(dict.fromkeys(model.calls)) == pytest.approx(LEVELS[:-1], abs=1e-6)
    assert len(model.calls) in (4, 8)


@pytest.mark.parametrize("family", SUPPORTED)
def test_without_a_list_a_sampler_keeps_its_own_schedule(family):
    model, _, _ = run(family, None, steps=4)
    own = get_arch(TrainConfig(model_arch=family)).sample_sigmas(model, 4, 64, 64, 5.0)
    assert model.calls == pytest.approx([float(s) for s in own[:-1]], abs=1e-6)
    assert model.calls != pytest.approx(LEVELS[:-1], abs=1e-3)


def test_flux3s_flow_map_is_told_the_next_level_of_the_list(monkeypatch):
    from rulztrainer.flux3 import sampler

    monkeypatch.setattr(sampler, "uses_distilled_schedule", lambda model: True)
    model, _, _ = run("flux3_klein", LEVELS)
    assert [float(t) / 1000 for t in model.targets] == pytest.approx(LEVELS[1:], abs=1e-6)


def test_h3_keyframe_clips_visit_the_levels(monkeypatch):
    from rulztrainer.h3 import keyframes

    monkeypatch.setattr(keyframes, "forward_keyframes", lambda model, x, t, e, m, cond, refs=(), text_tags=None, **kw:
                        model(x, t, e, m, **kw))
    model = Flow(24)
    text = torch.zeros(1, 3, 4), torch.ones(1, 3, dtype=torch.bool)
    get_arch(TrainConfig(model_arch="minimax_h3")).sample(
        model, *text, None, None, width=64, height=64, keyframes=[(0, torch.zeros(1, 24, 4, 4))], steps=4, frames=22,
        device="cpu", sigmas=torch.tensor(LEVELS))
    assert model.calls == pytest.approx(LEVELS[:-1], abs=1e-6)


@pytest.mark.parametrize("family, levels, experts", [
    ("wan22_14b", (1.0, 0.876, 0.875, 0.874, 0.5, 0.0), "high high high low low"),
    ("wan22_14b_i2v", (1.0, 0.9, 0.899, 0.5, 0.0), "high high low low"),
    ("wan22_14b", (0.8, 0.4, 0.0), "low low"), ("wan22_14b_i2v", (1.0, 0.95, 0.0), "high high"),
])
def test_wan_a14b_runs_the_expert_and_the_cfg_each_level_belongs_to(family, levels, experts):
    """The real pair routes each call by its noise level, wherever the list crosses the boundary; the CFG of a step is
    its expert's."""
    from rulztrainer.wan22.model import Wan22Transformer
    from rulztrainer.wan22.pair import WanExpertPair, lightning_steps_note

    arch = get_arch(TrainConfig(model_arch=family))
    tiny = dict(patch_size=(1, 2, 2), in_channels=16, out_channels=16, num_attention_heads=2, attention_head_dim=16,
                num_layers=1, ffn_dim=32, freq_dim=32, text_dim=4, cross_attn_norm=True, eps=1e-6)
    pair = WanExpertPair(Wan22Transformer(**tiny), Wan22Transformer(**tiny), arch.boundary, "cpu")
    ran = []
    for name in ("high", "low"):
        pair.expert(name).forward = lambda x, t, *a, name=name, **kw: (
            ran.append((name, round(float(torch.as_tensor(t).reshape(-1)[0]) / 1000, 4))), torch.zeros_like(x))[1]
    text = torch.zeros(1, 3, 4), torch.ones(1, 3, dtype=torch.bool)
    kw = dict(width=64, height=64, steps=len(levels) - 1, device="cpu", sigmas=torch.tensor(levels))
    arch.sample(pair, *text, *text, cfg=1.0, **kw)
    want = list(zip(experts.split(), [round(x, 4) for x in levels[:-1]], strict=True))
    assert ran == want
    assert lightning_steps_note(levels, arch.boundary) == ", ".join(experts.split())  # (what the log says)
    ran.clear()
    arch.sample(pair, *text, *text, cfg=1.0, cfg_high=3.0, **kw)  # (guided on the high expert's steps only)
    assert ran == [r for r in want for _ in range(2 if r[0] == "high" else 1)]


# ---------------------------------------------------------------- the trainer: training samples only
class RenderArch:
    supports_video = False
    expert_pair = False
    label, boundary, name = "Fake", 0.875, "fake"
    default_sample_steps, default_sample_cfg = 30, 4.0

    def __init__(self):
        self.calls = []

    def pad_embeds(self, rows):
        return torch.stack(rows), torch.ones(len(rows), rows[0].shape[0], dtype=torch.bool)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        self.calls.append(kw)
        return torch.zeros(1, 4, 2, 2)

    def decode_latents(self, vae, lat):
        return torch.zeros(1, 3, 8, 8)

    def lightning_sigmas(self):
        return torch.tensor([1.0, 0.9375, 0.8333, 0.625, 0.0])


class Status:
    def __init__(self):
        self.data = {"samples": []}

    def update(self, **kw):
        self.data.update(kw)


def make_trainer(tmp_path, **cfg):
    from safetensors.torch import save_file

    from rulztrainer.dataset import text_cache_path

    trainer = object.__new__(Trainer)
    trainer.cfg = TrainConfig(sample_prompts=["a", "b"], cache_dir=str(tmp_path / "cache"), **cfg)
    trainer.arch, trainer.status, trainer.job_dir = RenderArch(), Status(), tmp_path
    trainer.race, trainer.sample_graphs, trainer.edit_pairs = None, set(), []
    for p in trainer.cfg.sample_prompts:
        path = text_cache_path(trainer.cfg, p)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"embeds": torch.zeros(3, 4)}, str(path))
    return trainer


def render(trainer, jobs, model=None):
    trainer._render_round([SampleSlot(model or SimpleNamespace(), "cpu", None)], jobs, torch.ones(1, 3, 4),
                          torch.ones(1, 3, dtype=torch.bool), _Board(trainer.status, ""))
    return trainer.arch.calls


def test_samples_render_at_the_list_and_ignore_sample_steps(tmp_path):
    trainer = make_trainer(tmp_path, sample_steps=30, sample_sigmas="1.0, 0.75, 0.5")
    jobs = trainer._sample_jobs(10)
    assert [(j.steps, j.sigmas) for j in jobs] == [(3, (1.0, 0.75, 0.5, 0.0))] * 2
    for kw in render(trainer, jobs):
        assert kw["steps"] == 3 and kw["sigmas"].tolist() == [1.0, 0.75, 0.5, 0.0]


def test_an_edit_pairs_sample_gets_the_list_too(tmp_path):
    from tests.test_edit_training import _edit_trainer

    trainer = _edit_trainer(tmp_path, prompts=["p"])
    trainer.cfg.sample_sigmas = "1.0, 0.5"
    jobs = trainer._sample_jobs(10)
    assert len(jobs) > 1 and {(j.steps, j.sigmas) for j in jobs} == {(2, (1.0, 0.5, 0.0))}


def test_off_by_default_no_sampler_is_told_anything_new(tmp_path):
    trainer = make_trainer(tmp_path, sample_steps=30)
    jobs = trainer._sample_jobs(10)
    assert [(j.steps, j.sigmas) for j in jobs] == [(30, ())] * 2
    assert all("sigmas" not in kw and kw["steps"] == 30 for kw in render(trainer, jobs))


def test_a_probe_keeps_the_models_schedule_beside_the_samples(tmp_path):
    from safetensors.torch import save_file

    trainer = make_trainer(tmp_path, sample_sigmas="1.0, 0.5")
    save_file({"embeds": torch.zeros(3, 4)}, str(tmp_path / "t.safetensors"))
    probe = RenderJob("p", 32, 32, 8, 1.0, 1, tmp_path / "f.png", "face probe", "face",
                      text_path=tmp_path / "t.safetensors")
    calls = render(trainer, [*trainer._sample_jobs(10), probe])
    assert ["sigmas" in kw for kw in calls] == [True, True, False] and calls[-1]["steps"] == 8


def test_only_the_training_sample_jobs_ever_set_sigmas():
    """Probes, self-training pictures and held-out renders (trainer.py) and LoRA tests (loratest.py) build jobs of
    their own: none of them may carry the list, or their scores stop being comparable."""
    package = Path(__file__).resolve().parents[1] / "rulztrainer"
    hits, jobs = [], 0
    for path in (p for name in ("trainer.py", "loratest.py", "probeworker.py", "race_parallel.py", "selftrain.py")
                 for p in [package / name] if p.is_file()):
        for fn in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(fn):
                    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "RenderJob":
                        jobs += 1
                        hits += [fn.name] * any(k.arg == "sigmas" for k in node.keywords)
    assert jobs > 4 and set(hits) == {"_sample_jobs"}


def test_the_lightning_pair_keeps_its_cfg_1_and_gives_up_its_four_levels(tmp_path):
    trainer = make_trainer(tmp_path, sample_cfg=4.0, sample_sigmas="1.0, 0.9, 0.7, 0.5, 0.3")
    trainer.arch.expert_pair, trainer.arch.i2v = True, False
    pair = SimpleNamespace(turbo_lora_attached=True)
    calls = render(trainer, trainer._sample_jobs(10), pair)
    assert {(kw["steps"], kw["cfg"], len(kw["sigmas"])) for kw in calls} == {(5, 1.0, 6)}
    trainer.cfg.sample_sigmas = ""
    trainer.arch.calls.clear()
    calls = render(trainer, trainer._sample_jobs(10), pair)
    assert {(kw["steps"], kw["cfg"], len(kw["sigmas"])) for kw in calls} == {(4, 1.0, 5)}


def test_the_log_says_what_the_samples_use_and_what_does_not(tmp_path, caplog):
    trainer = make_trainer(tmp_path, sample_steps=30, sample_sigmas="1000, 600")
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        trainer._check_sample_settings()
    said = [r.getMessage() for r in caplog.records]
    line = next(m for m in said if m.startswith("sample_sigmas:"))
    assert "2 steps at the noise levels 1, 0.6, 0" in line and "sample_steps (30) is not used" in line
    assert "probes" in line and "LoRA tests" in line and "experts" not in line
    assert not any("starts at" in m for m in said)
    caplog.clear()
    trainer.cfg.sample_sigmas = "0.7, 0.3"  # pure noise told as 0.7
    trainer.arch.expert_pair = True
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        trainer._check_sample_settings()
    said = [r.getMessage() for r in caplog.records]
    assert any("sample_sigmas starts at 0.7" in m for m in said) and any("experts by step: low, low" in m for m in said)
    caplog.clear()
    trainer.cfg.sample_sigmas = ""
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        trainer._check_sample_settings()
    assert not any("sample_sigmas" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- another machine, the info card, the pages
def test_a_job_keeps_its_levels_on_the_way_to_another_machine(tmp_path):
    job = RenderJob("p", 64, 64, 2, 1.0, 1, Path("jobs/x/a.png"), "sample 1/1", "sample", sigmas=(1.0, 0.5, 0.0))
    d = json.loads(json.dumps(remoterender.job_to_dict(job, Path("jobs/x"))))
    assert remoterender.job_from_dict(d, tmp_path).sigmas == (1.0, 0.5, 0.0)
    d.pop("sigmas")  # a round from an older PC
    assert remoterender.job_from_dict(d, tmp_path).sigmas == ()


def test_the_recipe_hash_moves_only_when_the_list_is_set():
    base = TrainConfig(model_arch="krea2").to_dict()
    old = {k: v for k, v in base.items() if k != "sample_sigmas"}  # (what an older version hashed)
    assert remoterender.recipe_hash(base, {}) == remoterender.recipe_hash(old, {})
    assert remoterender.recipe_hash({**base, "sample_sigmas": "1, 0.5"}, {}) != remoterender.recipe_hash(base, {})


def test_the_comfyui_card_names_the_levels(tmp_path):
    (tmp_path / "run").mkdir()
    lora = tmp_path / "run" / "x.safetensors"
    lora.write_bytes(b"lora")
    (tmp_path / "comfy").mkdir()
    target = tmp_path / "comfy" / "x.safetensors"
    target.write_bytes(b"lora")
    import yaml

    for text, steps in (("1.0, 0.75, 0.5", 3), ("", 30)):
        cfg = TrainConfig(model_arch="krea2", sample_steps=30, sample_sigmas=text, trigger_word="ohwx")
        (tmp_path / "run" / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
        comfycard._write_card([lora], [target], None)
        card = json.loads((tmp_path / "comfy" / ("x" + comfycard.CARD_SUFFIX)).read_text(encoding="utf-8"))
        assert card["steps"] == steps
        assert any("1, 0.75, 0.5, 0" in n for n in card.get("notes", [])) == bool(text)


def test_the_review_shows_how_many_steps_the_list_makes():
    import webui

    rows = dict(webui.extra_review_rows(TrainConfig(model_arch="krea2", sample_steps=30, sample_sigmas="1, 0.5")))
    assert rows["Previews"].startswith("2 steps at your own noise levels, CFG")
    assert dict(webui.extra_review_rows(TrainConfig(sample_steps=30)))["Previews"].startswith("30 steps, CFG")
    unread = dict(webui.extra_review_rows(TrainConfig(sample_steps=30, sample_sigmas="x")))  # (the issues name it)
    assert unread["Previews"].startswith("30 steps, CFG")


def test_the_review_shows_the_levels_as_they_were_read():
    import webui

    for text, shown in (("1000, 750, 500", "1, 0.75, 0.5, 0"), ("75 25", "0.075, 0.025, 0")):
        rows = dict(webui.extra_review_rows(TrainConfig(model_arch="krea2", sample_sigmas=text)))
        assert rows["Previews"].endswith(f"(read as {shown})"), text
    assert "read as" not in dict(webui.extra_review_rows(TrainConfig()))["Previews"]


def test_both_pages_warn_about_a_list_that_starts_too_low(tmp_path):
    """The log's warning, before the run instead of after its start: the classic page asks before Start (start_warnings)
    and its review lists it, the new page's summary shows it."""
    import webui

    from PIL import Image

    data = tmp_path / "data"
    data.mkdir()
    Image.new("RGB", (64, 64)).save(data / "a.png")
    (data / "a.txt").write_text("a woman", encoding="utf-8")

    def said(text):
        cfg = TrainConfig(model_arch="krea2", dataset_dir=str(data), output_dir=str(tmp_path / "out"), sample_sigmas=text)
        lists = (webui.start_warnings(cfg),
                 [t for level, t in webui.review_issues(cfg, None, webui.datasets_summary([str(data)]), 1)
                  if level == "warning"],
                 [i["message"] for i in webui.train_summary(cfg, 1)["issues"] if i["level"] == "warning"])
        return [[t for t in found if "sample_sigmas" in t] for found in lists]

    low = said("75, 25")
    assert all(len(found) == 1 and "starts at 0.075" in found[0] for found in low) and low[0] == low[1] == low[2]
    assert said("1, 0.5") == said("0.9, 0.5") == said("") == [[], [], []]
    assert said("fast") == [[], [], []]  # (an error of its own)


def test_both_pages_say_what_is_wrong_with_the_text(tmp_path, monkeypatch):
    from tests.test_conflicts import Train

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.png").write_bytes(b"x")
    page = Train(tmp_path)
    page.change({"datasets": [{"path": str(tmp_path / "data")}], "trigger_word": "ohwx", "model_preset": "Krea-2-Raw"})
    page.change({"sample_sigmas": "1.0, fast"})
    assert page.get()["issues"][0]["message"].startswith("sample_sigmas '1.0, fast': give noise levels")
    page.change({"sample_sigmas": "1,0, 0,75, 0,5, 0,25"})
    assert "decimal comma" in page.get()["issues"][0]["message"]
    page.change({"sample_sigmas": " 1.0, 0.5 "})
    assert not any("sample_sigmas" in i["message"] for i in page.get()["issues"])
    form = page.ui.draft().form  # (the classic form's own code reads the same boxes)
    assert form.to_config().sample_sigmas == "1.0, 0.5"
