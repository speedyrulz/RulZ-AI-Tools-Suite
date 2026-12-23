"""Sample renders: the stage's `render` on a fake model (call arguments, file names, device moves) and on the tiny real
model (the official generate_audio with the LoRA active), and the schedule `run` follows (step 0, every N, the end)."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import soundfile as sf
import torch
from torch import nn

from fakes import FakeFlowStage  # noqa: F401  (sets up sys.path)
from rulzmusic import train as cli
from rulzmusic.families.acestep15.stage import (AceStepAcousticStage, AceStepFiles, AceStepSettings,
                                                build_text_prompt)
from test_acestep15_stage import HIDDEN, FakeTextEncoder, FakeTokenizer, tiny_model, tiny_stage
from test_cli import CliFakeStage, _song

T_SECONDS = 0.6  # 15 latent frames
FRAMES = 15


class FakeCodecOut:
    """A codec whose decode returns a deterministic wave of 1920 samples per latent frame."""

    def __init__(self):
        self.decoded = []
        self.released = 0

    def decode(self, latents):
        self.decoded.append(latents.clone())
        return torch.full((1, 2, latents.shape[1] * 1920), 0.1) * latents.mean()

    def release(self):
        self.released += 1


class RecordingModule(nn.Module):
    """A submodule that pretends to live on `dev` and records every .to() call."""

    def __init__(self, log: list, name: str, dev: str = "meta"):
        super().__init__()
        self.log, self.label, self.dev = log, name, torch.device(dev)

    def parameters(self, recurse=True):
        yield types.SimpleNamespace(device=self.dev)

    def to(self, *args, **kwargs):
        self.dev = torch.device(args[0])
        self.log.append((self.label, str(self.dev)))
        return self

    def forward(self):
        return self.dev


class FakeGenModel(nn.Module):
    """Just what render touches: null_condition_emb (device and dtype), the moved submodules and generate_audio."""

    def __init__(self):
        super().__init__()
        self.log: list = []
        self.null_condition_emb = nn.Parameter(torch.zeros(1, 1, HIDDEN), requires_grad=False)
        self.encoder = RecordingModule(self.log, "encoder")
        self.tokenizer = RecordingModule(self.log, "tokenizer")
        self.detokenizer = RecordingModule(self.log, "detokenizer")
        self.calls: list = []

    def generate_audio(self, **kwargs):
        # the encoder must be on the render device while it runs, and need not be there after
        kwargs["_encoder_ran_on"] = str(self.encoder())
        kwargs["_devices"] = {m.label: str(m.dev) for m in (self.encoder, self.tokenizer, self.detokenizer)}
        kwargs["_grad"] = torch.is_grad_enabled()
        self.calls.append(kwargs)
        length = kwargs["src_latents"].shape[1]
        return {"target_latents": torch.ones(1, length, 64) * (len(self.calls)), "time_costs": {}}


def fake_stage(variant="base", files=False, silence_frames=40):
    stage_files = AceStepFiles(variant, Path("dit"), Path("vae"), Path("te"), Path("s.pt")) if files else None
    tokenizer = FakeTokenizer()
    stage = AceStepAcousticStage(
        AceStepSettings(variant=variant, device="cpu", model_dtype="float32"), stage_files, codec=FakeCodecOut(),
        text_encoder=FakeTextEncoder(), tokenizer=tokenizer,
        silence_latent=torch.randn(1, silence_frames, 64, generator=torch.Generator().manual_seed(3)))
    return stage, tokenizer


PROMPTS = [{"name": "in_style", "caption": "lofi rain", "lyrics": "[Verse]\nla la"},
           {"name": "instrumental", "caption": "lofi rain", "lyrics": ""}]


def test_render_calls_generate_audio_like_the_reference_script(tmp_path):
    stage, tokenizer = fake_stage("base")
    model = FakeGenModel()
    out = stage.render_all({"dit": model}, PROMPTS, T_SECONDS, seed=42, steps=12, guidance=5.5, out_dir=tmp_path / "samples",
                       step=7)
    assert len(model.calls) == 2
    first = model.calls[0]
    silence = stage.silence_latent()
    assert first["seed"] == 42 and first["infer_steps"] == 12 and first["diffusion_guidance_sale"] == 5.5
    assert first["shift"] == 1.0 and first["use_progress_bar"] is False
    assert torch.equal(first["src_latents"], silence[:, :FRAMES]) and first["src_latents"].shape == (1, FRAMES, 64)
    assert first["chunk_masks"].shape == (1, FRAMES, 64) and bool((first["chunk_masks"] == 1).all())
    assert first["is_covers"].shape == (1,) and bool((first["is_covers"] == 0).all())
    assert first["refer_audio_acoustic_hidden_states_packed"].shape == (1, 1, 64)
    assert bool((first["refer_audio_acoustic_hidden_states_packed"] == 0).all())
    assert first["refer_audio_order_mask"].dtype == torch.long and first["refer_audio_order_mask"].shape == (1,)
    assert torch.equal(first["silence_latent"], silence)
    assert first["text_hidden_states"].shape[1] == 256 and first["lyric_hidden_states"].shape[1] == 512
    assert first["text_attention_mask"].shape == (1, 256) and first["lyric_attention_mask"].shape == (1, 512)
    assert first["_grad"] is False  # no autograd graph during a render
    # the prompt texts: the stage's own template (duration in whole seconds), "[Instrumental]" for empty lyrics
    texts = [t for t, _ in tokenizer.calls]
    assert texts[0] == build_text_prompt("lofi rain", None, "", "", 0)
    assert "duration: 0 seconds" in texts[0] and texts[1] == "[Verse]\nla la"
    assert texts[2].startswith("# Instruction") and texts[3] == "[Instrumental]"
    # the files
    folder = tmp_path / "samples" / "step-000007"
    assert [Path(r["path"]) for r in out] == [folder / "in_style.wav", folder / "instrumental.wav"]
    assert [r["name"] for r in out] == ["in_style", "instrumental"] and {r["step"] for r in out} == {7}
    for r in out:
        data, rate = sf.read(r["path"])
        assert rate == 48000 and data.shape == (FRAMES * 1920, 2)
        assert r["seconds"] == pytest.approx(FRAMES * 1920 / 48000, abs=0.01)
    # each render decoded its own latents (the fake model scales them by the call number)
    codec_latents = stage.codec.decoded
    assert len(codec_latents) == 2 and codec_latents[0].shape == (1, FRAMES, 64)
    assert not torch.equal(codec_latents[0], codec_latents[1])


def test_turbo_uses_its_own_sampler_settings(tmp_path):
    stage, _ = fake_stage("turbo")
    model = FakeGenModel()
    stage.render_all({"dit": model}, PROMPTS[:1], T_SECONDS, 3, steps=50, guidance=7.0, out_dir=tmp_path, step=0)
    call = model.calls[0]
    assert call["seed"] == 3
    for key in ("infer_steps", "diffusion_guidance_sale", "shift", "use_progress_bar"):
        assert key not in call


def test_render_has_the_condition_encoder_on_the_device_only_while_it_runs(tmp_path):
    stage, _ = fake_stage("base")
    model = FakeGenModel()
    stage.render_all({"dit": model}, PROMPTS, T_SECONDS, 1, 2, 1.0, tmp_path, 0)
    # the encoder ran on the render device (cpu here) and was back where it was ("meta" stands for "off the GPU")
    # before the diffusion and the VAE decode
    assert [c["_encoder_ran_on"] for c in model.calls] == ["cpu", "cpu"]
    assert all(c["_devices"] == {"encoder": "meta", "tokenizer": "meta", "detokenizer": "meta"} for c in model.calls)
    # the tokenizer and detokenizer make hints only covers use: the render passes hints instead of running them
    assert {label for label, _ in model.log} == {"encoder"}
    assert all(c["precomputed_lm_hints_25Hz"].shape == c["src_latents"].shape for c in model.calls)
    assert not model.encoder._forward_pre_hooks and not model.encoder._forward_hooks


def test_modules_return_even_when_generation_fails(tmp_path):
    stage, _ = fake_stage("base")
    model = FakeGenModel()

    def boom(**kwargs):
        raise RuntimeError("out of memory")

    model.generate_audio = boom
    with pytest.raises(RuntimeError, match="out of memory"):
        stage.render_all({"dit": model}, PROMPTS, T_SECONDS, 1, 2, 1.0, tmp_path, 0)
    assert all(str(m.dev) == "meta" for m in (model.encoder, model.tokenizer, model.detokenizer))


def test_encoders_are_freed_after_a_render_set_when_they_can_be_reloaded(tmp_path):
    stage, _ = fake_stage("base", files=True)
    stage.render_all({"dit": FakeGenModel()}, PROMPTS[:1], T_SECONDS, 1, 2, 1.0, tmp_path, 0)
    assert stage._text_encoder is None and stage._tokenizer is None
    assert stage.codec.released == 2  # once before the diffusion, once after the VAE decode
    # without files nothing could be loaded again, so what the caller passed in stays
    kept, _ = fake_stage("base", files=False)
    kept.render_all({"dit": FakeGenModel()}, PROMPTS[:1], T_SECONDS, 1, 2, 1.0, tmp_path, 0)
    assert kept._text_encoder is not None and kept.codec.released == 0


def test_file_names_are_safe_and_never_collide(tmp_path):
    stage, _ = fake_stage("base")
    prompts = [{"name": "a/b: c", "caption": "x", "lyrics": ""}, {"name": "a/b: c", "caption": "y", "lyrics": ""},
               {"name": "", "caption": "z", "lyrics": ""}]
    out = stage.render_all({"dit": FakeGenModel()}, prompts, T_SECONDS, 1, 2, 1.0, tmp_path, 12)
    assert [r["name"] for r in out] == ["a_b_c", "a_b_c_2", "prompt"]
    assert sorted(p.name for p in (tmp_path / "step-000012").iterdir()) == ["a_b_c.wav", "a_b_c_2.wav", "prompt.wav"]


def test_a_short_silence_latent_is_repeated_to_the_length(tmp_path):
    stage, _ = fake_stage("base", silence_frames=6)
    model = FakeGenModel()
    stage.render_all({"dit": model}, PROMPTS[:1], T_SECONDS, 1, 2, 1.0, tmp_path, 0)
    assert model.calls[0]["src_latents"].shape == (1, FRAMES, 64)


def test_sample_caption_applies_the_custom_tag():
    stage, _ = fake_stage("base")
    assert stage.sample_caption({"caption": "lofi", "custom_tag": "mystyle"}) == "mystyle, lofi"
    assert stage.sample_caption({"caption": "lofi"}) == "lofi"


class CaptureCodec:
    """Decode that keeps the latents it was given and returns a silent wave of the right length."""

    def __init__(self):
        self.latents = []

    def decode(self, latents):
        self.latents.append(latents.clone())
        return torch.zeros(1, 2, latents.shape[1] * 1920)


def test_real_tiny_model_renders_with_the_lora_active_and_not_merged(tmp_path):
    stage = tiny_stage(device="cpu")
    nets = stage.load_trainable({"rank": 4, "alpha": 8.0})
    stage.codec = CaptureCodec()
    stage._tokenizer, stage._text_encoder = FakeTokenizer(), FakeTextEncoder()
    stage._silence = torch.randn(1, 60, 64, generator=torch.Generator().manual_seed(5))
    model = nets["dit"]
    weights_before = {n: m.base.weight.detach().clone() if hasattr(m, "base") else None
                      for n, m in stage.injected.items()}
    model.eval()
    args = dict(prompts=PROMPTS[:1], seconds=T_SECONDS, seed=11, steps=2, guidance=3.0, step=0)

    def render(folder):
        return stage.render_all(nets, out_dir=tmp_path / folder, **args)

    out = render("a")
    assert Path(out[0]["path"]).is_file()
    plain = stage.codec.latents[-1]
    assert plain.shape == (1, FRAMES, 64) and torch.isfinite(plain).all()
    assert torch.equal(plain, (render("again"), stage.codec.latents[-1])[1])  # same seed, same latents
    for module in stage.injected.values():  # train the LoRA a little by hand: B leaves zero
        with torch.no_grad():
            module.lora_up.weight.add_(0.5)
    render("b")
    assert not torch.allclose(stage.codec.latents[-1], plain)  # the LoRA acts on the render
    for n, m in stage.injected.items():  # and nothing was merged into the frozen weights
        if weights_before[n] is not None:
            assert torch.equal(m.base.weight, weights_before[n])


# ---- the schedule `run` follows

class RenderingStage(CliFakeStage):
    """The CLI fake stage with a render that records when it ran and in which mode."""

    def __init__(self):
        super().__init__()
        self.renders: list[tuple] = []

    def render(self, nets, prompts, seconds, seed, steps, guidance, out_dir, step):
        net = nets["net"]
        self.renders.append((step, net.training, torch.is_grad_enabled(), prompts, seconds, seed, steps, guidance))
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        results = []
        for p in prompts:
            path = folder / f"{p['name']}.wav"
            path.write_bytes(b"RIFF fake")
            results.append({"step": step, "name": p["name"], "path": str(path), "seconds": seconds})
        return results


def run_job(tmp_path, stage, steps=10, samples=None, extra=None, name="job"):
    job = tmp_path / name
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(job), "name": "test",
        "train": {"steps": steps, "lr": 3e-3, "seed": 1, "timestep_mode": "uniform"},
        **({} if samples is None else {"samples": samples}), **(extra or {})})
    family = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))
    written = cli.run(cfg, family_factory=lambda c: (family, stage), job_dir=job)
    return written, job, json.loads((job / "status.json").read_text(encoding="utf-8"))


@pytest.fixture
def data(tmp_path):
    _song(tmp_path / "data", "a_first", caption="warm pads", lyrics="[Verse]\nhello")
    _song(tmp_path / "data", "b_second", caption="other")
    return tmp_path


def steps_of(stage):
    return [r[0] for r in stage.renders]


@pytest.mark.parametrize("steps,every,at_start,expected", [
    (10, 4, True, [0, 4, 8, 10]),   # the end is rendered
    (8, 4, True, [0, 4, 8]),        # no second set when the last step is a multiple
    (10, 0, True, [0, 10]),         # every 0: start and end only
    (10, 4, False, [4, 8, 10]),
    (3, 5, True, [0, 3]),           # shorter than one interval
    (10, 0, False, [10]),
])
def test_sample_schedule(data, steps, every, at_start, expected):
    stage = RenderingStage()
    run_job(data, stage, steps=steps, samples={"every": every, "at_start": at_start})
    assert steps_of(stage) == expected


def test_renders_run_in_eval_mode_without_grad_and_training_goes_on_in_train_mode(data):
    stage = RenderingStage()
    run_job(data, stage, steps=6, samples={"every": 2})
    assert all(training is False and grad is False for _, training, grad, *_ in stage.renders)
    assert stage.nets["net"].training  # back in train mode after the last render


def test_no_samples_section_renders_nothing(data):
    stage = RenderingStage()
    written, job, status = run_job(data, stage, steps=4)
    assert stage.renders == [] and "samples" not in written and status["samples"] == []
    assert not (job / "samples").exists()


def test_samples_land_in_the_status_with_relative_paths_and_in_the_result(data):
    stage = RenderingStage()
    written, job, status = run_job(data, stage, steps=4, samples={"every": 2, "seconds": 12, "steps": 9,
                                                                  "guidance": 4.0, "seed": 5})
    rows = [(s["step"], s["name"], s["path"]) for s in status["samples"]]
    assert rows == [(0, "in_style", "samples/step-000000/in_style.wav"),
                    (0, "instrumental", "samples/step-000000/instrumental.wav"),
                    (2, "in_style", "samples/step-000002/in_style.wav"),
                    (2, "instrumental", "samples/step-000002/instrumental.wav"),
                    (4, "in_style", "samples/step-000004/in_style.wav"),
                    (4, "instrumental", "samples/step-000004/instrumental.wav")]
    assert all((job / path).is_file() for _, _, path in rows) and len(written["samples"]) == 6
    assert all(s["seconds"] == 12 for s in status["samples"])
    assert stage.renders[0][4:] == (12, 5, 9, 4.0)  # seconds, seed, steps, guidance reach the stage


def test_default_prompts_come_from_the_first_dataset_item(data):
    stage = RenderingStage()
    run_job(data, stage, steps=2, samples={"every": 0})
    prompts = stage.renders[0][3]
    assert prompts == [{"name": "in_style", "caption": "warm pads", "lyrics": "[Verse]\nhello"},
                       {"name": "instrumental", "caption": "warm pads", "lyrics": "[Instrumental]"}]


def test_configured_prompts_replace_the_defaults(data):
    stage = RenderingStage()
    mine = [{"name": "chorus", "caption": "big drums", "lyrics": "[Chorus]"}]
    run_job(data, stage, steps=2, samples={"every": 0, "prompts": mine})
    assert stage.renders[0][3] == mine


def test_a_failing_render_does_not_end_the_run(data):
    class Flaky(RenderingStage):
        def render(self, *a, **k):
            if a[-1] == 2:
                raise RuntimeError("out of memory")
            return super().render(*a, **k)

    stage = Flaky()
    written, _, status = run_job(data, stage, steps=4, samples={"every": 2})
    assert status["state"] == "done" and status["step"] == 4
    assert [s["step"] for s in status["samples"]] == [0, 0, 4, 4]


def test_a_stage_without_render_ignores_the_samples_section(data):
    written, _, status = run_job(data, CliFakeStage(), steps=2, samples={"every": 1})
    assert status["state"] == "done" and status["samples"] == []


def test_samples_section_is_checked_when_the_config_is_read():
    base = {"family": "acestep15", "dataset": "d", "output_dir": "o"}
    with pytest.raises(ValueError, match="unknown samples keys"):
        cli.RunConfig.from_dict({**base, "samples": {"evry": 5}})
    with pytest.raises(ValueError, match="every must be"):
        cli.RunConfig.from_dict({**base, "samples": {"every": -1}})
    with pytest.raises(ValueError, match="unknown sample prompt keys"):
        cli.RunConfig.from_dict({**base, "samples": {"prompts": [{"name": "a", "caption": "b", "tags": "c"}]}})
    assert cli.RunConfig.from_dict({**base, "samples": {}}).samples == {}
    assert cli.RunConfig.from_dict(base).samples is None


# ---- rights reach the exports of the real stage

def test_rights_are_written_into_both_exports(tmp_path):
    from safetensors import safe_open

    stage = tiny_stage()
    stage.load_trainable(None)
    stage.export(fmt="ace_peft", path=tmp_path / "x.safetensors", rights_source="licensed", rights_note="CC BY 4.0")
    stage.export(fmt="peft_folder", path=tmp_path / "x_peft", rights_source="licensed", rights_note="CC BY 4.0")
    with safe_open(str(tmp_path / "x.safetensors"), framework="pt") as f:
        meta = f.metadata()
    assert meta["rulzmusic_rights_source"] == "licensed" and meta["rulzmusic_rights_note"] == "CC BY 4.0"
    info = json.loads((tmp_path / "x_peft" / "rulzmusic_adapter.json").read_text(encoding="utf-8"))
    assert info["rights_source"] == "licensed" and info["rights_note"] == "CC BY 4.0"
    with safe_open(str(tmp_path / "x_peft" / "adapter_model.safetensors"), framework="pt") as f:
        assert f.metadata()["rulzmusic_rights_source"] == "licensed"


def test_render_yields_one_prompt_at_a_time_and_closing_restores_the_modules(tmp_path):
    """A caller that stops after the first prompt (a STOP file) gets one file and one generate_audio call, and closing
    the generator still moves the condition modules back to where they were."""
    model = FakeGenModel()
    stage, _ = fake_stage()
    gen = stage.render({"dit": model}, PROMPTS, T_SECONDS, 1, 2, 1.0, tmp_path, 0)
    first = next(gen)
    assert {m.label: str(m.dev) for m in (model.encoder, model.tokenizer, model.detokenizer)} == {
        "encoder": "meta", "tokenizer": "meta", "detokenizer": "meta"}  # off the render device between prompts too
    gen.close()
    assert len(model.calls) == 1
    assert sorted(p.name for p in (tmp_path / "step-000000").glob("*.wav")) == [Path(first["path"]).name]
    assert all(str(m.dev) == "meta" for m in (model.encoder, model.tokenizer, model.detokenizer))
