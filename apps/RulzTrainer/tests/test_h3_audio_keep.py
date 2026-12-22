"""audio_preservation_weight: MiniMax H3's audio preservation pass (trainer.py _audio_keep_pass; after AkaneTendo25's
musubi-tuner, 28f905a). On the CPU with a tiny transformer: which batches and steps run it, its made-up inputs (their
own generator, the audio at the audio's level), the loss and gradient it adds with the LoRA's own prediction held to the
LoRA-off one, the settings' checks, and that only MiniMax H3 reads them. The whole run is in test_h3_sound.py."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs  # noqa: E402
from rulztrainer import capabilities as CAP  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.h3 import convert as C  # noqa: E402
from rulztrainer.h3.model import SHIFT_VIDEO, MiniMaxH3Transformer, shift_sigma  # noqa: E402

torch.set_num_threads(1)

TINY = C.diffusers_config_to_port(dict(
    num_attention_heads=2, attention_head_dim=32, hidden_size=48, num_layers=2, num_refiner_layers=1, ffn_dim=64,
    in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2), text_dim=40, freq_dim=256, time_embed_hidden_dim=56,
    time_embed_dim=24, rope_freq_dim=4, rope_theta=10000.0))
H3 = archs.arch_by_name("minimax_h3")


def cfg_of(tmp_path, **over):
    return TrainConfig(**{**dict(model_path="MiniMaxAI/MiniMax-H3", dataset_dir=str(tmp_path),
                                 output_dir=str(tmp_path / "o"), audio_preservation_weight=0.5), **over})


def items(n=2, **kw):
    return [SimpleNamespace(key=f"k{i}", audio_only=False, **kw) for i in range(n)]


# ---------------------------------------------------------------- when it runs
def test_it_follows_silent_batches_on_the_steps_picked(tmp_path):
    cfg = cfg_of(tmp_path, audio_preservation_every=3)
    assert T.audio_keep_due(cfg, H3, items(), None, 3)
    assert T.audio_keep_due(cfg, H3, items(), None, 6)
    assert not T.audio_keep_due(cfg, H3, items(), None, 4)
    assert not T.audio_keep_due(cfg, H3, items(), ("audio", "noise"), 3)  # a batch with sound trains it already
    recordings = [SimpleNamespace(key="r", audio_only=True)]
    assert not T.audio_keep_due(cfg, H3, recordings, None, 3)
    assert not T.audio_keep_due(cfg_of(tmp_path, audio_preservation_weight=0.0), H3, items(), None, 3)
    assert not T.audio_keep_due(cfg, archs.arch_by_name("p_h3_image"), items(), None, 3)


def test_the_made_up_inputs_have_their_own_generator_and_the_audio_level():
    state = torch.random.get_rng_state()
    args = (7, 12, ["a", "b"], 17, 186, 32, 128, H3)
    video, audio, sigma = T.audio_keep_inputs(*args)
    assert torch.equal(torch.random.get_rng_state(), state)  # the run's own stream is untouched
    again = T.audio_keep_inputs(*args)
    assert all(torch.equal(x, y) for x, y in zip((video, audio, sigma), again))  # a retry or resume draws the same
    other = T.audio_keep_inputs(7, 13, ["a", "b"], 17, 186, 32, 128, H3)
    assert not torch.equal(other[1], audio)  # another step, other sound
    assert video.shape == (2, 24, 17, 8, 8) and video.dtype == torch.bfloat16
    assert audio.shape == (2, 186, 32) and audio.dtype == torch.bfloat16
    assert bool(((sigma > 0) & (sigma < 1)).all())
    # the draws in order: clean rows, the audio's noise, the video's noise, the base time
    g = torch.Generator().manual_seed(T.zlib.crc32(b"7:12:a|b") ^ 0x4A75D10)
    clean, noise = torch.randn(2, 186, 32, generator=g), torch.randn(2, 186, 32, generator=g)
    v_noise = torch.randn(2, 24, 17, 8, 8, generator=g)
    base = torch.rand(2, generator=g).clamp(1e-4, 1 - 1e-4)
    torch.testing.assert_close(sigma, shift_sigma(base, SHIFT_VIDEO))
    sa = shift_sigma(base, 3.0).view(-1, 1, 1)  # the audio's own shift, the level its time embedding reads
    torch.testing.assert_close(audio.float(), ((1 - sa) * clean + sa * noise).to(torch.bfloat16).float())
    torch.testing.assert_close(video.float(), (sigma.view(-1, 1, 1, 1, 1) * v_noise).to(torch.bfloat16).float())


# ---------------------------------------------------------------- the pass
def tiny_with_lora(up_std=0.05):
    torch.manual_seed(0)
    m = MiniMaxH3Transformer(**TINY).float()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2)
    m.audio_silence = torch.zeros(4, 32)
    for p in m.parameters():
        p.requires_grad_(False)
    names = [n for n, _ in m.named_modules() if n.startswith("blocks.") and n.endswith(("mlp.fc1", "attn.qkv_proj"))]
    inj = L.inject_lora(m, 2, 2.0, ["q", "ffn_up_gate"], names=names)
    for mod in inj.values():
        torch.nn.init.normal_(mod.lora_up.weight, std=up_std)
    return m, inj


def run_pass(m, inj, n_total=2, weight=0.5, step=4):
    fake = SimpleNamespace(arch=H3, audio_keep_values=[])
    g = torch.Generator().manual_seed(9)
    embeds, mask = torch.randn(2, 6, 40, generator=g), torch.ones(2, 6, dtype=torch.bool)
    cfg = SimpleNamespace(seed=42, audio_preservation_weight=weight)
    T.Trainer._audio_keep_pass(fake, m, inj, torch.device("cpu"), items(), embeds, mask, step, n_total, cfg)
    return fake, (embeds, mask, cfg)


def test_the_lora_on_sound_is_held_to_the_lora_off_sound(monkeypatch):
    m, inj = tiny_with_lora()
    seen = []
    real = MiniMaxH3Transformer.forward

    def spy(self, *a, **k):
        out = real(self, *a, **k)
        seen.append((torch.is_grad_enabled(), {n: mod.multiplier for n, mod in inj.items()}, k, out))
        return out

    monkeypatch.setattr(MiniMaxH3Transformer, "forward", spy)
    fake, (embeds, mask, cfg) = run_pass(m, inj)
    assert [s[0] for s in seen] == [False, True]  # the target without gradients, then the prediction
    assert set(seen[0][1].values()) == {0.0} and set(seen[1][1].values()) == {1.0}
    assert all(mod.multiplier == 1.0 for mod in inj.values())  # put back
    for _, _, k, _ in seen:
        assert k["return_audio"] and k["audio_states"].shape == (2, 186, 32)
    target, pred = seen[0][3][1].detach().float(), seen[1][3][1].detach().float()
    loss = torch.nn.functional.mse_loss(pred, target)
    assert fake.audio_keep_values == [pytest.approx(float(loss))]
    assert float(loss) > 0
    # the gradient is the weighted loss's (weight / n_total), on the LoRA alone
    grads = {n: [p.grad.clone() for p in mod.adapter_params().values()] for n, mod in inj.items()}
    assert any(bool(g.abs().sum() > 0) for gs in grads.values() for g in gs)
    for mod in inj.values():
        for p in mod.adapter_params().values():
            p.grad = None
    monkeypatch.setattr(MiniMaxH3Transformer, "forward", real)
    video, audio, sigma = T.audio_keep_inputs(42, 4, ["k0", "k1"], 17, 186, 32, 128, H3)
    with torch.no_grad():
        L.set_multiplier(inj, 0.0)
        tgt = m(video, sigma * 1000.0, embeds, mask, audio_states=audio, return_audio=True)[1].float()
        L.set_multiplier(inj, 1.0)
    (torch.nn.functional.mse_loss(m(video, sigma * 1000.0, embeds, mask, audio_states=audio,
                                    return_audio=True)[1].float(), tgt) * 0.25).backward()
    for n, mod in inj.items():
        for a, p in zip(grads[n], mod.adapter_params().values()):
            torch.testing.assert_close(a, p.grad, atol=1e-6, rtol=1e-4)
    assert all(not p.requires_grad or p.grad is None for p in m.parameters() if p not in
               {q for mod in inj.values() for q in mod.adapter_params().values()})


def test_a_fresh_lora_adds_nothing():
    m, inj = tiny_with_lora(up_std=0.0)  # lora_up starts at zero: the LoRA changes nothing yet
    fake, _ = run_pass(m, inj)
    assert fake.audio_keep_values == [0.0]


def test_the_multiplier_comes_back_after_an_error(monkeypatch):
    m, inj = tiny_with_lora()

    def boom(self, *a, **k):
        raise torch.cuda.OutOfMemoryError("out of memory")

    monkeypatch.setattr(MiniMaxH3Transformer, "forward", boom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        run_pass(m, inj)
    assert all(mod.multiplier == 1.0 for mod in inj.values())


# ---------------------------------------------------------------- the settings
@pytest.mark.parametrize("over, msg", [
    (dict(audio_preservation_weight=-0.1), "audio_preservation_weight"),
    (dict(audio_preservation_weight=float("nan")), "audio_preservation_weight"),
    (dict(audio_preservation_weight=True), "audio_preservation_weight"),
    (dict(audio_preservation_every=0), "audio_preservation_every"),
    (dict(audio_preservation_every=2.0), "audio_preservation_every"),
    (dict(finetune=True), "full fine-tune"),
])
def test_the_settings_are_checked(tmp_path, over, msg):
    with pytest.raises(ValueError, match=msg):
        cfg_of(tmp_path, **over).validate()


def test_fine_and_ignored_elsewhere(tmp_path):
    cfg_of(tmp_path, audio_preservation_every=4).validate()
    cfg_of(tmp_path, audio_preservation_weight=0.0, finetune=True).validate_audio_preservation()
    # another family ignores it (the WebUI greys it out); a fine-tune there is not refused for it
    TrainConfig(model_path="black-forest-labs/FLUX.2-klein-9B", dataset_dir=str(tmp_path), output_dir=str(tmp_path),
                audio_preservation_weight=0.5, finetune=True).validate_audio_preservation()
    assert "audio_preservation_weight" not in CAP.rules_for("minimax_h3")
    for fam in ("p_h3_image", "minimax_h3_image", "ltx2", "flux3"):
        rules = CAP.rules_for(fam)
        assert rules["audio_preservation_weight"].ignored and rules["audio_preservation_every"].ignored
