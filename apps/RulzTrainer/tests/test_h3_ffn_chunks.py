"""ffn_chunk_rows: MiniMax H3's feed-forward in token chunks, each recomputed in the backward (h3/model.py MLP; after
AkaneTendo25's musubi-tuner, 1d4399b). On the CPU with a tiny transformer: the chunked layer gives the unchunked
layer's output and gradients, alone, inside a block checkpoint and inside the selective one (checkpoint_save_attention),
on a whole model with a LoRA; it stays whole without gradients, while a likeness tap is armed and in block-swapped
blocks; the setting is checked, and ignored by the other families."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.utils.checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import capabilities as CAP  # noqa: E402
from rulztrainer import checkpointing  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.h3 import convert as C  # noqa: E402
from rulztrainer.h3.model import MLP, MiniMaxH3Transformer  # noqa: E402

torch.set_num_threads(1)

TINY = C.diffusers_config_to_port(dict(
    num_attention_heads=2, attention_head_dim=32, hidden_size=48, num_layers=2, num_refiner_layers=1, ffn_dim=64,
    in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2), text_dim=40, freq_dim=256, time_embed_hidden_dim=56,
    time_embed_dim=24, rope_freq_dim=4, rope_theta=10000.0))


def _pair(rows=3, seed=0):
    torch.manual_seed(seed)
    ref = MLP(16, 24)
    cand = MLP(16, 24)
    cand.load_state_dict(ref.state_dict())
    cand.chunk_rows = rows
    return ref, cand


def _grads(mlp, x, wrap):
    x = x.detach().clone().requires_grad_(True)
    y = wrap(mlp, x)
    (y * torch.linspace(-1, 1, y.numel()).view_as(y)).sum().backward()
    return y.detach(), x.grad, mlp.fc1.weight.grad, mlp.fc2.weight.grad


WRAPS = {
    "plain": lambda m, x: m(x),
    "block_checkpoint": lambda m, x: torch.utils.checkpoint.checkpoint(m, x, use_reentrant=False),
    "selective_checkpoint": lambda m, x: checkpointing.sac_checkpoint(m, x),
}


@pytest.mark.parametrize("wrap", list(WRAPS))
def test_chunked_layer_matches_the_whole_one(wrap):
    ref, cand = _pair(rows=3)
    x = torch.randn(2, 11, 16, generator=torch.Generator().manual_seed(1))  # 11 tokens: 3 + 3 + 3 + 2
    for a, b in zip(_grads(ref, x, WRAPS[wrap]), _grads(cand, x, WRAPS[wrap])):
        torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-5)


def _count_checkpoints(monkeypatch):
    calls = []
    real = torch.utils.checkpoint.checkpoint

    def spy(fn, *a, **k):
        calls.append(getattr(fn, "__name__", ""))
        return real(fn, *a, **k)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", spy)
    return calls


def test_each_piece_runs_in_its_own_checkpoint_and_short_inputs_stay_whole(monkeypatch):
    calls = _count_checkpoints(monkeypatch)
    _, cand = _pair(rows=4)
    cand(torch.randn(1, 10, 16, requires_grad=True)).sum().backward()
    assert calls == ["_rows"] * 3  # 4 + 4 + 2
    calls.clear()
    cand(torch.randn(1, 4, 16, requires_grad=True))  # not more than chunk_rows: whole
    assert calls == []


def test_no_chunks_without_gradients(monkeypatch):
    calls = _count_checkpoints(monkeypatch)
    ref, cand = _pair(rows=2)
    x = torch.randn(1, 9, 16)
    with torch.no_grad():
        out = cand(x)
        torch.testing.assert_close(out, ref(x))
    assert calls == []


@pytest.mark.parametrize("arm", ["face_sink", "hull_arm"])
def test_an_armed_likeness_tap_keeps_the_layer_whole(monkeypatch, arm):
    calls = _count_checkpoints(monkeypatch)
    _, cand = _pair(rows=2)
    inj = L.inject_lora(cand, 2, 2.0, [], names=["fc1", "fc2"])
    x = torch.randn(1, 9, 16, requires_grad=True)
    cand(x)
    assert len(calls) == 5
    calls.clear()
    assert cand._chunked(x)
    setattr(inj["fc1"], arm, object())  # (armed: the layer is told to run whole; the stand-in is never read here)
    assert not cand._chunked(x)
    setattr(inj["fc1"], arm, None)
    assert cand._chunked(x)


def test_a_whole_model_with_a_lora_gets_the_same_output_and_gradients():
    def build():
        torch.manual_seed(0)
        m = MiniMaxH3Transformer(**TINY).float()
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, 0.2)
        m.audio_silence = torch.zeros(4, 32)
        for p in m.parameters():
            p.requires_grad_(False)
        inj = L.inject_lora(m, 2, 2.0, ["ffn_up_gate", "ffn_down", "q"],
                            names=[n for n, _ in m.named_modules() if n.startswith("blocks.")
                                   and n.endswith(("mlp.fc1", "mlp.fc2", "attn.qkv_proj"))])
        for mod in inj.values():
            torch.nn.init.normal_(mod.lora_up.weight, std=0.05)
        m.gradient_checkpointing = True
        return m.train(), inj

    g = torch.Generator().manual_seed(3)
    lat, enc = torch.randn(1, 24, 8, 8, generator=g), torch.randn(1, 7, 40, generator=g)
    t = torch.tensor([600.0])
    outs = []
    for rows in (0, 5):
        m, inj = build()
        for blk in m.blocks:
            blk.mlp.chunk_rows = rows
        y = m(lat, t, enc)
        (y * torch.linspace(-1, 1, y.numel()).view_as(y)).sum().backward()
        outs.append((y.detach(), [p.grad.clone() for mod in inj.values() for p in mod.adapter_params().values()]))
    torch.testing.assert_close(outs[1][0], outs[0][0], atol=1e-5, rtol=1e-4)
    for a, b in zip(outs[0][1], outs[1][1]):
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-4)


def test_the_trainer_leaves_block_swapped_blocks_whole():
    m = MiniMaxH3Transformer(**TINY)
    m.blocks[0]._rz_swap_index = 0  # (what BlockSwap marks a swapped block with)
    fake = SimpleNamespace(replicas=[(m, None, None)])
    n = T.Trainer._setup_ffn_chunks(fake, SimpleNamespace(ffn_chunk_rows=2048))
    assert n == 1
    assert [b.mlp.chunk_rows for b in m.blocks] == [0, 2048]


@pytest.mark.parametrize("value, ok", [(0, True), (256, True), (2048, True), (65536, True), (255, False),
                                       (65537, False), (-1, False), (True, False), (1024.0, False)])
def test_the_setting_is_checked(tmp_path, value, ok):
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", dataset_dir=str(tmp_path), output_dir=str(tmp_path / "o"),
                      ffn_chunk_rows=value)
    if ok:
        cfg.validate()
    else:
        with pytest.raises(ValueError, match="ffn_chunk_rows"):
            cfg.validate()


def test_only_the_h3_models_read_it():
    for fam in CAP.FFN_CHUNK_FAMILIES:
        assert "ffn_chunk_rows" not in CAP.rules_for(fam)
    rule = CAP.rules_for("flux3")["ffn_chunk_rows"]
    assert rule.ignored and rule.default == 0
