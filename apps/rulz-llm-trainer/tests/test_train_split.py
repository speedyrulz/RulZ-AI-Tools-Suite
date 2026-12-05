"""rulzllm.train with gpus.mode split, on two "cards" that are both the CPU (devices ["cpu", "cpu"]): the DeviceMover's
hooks run while nothing really moves (a cloning transform makes every move a real copy), the layers 0-1 / 2-3 of a
4-layer tiny Qwen3. The step's gradient and whole runs against one card, resume across modes, kept layers per card,
out of memory on one card (the allocator's count simulated), refusals, fit check and status per card. fp32; no GPU."""
from __future__ import annotations

import json
import math

import pytest
import torch

from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import train
from rulzllm.multi import split as msplit
from test_train_support import lora_tensors, make_cfg, model_copy, status, stop_at, trainer_state, write_cfg

CPU2 = ["cpu", "cpu"]
SPLIT = {"mode": "split", "devices": [0, 1]}
REL = 1e-5
BIG = 4096
HELD = {"held_out": {"every": 0, "ids": ["s1-keygen-000", "s1-keygen-001", "s1-keygen-002"]}}
ROW_KEYS = {"device", "index", "name", "role", "layers", "kept_blocks", "step_tokens", "step_samples", "step_seconds",
            "predicted_seconds", "waited_seconds", "tokens_per_s", "vram_step_gb", "vram_step_reserved_gb",
            "vram_peak_gb", "vram_peak_reserved_gb", "vram_limit_gb", "free_gb_at_start"}


def _save_tiny(folder, tokenizer, **over):
    from transformers import Qwen3ForCausalLM

    from conftest import tiny_qwen3_config

    torch.manual_seed(0)
    Qwen3ForCausalLM(tiny_qwen3_config(len(tokenizer), num_hidden_layers=4, **over)).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder


@pytest.fixture(scope="module")
def tiny4_dir(tmp_path_factory, tiny_tokenizer):
    """A saved tiny random Qwen3 with 4 decoder layers (two per card)."""
    return _save_tiny(tmp_path_factory.mktemp("tiny_qwen3_4"), tiny_tokenizer)


def split_cfg(job, model_dir, data_path, **over):
    gpus = {**SPLIT, **over.pop("gpus", {})}
    return make_cfg(job, model_dir, data_path, gpus=gpus, **over)


def close(a: float, b: float, rel: float = REL) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)


def same_losses(a: list, b: list, rel: float = REL) -> None:
    assert [s for s, _ in a] == [s for s, _ in b]
    bad = [(s, x, y) for (s, x), (_, y) in zip(a, b) if not close(x, y, rel)]
    assert not bad, f"losses differ beyond {rel}: {bad[:3]}"


def same_tensors(a: dict, b: dict, rel: float = REL) -> None:
    assert a.keys() == b.keys()
    num = sum(float((a[k] - b[k]).float().norm() ** 2) for k in a) ** 0.5
    den = sum(float(b[k].float().norm() ** 2) for k in b) ** 0.5
    assert num <= rel * den, f"tensors differ: relative {num / den:.2e}"


def _clone(t, dev):
    return t.clone()


def _trainer(cfg, devices, build, transform=None):
    t = train.Trainer(cfg, cfg.output_dir, status=train._QuietStatus(), devices=devices, dtype=torch.float32,
                      base={"skipped": "test"})
    t.mover_transform = transform
    t.prepare_data(build)
    t.load_model()
    return t


def _grads(lora) -> dict:
    return {k: p.grad.detach().clone() for k, p in lora.named_parameters() if p.grad is not None}


# ------------------------------------------------------------------------------------------------ one step
def test_split_gradient_equals_one_card(tmp_path, tiny4_dir, re_jsonl):
    """One step's samples through the split model (every tensor a layer receives copied by the mover) give the one
    card's loss and gradient (fp32, 1e-5; on the CPU in fact exactly)."""
    from test_model_common import randomize

    one_cfg = make_cfg(tmp_path / "one", tiny4_dir, re_jsonl)
    build = train.build_data(one_cfg, None)
    one = _trainer(one_cfg, ["cpu"], build)
    sp = _trainer(split_cfg(tmp_path / "split", tiny4_dir, re_jsonl), CPU2, build, transform=_clone)
    try:
        assert sp.assignment == [0, 0, 1, 1] and [c.layers for c in sp.cards] == ["0-1", "2-3"]
        assert [c.role for c in sp.cards] == ["split", "split"] and sp.pool is None and len(sp.copies) == 1
        assert sp.copies[0].cards == [0, 1] and sp.mem.layer_cards == [0, 0, 1, 1]
        for t in (one, sp):
            randomize(t.lora, seed=3)
        samples = sorted(build.train, key=lambda s: -len(s.input_ids))[:4]
        total1, n1 = train.accumulate(one.model, one.info, samples, torch.device("cpu"))
        moved = sp.mover.moved
        total2, n2 = train.accumulate(sp.model, sp.info, samples, torch.device("cpu"))
        assert sp.mover.moved > moved  # (the hooks ran, copying)
        assert n1 == n2 and close(float(total1), float(total2), 1e-6)
        ref, got = _grads(one.lora), _grads(sp.lora)
        assert got.keys() == ref.keys() and len(got) == len(sp.lora.parameters())
        num = sum(float((got[k] - ref[k]).norm() ** 2) for k in ref) ** 0.5
        den = sum(float(ref[k].norm() ** 2) for k in ref) ** 0.5
        assert num / den < REL
    finally:
        for t in (one, sp):
            t.release_model()


# ------------------------------------------------------------------------------------------------ whole runs
def test_split_run_matches_one_card(tmp_path, tiny4_dir, re_jsonl, monkeypatch):
    """A short split run (every move a real copy) gives the one-card run's losses, held-out losses and LoRA; status
    and trainer_state per card (role split, layers 0-1 / 2-3)."""
    over = dict(data=HELD, train={"max_steps": 6, "eval_every": 3, "save_every": 6, "tokens_per_step": BIG})
    one = train.run(make_cfg(tmp_path / "one", tiny4_dir, re_jsonl, **over))
    monkeypatch.setattr(msplit, "_to", _clone)
    job = tmp_path / "split"
    res = train.run(split_cfg(job, tiny4_dir, re_jsonl, **over), devices=CPU2)
    assert res["state"] == "done" and res["step"] == 6
    same_losses(res["losses"], one["losses"])
    same_losses(res["held_out"], one["held_out"])
    same_tensors(lora_tensors(ckptio.step_dir(job, 6)), lora_tensors(ckptio.step_dir(tmp_path / "one", 6)))
    st = status(job)
    assert st["gpus"]["mode"] == "split" and st["gpus"]["balance"] is None and "balance" not in st
    assert [d["device"] for d in st["gpus"]["devices"]] == ["cpu", "cpu"]
    rows = st["cards"]
    assert all(set(r) == ROW_KEYS for r in rows) and [r["role"] for r in rows] == ["split", "split"]
    assert [r["layers"] for r in rows] == ["0-1", "2-3"] and [r["kept_blocks"] for r in rows] == [0, 0]
    assert all(r["step_tokens"] == st["step_tokens"] and r["waited_seconds"] is None for r in rows)
    assert st["kept_blocks"] == 0
    g = trainer_state(ckptio.step_dir(job, 6))["gpus"]
    assert g["mode"] == "split" and g["layers"] == ["0-1", "2-3"] and g["kept_blocks"] == [0, 0]
    assert g["roles"] == ["split", "split"]
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "on cpu + cpu (split)" in log and "Split: card 0 (cpu) layers 0-1" in log
    assert "card 1 (cpu) layers 2-3" in log


def test_split_int8_base_matches_one_card(tmp_path, tiny4_dir, re_jsonl):
    """An int8 base (quantized once, then loaded from its prepared base and placed layer range by layer range) trains
    the same in split as on one card."""
    model = model_copy(tmp_path / "model", tiny4_dir)  # (its own prepared base, not the shared fixture's)
    over = dict(model={"base_format": "int8"}, train={"max_steps": 3, "eval_every": 3, "save_every": 3})
    one = train.run(make_cfg(tmp_path / "one", model, re_jsonl, **over), min_dim=16)
    job = tmp_path / "split"
    res = train.run(split_cfg(job, model, re_jsonl, **over), devices=CPU2, min_dim=16)
    same_losses(res["losses"], one["losses"])
    same_losses(res["held_out"], one["held_out"])
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "as int8 on cpu (split)" in log and "Quantized" not in log  # (the prepared base the one-card run wrote)


@pytest.mark.parametrize("first,then", [("split", "one"), ("one", "split")], ids=["split-to-one", "one-to-split"])
def test_resume_across_split(tmp_path, tiny4_dir, re_jsonl, first, then):
    over = dict(train={"max_steps": 6, "eval_every": 2, "save_every": 0})
    whole = train.run(make_cfg(tmp_path / "whole", tiny4_dir, re_jsonl, **over))
    job = tmp_path / "job"
    cfgs = {"one": (make_cfg(job, tiny4_dir, re_jsonl, **over), None),
            "split": (split_cfg(job, tiny4_dir, re_jsonl, **over), CPU2)}
    cfg, devs = cfgs[first]
    assert train.run(cfg, devices=devs, on_step=stop_at(3))["state"] == "stopped"
    cfg, devs = cfgs[then]
    res = train.run(cfg, resume=True, devices=devs)
    assert res["state"] == "done" and res["resumed_from"] == 3 and res["step"] == 6
    same_losses(res["losses"], whole["losses"])
    same_losses(res["held_out"], whole["held_out"])
    same_tensors(lora_tensors(ckptio.step_dir(job, 6)), lora_tensors(ckptio.step_dir(tmp_path / "whole", 6)))
    shown = {"one": "one on cpu", "split": "split on cpu + cpu"}
    assert f"to be calibrated again (gpus {shown[first]} -> {shown[then]})" in (job / "train.log").read_text(
        encoding="utf-8")


def test_split_runs_as_a_module(tmp_path, tiny4_dir, re_jsonl):
    """`python -m rulzllm.train` with a split config and no device list (as the WebUI starts it): without CUDA both
    cards are the CPU."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    job = tmp_path / "job"
    path = write_cfg(tmp_path / "run.yaml", split_cfg(tmp_path / "elsewhere", tiny4_dir, re_jsonl,
                                                      train={"max_steps": 2, "eval_every": 0}))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1"}
    app = Path(__file__).resolve().parents[1]
    p = subprocess.run([sys.executable, "-m", "rulzllm.train", str(path), "--job-dir", str(job)], cwd=str(app),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    st = status(job)
    assert st["state"] == "done" and st["gpus"]["mode"] == "split" and [r["layers"] for r in st["cards"]] == \
        ["0-1", "2-3"]


# ------------------------------------------------------------------------------------------------ kept layers per card
def _fake_split_calibration(monkeypatch, counts: list[int]) -> list[int]:
    """keep_blocks auto's calibration on "GPUs": card k keeps counts[k] of its range. Returns the steps it ran at."""
    calls: list[int] = []

    def fake(self):
        if self.cfg.memory.keep_blocks != "auto":
            return
        calls.append(self.step)
        self.kept_source = "calibrated"
        for c in self.cards:
            self.set_card_kept(c.pos, counts[c.pos])
            c.calibration = {"kept": counts[c.pos], "reason": "stand-in"}
        self.calibration = self.cards[0].calibration
        self.status.update(force=True, kept_blocks=self.card_kept(0), kept_source="calibrated", cards=self.card_rows())

    monkeypatch.setattr(train.Trainer, "calibrate_kept", fake)
    return calls


def test_split_keeps_each_cards_count_on_resume(tmp_path, tiny4_dir, re_jsonl, monkeypatch):
    calls = _fake_split_calibration(monkeypatch, [2, 1])
    job = tmp_path / "job"
    cfg = split_cfg(job, tiny4_dir, re_jsonl, train={"max_steps": 6, "eval_every": 0})
    assert train.run(cfg, devices=CPU2, on_step=stop_at(2))["state"] == "stopped" and calls == [0]
    ts = trainer_state(ckptio.step_dir(job, 2))
    assert ts["gpus"]["kept_blocks"] == [2, 1] and ts["kept_blocks"] == 2  # (top level: the primary's)
    res = train.run(cfg, resume=True, devices=CPU2, on_step=stop_at(4))
    st = status(job)
    assert res["state"] == "stopped" and calls == [0] and st["kept_source"] == "recorded"
    assert [r["kept_blocks"] for r in st["cards"]] == [2, 1] and st["kept_blocks"] == 2

    other = split_cfg(job, tiny4_dir, re_jsonl, train={"max_steps": 6, "eval_every": 0},
                      gpus={"split_plan": "cuda:0=0-2;cuda:1=3"})  # other layer ranges: measured again
    res = train.run(other, resume=True, devices=CPU2)
    assert res["state"] == "done" and calls == [0, 4]
    assert [r["layers"] for r in status(job)["cards"]] == ["0-2", "3"]


def _oom_on_card(monkeypatch, card: int | None, *, at: set[int] | None = None, from_call: int | None = None):
    """train.accumulate raises out of memory (after doing its work, so gradients exist) on its calls in `at`
    (1-based) or from `from_call` on; the allocator's out-of-memory count of card `card` rises with it (None: no
    card's does, the card is not known). Returns the per-card counts."""
    counts = [0, 0]
    real = train.accumulate
    n = [0]

    def fake(model, info, samples, device, **kw):
        out = real(model, info, samples, device, **kw)
        n[0] += 1
        if (at and n[0] in at) or (from_call is not None and n[0] >= from_call):
            if card is not None:
                counts[card] += 1
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (simulated)")
        return out

    monkeypatch.setattr(train, "accumulate", fake)
    monkeypatch.setattr(train.Trainer, "_oom_counts", lambda self: list(counts))
    return counts


def test_split_out_of_memory_on_one_card(tmp_path, tiny4_dir, re_jsonl, monkeypatch):
    """Card 1's allocator runs out in step 3: card 1's kept layers halve (card 0's stay), the same step runs again;
    the run equals one without the error."""
    over = dict(memory={"keep_blocks": 2}, train={"max_steps": 5, "eval_every": 0, "save_every": 5})
    plain = train.run(split_cfg(tmp_path / "plain", tiny4_dir, re_jsonl, **over), devices=CPU2)
    _oom_on_card(monkeypatch, 1, at={3})
    job = tmp_path / "job"
    res = train.run(split_cfg(job, tiny4_dir, re_jsonl, **over), devices=CPU2)
    assert res["state"] == "done" and res["step"] == 5
    same_losses(res["losses"], plain["losses"])
    same_tensors(lora_tensors(ckptio.step_dir(job, 5)), lora_tensors(ckptio.step_dir(tmp_path / "plain", 5)))
    st = status(job)
    assert [r["kept_blocks"] for r in st["cards"]] == [2, 1] and st["kept_blocks"] == 2
    assert "running it again with 1 layers keeping their activations on card 1 (cpu)" in (
        job / "train.log").read_text(encoding="utf-8")


def test_split_out_of_memory_on_an_unknown_card(tmp_path, tiny4_dir, re_jsonl, monkeypatch):
    """No allocator says which card ran out: every card that still keeps layers gives up half."""
    _oom_on_card(monkeypatch, None, at={2})
    job = tmp_path / "job"
    res = train.run(split_cfg(job, tiny4_dir, re_jsonl, memory={"keep_blocks": 2},
                              train={"max_steps": 3, "eval_every": 0}), devices=CPU2)
    assert res["state"] == "done" and [r["kept_blocks"] for r in status(job)["cards"]] == [1, 1]


def test_split_out_of_memory_with_nothing_left_on_that_card_stops(tmp_path, tiny4_dir, re_jsonl, monkeypatch):
    _oom_on_card(monkeypatch, 1, from_call=3)
    job = tmp_path / "job"
    cfg = split_cfg(job, tiny4_dir, re_jsonl, memory={"keep_blocks": 2},
                    train={"max_steps": 5, "eval_every": 0, "save_every": 0})
    with pytest.raises(train.OutOfMemoryStop, match="card 1 \\(cpu\\) has no kept layer left") as e:
        train.run(cfg, devices=CPU2)
    assert e.value.cards == [1] and "step-2" in str(e.value) and "gpus.split_plan" in str(e.value)
    assert "block_swap" not in str(e.value)  # (split refuses block swap: its own advice)
    st = status(job)
    assert st["state"] == "failed" and [r["kept_blocks"] for r in st["cards"]] == [2, 0]
    assert ckptio.list_steps(job) == [2] and trainer_state(ckptio.step_dir(job, 2))["oom_stop"] is True


# ------------------------------------------------------------------------------------------------ refusals, tied head
def test_split_refusals(tmp_path, tiny4_dir, re_jsonl):
    shared = model_copy(tmp_path / "shared", tiny4_dir, num_kv_shared_layers=2)
    with pytest.raises(train.TrainError, match="KV-shared layers"):
        train.run(split_cfg(tmp_path / "j1", shared, re_jsonl), devices=CPU2)
    assert status(tmp_path / "j1")["state"] == "failed"
    with pytest.raises(train.TrainError, match="assigns layer 1 twice"):
        train.run(split_cfg(tmp_path / "j2", tiny4_dir, re_jsonl, gpus={"split_plan": "cuda:0=0-1;cuda:1=1-3"}),
                  devices=CPU2)
    with pytest.raises(train.TrainError, match="names cuda:5"):
        train.fit_check(split_cfg(tmp_path / "j3", tiny4_dir, re_jsonl, gpus={"split_plan": "cuda:0=0-1;cuda:5=2-3"}),
                        devices=CPU2)
    with pytest.raises(rcfg.ConfigError, match="block_swap"):
        split_cfg(tmp_path / "j4", tiny4_dir, re_jsonl, memory={"block_swap": 1})
    with pytest.raises(train.TrainError, match="trains on 2 cards, 1 given"):
        train.run(split_cfg(tmp_path / "j5", tiny4_dir, re_jsonl), devices=["cpu"])


def test_split_tied_head_on_the_primary(tmp_path, tiny_tokenizer, re_jsonl):
    """A tied model splits: its head and embedding are one Parameter on the primary, the loss runs there, and the
    gradient is the one card's."""
    from test_model_common import randomize

    tied = _save_tiny(tmp_path / "tied", tiny_tokenizer, tie_word_embeddings=True)
    one_cfg = make_cfg(tmp_path / "one", tied, re_jsonl)
    build = train.build_data(one_cfg, None)
    one = _trainer(one_cfg, ["cpu"], build)
    sp = _trainer(split_cfg(tmp_path / "split", tied, re_jsonl), CPU2, build, transform=_clone)
    try:
        assert sp.info.tied and sp.model.lm_head.weight is sp.model.model.embed_tokens.weight
        for t in (one, sp):
            randomize(t.lora, seed=4)
        samples = build.train[:3]
        train.accumulate(one.model, one.info, samples, torch.device("cpu"))
        train.accumulate(sp.model, sp.info, samples, torch.device("cpu"))
        ref, got = _grads(one.lora), _grads(sp.lora)
        for k in ref:
            assert torch.allclose(got[k], ref[k], rtol=REL, atol=1e-8), k
    finally:
        for t in (one, sp):
            t.release_model()


# ------------------------------------------------------------------------------------------------ fit check
def test_fit_check_split(tmp_path, tiny4_dir, re_jsonl):
    ans = train.fit_check(split_cfg(tmp_path / "job", tiny4_dir, re_jsonl, memory={"keep_blocks": 1}), devices=CPU2)
    assert ans["fits"] is True and ans["mode"] == "split" and ans["assignment"] == [0, 0, 1, 1]
    rows = ans["cards"]
    assert [r["layers"] for r in rows] == ["0-1", "2-3"] and set(rows[0]) == set(train.FIT_CARD_KEYS)
    assert all(r["fits"] is True and r["seconds_per_step"] > 0 and r["kept_blocks"] == 1 for r in rows)
    assert [r["index"] for r in rows] == [None, None] and ans["advice"] is None
    assert not (tmp_path / "job").exists()


def test_fit_check_split_out_of_memory(tmp_path, tiny4_dir, re_jsonl, monkeypatch):
    """Card 1 keeps running out: its kept layers go 2 -> 1 -> 0 (card 0's stay), then the check says it does not fit
    there, with the split's advice."""
    _oom_on_card(monkeypatch, 1, from_call=1)
    ans = train.fit_check(split_cfg(tmp_path / "job", tiny4_dir, re_jsonl, memory={"keep_blocks": 2}), devices=CPU2)
    assert ans["fits"] is False and ans["advice"] == train.SPLIT_ADVICE
    assert ans["oom"]["phase"] == "the forward and backward"
    assert [r["fits"] for r in ans["cards"]] == [None, False] and [r["kept_blocks"] for r in ans["cards"]] == [2, 0]
    assert [r["layers"] for r in ans["cards"]] == ["0-1", "2-3"] and ans["kept_blocks"] == 0  # (the worst card)


def test_split_fit_check_reads_as_json(tmp_path, tiny4_dir, re_jsonl, capsys):
    path = write_cfg(tmp_path / "run.yaml", split_cfg(tmp_path / "job", tiny4_dir, re_jsonl))
    out = tmp_path / "fit.json"
    assert train.main([str(path), "--fit-check", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["mode"] == "split" and [r["layers"] for r in data["cards"]] == ["0-1", "2-3"]
