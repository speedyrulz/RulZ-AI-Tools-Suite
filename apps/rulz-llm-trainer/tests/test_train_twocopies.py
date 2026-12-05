"""rulzllm.train with gpus.mode two_copies, on two "cards" that are both the CPU (devices ["cpu", "cpu"]): the replica,
the step's gradient against one card's, whole runs against one-card runs, resume across modes, out of memory on one
card, the serial-pass rule and the balancer's timings, status.json / fit.json per card, refusals. fp32, the tiny
Qwen3 model; no GPU."""
from __future__ import annotations

import json
import math

import pytest
import torch

from rulzllm import checkpoint as ckptio
from rulzllm import train
from rulzllm.multi import twocopies as tcopies
from test_train_support import fake_gpu_calibration, lora_tensors, make_cfg, status, stop_at, trainer_state, write_cfg

CPU2 = ["cpu", "cpu"]
TWO = {"mode": "two_copies", "devices": [0, 1]}
ROW_KEYS = {"device", "index", "name", "role", "layers", "kept_blocks", "step_tokens", "step_samples", "step_seconds",
            "predicted_seconds", "waited_seconds", "tokens_per_s", "vram_step_gb", "vram_step_reserved_gb",
            "vram_peak_gb", "vram_peak_reserved_gb", "vram_limit_gb", "free_gb_at_start"}
REL = 1e-5
BIG = 4096  # tokens per step: about four samples a step, so both cards get some in every step
HELD = {"held_out": {"every": 0, "ids": ["s1-keygen-000", "s1-keygen-001", "s1-keygen-002"]}}  # three held out


def two_cfg(job, model_dir, data_path, **over):
    gpus = {**TWO, **over.pop("gpus", {})}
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


# ------------------------------------------------------------------------------------------------ the replica
def test_replica_is_a_bit_identical_copy(tmp_path, tiny_model_dir, tiny_tokenizer):
    from test_model_common import load_tiny
    from test_train_support import model_copy

    from rulzllm.model.load import replicate
    from rulzllm.model.quantize import quantized_modules

    loaded = load_tiny(model_copy(tmp_path / "model", tiny_model_dir), "int8")  # (its prepared base: not the fixture's)
    model = loaded.model
    assert quantized_modules(model)  # int8 storage: the weights are buffers
    rep = replicate(model, torch.device("cpu"))
    a = dict(model.named_parameters()) | dict(model.named_buffers())
    b = dict(rep.named_parameters()) | dict(rep.named_buffers())
    assert a.keys() == b.keys() and len(a) > 10
    for k in a:
        assert torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype, k
        if a[k].numel():
            assert a[k].data_ptr() != b[k].data_ptr(), f"{k} shares storage"  # a real copy, its own memory
    assert not any(p.requires_grad for p in rep.parameters()) and not rep.training
    assert rep.model.layers[0] is not model.model.layers[0]

    # a tied head stays tied in the copy (one Parameter), and is not the original's
    from conftest import tiny_qwen3_config
    from transformers import Qwen3ForCausalLM

    tied = Qwen3ForCausalLM(tiny_qwen3_config(len(tiny_tokenizer), tie_word_embeddings=True)).eval()
    assert tied.lm_head.weight is tied.model.embed_tokens.weight
    t2 = replicate(tied, torch.device("cpu"))
    assert t2.lm_head.weight is t2.model.embed_tokens.weight
    assert t2.lm_head.weight is not tied.lm_head.weight and torch.equal(t2.lm_head.weight, tied.lm_head.weight)


def test_replica_keeps_block_swapped_layers_in_ram(tiny_model_dir):
    """With block_swap on a GPU the first layers' weights stay in RAM: the copy shares their storage through its own
    Parameter objects (block swap rebinds .data per Parameter, so the copies' swaps never meet); every other weight
    goes to the copy's card ("meta" stands in for a GPU here: anything but the CPU counts as one)."""
    from test_model_common import load_tiny

    from rulzllm.model.load import replicate

    model = load_tiny(tiny_model_dir, "bf16").model
    rep = replicate(model, torch.device("meta"), block_swap=1)
    src = dict(model.named_parameters())
    for name, p in rep.named_parameters():
        if name.startswith("model.layers.0."):
            assert p.device.type == "cpu" and p.data_ptr() == src[name].data_ptr() and p is not src[name]
        else:
            assert p.device.type == "meta", name


# ------------------------------------------------------------------------------------------------ one step
def _trainer(cfg, devices, build):
    t = train.Trainer(cfg, cfg.output_dir, status=train._QuietStatus(), devices=devices, dtype=torch.float32,
                      base={"skipped": "test"})
    t.prepare_data(build)
    t.load_model()
    return t


def _grads(lora) -> dict:
    return {k: p.grad.detach().clone() for k, p in lora.named_parameters() if p.grad is not None}


def test_two_copies_gradient_equals_one_card(tmp_path, tiny_model_dir, re_jsonl):
    """One step's gradient on the primary (replica gradients ADDED, the step-wide N on both cards) is the one card's
    gradient to 1e-5, with an uneven assignment (speeds 1 : 3); averaging would be off by half."""
    from test_model_common import randomize

    one_cfg = make_cfg(tmp_path / "one", tiny_model_dir, re_jsonl)
    cfg = two_cfg(tmp_path / "two", tiny_model_dir, re_jsonl)
    build = train.build_data(one_cfg, None)
    one = _trainer(one_cfg, ["cpu"], build)
    two = _trainer(cfg, CPU2, build)
    try:
        # the replica is the primary's: frozen weights and LoRA
        pa = dict(two.copies[0].model.named_parameters())
        for k, p in two.copies[1].model.named_parameters():
            assert torch.equal(p, pa[k]), k
        for t in (one, two):
            randomize(t.lora, seed=3)  # (B starts at zero: A would get no gradient)
        two._sync_replicas()
        samples = sorted(build.train, key=lambda s: -len(s.input_ids))[:6]
        assert len({s.n_trained for s in samples}) > 1
        two.balancer.in_use = [1.0, 3.0]
        shares = tcopies.assign_by_tokens([len(s.input_ids) for s in samples], [1.0, 3.0])
        tokens = [sum(len(samples[i].input_ids) for i in idx) for idx in shares]
        trained = [sum(samples[i].n_trained for i in idx) for idx in shares]
        assert all(shares) and tokens[0] != tokens[1] and trained[0] != trained[1]

        total1, n1 = train.accumulate(one.model, one.info, samples, torch.device("cpu"))
        ref = _grads(one.lora)
        total2, n2, rows = two.backward_copies(samples)
        got = _grads(two.lora)
        assert n1 == n2 == sum(s.n_trained for s in samples)
        assert close(float(total1) / n1, total2 / n2, 1e-6)
        assert [r["samples"] for r in rows] == [len(x) for x in shares] and [r["tokens"] for r in rows] == tokens
        assert all(p.grad is None for p in two.copies[1].lora.parameters())  # consumed by the primary
        assert got.keys() == ref.keys() and len(got) == len(two.lora.parameters())
        num = sum(float((got[k] - ref[k]).norm() ** 2) for k in ref) ** 0.5
        den = sum(float(ref[k].norm() ** 2) for k in ref) ** 0.5
        assert num / den < REL
        half = sum(float((got[k] / 2 - ref[k]).norm() ** 2) for k in ref) ** 0.5
        assert half / den > 0.05  # a mean over the cards would be clearly wrong, not a rounding difference
    finally:
        for t in (one, two):
            t.release_model()


# ------------------------------------------------------------------------------------------------ whole runs
def test_six_steps_match_one_card(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    over = dict(data=HELD, train={"max_steps": 6, "eval_every": 3, "save_every": 6, "tokens_per_step": BIG})
    one = train.run(make_cfg(tmp_path / "one", tiny_model_dir, re_jsonl, **over))
    monkeypatch.setattr(tcopies.Balancer, "speeds", lambda self: [1.0, 2.5])  # uneven shares every step
    job = tmp_path / "two"
    two = train.run(two_cfg(job, tiny_model_dir, re_jsonl, **over), devices=CPU2)
    assert two["state"] == "done" and two["step"] == 6
    same_losses(two["losses"], one["losses"])
    same_losses(two["held_out"], one["held_out"])
    same_tensors(lora_tensors(ckptio.step_dir(job, 6)), lora_tensors(ckptio.step_dir(tmp_path / "one", 6)))
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "on cpu + cpu (two copies)" in log and "Copying the base model to cpu" in log
    assert "card 0 (cpu)" in log and "card 1 (cpu)" in log and "waited" in log


def test_status_and_checkpoint_fields(tmp_path, tiny_model_dir, re_jsonl):
    """status.json `gpus`, `cards` (one row per card) and `balance`; trainer_state.json `gpus` (M3 contract 5)."""
    job = tmp_path / "one"
    train.run(make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 2, "eval_every": 0}))
    st = status(job)
    assert st["gpus"] == {"mode": "one", "balance": None,
                          "devices": [{"index": None, "device": "cpu", "name": None, "total_gb": None}]}
    assert "balance" not in st and len(st["cards"]) == 1
    row = st["cards"][0]
    assert set(row) == ROW_KEYS and row["role"] == "primary" and row["kept_blocks"] == st["kept_blocks"] == 0
    assert row["step_tokens"] == st["step_tokens"] and row["step_samples"] >= 1 and row["vram_step_gb"] is None
    assert row["predicted_seconds"] is None and row["waited_seconds"] is None and row["tokens_per_s"] > 0
    ts = trainer_state(ckptio.step_dir(job, 2))
    assert ts["gpus"]["mode"] == "one" and ts["gpus"]["kept_blocks"] == [0] and ts["device"] == "cpu"

    job = tmp_path / "two"
    train.run(two_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 3, "eval_every": 0},
                      gpus={"balance": "even"}), devices=CPU2)
    st = status(job)
    assert st["gpus"]["mode"] == "two_copies" and st["gpus"]["balance"] == "even"
    assert [d["device"] for d in st["gpus"]["devices"]] == ["cpu", "cpu"]
    rows = st["cards"]
    assert [r["role"] for r in rows] == ["primary", "replica"] and all(set(r) == ROW_KEYS for r in rows)
    assert sum(r["step_tokens"] for r in rows) == st["step_tokens"]
    # (a wait is the pass's wall time less the card's own seconds: never negative, and the whole of the other card's
    # pass when the cards ran one after the other: test_waits_follow_the_pass_timeline)
    assert all(r["waited_seconds"] is not None and r["waited_seconds"] >= 0 for r in rows)
    assert st["kept_blocks"] == rows[0]["kept_blocks"] == 0 and st["device"] == "cpu"
    bal = st["balance"]
    assert bal["mode"] == "even" and bal["speeds"] is None and bal["shares"] == [0.5, 0.5]
    assert all(0 <= t <= 2 for t in bal["timed"])  # (3 steps: step 1 is never timed, alone passes neither)
    ts = trainer_state(ckptio.step_dir(job, 3))
    g = ts["gpus"]
    assert g["mode"] == "two_copies" and g["balance"] == "even" and g["kept_blocks"] == [0, 0]
    assert [d["device"] for d in g["devices"]] == ["cpu", "cpu"] and g["roles"] == ["primary", "replica"]
    assert {"speeds", "decided_at", "calibration"} <= set(g)


@pytest.mark.parametrize("first,then", [("two", "one"), ("one", "two")], ids=["two-to-one", "one-to-two"])
def test_resume_across_modes(tmp_path, tiny_model_dir, re_jsonl, first, then):
    over = dict(train={"max_steps": 6, "eval_every": 2, "save_every": 0})
    whole = train.run(make_cfg(tmp_path / "whole", tiny_model_dir, re_jsonl, **over))
    job = tmp_path / "job"
    cfgs = {"one": (make_cfg(job, tiny_model_dir, re_jsonl, **over), None),
            "two": (two_cfg(job, tiny_model_dir, re_jsonl, **over), CPU2)}
    cfg, devs = cfgs[first]
    assert train.run(cfg, devices=devs, on_step=stop_at(3))["state"] == "stopped"
    cfg, devs = cfgs[then]
    res = train.run(cfg, resume=True, devices=devs)
    assert res["state"] == "done" and res["resumed_from"] == 3 and res["step"] == 6
    same_losses(res["losses"], whole["losses"])
    same_losses(res["held_out"], whole["held_out"])
    same_tensors(lora_tensors(ckptio.step_dir(job, 6)), lora_tensors(ckptio.step_dir(tmp_path / "whole", 6)))
    st = status(job)
    assert st["kept_source"] == "calibrated" and len(st["cards"]) == (2 if then == "two" else 1)
    shown = {"one": "one on cpu", "two": "two_copies on cpu + cpu"}
    assert f"to be calibrated again (gpus {shown[first]} -> {shown[then]})" in (job / "train.log").read_text(
        encoding="utf-8")


def _fake_card_calibration(monkeypatch, counts: list[int]) -> list[int]:
    """keep_blocks auto's calibration on "GPUs": card k gets counts[k]. Returns the steps at which it ran."""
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
        self.status.update(force=True, kept_blocks=self.mem.kept, kept_source="calibrated", cards=self.card_rows())

    monkeypatch.setattr(train.Trainer, "calibrate_kept", fake)
    return calls


def test_a_0_1_0_checkpoint_resumes_without_recalibrating(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """A checkpoint without `gpus` (written by 0.1.0) reads as one card on its recorded device: the recorded kept
    count stands, nothing is measured again."""
    calls = fake_gpu_calibration(monkeypatch, kept=2)
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 0})
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped" and calls == [0]
    path = ckptio.step_dir(job, 2) / ckptio.STATE_FILE
    state = json.loads(path.read_text(encoding="utf-8"))
    del state["gpus"]
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and calls == [0] and res["kept_blocks"] == 2
    assert status(job)["kept_source"] == "recorded"
    assert trainer_state(ckptio.step_dir(job, 4))["gpus"]["kept_blocks"] == [2]


def test_two_copies_resume_keeps_each_cards_count(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    calls = _fake_card_calibration(monkeypatch, [2, 1])
    job = tmp_path / "job"
    cfg = two_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 0})
    assert train.run(cfg, devices=CPU2, on_step=stop_at(2))["state"] == "stopped" and calls == [0]
    assert trainer_state(ckptio.step_dir(job, 2))["gpus"]["kept_blocks"] == [2, 1]
    res = train.run(cfg, resume=True, devices=CPU2)
    st = status(job)
    assert res["state"] == "done" and calls == [0] and st["kept_source"] == "recorded"
    assert [r["kept_blocks"] for r in st["cards"]] == [2, 1]


# ------------------------------------------------------------------------------------------------ out of memory
def _tag_cards(monkeypatch) -> None:
    """Each copy's model learns its card position (the fakes below tell the cards apart: both are the CPU)."""
    real = train.Trainer.load_model

    def tagged(self):
        real(self)
        for c in self.copies:
            c.model._test_card = c.cards[0]

    monkeypatch.setattr(train.Trainer, "load_model", tagged)


def _card1_fails(monkeypatch, *, at: set[int] | None = None, from_call: int | None = None) -> list[int]:
    """train.accumulate on card 1 raises out of memory (after doing its work, so gradients exist) on its calls in
    `at` (1-based, card 1's own count) or from `from_call` on. Returns every call's card."""
    real = train.accumulate
    calls: list[int] = []

    def fake(model, info, samples, device, **kw):
        card = getattr(model, "_test_card", 0)
        calls.append(card)
        out = real(model, info, samples, device, **kw)
        k = calls.count(1)
        if card == 1 and ((at and k in at) or (from_call is not None and k >= from_call)):
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (simulated)")
        return out

    monkeypatch.setattr(train, "accumulate", fake)
    return calls


def test_out_of_memory_on_one_card_redoes_the_step(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Card 1 runs out once: both threads finish, both copies' gradients go, card 1's kept layers halve (card 0's
    stay), the same step runs again; the run equals one without the error."""
    over = dict(memory={"keep_blocks": 2}, train={"max_steps": 5, "eval_every": 0, "save_every": 5,
                                                  "tokens_per_step": BIG}, gpus={"balance": "even"})
    plain = train.run(two_cfg(tmp_path / "plain", tiny_model_dir, re_jsonl, **over), devices=CPU2)
    _tag_cards(monkeypatch)
    calls = _card1_fails(monkeypatch, at={3})
    cleared = []
    real_free = train.Trainer._free_after_oom

    def free(self):
        real_free(self)
        cleared.append(all(p.grad is None for c in self.copies for p in c.lora.parameters()))

    monkeypatch.setattr(train.Trainer, "_free_after_oom", free)
    job = tmp_path / "job"
    res = train.run(two_cfg(job, tiny_model_dir, re_jsonl, **over), devices=CPU2)
    assert res["state"] == "done" and res["step"] == 5 and cleared == [True]
    assert calls.count(1) == 6 and calls.count(0) in (5, 6)  # card 1's 3rd call failed and ran again (card 0's
    # share of that step ran too unless card 1 ran alone first: the serial-pass rule)
    same_losses(res["losses"], plain["losses"])
    same_tensors(lora_tensors(ckptio.step_dir(job, 5)), lora_tensors(ckptio.step_dir(tmp_path / "plain", 5)))
    st = status(job)
    assert [r["kept_blocks"] for r in st["cards"]] == [2, 1] and st["kept_blocks"] == 2
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "running it again with 1 layers keeping their activations on card 1 (cpu)" in log


def test_out_of_memory_with_nothing_left_on_that_card_stops(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Card 1 keeps running out: it gives up 2 -> 1 -> 0 kept layers, then the run stops (card 0 still keeps 2,
    which would not help card 1); the last completed step is saved."""
    _tag_cards(monkeypatch)
    _card1_fails(monkeypatch, from_call=3)
    job = tmp_path / "job"
    cfg = two_cfg(job, tiny_model_dir, re_jsonl, memory={"keep_blocks": 2},
                  train={"max_steps": 5, "eval_every": 0, "save_every": 0, "tokens_per_step": BIG},
                  gpus={"balance": "even"})
    with pytest.raises(train.OutOfMemoryStop, match="card 1 \\(cpu\\) has no kept layer left") as e:
        train.run(cfg, devices=CPU2)
    assert e.value.cards == [1] and "step-2" in str(e.value)
    st = status(job)
    assert st["state"] == "failed" and [r["kept_blocks"] for r in st["cards"]] == [2, 0]
    assert ckptio.list_steps(job) == [2] and trainer_state(ckptio.step_dir(job, 2))["oom_stop"] is True


def test_held_out_out_of_memory_on_one_card_is_skipped(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """The held-out loss over both cards: card 1 running out of memory skips that measurement (recorded), training
    goes on and is the same as without it."""
    import rulzllm.model

    over = dict(data=HELD, train={"max_steps": 3, "eval_every": 3, "tokens_per_step": BIG}, gpus={"balance": "even"})
    plain = train.run(two_cfg(tmp_path / "plain", tiny_model_dir, re_jsonl, **over), devices=CPU2)
    assert [s for s, _ in plain["held_out"]] == [0, 3]
    _tag_cards(monkeypatch)
    real_hidden = rulzllm.model.hidden_states

    def hidden(model, ids, mask=None):
        if not torch.is_grad_enabled() and getattr(model, "_test_card", 0) == 1:  # card 1's held-out pass only
            raise RuntimeError("CUDA error: out of memory (simulated)")
        return real_hidden(model, ids, mask)

    monkeypatch.setattr(rulzllm.model, "hidden_states", hidden)
    job = tmp_path / "job"
    res = train.run(two_cfg(job, tiny_model_dir, re_jsonl, **over), devices=CPU2)
    errors = [[0, "out of memory"], [3, "out of memory"]]
    assert res["state"] == "done" and res["held_out"] == [] and res["held_out_errors"] == errors
    same_losses(res["losses"], plain["losses"])
    st = status(job)
    assert st["held_out_errors"] == errors and st["held_out"] == []
    assert "Held-out loss at step 3 skipped: out of GPU memory (card 1 (cpu)" in (job / "train.log").read_text(
        encoding="utf-8")


def test_two_copies_runs_as_a_module(tmp_path, tiny_model_dir, re_jsonl):
    """`python -m rulzllm.train` with a two_copies config and no device list (as the WebUI starts it): without CUDA
    both cards are the CPU; the run ends cleanly with the cards' threads."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    job = tmp_path / "job"
    cfg = two_cfg(tmp_path / "elsewhere", tiny_model_dir, re_jsonl,
                  train={"max_steps": 2, "eval_every": 0, "tokens_per_step": BIG})
    path = write_cfg(tmp_path / "run.yaml", cfg)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1"}
    app = Path(__file__).resolve().parents[1]
    p = subprocess.run([sys.executable, "-m", "rulzllm.train", str(path), "--job-dir", str(job)], cwd=str(app),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    st = status(job)
    assert st["state"] == "done" and st["step"] == 2 and st["gpus"]["mode"] == "two_copies"
    assert [r["device"] for r in st["cards"]] == ["cpu", "cpu"] and all(r["step_samples"] for r in st["cards"])
    assert trainer_state(ckptio.step_dir(job, 2))["gpus"]["mode"] == "two_copies"


# ------------------------------------------------------------------------------------------------ threads, balance
def test_serial_passes_and_timed_steps(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Each card's first grad pass and first no-grad pass run alone; the balancer times neither the first step, nor
    a step that ran again after running out of memory, nor any card of a step in which a pass ran alone (compiling,
    and the other card then ran without contention), nor a card with nothing to do."""
    _tag_cards(monkeypatch)
    _card1_fails(monkeypatch, at={4})
    recorded: list[tuple] = []
    real_record = train.Trainer._record_cards

    def record(self, res, samples, cuda):
        before = [self.balancer.timed(k) for k in range(2)]
        rows = real_record(self, res, samples, cuda)
        added = [self.balancer.timed(k) - before[k] for k in range(2)]
        recorded.append((self.step, res.retried, [dict(r) for r in rows], added))
        return rows

    monkeypatch.setattr(train.Trainer, "_record_cards", record)
    history = []
    job = tmp_path / "job"
    res = train.run(two_cfg(job, tiny_model_dir, re_jsonl, memory={"keep_blocks": 2}, data=HELD,
                            train={"max_steps": 6, "eval_every": 3, "save_every": 0, "tokens_per_step": BIG}),
                    devices=CPU2,
                    on_step=lambda t, s: history.__setitem__(slice(None), list(t.pool.history)))
    assert res["state"] == "done" and len(recorded) == 6
    first = {}
    for card, kind, alone in history:
        first.setdefault((card, kind), alone)
    assert first == {(0, "nograd"): True, (1, "nograd"): True, (0, "grad"): True, (1, "grad"): True}
    assert sum(1 for _, retried, _, _ in recorded if retried) == 1
    for step, retried, rows, added in recorded:
        for card in (0, 1):
            timed = step > 1 and not retried and rows[card]["samples"] > 0 and not any(r["alone"] for r in rows)
            assert added[card] == int(timed), (step, card, retried, rows[card])
    assert any(sum(added) for *_, added in recorded)  # some passes were timed


def test_known_shapes_run_together(tmp_path, tiny_model_dir, re_jsonl):
    """Once both cards ran a step's shapes, the same samples run on both cards at once."""
    cfg = two_cfg(tmp_path / "job", tiny_model_dir, re_jsonl)
    t = _trainer(cfg, CPU2, train.build_data(cfg, None))
    try:
        samples = t.build.train[:4]
        _, _, rows = t.backward_copies(samples)
        t._clear_grads()
        assert all(r["alone"] for r in rows) and all(r["samples"] for r in rows)
        _, _, rows = t.backward_copies(samples)
        t._clear_grads()
        assert not any(r["alone"] for r in rows)
        assert list(t.pool.history)[-2:] in ([(0, "grad", False), (1, "grad", False)],
                                             [(1, "grad", False), (0, "grad", False)])
    finally:
        t.release_model()


# ------------------------------------------------------------------------------------------------ fit check
def test_fit_check_two_copies(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Both copies, the longest sample on both cards (a pass alone per card first, since nothing has compiled yet,
    then the measured pass together); `cards` per card, the top level the worst card's; AdamW's stand-ins on the
    primary only."""
    calls = []
    real = train.accumulate

    def spy(model, info, samples, device, **kw):
        calls.append(len(samples))
        return real(model, info, samples, device, **kw)

    monkeypatch.setattr(train, "accumulate", spy)
    ans = train.fit_check(two_cfg(tmp_path / "job", tiny_model_dir, re_jsonl), devices=CPU2)
    assert ans["fits"] is True and ans["mode"] == "two_copies" and calls == [1, 1, 1, 1]
    rows = ans["cards"]
    assert [r["device"] for r in rows] == ["cpu", "cpu"] and set(rows[0]) == set(train.FIT_CARD_KEYS)
    assert all(r["fits"] is True and r["seconds_per_step"] > 0 and r["kept_blocks"] == 0 for r in rows)
    worst = train.worst_card(rows)
    assert ans["seconds_per_step"] == worst["seconds_per_step"] == max(r["seconds_per_step"] for r in rows)
    assert not (tmp_path / "job").exists()

    one = train.fit_check(make_cfg(tmp_path / "one", tiny_model_dir, re_jsonl))
    assert one["mode"] == "one" and len(one["cards"]) == 1
    assert {k: one["cards"][0][k] for k in ("fits", "kept_blocks", "seconds_per_step", "device")} == \
        {"fits": True, "kept_blocks": one["kept_blocks"], "seconds_per_step": one["seconds_per_step"],
         "device": "cpu"}


def test_fit_check_two_copies_out_of_memory_on_one_card(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    _tag_cards(monkeypatch)
    _card1_fails(monkeypatch, from_call=1)
    ans = train.fit_check(two_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, memory={"keep_blocks": 2}),
                          devices=CPU2)
    assert ans["fits"] is False and ans["advice"] == train.ADVICE and ans["oom"]["phase"] == "the forward and backward"
    assert [r["fits"] for r in ans["cards"]] == [None, False] and [r["kept_blocks"] for r in ans["cards"]] == [2, 0]
    assert ans["device"] == "cpu" and ans["kept_blocks"] == 0  # the top level: the card that does not fit


def test_worst_card():
    rows = [{"fits": True, "headroom_gb": 2.0, "seconds_per_step": 1.0},
            {"fits": True, "headroom_gb": 0.5, "seconds_per_step": 0.5}]
    assert train.worst_card(rows) is rows[1]
    rows[0]["fits"] = False
    assert train.worst_card(rows) is rows[0]
    cpu = [{"fits": True, "headroom_gb": None, "seconds_per_step": 1.0},
           {"fits": True, "headroom_gb": None, "seconds_per_step": 3.0}]
    assert train.worst_card(cpu) is cpu[1]


# ------------------------------------------------------------------------------------------------ refusals, check
def test_device_refused_with_two_cards(tmp_path, tiny_model_dir, re_jsonl, capsys):
    job = tmp_path / "job"
    cfg = two_cfg(job, tiny_model_dir, re_jsonl)
    with pytest.raises(train.TrainError, match="--device only picks the card of gpus.mode one"):
        train.run(cfg, device="cpu")
    with pytest.raises(train.TrainError, match="--device"):
        train.fit_check(cfg, device="cpu")
    path = write_cfg(tmp_path / "run.yaml", cfg)
    assert train.main([str(path), "--device", "cuda:0"]) == 1
    assert train.main([str(path), "--fit-check", "--device", "cuda:0"]) == 1
    assert "--device only picks the card" in capsys.readouterr().err
    assert not job.exists()  # refused before anything was written
    with pytest.raises(train.TrainError, match="two cards, 1 given|trains on 2 cards"):
        train.run(cfg, devices=["cpu"])
    with pytest.raises(train.TrainError, match="one kind"):
        train.resolve_devices(cfg, devices=["cpu", "meta"])
    assert train.resolve_devices(cfg) == [torch.device("cpu")] * 2  # no CUDA: every card is the CPU (tests)
    split = make_cfg(job, tiny_model_dir, re_jsonl, gpus={"mode": "split", "devices": [0, 1]})
    with pytest.raises(train.TrainError, match="--device only picks the card of gpus.mode one"):  # (split is built:
        train.run(split, device="cpu")  # tests/test_train_split.py; --device is still one card's)
    assert not job.exists()


def test_check_warns_about_one_sample_steps(tmp_path, tiny_model_dir, re_jsonl, capsys):
    one = write_cfg(tmp_path / "one.yaml", make_cfg(tmp_path / "j1", tiny_model_dir, re_jsonl))
    assert train.main([str(one), "--check"]) == 0
    assert json.loads(capsys.readouterr().out)["warnings"] == []
    two = write_cfg(tmp_path / "two.yaml", two_cfg(tmp_path / "j2", tiny_model_dir, re_jsonl))  # 2000 < 2 x 1024
    assert train.main([str(two), "--check"]) == 0
    w = json.loads(capsys.readouterr().out)["warnings"]
    assert len(w) == 1 and "second card waits" in w[0]
    ok = write_cfg(tmp_path / "ok.yaml", two_cfg(tmp_path / "j3", tiny_model_dir, re_jsonl,
                                                 train={"tokens_per_step": 4096}))
    assert train.main([str(ok), "--check"]) == 0
    assert json.loads(capsys.readouterr().out)["warnings"] == []
