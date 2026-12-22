"""Second audit, the two-card modes: the evaluation helper's due probes and its process group, a card the balancer had
left without samples, and what the Fit planner says about split plans, one card, LoRA targets and card numbers. CPU
only; nvidia-smi is faked."""
from __future__ import annotations

import os
import sys

import pytest
import torch

from rulzllm import fitplan, train
from rulzllm import helper as hlp
from rulzllm.evals import probes
from rulzllm.multi import assign
from rulzllm.multi import twocopies as tc
from rulzllm.webui.train_page import plan_summary
from test_fitplan import QWEN3_8B, _cfg, _gpus
from test_helper import make_job, new_helper
from test_model_common import model_dir  # noqa: F401  (a fixture)
from test_train_support import trainer_state
from test_train_twocopies import CPU2, _trainer, two_cfg

QWEN3_14B = {**QWEN3_8B, "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 40,
             "num_attention_heads": 40}
QWEN3_70B = {**QWEN3_8B, "hidden_size": 8192, "intermediate_size": 28672, "num_hidden_layers": 80,
             "num_attention_heads": 64}


def _smi(*free):
    return [{"index": i, "name": "RTX", "total_gb": 16.0, "used_gb": round(16.0 - f, 2), "free_gb": f}
            for i, f in enumerate(free)]


def _plan(config, free, **over):
    over.setdefault("memory", {}).setdefault("vram_limit_gb", None)
    return fitplan.estimate(_cfg(**over), cards=_smi(*free), model=(config, None, "config"))


# ------------------------------------------------------------------------------------------------ 24: the helper's probes
def test_a_helper_one_checkpoint_behind_still_answers_the_due_probes(tmp_path, model_dir):  # noqa: F811
    job, cfg, add, _ = make_job(tmp_path, model_dir, save_every=5, probe_every=2, total=60)
    h = new_helper(job)
    h.load()
    h.run_base()
    for steps in ((5,), (10, 15), (20, 25), (30, 35, 40)):
        for s in steps:
            add(s)
        assert h.cycle() == "worked"
    assert probes.done_steps(job) == [0, 10, 20, 40]  # (40 is due itself: 30 is not caught up on)
    pairs = sorted(int(p.stem[5:]) for p in (job / "preference").glob("step-*.json"))
    assert pairs == [0, 5, 15, 25, 40]  # the pairs stay with the newest
    assert h.done == [5, 10, 15, 20, 25, 40] and [s["step"] for s in h.skipped] == [30, 35]
    assert h.cycle() == "idle"


def test_a_due_checkpoint_that_is_gone_does_not_cost_the_newest(tmp_path, model_dir, monkeypatch):  # noqa: F811
    job, cfg, add, _ = make_job(tmp_path, model_dir, save_every=5, probe_every=2, total=60)
    h = new_helper(job)
    h.load()
    h.run_base()
    add(10)
    add(15)
    real = hlp.Helper.read_checkpoint
    monkeypatch.setattr(hlp.Helper, "read_checkpoint",
                        lambda self, step: "FileNotFoundError: pruned" if step == 10 else real(self, step))
    assert h.cycle() == "worked"
    assert (job / "preference" / "step-15.json").is_file() and h.done == [15]
    assert [s["step"] for s in h.skipped] == [10] and "could not be read" in h.skipped[0]["why"]


# ------------------------------------------------------------------------------------------------ 25: Ctrl+C
def test_the_helper_does_not_share_the_trainers_process_group(tmp_path, monkeypatch):
    """A terminal's Ctrl+C reaches every process of the foreground group: the helper must be outside it."""
    real, seen = hlp.subprocess.Popen, {}

    def popen(cmd, **kw):
        seen.update(kw)
        return real([sys.executable, "-c", "import time; time.sleep(60)"], **kw)

    monkeypatch.setattr(hlp.subprocess, "Popen", popen)
    hp = hlp.HelperProcess(tmp_path, "cpu")
    hp.start()
    try:
        if sys.platform == "win32":
            assert seen["creationflags"] & hlp.subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            assert os.getpgid(hp.proc.pid) != os.getpgid(0)
    finally:
        hp.kill()
        hp._close_log()


# ------------------------------------------------------------------------------------------------ 26: the balancer
class Sim:
    """The trainer's use of the balancer (backward_copies, _record_cards) with simulated speeds."""

    def __init__(self, b, lengths=(16384, 16384)):
        self.b, self.lengths, self.step, self.seconds = b, list(lengths), 0, 0.0

    def run(self, steps, speeds):
        shares = []
        for _ in range(steps):
            self.step += 1
            if hasattr(self.b, "assign"):
                idx, _ = self.b.assign(self.lengths)
            else:  # (the old balancer)
                idx = tc.assign_by_tokens(self.lengths, self.b.speeds())
            tokens = [sum(self.lengths[i] for i in x) for x in idx]
            if hasattr(self.b, "took"):
                self.b.took([len(x) for x in idx])
            for c, t in enumerate(tokens):
                self.b.observe(c, t, t / speeds[c])
            self.b.update(self.step)
            self.seconds += max(t / s for t, s in zip(tokens, speeds))
            shares.append([len(x) for x in idx])
        return shares


def test_a_card_that_was_slow_for_a_moment_gets_samples_again():
    b = tc.Balancer(2)
    sim = Sim(b)
    assert sim.run(20, [376, 113])[-1] == [2, 0]  # card 1 is busy with something else
    after = sim.run(60, [376, 339])
    assert after[-1] == [1, 1] and b.speeds() == pytest.approx([376, 339])
    assert all(sum(s) == 2 for s in after)
    # a resume with the speeds of the slow moment
    c = tc.Balancer(2)
    assert c.restore({"mode": "auto", "speeds": [376.0, 113.0], "decided_at": 4, "checked_at": 4})
    assert Sim(c).run(60, [376, 339])[-1] == [1, 1]


def test_a_card_that_really_is_slow_costs_little():
    b = tc.Balancer(2)
    sim = Sim(b)
    sim.run(10, [376, 94])
    sim.seconds = 0.0
    shares = sim.run(2000, [376, 94])
    probed = [i for i, s in enumerate(shares) if s[1]]
    assert 4 <= len(probed) <= 10  # one step each, ever further apart
    assert max(b_ - a for a, b_ in zip(probed, probed[1:])) == tc.PROBE_WAIT_MAX + 1
    assert sim.seconds < 1.01 * 2000 * 32768 / 376
    assert all(s[1] <= 1 for s in shares)


def test_a_probe_hands_over_the_shortest_sample_and_ends_without_timings():
    b = tc.Balancer(2)
    assert b.restore({"mode": "auto", "speeds": [400.0, 100.0]})
    lengths = [900, 1000, 1000]
    for _ in range(tc.REFRESH_EVERY):
        assert b.assign(lengths) == ([[0, 1, 2], []], [])
        b.took([3, 0])
    for step in range(2 * tc.READY_AFTER):  # passes that ran alone are not timed
        assert b.assign(lengths) == ([[1, 2], [0]], [1])
        assert b.assign([900]) == ([[0], []], [])  # a step's only sample stays where it is
        b.took([2, 1])
        assert b.update(step) is False
    assert b.assign(lengths)[1] == [] and b.speeds() == [400.0, 100.0]


@pytest.mark.parametrize("timing", [True, False])
def test_a_failed_probe_does_not_blind_the_balancer(timing):
    """The slow card stays slow in its probe (or runs out of memory); then the fast one slows down: the speeds follow at
    the next refresh, not after the next probe."""
    b, step = tc.Balancer(2), 0

    def run(n, fast, slow=400.0):
        nonlocal step
        changed = []
        for _ in range(n):
            shares, probed = b.assign([8000, 8000])
            if probed and not timing:
                b.give_up(1, tc.PROBE_WAIT_MAX)
                shares = [[0, 1], []]
            b.took([len(s) for s in shares])
            for k, speed in enumerate((fast, slow)):
                if shares[k]:
                    b.observe(k, 8000 * len(shares[k]), 8000 * len(shares[k]) / speed)
            step += 1
            if b.update(step):
                changed.append(step)
        return changed

    run(3 * tc.REFRESH_EVERY, 1000.0)
    assert b.wait[1] > tc.REFRESH_EVERY  # a probe has failed
    assert run(2 * tc.REFRESH_EVERY, 150.0) and b.speeds()[0] < b.speeds()[1]


def test_a_probe_that_runs_out_of_memory_does_not_stop_the_run(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """The probed card has no kept layer to give up (else: "every layer already checkpointed", the run stops): the
    step is done without it, with the gradient of the whole step."""
    cfg = two_cfg(tmp_path / "two", tiny_model_dir, re_jsonl)
    build = train.build_data(cfg, None)
    t = _trainer(cfg, CPU2, build)
    try:
        samples = sorted(build.train, key=lambda s: len(s.input_ids))[-2:]
        t.balancer.in_use = [1000.0, 1.0]
        want = t.backward_copies(samples)
        grads = {k: p.grad.clone() for k, p in t.lora.named_parameters()}
        t._clear_grads()
        for _ in range(tc.REFRESH_EVERY):
            t.balancer.took([2, 0])
        assert t.balancer.assign([len(s.input_ids) for s in samples])[1] == [1]
        real, calls = t._card_pass, []

        def card_pass(pos, mine, n):
            calls.append((pos, len(mine)))
            if pos == 1:
                raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
            return real(pos, mine, n)

        monkeypatch.setattr(t, "_card_pass", card_pass)
        got = t.backward_copies(samples)
        assert calls[-1] == (0, 2) and (1, 1) in calls and [r["samples"] for r in got[2]] == [2, 0]
        assert got[0] == pytest.approx(want[0], rel=1e-6) and got[1] == want[1]
        for k, p in t.lora.named_parameters():
            assert torch.allclose(p.grad, grads[k], rtol=1e-4, atol=1e-7), k
        assert t.balancer.assign([1, 1])[1] == [] and t.balancer.wait[1] == tc.PROBE_WAIT_MAX
    finally:
        t.release_model()


def test_a_run_trains_on_through_a_probe(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """The trainer's own wiring: the idle card is probed, timed, and trains again."""
    monkeypatch.setattr(tc.Balancer, "relative", staticmethod(lambda s: [1.0, 9.0] if min(s) > 1 else [1.0, 1.0]))
    init = tc.Balancer.__init__

    def starved(self, *a, **k):
        init(self, *a, **{**k, "every": 3})
        self.in_use = [1000.0, 1.0]

    monkeypatch.setattr(tc.Balancer, "__init__", starved)
    counts, record = [], train.Trainer._record_cards

    def rec(self, res, samples, cuda):
        rows = record(self, res, samples, cuda)
        counts.append([r["samples"] for r in rows])
        return rows

    monkeypatch.setattr(train.Trainer, "_record_cards", rec)
    cfg = two_cfg(tmp_path / "two", tiny_model_dir, re_jsonl,
                  train={"max_steps": 14, "epochs": 20, "eval_every": 0, "tokens_per_step": 4000})
    res = train.run(cfg, devices=CPU2)
    assert res["state"] == "done" and any(c[1] for c in counts), counts
    assert trainer_state(tmp_path / "two" / "checkpoints" / "step-14")["gpus"]["balance"] == "auto"


# ------------------------------------------------------------------------------------------------ 27: split plans
def test_a_wrong_split_plan_is_named_in_the_advice():
    """Layer 21 is in no range: the page must say so, not send the user to 4bit and another mode."""
    bad = _plan(QWEN3_14B, (15.5, 15.5), **_gpus("split", [0, 1], split_plan="cuda:0=0-20;cuda:1=22-39"))
    assert bad["fits"] is False and "unassigned: [21]" in bad["advice"] and "4bit" not in bad["advice"]
    s = bad["suggestion"]
    assert (s["base_format"], s["max_tokens"], s["mode"], s["fits"]) == ("int8", 16384, "split", True)
    page = plan_summary(bad)
    assert "unassigned: [21]" in page["suggestion"] and any("unassigned" in x for x in page["advice"])
    # nothing fits either way: the plan's fault is still named
    big = _plan(QWEN3_70B, (15.0, 15.0), **_gpus("split", [0, 1], split_plan="cuda:0=0-20;cuda:1=22-79"))
    assert big["suggestion"]["fits"] is False and "unassigned: [21]" in big["advice"]


def test_a_split_plan_that_does_not_fit_where_the_automatic_cut_does():
    p = _plan(QWEN3_14B, (15.5, 15.5), **_gpus("split", [0, 1], split_plan="cuda:0=0-34;cuda:1=35-39"))
    s = p["suggestion"]
    assert p["fits"] is False and (s["base_format"], s["max_tokens"], s["mode"]) == ("int8", 16384, "split")
    assert "clear it" in s["reason"] and "gpus.split_plan" in p["advice"] and "4bit" not in p["advice"]


# ------------------------------------------------------------------------------------------------ 28, 31: suggestions
def test_the_primary_card_alone_is_suggested_when_only_it_fits():
    p = _plan(QWEN3_8B, (15.0, 9.5), memory={"block_swap": 4}, **_gpus("two_copies", [0, 1]))
    s = p["suggestion"]
    assert p["fits"] is False and (s["base_format"], s["max_tokens"], s["mode"]) == ("int8", 16384, "one")
    assert "gpus.mode one with gpus.devices [0]" in p["advice"] and "GPU 0 alone" in s["reason"]
    kv = _plan({**QWEN3_8B, "num_kv_shared_layers": 4}, (15.0, 7.0), **_gpus("two_copies", [0, 1]))
    assert kv["suggestion"]["mode"] == "one" and kv["suggestion"]["max_tokens"] == 16384


def test_a_split_model_is_not_sent_to_block_swap():
    p = _plan(QWEN3_70B, (15.0, 15.0), **_gpus("split", [0, 1]))
    assert p["suggestion"]["fits"] is False and "try memory.block_swap" not in p["advice"]
    assert "smaller model" in p["advice"] and "gpus.mode one with memory.block_swap" in p["advice"]
    two = _plan(QWEN3_70B, (15.0, 15.0), **_gpus("two_copies", [0, 1]))
    assert "try memory.block_swap or a smaller model" in two["advice"]


# ------------------------------------------------------------------------------------------------ 30: LoRA targets
@pytest.mark.parametrize("targets,exclude", [
    ("all-linear", []), ("all-linear", ["gate_proj", "up_proj", "down_proj"]), ("all-linear", ["mlp.gate_proj"]),
    (["self_attn.q_proj", "mlp.down_proj"], []), (["q_proj", "lm_head"], []), (["all-linear", "lm_head"], ["o_proj"]),
    (["q_proj", "model.embed_tokens"], []), (["q_proj", "lm_head"], ["lm_head"])])
def test_lora_parameters_are_the_trainers_own_selection(targets, exclude):
    from transformers import AutoModelForCausalLM, Qwen3Config

    from rulzllm.model.lora import select_targets

    shape = {k: v for k, v in QWEN3_8B.items() if k not in ("model_type", "torch_dtype")} | {"num_hidden_layers": 2}
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(Qwen3Config(**shape))
    mods = dict(model.named_modules())
    real = sum(16 * sum(mods[n].weight.shape) for n in select_targets(model, targets, exclude))
    cfg = _cfg(lora={"targets": targets, "exclude": exclude}, **_gpus("split", [0, 1]))
    a = fitplan.arch_of({**QWEN3_8B, "num_hidden_layers": 2})
    assert fitplan.lora_params(a, cfg.lora) == real > 0
    head = sum(16 * sum(mods[n].weight.shape) for n in ("lm_head", "model.embed_tokens")
               if n in select_targets(model, targets, exclude))
    assert 2 * fitplan._layer_lora_params(a, "full_attention", cfg.lora) == real - head  # the split's cut


# ------------------------------------------------------------------------------------------------ 32: card numbers
def test_a_split_that_does_not_fit_names_the_nvidia_smi_number():
    cfg = _cfg(memory={"vram_limit_gb": None}, **_gpus("split", [1, 0]))
    over = fitplan.split_for(cfg, QWEN3_14B, [5.0, 15.5])["reason"]  # GPU 1, the primary, is the full one
    assert "GPU 1 needs" in over and "card 0" not in over and "(GPU 1), " in over
    with pytest.raises(assign.SplitError, match="GPU 1 needs"):
        assign.split_layers([4.0, 4.0], [1.0, 9.0], devices=[1, 0])
    with pytest.raises(assign.SplitError, match="card 0 needs"):
        assign.split_layers([4.0, 4.0], [1.0, 9.0])
