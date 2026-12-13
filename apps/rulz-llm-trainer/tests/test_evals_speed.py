"""Eval speed-ups: a pair's two answers as one batch of two (preference.logprob_pair / score_pairs(batch=True) /
Evaluator.batch_pairs) must leave the records as they were, and the base arm is computed once per run (step 0's files
are the record: later steps and a resume never recompute it). CPU, fp32, the tiny Qwen3."""
from __future__ import annotations

import json

import pytest
import torch

from rulzllm import evals
from rulzllm.evals import preference as pref
from rulzllm.evals import probes as eprobes
from test_model_common import load_tiny, lora_cfg, model_dir, randomize  # noqa: F401  (model_dir: a fixture)
from test_train_support import make_cfg

CPU = torch.device("cpu")


def write_pairs(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def pair_row(i, chosen, rejected):
    return {"prompt": [{"role": "user", "content": f"Request {i}: find the key for alice."}], "chosen": chosen,
            "rejected": rejected, "meta": {"id": f"req-{i}", "source": "alts"}}


# answers of very different lengths: the shorter one is padded in the batch
ROWS = [pair_row(0, "The key is ALICE-5A13.", "No."),
        pair_row(1, "Yes.", "I do not know the key for alice, sorry about that, ask somebody else please."),
        pair_row(2, "The key is 5A13 and it was found at offset 0x401000.", "The key is 5A13 and it was found."),
        pair_row(3, "Same length answer.", "Other length answer.")]


def build(model_dir, tmp_path, **kw):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir)
    torch.manual_seed(3)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    randomize(lora, seed=1)
    (tmp_path / "ev").mkdir(exist_ok=True)
    pf = write_pairs(tmp_path / "ev" / "pairs.jsonl", ROWS)
    return loaded, lora, pf


def evaluator(model_dir, tmp_path, name, loaded, lora, pf, **kw):
    job = tmp_path / name
    cfg = make_cfg(job, model_dir, tmp_path / "unused.jsonl", eval={"pairs": [str(pf)]})
    ev = evals.Evaluator(cfg, job, model=loaded.model, info=loaded.info, lora=lora, tokenizer=loaded.tokenizer,
                         device=CPU, max_tokens=1024, **kw)
    ev.prepare()
    return ev, job


def strip(rec):
    return {k: v for k, v in rec.items() if k != "seconds"}


def test_batched_scores_equal_one_by_one_scores(model_dir, tmp_path):
    loaded, lora, pf = build(model_dir, tmp_path)
    pairs, _ = pref.read_pairs(pf)
    enc, _ = pref.encode_pairs(loaded.tokenizer, pairs, max_tokens=1024)
    assert len({len(e.chosen_ids) - len(e.rejected_ids) for e in enc}) > 1  # unequal lengths are in the test
    plain = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=3, lora=lora)
    batched = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=3, lora=lora, batch=True)
    assert plain["n"] == batched["n"] == len(ROWS) and batched["errors"] == 0
    assert json.dumps(strip(plain), sort_keys=True) == json.dumps(strip(batched), sort_keys=True)  # bit-identical


def test_the_padding_never_reaches_a_real_position(model_dir, tmp_path):
    """Whatever token pads the shorter answer, its real positions score as when it runs alone (no mask is needed
    under causal attention)."""
    loaded, lora, pf = build(model_dir, tmp_path)
    pairs, _ = pref.read_pairs(pf)
    enc, _ = pref.encode_pairs(loaded.tokenizer, pairs, max_tokens=1024)
    e = enc[1]
    assert len(e.chosen_ids) < len(e.rejected_ids)
    with torch.no_grad():
        alone = pref.logprob(loaded.model, loaded.info, e.chosen_ids, e.chosen_labels, CPU)
        loaded.model.eval()
        for pad in (0, 5, 77):
            width = len(e.rejected_ids)
            x = torch.tensor([e.chosen_ids + [pad] * (width - len(e.chosen_ids)), e.rejected_ids])
            from rulzllm.model import hidden_states, loss_sum
            h = hidden_states(loaded.model, x, None)
            nll, n = loss_sum(loaded.model, loaded.info, h[0:1, :len(e.chosen_ids)],
                              torch.tensor([e.chosen_labels]))
            assert (-float(nll), int(n)) == alone


def test_the_evaluator_batches_by_default_and_writes_the_same_record(model_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("RULZLLM_EVAL_BATCH_PAIRS", raising=False)
    loaded, lora, pf = build(model_dir, tmp_path)
    ev_on, job_on = evaluator(model_dir, tmp_path, "on", loaded, lora, pf)
    ev_off, job_off = evaluator(model_dir, tmp_path, "off", loaded, lora, pf, batch_pairs=False)
    assert ev_on.batch_pairs is True and ev_off.batch_pairs is False
    for step in (0, 4):
        ev_on.run_preference(step)
        ev_off.run_preference(step)
        a = json.loads((job_on / "preference" / f"step-{step}.json").read_text(encoding="utf-8"))
        b = json.loads((job_off / "preference" / f"step-{step}.json").read_text(encoding="utf-8"))
        assert json.dumps(strip(a), sort_keys=True) == json.dumps(strip(b), sort_keys=True)
    assert list(a) == list(b)  # the same keys in the same order: the file format is unchanged
    assert ev_on.status_fields()["preference"][0][1:] == ev_off.status_fields()["preference"][0][1:]


def test_the_environment_switch_turns_the_batching_off(model_dir, tmp_path, monkeypatch):
    loaded, lora, pf = build(model_dir, tmp_path)
    for value, want in (("0", False), ("off", False), ("false", False), ("1", True), ("", True)):
        monkeypatch.setenv("RULZLLM_EVAL_BATCH_PAIRS", value)
        ev, _ = evaluator(model_dir, tmp_path, f"env{value or 'empty'}", loaded, lora, pf)
        assert ev.batch_pairs is want, value


def test_a_batch_that_runs_out_of_memory_is_run_one_answer_at_a_time(model_dir, tmp_path, monkeypatch):
    loaded, lora, pf = build(model_dir, tmp_path)
    pairs, _ = pref.read_pairs(pf)
    enc, _ = pref.encode_pairs(loaded.tokenizer, pairs, max_tokens=1024)
    plain = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=2, lora=lora)
    calls = []

    def oom(*a, **k):
        calls.append(1)
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(pref, "logprob_pair", oom)
    freed = []
    res = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=2, lora=lora, batch=True,
                           on_oom=lambda: freed.append(1))
    assert len(enc) > 1
    assert len(calls) == 1 and len(freed) == 1  # the first pair tried the batch; the rest of the step went one by one
    assert res["errors"] == 0 and res["n"] == len(enc)  # and none was lost
    assert json.dumps(strip(plain), sort_keys=True) == json.dumps(strip(res), sort_keys=True)


def test_an_error_that_is_not_out_of_memory_is_raised(model_dir, tmp_path, monkeypatch):
    loaded, lora, pf = build(model_dir, tmp_path)
    pairs, _ = pref.read_pairs(pf)
    enc, _ = pref.encode_pairs(loaded.tokenizer, pairs, max_tokens=1024)

    def boom(*a, **k):
        raise ValueError("a bug")

    monkeypatch.setattr(pref, "logprob_pair", boom)
    with pytest.raises(ValueError, match="a bug"):
        pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=2, lora=lora, batch=True)


def test_a_stop_during_a_batched_step_still_abandons_it_and_writes_nothing(model_dir, tmp_path):
    loaded, lora, pf = build(model_dir, tmp_path)
    seen = []

    def stop_at_second_pair():
        seen.append(1)
        if len(seen) == 2:
            raise evals.EvalStop()

    ev, job = evaluator(model_dir, tmp_path, "stopped", loaded, lora, pf, should_stop=stop_at_second_pair)
    with pytest.raises(evals.EvalStop):
        ev.run_preference(5)
    assert not ev.preference_done(5) and not (job / "preference" / "step-5.json").exists()
    # the next try (a resume) scores it whole
    ev2, _ = evaluator(model_dir, tmp_path, "stopped", loaded, lora, pf)
    assert ev2.run_preference(5)["n"] == len(ROWS)


def test_the_base_arm_is_computed_once_per_run_and_never_again_on_a_resume(model_dir, tmp_path, monkeypatch):
    """Step 0 (the LoRA off) is the only base computation: later steps run the LoRA, and a new Evaluator over the same
    job (a resume, the helper restarting) finds step-0's files and does nothing."""
    loaded, lora, pf = build(model_dir, tmp_path)
    probes_file = tmp_path / "probes.jsonl"
    probes_file.write_text(json.dumps({"id": "a", "prompt": "Find the key.", "max_new_tokens": 3}) + "\n",
                           encoding="utf-8")
    job = tmp_path / "once"
    cfg = make_cfg(job, model_dir, tmp_path / "unused.jsonl", eval={"pairs": [str(pf)], "probes": str(probes_file)})

    def new_evaluator():
        ev = evals.Evaluator(cfg, job, model=loaded.model, info=loaded.info, lora=lora, tokenizer=loaded.tokenizer,
                             device=CPU, max_tokens=1024)
        ev.prepare()
        return ev

    lora_off = []
    real_scoring, real_probes = pref.score_pairs, eprobes.answer_probes
    monkeypatch.setattr(pref, "score_pairs", lambda *a, **k: (lora_off.append(("pairs", k["step"], k["lora_on"])),
                                                              real_scoring(*a, **k))[1])
    monkeypatch.setattr(eprobes, "answer_probes", lambda *a, **k: (lora_off.append(("probes", k["step"],
                                                                                    k["lora_on"])),
                                                                   real_probes(*a, **k))[1])
    ev = new_evaluator()
    for step in (0, 5, 5, 10, 0):
        ev.run_probes(step)
        ev.run_preference(step)
    resumed = new_evaluator()
    for step in (0, 5, 10):
        assert resumed.run_probes(step) is None and resumed.run_preference(step) is None
    base = [c for c in lora_off if not c[2]]
    assert sorted(base) == [("pairs", 0, False), ("probes", 0, False)]  # exactly one base computation of each
    assert sorted(c for c in lora_off if c[2]) == [("pairs", 5, True), ("pairs", 10, True), ("probes", 5, True),
                                                   ("probes", 10, True)]


def test_pairs_are_not_batched_when_the_rope_depends_on_the_input_length():
    from types import SimpleNamespace as NS

    assert pref.padding_safe(NS(config=NS(rope_scaling=None)))
    assert pref.padding_safe(NS(config=NS(rope_scaling={"rope_type": "linear", "factor": 2.0})))
    assert not pref.padding_safe(NS(config=NS(rope_scaling={"rope_type": "dynamic", "factor": 2.0})))
    assert not pref.padding_safe(NS(config=NS(rope_scaling={"type": "longrope"})))
    assert not pref.padding_safe(NS(config=NS(text_config=NS(rope_parameters={"rope_type": "dynamic"}))))
    assert not pref.padding_safe(NS(config=NS(rope_parameters={"full_attention": {"rope_type": "longrope"}})))
    assert pref.padding_safe(NS())  # no config to read: nothing says otherwise


def test_a_dynamic_rope_model_scores_pairs_one_answer_at_a_time(model_dir, tmp_path, monkeypatch):
    loaded, lora, pf = build(model_dir, tmp_path)
    pairs, _ = pref.read_pairs(pf)
    enc, _ = pref.encode_pairs(loaded.tokenizer, pairs, max_tokens=1024)
    monkeypatch.setattr(pref, "padding_safe", lambda model: False)
    calls = []
    monkeypatch.setattr(pref, "logprob_pair", lambda *a, **k: calls.append(1))
    res = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=2, lora=lora, batch=True)
    assert calls == [] and res["n"] == len(enc)
