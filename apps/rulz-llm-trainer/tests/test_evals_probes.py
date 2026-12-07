"""rulzllm.evals.probes: fixed prompts answered by greedy decoding through the quantized-model path (here the tiny
Qwen3 on the CPU in fp32), the base model as the LoRA switched off, the too-long refusal, the files and status fields,
and the two-copies / split paths. No GPU, no network."""
from __future__ import annotations

import json
import random

import pytest
import torch

from rulzllm import evals
from rulzllm.evals import probes
from test_model_common import load_tiny, lora_cfg, model_dir, randomize  # noqa: F401  (model_dir: a fixture)
from test_train_support import make_cfg


def write_probes(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


ROWS = [{"id": "alpha", "prompt": "Find the license key for alice.", "max_new_tokens": 12},
        {"id": "beta", "messages": [{"role": "system", "content": "You are a reverse engineer."},
                                    {"role": "user", "content": "What does the function at 0x401000 do?"}],
         "max_new_tokens": 9}]


@pytest.fixture
def tiny(model_dir):
    """(loaded model with a random non-zero LoRA, the LoraSet): fp32 CPU."""
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir)
    torch.manual_seed(3)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    randomize(lora, seed=1)
    return loaded, lora


def answer(loaded, lora, plist, step, out, *, lora_on=True, **kw):
    return probes.answer_probes(loaded.model, loaded.tokenizer, plist, step=step, device=torch.device("cpu"),
                                stop=probes.stop_ids(loaded.tokenizer, loaded.model), out_dir=out, lora=lora,
                                lora_on=lora_on, **kw)


def test_greedy_is_stable_and_base_differs_from_the_lora(tiny, tmp_path):
    loaded, lora = tiny
    f = write_probes(tmp_path / "p.jsonl", ROWS)
    plist, info = probes.load_probes(f, loaded.tokenizer, max_tokens=1024, default_new=16)
    assert [p.id for p in plist] == ["alpha", "beta"] and info["read"] == 2 and not info["refused"]
    assert plist[0].max_new_tokens == 12 and plist[1].max_new_tokens == 9
    rng = (random.getstate(), torch.get_rng_state())
    a = answer(loaded, lora, plist, 5, tmp_path / "o1")
    b = answer(loaded, lora, plist, 5, tmp_path / "o2")
    assert (random.getstate(), torch.get_rng_state())[0] == rng[0] and torch.equal(torch.get_rng_state(), rng[1])
    rows_a = [json.loads(x) for x in (tmp_path / "o1" / "step-5.jsonl").read_text(encoding="utf-8").splitlines()]
    rows_b = [json.loads(x) for x in (tmp_path / "o2" / "step-5.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["text"], r["tokens"], r["finish"]) for r in rows_a] == \
           [(r["id"], r["text"], r["tokens"], r["finish"]) for r in rows_b]
    assert a["count"] == 2 and a["refused"] == 0 and a["oom"] == 0 and a["seconds"] >= 0
    assert all(r["step"] == 5 and r["finish"] in ("stop", "length") and r["tokens"] >= 1 for r in rows_a)
    assert rows_a[0]["tokens"] <= 12 and rows_a[1]["tokens"] <= 9
    assert set(rows_a[0]) == {"id", "step", "text", "tokens", "seconds", "finish", "prompt_tokens"}

    # the base is the LoRA switched off: different words from the adapted model, and the alphas come back
    alphas = {n: m.alpha for n, m in lora.layers.items()}
    answer(loaded, lora, plist, 0, tmp_path / "o1", lora_on=False)
    assert {n: m.alpha for n, m in lora.layers.items()} == alphas
    base = [json.loads(x) for x in (tmp_path / "o1" / "step-0.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in base] != [r["text"] for r in rows_a]
    assert not loaded.model.training  # the model's mode is as it was


def test_the_kv_cache_loop_equals_recomputing_the_whole_sequence(tiny, tmp_path):
    """Greedy with the KV cache (one token per forward after the prompt) gives the tokens a no-cache loop gives."""
    loaded, lora = tiny
    plist, _ = probes.load_probes(write_probes(tmp_path / "p.jsonl", ROWS), loaded.tokenizer, max_tokens=1024,
                                  default_new=10)
    model = loaded.model
    for pr in plist:
        cached, _ = probes.greedy(model, pr.ids, max_new=10, stop=set(), device=torch.device("cpu"))
        ids = list(pr.ids)
        with torch.no_grad():
            for _ in range(10):
                ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
        assert cached == ids[len(pr.ids):]


def test_base_answers_equal_a_model_without_any_lora(model_dir, tmp_path):
    """LoRA off is the real base: the same answers as the plain loaded model before any adapter exists."""
    from rulzllm.model import inject_lora

    plain = load_tiny(model_dir)
    plist, _ = probes.load_probes(write_probes(tmp_path / "p.jsonl", ROWS), plain.tokenizer, max_tokens=1024,
                                  default_new=10)
    answer(plain, None, plist, 0, tmp_path / "plain")
    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    randomize(lora, seed=2)
    answer(loaded, lora, plist, 0, tmp_path / "off", lora_on=False)
    read = lambda d: [json.loads(x)["text"] for x in (d / "step-0.jsonl").read_text(encoding="utf-8").splitlines()]
    assert read(tmp_path / "plain") == read(tmp_path / "off")


def test_too_long_probe_is_refused_not_dropped(tiny, tmp_path):
    loaded, lora = tiny
    rows = [{"id": "ok", "prompt": "Hi.", "max_new_tokens": 4},
            {"id": "long", "prompt": "word " * 60, "max_new_tokens": 8}]
    plist, info = probes.load_probes(write_probes(tmp_path / "p.jsonl", rows), loaded.tokenizer, max_tokens=64,
                                     default_new=4)
    assert info["long"] == 1 and plist[1].refused and "exceed data.max_tokens 64" in plist[1].refused
    res = answer(loaded, lora, plist, 3, tmp_path / "o")
    rows_out = [json.loads(x) for x in (tmp_path / "o" / "step-3.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["finish"] for r in rows_out][1] == "refused" and rows_out[1]["text"] == "" and rows_out[1]["tokens"] == 0
    assert "reason" in rows_out[1] and rows_out[0]["finish"] in ("stop", "length")
    assert res["refused"] == 1 and res["count"] == 2


def test_file_rules(tiny, tmp_path):
    loaded, _ = tiny
    tok = loaded.tokenizer
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(["not json", json.dumps({"id": "a"}), json.dumps({"prompt": "x", "max_new_tokens": 0}),
                              json.dumps({"id": "d", "prompt": "fine", "tools": "nope"}),
                              json.dumps({"id": "g", "prompt": "good"}), json.dumps({"id": "g", "prompt": "again"}),
                              json.dumps({"prompt": "no id"})]) + "\n", encoding="utf-8")
    plist, info = probes.load_probes(bad, tok, max_tokens=512, default_new=7)
    assert [p.id for p in plist] == ["g", "probe-7"] and plist[0].max_new_tokens == 7
    assert info["read"] == 7 and sum(info["refused"].values()) == 5 and probes.REFUSE_DUPLICATE in info["refused"]
    with pytest.raises(probes.ProbeFileError, match="not a file"):
        probes.load_probes(tmp_path / "missing.jsonl", tok, max_tokens=512, default_new=4)
    only_bad = tmp_path / "ob.jsonl"
    only_bad.write_text("nope\n", encoding="utf-8")
    with pytest.raises(probes.ProbeFileError, match="no usable probe"):
        probes.load_probes(only_bad, tok, max_tokens=512, default_new=4)


def test_tools_reach_the_template(tiny, tmp_path):
    from conftest import TOOLS

    loaded, _ = tiny
    plain = probes.load_probes(write_probes(tmp_path / "a.jsonl", [{"id": "t", "prompt": "Decompile it."}]),
                               loaded.tokenizer, max_tokens=4096, default_new=4)[0][0]
    tooled = probes.load_probes(write_probes(tmp_path / "b.jsonl", [{"id": "t", "prompt": "Decompile it.",
                                                                     "tools": TOOLS}]),
                                loaded.tokenizer, max_tokens=4096, default_new=4)[0][0]
    assert len(tooled.ids) > len(plain.ids)
    text = loaded.tokenizer.decode(tooled.ids)
    assert "rea__decompile" in text and text.rstrip().endswith("<|im_start|>assistant")


def test_due_rule():
    due = probes.probes_due
    assert due(0, save_every=5, probe_every=3, total=40) and due(5, save_every=5, probe_every=1, total=40)
    # every third checkpoint of a grid of 5 (15, 30); the last one and an off-grid one (a STOP's) always
    got = [s for s in range(5, 41, 5) if due(s, save_every=5, probe_every=3, total=40)]
    assert got == [15, 30, 40]
    assert due(17, save_every=5, probe_every=3, total=40) and due(7, save_every=0, probe_every=4, total=40)


def test_status_fields_from_files(tiny, tmp_path):
    loaded, lora = tiny
    plist, _ = probes.load_probes(write_probes(tmp_path / "p.jsonl", ROWS), loaded.tokenizer, max_tokens=1024,
                                  default_new=5)
    job = tmp_path / "job"
    assert probes.probes_status(job) is None
    answer(loaded, lora, plist, 0, probes.probes_dir(job), lora_on=False)
    answer(loaded, lora, plist, 6, probes.probes_dir(job))
    st = probes.probes_status(job)
    assert st["done_steps"] == [0, 6] and st["last_step"] == 6 and st["count"] == 2 and st["refused"] == 0
    assert st["seconds"] > 0
    got = evals.scan(job)
    assert got["probes"] == st and got["preference"] == []


def test_abandoned_step_leaves_no_file(tiny, tmp_path):
    loaded, lora = tiny
    plist, _ = probes.load_probes(write_probes(tmp_path / "p.jsonl", ROWS), loaded.tokenizer, max_tokens=1024,
                                  default_new=6)
    calls = []

    def stop():
        calls.append(1)
        if len(calls) > 1:  # the first call is the probe's own, the second its first token
            raise evals.EvalStop("gone")

    with pytest.raises(evals.EvalStop):
        answer(loaded, lora, plist, 2, tmp_path / "o", should_stop=stop)
    assert not (tmp_path / "o" / "step-2.jsonl").exists()
    assert not [p for p in (tmp_path / "o").iterdir() if p.name.endswith(".tmp")]
    assert not loaded.model.training


def test_out_of_memory_is_recorded_and_the_next_probe_goes_on(tiny, tmp_path, monkeypatch):
    loaded, lora = tiny
    plist, _ = probes.load_probes(write_probes(tmp_path / "p.jsonl", ROWS), loaded.tokenizer, max_tokens=1024,
                                  default_new=5)
    real, n = probes.greedy, []

    def flaky(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
        return real(*a, **k)

    freed = []
    monkeypatch.setattr(probes, "greedy", flaky)
    res = answer(loaded, lora, plist, 1, tmp_path / "o", on_oom=lambda: freed.append(1))
    rows = [json.loads(x) for x in (tmp_path / "o" / "step-1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["finish"] for r in rows][0] == "oom" and "out of GPU memory" in rows[0]["reason"]
    assert rows[1]["finish"] in ("stop", "length") and res["oom"] == 1 and freed == [1]


def test_evaluator_runs_base_and_checkpoint_and_is_idempotent(model_dir, tmp_path):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    randomize(lora, seed=4)
    pf = write_probes(tmp_path / "p.jsonl", ROWS)
    cfg = make_cfg(tmp_path / "job", model_dir, tmp_path / "unused.jsonl", eval={"probes": str(pf),
                                                                                  "max_new_tokens": 6})
    ev = evals.Evaluator(cfg, tmp_path / "job", model=loaded.model, info=loaded.info, lora=lora,
                         tokenizer=loaded.tokenizer, device=torch.device("cpu"), max_tokens=1024)
    notes = ev.prepare()
    assert ev.has_probes and not ev.has_pairs and "probes: 2" in notes[0]
    state = torch.get_rng_state().clone()
    r0, r5 = ev.run_probes(0), ev.run_probes(5)
    assert torch.equal(torch.get_rng_state(), state)
    assert r0["count"] == r5["count"] == 2 and ev.run_probes(5) is None and ev.probes_done(0)
    assert evals.scan(tmp_path / "job")["probes"]["done_steps"] == [0, 5]
    # a changed probes file moves the earlier answers aside
    write_probes(pf, ROWS[:1])
    ev2 = evals.Evaluator(cfg, tmp_path / "job", model=loaded.model, info=loaded.info, lora=lora,
                          tokenizer=loaded.tokenizer, device=torch.device("cpu"), max_tokens=1024)
    ev2.prepare()
    assert not ev2.probes_done(0) and list((tmp_path / "job").glob("probes-before-*"))
    evals.clear_outputs(tmp_path / "job")
    assert not (tmp_path / "job" / "probes").exists()


def test_two_copies_primary_and_split_cpu_paths(tiny_tokenizer, tmp_path, tiny_model_dir):
    """The primary copy of Two copies is the plain model; a split model answers through the DeviceMover with the KV
    cache (both 'cards' are the CPU, every move a real copy): the same words as the unsplit model."""
    import shutil

    from rulzllm.model import inject_lora
    from rulzllm.multi import split as msplit
    from test_train_split import _clone, _save_tiny

    folder = _save_tiny(tmp_path / "m4", tiny_tokenizer)
    one = load_tiny(folder)
    lora1 = inject_lora(one.model, lora_cfg(rank=4, alpha=8.0), one.info)
    randomize(lora1, seed=5)
    plist, _ = probes.load_probes(write_probes(tmp_path / "p.jsonl", ROWS), one.tokenizer, max_tokens=1024,
                                  default_new=8)
    answer(one, lora1, plist, 2, tmp_path / "one")

    two = load_tiny(folder)  # a "split" copy: layers 0-1 on card 0, 2-3 on card 1
    lora2 = inject_lora(two.model, lora_cfg(rank=4, alpha=8.0), two.info)
    lora2.load_raw(lora1.raw_state())
    cpu = torch.device("cpu")
    mover = msplit.DeviceMover(two.model, [cpu, cpu], [0, 0, 1, 1], transform=_clone).install()
    try:
        answer(two, lora2, plist, 2, tmp_path / "split")
        moved = mover.moved
        answer(two, lora2, plist, 0, tmp_path / "split", lora_on=False)
    finally:
        mover.remove()
    assert moved > 0
    read = lambda d, s: [json.loads(x)["text"] for x in (d / f"step-{s}.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert read(tmp_path / "one", 2) == read(tmp_path / "split", 2)
    assert read(tmp_path / "split", 0) != read(tmp_path / "split", 2)
    shutil.rmtree(tmp_path / "m4", ignore_errors=True)


def test_prompts_file_makes_the_answers_self_contained(model_dir, tmp_path):
    """probes/prompts.jsonl: every probe's id and chat messages (before the template), in file order, named in the
    manifest; kept on a resume with the same file, replaced together with the answers when the probes file changes."""
    from conftest import TOOLS
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    rows = [*ROWS, {"id": "tooled", "prompt": "Decompile it.", "tools": TOOLS, "max_new_tokens": 3}]
    pf = write_probes(tmp_path / "p.jsonl", rows)
    job = tmp_path / "job"
    cfg = make_cfg(job, model_dir, tmp_path / "unused.jsonl", eval={"probes": str(pf), "max_new_tokens": 4})

    def evaluator():
        return evals.Evaluator(cfg, job, model=loaded.model, info=loaded.info, lora=lora, tokenizer=loaded.tokenizer,
                               device=torch.device("cpu"), max_tokens=1024)

    ev = evaluator()
    ev.prepare()
    path = job / "probes" / "prompts.jsonl"
    got = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in got] == ["alpha", "beta", "tooled"]
    assert got[0]["messages"] == [{"role": "user", "content": "Find the license key for alice."}]
    assert got[1]["messages"] == ROWS[1]["messages"] and "tools" not in got[0] and got[2]["tools"] == TOOLS
    assert json.loads((job / "probes" / "manifest.json").read_text(encoding="utf-8"))["prompts"] == "prompts.jsonl"
    assert not [p for p in (job / "probes").iterdir() if p.name.endswith(".tmp")]
    # the answer rows use the same ids
    ev.run_probes(0)
    assert [r["id"] for r in probes.read_step(job, 0)] == [r["id"] for r in got]
    # a resume with the same file keeps the copy (not rewritten)
    before = path.stat().st_mtime_ns
    evaluator().prepare()
    assert path.stat().st_mtime_ns == before and probes.done_steps(job) == [0]
    # a changed file: the old answers and their prompts move aside together, the copy describes the new file
    write_probes(pf, ROWS[:1])
    evaluator().prepare()
    new = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in new] == ["alpha"] and probes.done_steps(job) == []
    aside = list(job.glob("probes-before-*"))
    assert aside and (aside[0] / "prompts.jsonl").is_file() and (aside[0] / "step-0.jsonl").is_file()
