"""rulzllm.evals.preference: preference accuracy on pairs (chosen against rejected), the held-out pick, the answer-only
labels, the scores against an independent log-softmax, the files and status fields. CPU, fp32, the tiny Qwen3."""
from __future__ import annotations

import json
import random

import pytest
import torch
import torch.nn.functional as F

from rulzllm import evals
from rulzllm.evals import preference as pref
from test_model_common import load_tiny, lora_cfg, model_dir, randomize  # noqa: F401  (model_dir: a fixture)
from test_train_support import make_cfg

CPU = torch.device("cpu")


def write_pairs(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def pair_row(i, chosen="The key is ALICE-5A13.", rejected="I do not know.", prompt=None, **meta):
    return {"prompt": prompt or [{"role": "system", "content": "You are a reverse engineer."},
                                 {"role": "user", "content": f"Request {i}: find the key for alice."}],
            "chosen": chosen, "rejected": rejected, "meta": {"id": f"req-{i}", "source": "alts", **meta}}


@pytest.fixture
def tiny(model_dir):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir)
    torch.manual_seed(3)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    randomize(lora, seed=1)
    return loaded, lora


def reference_logp(model, ids, labels):
    """Independent: whole logits, log_softmax, the labelled next tokens summed."""
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0].float()
    lp = F.log_softmax(logits, dim=-1)
    total, n = 0.0, 0
    for t in range(len(ids) - 1):
        y = labels[t + 1]
        if y != -100:
            total += float(lp[t, y])
            n += 1
    return total, n


def test_scores_match_an_independent_log_softmax_and_labels_are_the_answer_only(tiny):
    loaded, lora = tiny
    tok = loaded.tokenizer
    p = pref.Pair(id="r", prompt=[{"role": "user", "content": "Find the key."}], chosen="The key is 5A13.",
                  rejected="Nope.", tools=None, file="pairs.jsonl")
    enc, refused = pref.encode_pairs(tok, [p], max_tokens=512)
    assert not refused and len(enc) == 1
    e = enc[0]
    # only the answer is labelled: from the end of the generation prompt through the end token
    from rulzllm.data.template import render_ids

    gen = render_ids(tok, p.prompt, None, add_generation_prompt=True)
    lab = [i for i, x in enumerate(e.chosen_labels) if x != -100]
    assert lab[0] == len(gen) and lab[-1] < len(e.chosen_ids) and e.chosen_ids[:len(gen)] == gen
    assert all(x == -100 for x in e.chosen_labels[:len(gen)]) and e.chosen_labels[len(gen):] == e.chosen_ids[len(gen):]
    res = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=7, lora=lora)
    row = res["pairs"][0]
    ref_c, nc = reference_logp(loaded.model, e.chosen_ids, e.chosen_labels)
    ref_r, nr = reference_logp(loaded.model, e.rejected_ids, e.rejected_labels)
    assert row["chosen_tokens"] == nc and row["rejected_tokens"] == nr
    assert row["chosen_logp"] == pytest.approx(ref_c, rel=1e-4) and row["rejected_logp"] == pytest.approx(ref_r, rel=1e-4)
    assert row["margin"] == pytest.approx(ref_c - ref_r, rel=1e-4, abs=1e-4) and row["correct"] == (ref_c > ref_r)
    assert res["n"] == 1 and res["step"] == 7 and res["accuracy"] in (0.0, 1.0) and res["errors"] == 0
    assert res["margin"] == row["margin"]
    assert res["margin_per_token"] == pytest.approx(ref_c / nc - ref_r / nr, rel=1e-4, abs=1e-4)
    assert not loaded.model.training


def test_the_models_own_greedy_continuation_beats_its_least_likely_one(tiny):
    """Pairs made at token level: chosen = what the model itself would say, rejected = what it finds least likely."""
    loaded, lora = tiny
    model, tok = loaded.model, loaded.tokenizer
    from rulzllm.data.template import render_ids

    enc = []
    for i, text in enumerate(("Find the key for alice.", "What does it do?", "Hello there.")):
        prompt = render_ids(tok, [{"role": "user", "content": text}], None, add_generation_prompt=True)
        good, bad = list(prompt), list(prompt)
        with torch.no_grad():
            for _ in range(6):
                lg_g = model(input_ids=torch.tensor([good])).logits[0, -1]
                lg_b = model(input_ids=torch.tensor([bad])).logits[0, -1]
                good.append(int(lg_g.argmax()))
                bad.append(int(lg_b.argmin()))
        mk = lambda ids: [-100] * len(prompt) + ids[len(prompt):]
        enc.append(pref.Encoded(id=f"p{i}", chosen_ids=good, chosen_labels=mk(good), rejected_ids=bad,
                                rejected_labels=mk(bad)))
    res = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=1, lora=lora)
    assert res["accuracy"] == 1.0 and res["accuracy_per_token"] == 1.0 and res["margin"] > 0 and res["n"] == 3
    swapped = [pref.Encoded(e.id, e.rejected_ids, e.rejected_labels, e.chosen_ids, e.chosen_labels) for e in enc]
    assert pref.score_pairs(loaded.model, loaded.info, swapped, CPU, step=1, lora=lora)["accuracy"] == 0.0


def test_base_is_the_lora_off_and_differs_from_the_adapted_model(tiny):
    loaded, lora = tiny
    p = pref.Pair("r", [{"role": "user", "content": "Find the key."}], "The key is 5A13.", "Nope.", None, "f")
    enc, _ = pref.encode_pairs(loaded.tokenizer, [p], max_tokens=512)
    on = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=1, lora=lora)
    off = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=0, lora=lora, lora_on=False)
    again = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=1, lora=lora)
    assert on["pairs"][0]["chosen_logp"] != off["pairs"][0]["chosen_logp"]
    assert again["pairs"] == on["pairs"]  # the alphas came back


def write_export(folder, n=24, with_ids=True, extra_unmatched=3):
    """A real LLM Suite Writing export: train.jsonl (one row per request: messages + the accepted answer, meta with the
    request id) and pairs.jsonl (one pair per request, chosen = that answer, plus pairs of requests that have no training
    row). The answers carry unique words so a test can search the training samples for them."""
    folder.mkdir(parents=True, exist_ok=True)
    train, pairs = [], []
    for i in range(n):
        prompt = [{"role": "system", "content": "You are a novelist."},
                  {"role": "user", "content": f"Rewrite scene {i} with more tension."}]
        chosen = f"ZQ{i:03d}CHOSEN the lamp guttered and the door opened slowly onto the cold hall."
        meta = {"id": f"req-{i}", "action": "rewrite", "at": "2026-12-01T00:00:00Z"} if with_ids else {
            "action": "rewrite"}
        train.append({"messages": [*prompt, {"role": "assistant", "content": chosen}], "meta": meta})
        pairs.append({"prompt": prompt, "chosen": chosen, "rejected": f"Plain rejected text {i}.",
                      "meta": {"id": f"req-{i}", "source": "alts"} if with_ids else {}})
    for j in range(extra_unmatched):  # requests the data layer never saw as training rows
        pairs.append({"prompt": [{"role": "user", "content": f"Another scene {j}."}],
                      "chosen": f"ZZ{j:03d}ORPHAN a different chosen answer entirely.",
                      "rejected": "Nope.", "meta": {"id": f"orphan-{j}", "source": "alts"}})
    (folder / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train), encoding="utf-8")
    write_pairs(folder / "pairs.jsonl", pairs)
    return folder


@pytest.mark.parametrize("with_ids", [True, False])
def test_no_scored_pair_was_trained_on(model_dir, tmp_path, tiny_tokenizer, with_ids):
    """A real Writing export (train.jsonl + pairs.jsonl beside it): the pairs scored are the held-out requests' (and the
    ones with no training row, labelled evaluation-only); the chosen text of a scored pair is in no training sample, and
    that of every held-out request is in the held-out ones. Without meta.id the prompt + chosen text find the row."""
    from rulzllm import train
    from rulzllm.model import inject_lora

    export = write_export(tmp_path / "export", with_ids=with_ids)
    cfg = make_cfg(tmp_path / "job", model_dir, export, eval={"pairs": [str(export / "pairs.jsonl")]})
    build = train.build_data(cfg, tmp_path / "job", write=False)
    assert build.train and build.held_out
    decode = lambda samples: "\n".join(tiny_tokenizer.decode(list(s.input_ids)) for s in samples)  # noqa: E731
    trained_text, held_text = decode(build.train), decode(build.held_out)
    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    ev = evals.Evaluator(cfg, tmp_path / "job", model=loaded.model, info=loaded.info, lora=lora,
                         tokenizer=loaded.tokenizer, device=CPU, max_tokens=1024, build=build)
    ev.prepare()
    assert not ev.errors and ev.has_pairs
    info = ev.pair_info
    assert info["evaluation_only"] is False and info["unmatched"] == 3
    assert info["held_out"] == len(build.held_out) and info["held_out"] > 0
    assert info["trained_left_out"] == len(build.train) and info["scored"] == info["held_out"] + 3
    scored_chosen = [tok for tok in (loaded.tokenizer.decode(e.chosen_ids) for e in ev.pairs)]
    for text in scored_chosen:
        marker = next(w for w in text.split() if w.startswith(("ZQ", "ZZ")))
        assert marker not in trained_text  # nothing the run trained on
        assert marker.startswith("ZZ") or marker in held_text
    assert sum(1 for t in scored_chosen if "ZQ" in t) == len(build.held_out)
    # the file entry says what happened to its pairs
    f = info["files"][0]
    assert f["held_out"] == info["held_out"] and f["unmatched"] == 3 and f["trained"] == len(build.train)


@pytest.mark.parametrize("with_ids", [True, False])
@pytest.mark.parametrize("rule", ["all", "new"])
def test_a_continued_run_scores_no_pair_an_earlier_run_trained(model_dir, tmp_path, with_ids, rule):
    """The next export has other requests only, and the pairs of both. What the first run trained is left out, whether
    or not the new run has the row; what it held out is scored."""
    from rulzllm.data import build_dataset, history

    def request(i, *, text=None, tools=None):
        meta = {"id": f"req-{i}", "action": "rewrite"} if with_ids else {}
        row = {"messages": [{"role": "user", "content": text or f"Rewrite scene {i}."},
                            {"role": "assistant", "content": f"Scene {i}, rewritten."}], "meta": meta}
        return {**row, "tools": tools} if tools else row

    def pair(i, **over):
        return {"prompt": [{"role": "user", "content": f"Rewrite scene {i}."}], "chosen": f"Scene {i}, better.",
                "rejected": "No.", "meta": {"id": f"req-{i}"} if with_ids else {}, **over}

    def build(name, rows, h=None):
        path = write_pairs(tmp_path / name, rows)
        cfg = make_cfg(tmp_path / "job", model_dir, path, data={"held_out": {"every": 3}},
                       start={"run": "run-a", "data": rule} if h is not None else {})
        from rulzllm.prepare import load_tokenizer
        return cfg, build_dataset(cfg.data, load_tokenizer(cfg.model), max_tokens=1024, history=h,
                                  only_new=h is not None and rule == "new")

    _, first = build("a.jsonl", [request(i) for i in range(12)])
    old = history.History()
    for r in first.rows["rows"]:
        old.add({"train": "trained", "held_out": "held_out"}[r[7]], content=r[2], asked=r[3], id=r[4], session=r[5])
    trained = {i for i, r in enumerate(first.rows["rows"]) if r[7] == "train"}
    cfg, second = build("b.jsonl", [request(i) for i in range(6, 20)], old)
    pairs, _ = pref.read_pairs(write_pairs(tmp_path / "pairs.jsonl", [pair(i) for i in range(24)]))
    scored, counts = pref.split_by_training(pairs, cfg, second)
    now = {i for i, r in enumerate(second.rows["rows"], 6) if r[7] != "held_out"}
    got = {pairs.index(p) for p in scored}
    assert got == set(range(24)) - trained - now and set(range(12)) - trained <= got
    assert counts["trained"] == len(trained | now) and trained - now  # (some are only the first run's)
    # the request is told by either: its id, or its prompt with the tools
    if with_ids:
        i = min(trained - now)
        edited, _ = pref.read_pairs(write_pairs(tmp_path / "e.jsonl", [
            pair(i, prompt="Another wording."), pair(i, meta={"id": "other"}),
            pair(i, prompt="Another wording.", meta={"id": "other"})]))
        assert pref.split_by_training(edited, cfg, second)[0] == edited[2:]


def test_a_continued_run_never_guesses_about_pairs(model_dir, tmp_path, tiny_tokenizer):
    """Without the split no pair of a continued run is scored, wherever its file is: an earlier run may have trained on
    it. With a history that is not known in full they are scored, and the log says what that means."""
    from rulzllm.data import build_dataset, history
    from rulzllm.model import inject_lora

    export = write_export(tmp_path / "export")
    own = write_pairs(tmp_path / "own.jsonl", [pair_row(i) for i in range(100, 103)])
    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    cfg = make_cfg(tmp_path / "job", model_dir, export, eval={"pairs": [str(own)]}, start={"run": "run-a"})

    def prepared(build):
        ev = evals.Evaluator(cfg, tmp_path / "job", model=loaded.model, info=loaded.info, lora=lora,
                             tokenizer=loaded.tokenizer, device=CPU, max_tokens=1024, build=build)
        return ev, " ".join(ev.prepare())

    ev, notes = prepared(None)
    assert not ev.has_pairs and "an earlier run may have trained on it" in notes
    build = build_dataset(cfg.data, tiny_tokenizer, max_tokens=1024, history=history.History(unknown=True))
    ev, notes = prepared(build)
    assert ev.pair_info["scored"] == 3 and "not fully known" in notes


def test_pairs_beside_a_source_are_not_scored_without_the_split_and_files_of_their_own_are(model_dir, tmp_path):
    from rulzllm.model import inject_lora

    export = write_export(tmp_path / "export")
    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    own = write_pairs(tmp_path / "own.jsonl", [pair_row(i) for i in range(3)])
    cfg = make_cfg(tmp_path / "job", model_dir, export,
                   eval={"pairs": [str(export / "pairs.jsonl"), str(own)]})
    ev = evals.Evaluator(cfg, tmp_path / "job", model=loaded.model, info=loaded.info, lora=lora,
                         tokenizer=loaded.tokenizer, device=CPU, max_tokens=1024)  # no build
    notes = ev.prepare()
    assert any("none of it is scored" in n for n in notes)
    assert ev.pair_info["scored"] == 3 and [f["scored"] for f in ev.pair_info["files"]] == [0, 3]


def test_reading_rules(tmp_path):
    rows = [pair_row(1, prompt="a plain string prompt"),
            {"prompt": [{"role": "user", "content": "x"}], "chosen": "a"},  # no rejected
            {"prompt": "p", "chosen": "", "rejected": "b"},
            {"prompt": [{"content": "no role"}], "chosen": "a", "rejected": "b"},
            {"prompt": [{"role": "user", "content": "no meta"}], "chosen": "a", "rejected": "b"}]
    f = tmp_path / "pairs.jsonl"
    f.write_text("not json\n" + "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pairs, refused = pref.read_pairs(f)
    assert [p.id for p in pairs][0] == "req-1" and len(pairs) == 2 and len(pairs[1].id) == 16
    assert pairs[0].prompt == [{"role": "user", "content": "a plain string prompt"}]
    assert refused[pref.REFUSE_FIELDS] == 3 and refused[pref.REFUSE_JSON] == 1
    with pytest.raises(pref.PairsError, match="not a file"):
        pref.read_pairs(tmp_path / "missing.jsonl")


def test_too_long_pairs_are_refused_and_counted(tiny):
    loaded, _ = tiny
    pairs = [pref.Pair("a", [{"role": "user", "content": "hi"}], "short", "also short", None, "f"),
             pref.Pair("b", [{"role": "user", "content": "hi"}], "word " * 100, "short", None, "f")]
    enc, refused = pref.encode_pairs(loaded.tokenizer, pairs, max_tokens=64)
    assert [e.id for e in enc] == ["a"] and refused[pref.REFUSE_LONG] == 1


def test_evaluation_only_by_the_data_sources_folder(tmp_path, tiny_model_dir):
    data = tmp_path / "export"
    data.mkdir()
    (data / "train.jsonl").write_text("", encoding="utf-8")
    cfg = make_cfg(tmp_path / "job", tiny_model_dir, data / "train.jsonl")
    assert pref.evaluation_only(data / "pairs.jsonl", cfg) is False  # beside a training source
    assert pref.evaluation_only(tmp_path / "elsewhere" / "pairs.jsonl", cfg) is True


def test_evaluator_writes_files_and_status_fields(model_dir, tmp_path):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    randomize(lora, seed=6)
    (tmp_path / "ev").mkdir()
    pf = write_pairs(tmp_path / "ev" / "pairs.jsonl", [pair_row(i, rejected=f"nope {i}") for i in range(5)])
    job = tmp_path / "job"
    cfg = make_cfg(job, model_dir, tmp_path / "unused.jsonl", eval={"pairs": [str(pf)], "pairs_every": 2})
    ev = evals.Evaluator(cfg, job, model=loaded.model, info=loaded.info, lora=lora, tokenizer=loaded.tokenizer,
                         device=CPU, max_tokens=1024)
    notes = ev.prepare()
    assert ev.has_pairs and not ev.has_probes and "5 scored of 5 read (0 held-out requests, 5 evaluation-only" in notes[0]
    rng = (random.getstate(), torch.get_rng_state().clone())
    r0 = ev.run_preference(0)
    r4 = ev.run_preference(4)
    assert (random.getstate(), torch.equal(torch.get_rng_state(), rng[1])) == (rng[0], True)
    assert ev.run_preference(4) is None and ev.preference_done(0)
    st = ev.status_fields()
    assert [r[0] for r in st["preference"]] == [0, 4] and all(len(r) == 4 for r in st["preference"])
    assert st["preference"][0] == [0, r0["accuracy"], r0["margin"], 5]
    assert st["preference"][1][3] == r4["n"] == 5
    assert [r[0] for r in st["preference_per_token"]] == [0, 4]
    info = st["preference_info"]
    assert info["read"] == 5 and info["scored"] == 5 and info["evaluation_only"] is True and info["unmatched"] == 5
    data = json.loads((job / "preference" / "step-4.json").read_text(encoding="utf-8"))
    assert set(data) >= {"step", "accuracy", "margin", "n", "accuracy_per_token", "margin_per_token", "seconds",
                         "errors", "pairs"} and len(data["pairs"]) == 5
    assert set(data["pairs"][0]) == {"id", "chosen_logp", "rejected_logp", "chosen_tokens", "rejected_tokens",
                                     "margin", "correct"}


def test_pairs_out_of_memory_is_counted(tiny, monkeypatch):
    loaded, lora = tiny
    p = pref.Pair("r", [{"role": "user", "content": "Find the key."}], "The key is 5A13.", "Nope.", None, "f")
    enc, _ = pref.encode_pairs(loaded.tokenizer, [p, p], max_tokens=512)
    real, n = pref.logprob, []

    def flaky(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*a, **k)

    monkeypatch.setattr(pref, "logprob", flaky)
    freed = []
    res = pref.score_pairs(loaded.model, loaded.info, enc, CPU, step=2, lora=lora, on_oom=lambda: freed.append(1))
    assert res["errors"] == 1 and res["n"] == 1 and freed == [1]


def test_the_runs_loss_head_settings_reach_the_scoring(model_dir, tmp_path, monkeypatch):
    """The helper's model has no memory settings attached, so the Evaluator passes memory.loss and memory.ce_chunk
    on: one chart never mixes two loss heads."""
    import rulzllm.model as model_pkg
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    (tmp_path / "ev").mkdir()
    pf = write_pairs(tmp_path / "ev" / "pairs.jsonl", [pair_row(i) for i in range(2)])
    cfg = make_cfg(tmp_path / "job", model_dir, tmp_path / "unused.jsonl", eval={"pairs": [str(pf)]},
                   memory={"loss": "chunked", "ce_chunk": 7})
    ev = evals.Evaluator(cfg, tmp_path / "job", model=loaded.model, info=loaded.info, lora=lora,
                         tokenizer=loaded.tokenizer, device=CPU, max_tokens=1024)
    ev.prepare()
    real, seen = model_pkg.loss_sum, []

    def spy(model, info, hidden, labels, *, loss=None, chunk=None):
        seen.append((loss, chunk))
        return real(model, info, hidden, labels, loss=loss, chunk=chunk)

    monkeypatch.setattr(model_pkg, "loss_sum", spy)
    assert ev.run_preference(0)["n"] == 2
    assert seen and set(seen) == {("chunked", 7)}


def test_a_pair_whose_prompt_was_trained_on_with_another_answer_is_left_out(model_dir, tmp_path, tiny_tokenizer):
    """No meta.id and a chosen text that is not the training row's (an edited or regenerated answer): the prompt alone
    says the model has seen the request, so it is left out; a prompt only the held-out samples have stays scored."""
    from rulzllm import train

    export = write_export(tmp_path / "export", with_ids=False, extra_unmatched=0)
    cfg = make_cfg(tmp_path / "job", model_dir, export)
    build = train.build_data(cfg, tmp_path / "job", write=False)
    decode = lambda samples: "\n".join(tiny_tokenizer.decode(list(s.input_ids)) for s in samples)  # noqa: E731
    trained_text, held_text = decode(build.train), decode(build.held_out)
    in_train = [i for i in range(24) if f"Rewrite scene {i} with" in trained_text]
    in_held = [i for i in range(24) if f"Rewrite scene {i} with" in held_text]
    assert in_train and in_held

    def other_answer(i):
        return {"prompt": [{"role": "system", "content": "You are a novelist."},
                           {"role": "user", "content": f"Rewrite scene {i} with more tension."}],
                "chosen": f"QX{i:03d}EDITED a regenerated answer the training file does not hold.",
                "rejected": "No.", "meta": {}}

    pairs = [other_answer(in_train[0]), other_answer(in_held[0])]
    pf = write_pairs(tmp_path / "other.jsonl", pairs)
    got, refused = pref.read_pairs(pf)
    scored, counts = pref.split_by_training(got, cfg, build)
    assert counts == {"trained": 1, "held_out": 1, "unmatched": 0}
    assert [p.chosen for p in scored] == [pairs[1]["chosen"]]
    # tools are part of the prompt: the same messages with other tools is another request
    tooled = dict(other_answer(in_train[1] if len(in_train) > 1 else in_train[0]), tools=[{"type": "function"}])
    got2, _ = pref.read_pairs(write_pairs(tmp_path / "tooled.jsonl", [tooled]))
    assert pref.split_by_training(got2, cfg, build)[1] == {"trained": 0, "held_out": 0, "unmatched": 1}


def test_a_left_out_row_no_run_trained_does_not_hide_its_pair(model_dir, tmp_path, tiny_tokenizer):
    """A continued run leaves out a group that stood on both sides: whether its pair was trained is the history's."""
    from rulzllm.data import build_dataset, formats, history, sample_id

    path = write_pairs(tmp_path / "a.jsonl", [
        {"messages": [{"role": "user", "content": f"Rewrite scene {i}."}, {"role": "assistant", "content": f"No. {i}"}],
         "meta": {"id": f"req-{i}", "action": "rewrite"}} for i in range(6)])
    cfg = make_cfg(tmp_path / "job", model_dir, path, start={"run": "run-a"})
    build = build_dataset(cfg.data, tiny_tokenizer, max_tokens=1024, history=history.History())
    pairs, _ = pref.read_pairs(write_pairs(tmp_path / "pairs.jsonl", [
        {"prompt": [{"role": "user", "content": "Rewrite scene 0."}], "chosen": "a", "rejected": "b",
         "meta": {"id": "req-0"}}]))
    row = next(r for r in build.rows["rows"] if r[4] == "req-0")
    src = formats.read_source(str(path), "auto")
    sid = sample_id(src.name, src.rows[0].index, src.rows[0].content_hash)
    build.train = [s for s in build.train if s.sample_id != sid]
    build.held_out = [s for s in build.held_out if s.sample_id != sid]
    row[7] = "left_out"
    assert pref.split_by_training(pairs, cfg, build)[1]["trained"] == 0
    build.history.add("trained", id="req-0")
    assert pref.split_by_training(pairs, cfg, build)[1]["trained"] == 1
