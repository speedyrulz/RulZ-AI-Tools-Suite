"""data.detect: how far `kind: auto` looks for a task id. "head" is the rule every run made before the setting existed
was built with, and must not show anywhere (config, hashes, fingerprint, checkpoint); "all" finds the ids of an RE
export merged behind other chats, and is what the WebUI writes for a new run."""
from __future__ import annotations

import json

import pytest

from conftest import FIXTURES, make_re_sample, write_jsonl

# from 0.10.0's own code, for merged() below
OLD_FINGERPRINT = "71b37b03714935d4fe1a966bf8c60276b6a1faa16fdfe838e4602eefdb01f26f"
OLD_TRAINING_HASH = "8bc40a637b1c505ab4e2778afbb83028ca659d0aa2e9013cbbcf3ed0e30c07dd"
FIRST = 61  # the row of the first task id in merged()


def chat(i=0):
    return {"messages": [{"role": "user", "content": f"Question {i}?"},
                         {"role": "assistant", "content": f"Answer {i}."}]}


def merged_rows():
    return [chat(i) for i in range(60)] + [make_re_sample(f"s1-keygen-{i % 4:03d}", turns=2 + i % 4) for i in range(12)]


@pytest.fixture
def merged(tmp_path):
    return write_jsonl(tmp_path / "merged.jsonl", merged_rows())


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(FIXTURES / "run_0_9_6" / "model")


def config_of(path, **data):
    from rulzllm import config

    return config.from_dict({"output_dir": "x", "model": {"path": "m"},
                             "data": {"sources": [{"path": str(path)}], "max_tokens": 900, **data}})


# ------------------------------------------------------------------------------------------------ the rule
@pytest.mark.parametrize("array", [False, True], ids=["jsonl", "json-array"])
def test_a_task_id_after_the_first_rows(tmp_path, array):
    from rulzllm.data import formats

    path = tmp_path / "merged.json"
    if array:
        path.write_text(json.dumps(merged_rows()), encoding="utf-8")
    else:
        write_jsonl(path, merged_rows())
    assert formats.resolve(path)[0] == formats.resolve(path, "auto", "head")[0] == formats.detect_rows(path) == "chat"
    assert formats.resolve(path, "auto", "all")[0] == "re"
    assert formats.resolve(path, "chat", "all")[0] == "chat"  # a kind that is set is taken as given
    old, new = formats.read_source(path), formats.read_source(path, "auto", "all")
    assert (old.kind, new.kind) == ("chat", "re") and old.first_task_row == new.first_task_row == FIRST
    assert {r.task_id for r in old.rows} == {None}
    assert [r.task_id for r in new.rows] == [None] * 60 + [f"s1-keygen-{i % 4:03d}" for i in range(12)]
    assert [(r.index, r.messages, r.content_hash) for r in old.rows] == \
        [(r.index, r.messages, r.content_hash) for r in new.rows]


def test_only_chat_and_writing_can_become_re(tmp_path):
    from rulzllm.data import formats

    late = [{"messages": chat()["messages"], "meta": {"task": "t1"}}]
    share = [{"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}] * 55
    alpaca = [{"instruction": "Add.", "input": "", "output": "3"}] * 55
    writing = [{**chat(i), "meta": {"action": "continue"}} for i in range(55)]
    for name, rows, want in (("s", share, "sharegpt"), ("a", alpaca, "alpaca"),
                             ("w", writing, "writing"), ("r", late + [chat()], "re"), ("c", [chat(i) for i in range(70)], "chat")):
        path = write_jsonl(tmp_path / f"{name}.jsonl", rows + (late if name in "sa" else []))
        src = formats.read_source(path, "auto", "all")
        assert src.kind == want == formats.read_source(path).kind and src.first_task_row is None
    path = write_jsonl(tmp_path / "merged.jsonl", writing + late)
    old, new = formats.read_source(path), formats.read_source(path, "auto", "all")
    assert (old.kind, new.kind) == ("writing", "re") and old.first_task_row == new.first_task_row == 56
    assert new.rows[-1].task_id == "t1" and [r.messages for r in old.rows] == [r.messages for r in new.rows]


def test_a_run_whose_config_misses_the_task_ids_is_warned(merged, tokenizer):
    from rulzllm import config
    from rulzllm.data import build_dataset

    for data, warned in (({}, True), ({"detect": "all"}, False)):
        cfg = config_of(merged, **data)
        report = build_dataset(cfg.data, tokenizer, max_tokens=900).report
        text = config.task_ids_warning(cfg, report["sources"])
        assert bool(text) == warned and (not warned or "merged.jsonl (from row 61)" in text)


def test_the_search_numbers_and_skips_lines_as_reading_does(tmp_path):
    """Blank lines count, broken lines and empty task ids do not make a hit, an escaped key does, and the search stops
    there (what follows is not even text)."""
    from rulzllm.data import formats

    lines = [json.dumps(chat(i)) for i in range(55)]
    lines += ["", '{"messages": [], "meta": {"task": "broken"', json.dumps({**chat(), "meta": {"task": ""}}),
              json.dumps({**chat(), "meta": {"task": None}}), '["task"]', '"task"',
              json.dumps({"messages": [{"role": "user", "content": "the task"}]}),
              json.dumps({**chat(), "meta": {"task": "t9"}}).replace('"task"', r'"ta\u0073\u006B"')]
    path = tmp_path / "chat.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + "\r\n".join(lines).encode("utf-8") + b"\n")
    assert formats.first_task_row(path) == len(lines) == 63
    src = formats.read_source(path, "auto", "all")
    assert src.kind == "re" and src.first_task_row == 63 and src.rows[-1].task_id == "t9" and src.rows[-1].index == 63
    path.write_bytes(path.read_bytes() + json.dumps(chat()).encode() * 1000 + b"\xff\xfe\n")
    assert formats.first_task_row(path) == 63
    path.write_text("\n".join(lines[:-1]), encoding="utf-8")
    assert formats.first_task_row(path) is None and formats.resolve(path, "auto", "all")[0] == "chat"
    path.write_text('[1]\n' + "\n".join(lines), encoding="utf-8")  # JSONL that begins like an array
    assert formats.resolve(path, "auto", "all")[0] == "re" and formats.first_task_row(path) == 64


def test_the_search_passes_over_a_row_nested_too_deeply(tmp_path):
    from rulzllm.data import formats

    path = tmp_path / "deep.jsonl"
    path.write_text('{"task": ' + "[" * 100_000 + "\n" + json.dumps(make_re_sample("t1")) + "\n", encoding="utf-8")
    assert formats.first_task_row(path) == 2


def test_rows_in_other_forms_are_kept(tmp_path, tokenizer):
    """A merged file taken for chat reads each row by its own keys; finding the task ids must not refuse any of them."""
    from rulzllm.data import build_dataset

    rows = merged_rows() + [{"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]},
                            {"instruction": "Add 1 and 2.", "input": "", "output": "3"}]
    path = write_jsonl(tmp_path / "merged.jsonl", rows)
    old = build_dataset(config_of(path).data, tokenizer, max_tokens=900)
    new = build_dataset(config_of(path, detect="all").data, tokenizer, max_tokens=900)
    texts = [sorted((s.sample_id, s.input_ids, s.labels) for s in b.train + b.held_out) for b in (old, new)]
    assert len(texts[0]) == 74 and texts[0] == texts[1]


def test_all_groups_the_split_by_task_and_the_report_says_so(merged, tokenizer):
    from rulzllm.data import build_dataset

    old = build_dataset(config_of(merged, held_out={"every": 3}).data, tokenizer, max_tokens=900)
    new = build_dataset(config_of(merged, held_out={"every": 3}, detect="all").data, tokenizer, max_tokens=900)
    assert old.report["held_out"]["tasks"] == [] and new.report["held_out"]["tasks"]
    tasks = [{s.task_id for s in part if s.task_id} for part in (new.train, new.held_out)]
    assert tasks[0] and tasks[1] and not tasks[0] & tasks[1]
    assert [(b.report["sources"][0]["kind"], b.report["sources"][0]["first_task_row"]) for b in (old, new)] == \
        [("chat", FIRST), ("re", FIRST)]


def test_the_report_is_silent_when_the_rule_does_not_matter(tmp_path, tokenizer):
    from rulzllm.data import build_dataset

    for name, rows in (("re", [make_re_sample(f"t{i}") for i in range(3)]), ("chat", [chat(i) for i in range(60)])):
        path = write_jsonl(tmp_path / f"{name}.jsonl", rows)
        for detect in ("head", "all"):
            build = build_dataset(config_of(path, detect=detect).data, tokenizer, max_tokens=900)
            assert "first_task_row" not in build.report["sources"][0]


# ------------------------------------------------------------------------------------------------ old configs and runs
def test_head_cannot_be_seen(merged, tokenizer):
    from rulzllm import config, train
    from rulzllm.data import build_dataset, _config_without_paths

    absent, head, blank = config_of(merged), config_of(merged, detect="head"), config_of(merged, detect=None)
    for cfg in (absent, head, blank):
        assert cfg.data.detect == "head"
        assert "detect" not in config.to_dict(cfg)["data"] and "detect" not in _config_without_paths(cfg.data)
        assert config.training_hash(cfg) == OLD_TRAINING_HASH
        assert build_dataset(cfg.data, tokenizer, max_tokens=900).fingerprint == OLD_FINGERPRINT
        assert config.normalised(config.to_dict(cfg)) == config.to_dict(absent)
        assert config.same_training("another hash", config.to_dict(absent), cfg)
        assert train.config_changes(config.to_dict(absent), cfg) == []
    assert config.to_dict(config.from_dict(config.to_dict(absent))) == config.to_dict(absent)


def test_all_is_another_training_and_the_refusal_names_it(merged, tokenizer):
    from rulzllm import config, train
    from rulzllm.data import build_dataset

    head, new = config_of(merged), config_of(merged, detect="all")
    assert config.to_dict(new)["data"]["detect"] == "all"
    assert config.normalised(config.to_dict(new)) == config.to_dict(new)
    assert config.training_hash(new) != OLD_TRAINING_HASH
    assert not config.same_training(OLD_TRAINING_HASH, config.to_dict(head), new)
    assert train.config_changes(config.to_dict(head), new) == ['data.detect: "head" -> "all"']
    assert train.config_changes(config.to_dict(new), head) == ['data.detect: "all" -> "head"']
    assert build_dataset(new.data, tokenizer, max_tokens=900).fingerprint != OLD_FINGERPRINT


def test_another_value_is_refused(merged):
    from rulzllm import config

    with pytest.raises(config.ConfigError, match="data.detect must be one of head, all"):
        config_of(merged, detect="some")


def test_the_cache_keeps_the_rules_apart(merged, tokenizer, tmp_path):
    from rulzllm.data import build_dataset

    def build(**data):
        return build_dataset(config_of(merged, **data).data, tokenizer, max_tokens=900, cache_dir=tmp_path / "cache")

    old = build()
    assert build(detect="head").report["cache"] == "hit"
    new = build(detect="all")
    assert new.report["cache"] == "miss" and new.report["cache_key"] != old.report["cache_key"]
    again = build(detect="all")
    assert again.report["cache"] == "hit" and again.fingerprint == new.fingerprint
    assert {s.task_id for s in again.train} != {None} and again.report["sources"][0]["first_task_row"] == FIRST


@pytest.mark.parametrize("detect", [None, "all"], ids=["as-0.10.0", "new"])
def test_a_run_resumes_under_its_own_rule(tmp_path, tiny_model_dir, merged, detect):
    """A run whose config has no `detect` (every run of 0.10.0) keeps its answer and its config.yaml; a new one too."""
    import yaml

    from rulzllm import config, train
    from test_train_support import make_cfg, status, stop_at, trainer_state

    over = {"train": {"max_steps": 4, "tokens_per_step": 400, "save_every": 0, "eval_every": 2}}
    if detect:
        over["data"] = {"detect": detect}
    job = tmp_path / "job"
    train.run(make_cfg(job, tiny_model_dir, merged, **over), on_step=stop_at(2))
    copy = yaml.safe_load((job / "config.yaml").read_text(encoding="utf-8"))
    assert copy["data"].get("detect") == detect
    ckpt = sorted((job / "checkpoints").glob("step-*"))[-1]
    assert trainer_state(ckpt)["config"]["data"].get("detect") == detect
    before = status(job)["data"]
    assert before["sources"][0]["kind"] == ("re" if detect else "chat")
    other = config.from_dict({**copy, "data": {**copy["data"], "detect": "head" if detect else "all"}})
    with pytest.raises(Exception, match="data.detect"):
        train.run(other, resume=True)
    res = train.run(config.load(job / "config.yaml"), resume=True)
    assert res["state"] == "done" and res["step"] == 4 and res["resumed_from"] == 2
    after = status(job)["data"]
    assert after["fingerprint"] == before["fingerprint"] and after["held_out_key"] == before["held_out_key"]


def test_new_runs_from_the_form_search_the_whole_file(merged, tmp_path):
    """Also with the settings of an old run, a saved form or a preset: none of them holds the rule."""
    import yaml

    from rulzllm import config
    from rulzllm.webui import presets, runconfig

    def rule(form):
        text, problem = runconfig.check_config_text(form, tmp_path / "check")
        assert problem is None and yaml.safe_load(text)["data"]["detect"] == "all"
        res = runconfig.build(form, tmp_path / "new")
        return res.cfg.data.detect, yaml.safe_load(runconfig.to_yaml(res.raw))["data"]["detect"]

    old = config.to_dict(config_of(merged))
    form = runconfig.form_from_dict(old, "out")
    assert "detect" not in form and rule(form) == ("all", "all")
    run = tmp_path / "out" / "old-run"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(old), encoding="utf-8")
    used = runconfig.form_defaults("out")
    presets.use_run(used, run, tmp_path / "out")
    assert rule(used) == ("all", "all")
    saved = {**runconfig.form_defaults("out"), **presets.clean({**form, "detect": "head"})}
    presets.apply_preset(saved, {"model_path": "m", "detect": "head"})
    assert rule(saved) == ("all", "all")
    assert yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")) == old
