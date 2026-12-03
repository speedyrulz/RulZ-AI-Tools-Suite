"""The form <-> config YAML: every config is validated with rulzllm.config before it is written."""
import dataclasses

import pytest
import yaml

from rulzllm import config as rcfg
from rulzllm.webui import runconfig


def filled(**over):
    form = runconfig.form_defaults("C:/out")
    form.update(name="my-run", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    form.update(over)
    return form


def test_defaults_build_and_round_trip_through_rulzllm_config(tmp_path):
    res = runconfig.build(filled(), tmp_path / "my-run")
    assert res.ok, res.problem
    text = runconfig.to_yaml(res.raw)
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    cfg = rcfg.load(path)  # the file the trainer reads
    assert rcfg.to_dict(cfg) == rcfg.to_dict(res.cfg)
    assert cfg.name == "my-run" and cfg.output_dir == str(tmp_path / "my-run")
    assert cfg.model.path == "Qwen/Qwen3-8B" and cfg.model.base_format == "int8"
    assert cfg.data.sources[0].path == "C:/d/train.jsonl" and cfg.data.sources[0].kind == "re"
    assert cfg.memory.vram_limit_gb == 14.8 and cfg.memory.keep_blocks == "auto"
    assert cfg.export.gguf and cfg.export.logits_check


def test_the_forms_defaults_are_the_trainers_defaults_plus_the_card_limit():
    d = rcfg.RunConfig()
    form = runconfig.form_defaults()
    assert form["rank"] == d.lora.rank and form["lr"] == d.train.lr and form["max_tokens"] == d.data.max_tokens
    assert form["tile_mlp"] == d.memory.tile_mlp and form["held_out_every"] == d.data.held_out.every
    assert form["vram_limit_gb"] == 14.8 != d.memory.vram_limit_gb


def test_form_to_config_to_form_keeps_every_field(tmp_path):
    form = filled(rank=32, alpha=64, rslora=True, targets="custom", target_list="q_proj, v_proj", exclude="lm_head",
                  epochs=3, max_steps=100, lr=2e-4, schedule="linear", seed=7, keep_blocks="n", keep_blocks_n=2,
                  block_swap=4, loss="chunked", ce_chunk=512, vram_limit_gb=None, held_out_every=0,
                  held_out_ids="a1, b2", long_sessions="drop", export_gguf=False, logits_check=False,
                  sources=[{"path": "C:/a.jsonl", "kind": "chat"}, {"path": "C:/texts", "kind": "text"}])
    res = runconfig.build(form, tmp_path / "x", llama_cpp_dir="C:/llama.cpp")
    assert res.ok, res.problem
    assert res.cfg.lora.targets == ["q_proj", "v_proj"] and res.cfg.lora.exclude == ["lm_head"]
    assert res.cfg.memory.keep_blocks == 2 and res.cfg.memory.vram_limit_gb is None
    assert res.cfg.data.held_out.ids == ["a1", "b2"] and res.cfg.train.max_steps == 100
    assert res.cfg.export.llama_cpp_dir == "C:/llama.cpp"
    back = runconfig.form_from_dict(yaml.safe_load(runconfig.to_yaml(res.raw)), "C:/out")
    for key in ("rank", "alpha", "rslora", "targets", "target_list", "exclude", "epochs", "max_steps", "lr", "schedule",
                "seed", "keep_blocks", "keep_blocks_n", "block_swap", "loss", "ce_chunk", "vram_limit_gb",
                "held_out_every", "held_out_ids", "long_sessions", "export_gguf", "logits_check", "sources", "name",
                "model_path", "base_format"):
        assert back[key] == form[key], key


def test_a_refusal_is_shown_next_to_the_field_it_names(tmp_path):
    cases = [({"rank": 0}, "rank"), ({"max_tokens": 10}, "max_tokens"), ({"lr": 0}, "lr"),
             ({"schedule": "zigzag"}, "schedule"), ({"base_format": "fp4"}, "base_format"),
             ({"vram_limit_gb": 1}, "vram_limit_gb"), ({"model_path": ""}, "model_path"),
             ({"sources": [{"path": "", "kind": "auto"}]}, "sources"), ({"tile_mlp": -1}, "tile_mlp"),
             ({"keep_blocks": "n", "keep_blocks_n": -1}, "keep_blocks"), ({"loss": "x"}, "loss"),
             ({"held_out_every": -1}, "held_out_every"), ({"text_overlap": 99999}, "text_overlap"),
             ({"keep_checkpoints": 0}, "keep_checkpoints")]
    for over, field in cases:
        res = runconfig.build(filled(**over), tmp_path / "x")
        assert not res.ok, over
        assert res.problem.field == field, (over, res.problem)
        assert res.problem.message


def test_a_value_that_is_not_a_number_is_named(tmp_path):
    for key in ("rank", "lr", "epochs", "tokens_per_step", "seed"):
        res = runconfig.build(filled(**{key: "abc"}), tmp_path / "x")
        assert not res.ok and res.problem.field == key and "number" in res.problem.message
    res = runconfig.build(filled(rank=2.5), tmp_path / "x")
    assert res.problem.field == "rank" and "whole number" in res.problem.message
    res = runconfig.build(filled(lr=None), tmp_path / "x")
    assert res.problem.field == "lr"
    assert runconfig.build(filled(max_steps=None, vram_limit_gb=""), tmp_path / "x").ok  # optional ones may be empty


def test_problem_field_maps_the_configs_own_messages():
    f = runconfig.problem_field
    assert f("unknown key train.lrr") is None
    assert f("data.sources[0].path is required") == "sources"
    assert f("data.sources[1].kind must be one of auto, re") == "sources"
    assert f("data.held_out.every must be 0 (none) or more") == "held_out_every"
    assert f("output_dir is required") == "name"
    assert f("model.base_format must be one of bf16") == "base_format"
    assert f('lora.targets must be "all-linear"') == "targets"
    assert f("nothing recognisable") is None


def test_unknown_revision_is_refused_by_the_trainer_and_shown_at_its_field(tmp_path):
    res = runconfig.build(filled(model_revision="abc123"), tmp_path / "x")
    if any(f.name == "revision" for f in dataclasses.fields(rcfg.ModelConfig)):
        assert res.ok and res.cfg.model.revision == "abc123"
    else:  # the trainer (agent T) has not added model.revision yet: the refusal names the field
        assert not res.ok and res.problem.field == "model_revision"
    assert runconfig.build(filled(model_revision=""), tmp_path / "x").ok  # empty: the key is not written at all


def test_check_config_points_the_output_at_the_checks_own_folder(tmp_path):
    text, problem = runconfig.check_config_text(filled(), tmp_path / "_checks" / "data-1")
    assert problem is None
    assert yaml.safe_load(text)["output_dir"] == str(tmp_path / "_checks" / "data-1")
    text, problem = runconfig.check_config_text(filled(rank=0), tmp_path)
    assert text is None and problem.field == "rank"


def test_the_sources_with_an_empty_path_are_left_out(tmp_path):
    form = filled(sources=[{"path": "", "kind": "auto"}, {"path": " C:/x.jsonl ", "kind": "auto"}])
    res = runconfig.build(form, tmp_path / "x")
    assert res.ok and [s.path for s in res.cfg.data.sources] == ["C:/x.jsonl"]


def test_unused_choices_are_valid_config_values():
    assert set(runconfig.BASE_FORMAT_CHOICES) == set(rcfg.BASE_FORMATS)
    assert set(runconfig.SCHEDULE_CHOICES) == set(rcfg.SCHEDULES)
    assert set(runconfig.LONG_SESSION_CHOICES) == set(rcfg.LONG_SESSIONS)
    assert set(runconfig.LOSS_CHOICES) == set(rcfg.LOSSES)
    assert set(runconfig.KIND_CHOICES) == set(rcfg.SOURCE_KINDS)
