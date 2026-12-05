"""rulzllm.prepare.step_shape: samples per optimizer step from the real step plan (M3 contract section 1)."""
from __future__ import annotations

from types import SimpleNamespace

from rulzllm import prepare

LENGTHS = [14800, 15200, 15000, 14900, 15100, 15300, 14700, 15050]  # RE-like: about 15k each


def test_one_sample_per_step_at_16384_warns_in_two_copies():
    shape = prepare.step_shape(LENGTHS, 16384, "two_copies", seed=1234)
    assert shape["steps"] == 8 and shape["one_sample_steps"] == 8 and shape["samples_per_step_mean"] == 1.0
    assert "8 of 8 steps hold one sample" in shape["warning"]
    assert "30600" in shape["warning"]  # twice the longest sample: 2 x 15300
    assert set(shape) == {"steps", "samples_per_step_mean", "one_sample_steps", "warning"}


def test_no_warning_in_other_modes():
    for mode in ("one", "split"):
        shape = prepare.step_shape(LENGTHS, 16384, mode)
        assert shape["one_sample_steps"] == 8 and shape["warning"] is None


def test_two_samples_per_step_at_32768():
    shape = prepare.step_shape(LENGTHS, 32768, "two_copies", seed=7)
    assert shape["steps"] == 4 and shape["samples_per_step_mean"] == 2.0 and shape["one_sample_steps"] == 0
    assert shape["warning"] is None


def test_a_leftover_single_sample_is_counted_but_does_not_warn():
    shape = prepare.step_shape(LENGTHS[:7], 32768, "two_copies")
    assert shape["steps"] == 4 and shape["one_sample_steps"] == 1 and shape["samples_per_step_mean"] == 1.75
    assert shape["warning"] is None  # one of four steps is not over half


def test_it_follows_the_real_step_plan():
    from rulzllm.data.batching import step_plan

    lengths = [900, 8000, 8100, 300, 16000, 15000, 7900, 400]
    plan = step_plan([SimpleNamespace(input_ids=[0] * n) for n in lengths], tokens_per_step=16384, seed=3, epoch=0)
    shape = prepare.step_shape(lengths, 16384, "two_copies", seed=3)
    assert shape["steps"] == len(plan) and shape["one_sample_steps"] == sum(1 for s in plan if len(s) == 1)
    assert shape["samples_per_step_mean"] == round(len(lengths) / len(plan), 2)


def test_no_samples():
    assert prepare.step_shape([], 16384, "two_copies") == {"steps": 0, "samples_per_step_mean": 0.0,
                                                          "one_sample_steps": 0, "warning": None}


def test_the_data_check_report_carries_step_shape(tmp_path, tiny_model_dir, re_jsonl, capsys):
    """`python -m rulzllm.prepare cfg --out report.json` adds step_shape from the training samples, the config's
    tokens_per_step, mode and seed (the tiny data's samples are far under 2 x 2000, so two_copies is not flagged)."""
    import json

    from rulzllm import config as rcfg
    from test_train_support import make_cfg, write_cfg

    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, gpus={"mode": "two_copies", "devices": [0, 1]})
    path = write_cfg(tmp_path / "run.yaml", cfg)
    out = tmp_path / "rep" / "report.json"
    assert prepare.main([str(path), "--out", str(out)]) == 0
    capsys.readouterr()
    saved = json.loads(out.read_text(encoding="utf-8"))
    build = prepare.build_data(cfg, prepare.load_tokenizer(cfg.model))
    want = prepare.step_shape([len(s.input_ids) for s in build.train], cfg.train.tokens_per_step, "two_copies",
                              seed=cfg.train.seed)
    assert saved["step_shape"] == want and want["steps"] >= 1
    assert prepare.summary(build)["fingerprint"] == build.fingerprint and "step_shape" not in prepare.summary(build)
    assert prepare.summary(build, cfg)["step_shape"] == want
    assert rcfg.to_dict(cfg)["gpus"]["mode"] == "two_copies"
