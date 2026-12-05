"""rulzllm.bench_lengths: the pure arithmetic on hand-made timings (fit, packing, recommendation), and the whole
measurement on the CPU with the tiny Qwen3 model (a JSON with every field)."""
from __future__ import annotations

import json

import pytest

from rulzllm import bench_lengths as B
from test_train_support import make_cfg, write_cfg


# ---- pure functions
def test_parse_lengths():
    assert B.parse_lengths("1024, 512,2k,512") == [512, 1024, 2048]
    for bad in ("", "abc", "1"):
        with pytest.raises(ValueError):
            B.parse_lengths(bad)


def test_fit_recovers_an_exact_quadratic():
    a, b, c = 0.2, 3e-4, 2e-8
    pts = [(n, a + b * n + c * n * n) for n in (512, 1024, 2048, 4096, 8192, 16384)]
    fit = B.fit_cost(pts)
    assert fit["terms"] == "a+b+c" and fit["points"] == 6
    assert fit["a"] == pytest.approx(a, rel=1e-6) and fit["b"] == pytest.approx(b, rel=1e-6)
    assert fit["c"] == pytest.approx(c, rel=1e-6) and fit["max_rel_error"] < 1e-9
    assert B.predict(fit, 3000) == pytest.approx(a + b * 3000 + c * 3000 ** 2, rel=1e-9)


def test_fit_with_two_points_is_a_line_and_drops_negative_terms():
    fit = B.fit_cost([(100, 1.1), (200, 1.2)])
    assert fit["terms"] == "a+b" and fit["c"] == 0.0
    assert fit["a"] == pytest.approx(1.0) and fit["b"] == pytest.approx(0.001)
    # time falling with length: a negative slope is noise, only the fixed cost stays
    flat = B.fit_cost([(100, 1.2), (200, 1.0)])
    assert flat["terms"] == "a" and flat["b"] == 0.0 and flat["a"] == pytest.approx(1.1)
    # a convex-down series: the quadratic would be negative, the line is kept
    down = B.fit_cost([(100, 1.0), (200, 1.9), (300, 2.7), (400, 3.4)])
    assert down["terms"] == "a+b" and down["c"] == 0.0
    with pytest.raises(ValueError):
        B.fit_cost([(100, 1.0)])


def test_fit_keeps_b_and_c_when_the_intercept_would_be_negative():
    # exact b*n + c*n^2 plus a little noise that pulls the unconstrained intercept below zero
    b, c = 1e-3, 5e-8
    pts = [(n, b * n + c * n * n) for n in (512, 1024, 2048, 4096, 8192)]
    pts[0] = (512, pts[0][1] - 0.02)
    pts[4] = (8192, pts[4][1] + 0.05)
    unconstrained = B._lstsq(pts, (0, 1, 2))
    assert unconstrained[0] < 0 and unconstrained[1] > 0 and unconstrained[2] > 0
    fit = B.fit_cost(pts)
    assert fit["a"] == 0.0 and fit["b"] > 0 and fit["c"] > 0 and fit["terms"] == "b+c"
    # all coefficients non-negative whatever the data
    assert min(fit["a"], fit["b"], fit["c"]) >= 0.0
    # exact data still picks the full model
    assert B.fit_cost([(n, 0.1 + b * n + c * n * n) for n in (512, 1024, 2048, 4096)])["terms"] == "a+b+c"


def test_overhead_share():
    fit = {"a": 0.5, "b": 0.001, "c": 0.0}
    assert B.overhead_share(fit, 500) == pytest.approx(0.5 / 1.0)
    assert B.overhead_share(fit, 4500) == pytest.approx(0.5 / 5.0)


def test_pack_rows_first_fit_decreasing():
    rows = B.pack_rows([70, 30, 60, 40, 50, 50], 100)
    assert sorted(map(sorted, rows)) == [[30, 70], [40, 60], [50, 50]]
    assert B.pack_rows([], 100) == []
    # a sample longer than a row has a row of its own; every sample appears once
    rows = B.pack_rows([250, 40, 30, 20], 100)
    assert sorted(len(r) for r in rows) == [1, 3] and sorted(sum(rows, [])) == [20, 30, 40, 250]


def test_packing_gain_arithmetic():
    fit = {"a": 1.0, "b": 0.01, "c": 0.0, "max_measured": 100}
    # 4 samples of 50 tokens: now 4 * (1 + 0.5) = 6 s; packed in rows of 100: 2 rows * (1 + 1) = 4 s -> 33.3 %
    got = B.packing_gain([50, 50, 50, 50], fit, 100)
    assert got["rows"] == 2 and got["seconds_now"] == pytest.approx(6.0)
    assert got["seconds_packed_varlen"] == pytest.approx(4.0) and got["seconds_packed_dense"] == pytest.approx(4.0)
    assert got["gain_percent_varlen"] == pytest.approx(100 / 3) and got["fill_percent"] == pytest.approx(100.0)
    assert got["outside_measured"] == 0 and got["over_row"] == 0
    # attention only (c): varlen keeps per-sample attention (no gain), dense pays (sum n)^2 = 100^2 per row
    fit2 = {"a": 0.0, "b": 0.0, "c": 1e-4, "max_measured": 100}
    g2 = B.packing_gain([50, 50, 50, 50], fit2, 100)
    assert g2["seconds_now"] == pytest.approx(1.0)  # 4 * 50^2 * 1e-4
    assert g2["seconds_packed_varlen"] == pytest.approx(1.0) and g2["gain_percent_varlen"] == pytest.approx(0)
    assert g2["seconds_packed_dense"] == pytest.approx(2.0)  # 2 rows * 100^2 * 1e-4
    assert g2["gain_percent_dense"] == pytest.approx(-100.0)
    assert B.packing_gain([80, 80, 80], {**fit, "max_measured": 100}, 200)["outside_measured"] >= 1


def test_recommendation_names_the_attention_it_assumes():
    both = B.recommendation(20.0, 15.0)
    assert "worth it" in both and "not worth it" not in both and "only with" not in both
    only_varlen = B.recommendation(20.0, 3.0)
    assert "worth it only with per-sample (varlen) attention" in only_varlen
    neither = B.recommendation(9.4, 2.0)
    assert "not worth it" in neither and "about 9%" in neither
    assert "no recommendation" in B.recommendation(None)


# ---- the whole thing on the CPU
def test_bench_on_the_cpu(tmp_path, tiny_model_dir, re_jsonl, capsys):
    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl)
    path = write_cfg(tmp_path / "run.yaml", cfg)
    out = tmp_path / "answers" / "bench.json"
    assert B.main([str(path), "--lengths", "16,32,64,128", "--steps", "2", "--data", "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    printed = capsys.readouterr().out
    assert json.loads(printed.splitlines()[0]) == res and "one epoch:" in printed
    for key in ("ok", "name", "model", "device", "card", "mode", "base_format", "kept_source", "kept_blocks",
                "max_tokens", "steps", "warmup", "lengths", "points", "fit", "overhead", "data", "recommendation",
                "seconds", "note", "warnings"):
        assert key in res, key
    assert res["ok"] is True and res["device"] == "cpu" and res["mode"] == "one" and res["card"] is None
    assert [p["length"] for p in res["points"]] == [16, 32, 64, 128]
    for p in res["points"]:
        assert p["status"] == "ok" and p["seconds"] > 0 and len(p["seconds_all"]) == 2 and p["tokens_per_s"] > 0
        assert p["peak_gb"] is None and 0.0 <= p["overhead_share"] <= 1.0 and p["loss"] is not None
    assert set(res["fit"]) >= {"a", "b", "c", "terms", "points", "max_rel_error"} and res["fit"]["points"] == 4
    d = res["data"]
    assert d["samples"] > 0 and d["rows"] <= d["samples"] and d["row_tokens"] == 1024
    assert d["seconds_now"] > 0 and d["seconds_packed_varlen"] > 0 and "histogram" in d and "lengths" in d
    assert d["seconds_packed_dense"] >= d["seconds_packed_varlen"]
    assert d["gain_percent_varlen"] == pytest.approx(
        (d["seconds_now"] - d["seconds_packed_varlen"]) / d["seconds_now"] * 100)
    assert res["recommendation"].startswith("packing would save about")
    assert not (tmp_path / "job").exists()  # nothing written into the job dir


def test_bench_without_data_and_with_one_length(tmp_path, tiny_model_dir, re_jsonl):
    from rulzllm import config as rcfg

    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl)
    res = B.bench(cfg, [32], steps=1)
    assert res["data"] is None and res["fit"] is None and "no recommendation" in res["recommendation"]
    assert any("fewer than two" in w for w in res["warnings"]) and rcfg  # (one point: no fit)


def test_bench_failure_is_an_answer(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nbogus: 1\n", encoding="utf-8")
    out = tmp_path / "bench.json"
    assert B.main([str(bad), "--out", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is False
