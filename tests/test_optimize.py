"""Tests for mqo.optimize (pure Python port of the dashboard vram_target optimizer)."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mqo import optimize
from mqo.optimize import assign, estimate, make_recipe

ROOT = Path(__file__).resolve().parent.parent


def layer(name, saved, error, time_saved):
    """Same shape as layer() in tests/dashboard_optimizer.test.js."""
    return {"name": name, "block": "b", "kind": "other", "allowed": ["bf16", "int8_convrot", "nvfp4"],
            "bytes": {"bf16": saved + 200, "int8_convrot": saved + 100, "nvfp4": 100},
            "error": {"int8_convrot": {"rel_mse": 0}, "nvfp4": {"rel_mse": error}},
            "time_ms": {"bf16": 30, "int8_convrot": 20, "nvfp4": 20 - time_saved}, "calls_per_step": 1}


def small_report(layers, **extra):
    r = {"schema": "mqo/1", "kind": "report", "model": {"name": "test", "sha256": "abc"},
         "non_quantizable_bytes": 0, "baseline_step_ms": 1000, "layers": layers}
    r.update(extra)
    return r


def generated():
    return {"schema": "mqo/1", "kind": "report", "model": {"name": "test"}, "non_quantizable_bytes": 100,
            "baseline_step_ms": 1000,
            "layers": [{"name": f"l{i}", "allowed": ["bf16", "int8_convrot", "nvfp4"],
                        "bytes": {"bf16": 2000 + i * 13, "int8_convrot": 1000 + i * 7, "nvfp4": 500 + i * 3},
                        "error": {"int8_convrot": {"rel_mse": (i % 5) * 0.0001},
                                  "nvfp4": {"rel_mse": 0.001 + (i * 17 % 37) * 0.0003}},
                        "time_ms": {"bf16": 4, "int8_convrot": 2, "nvfp4": 1 + (i % 7) * 0.3},
                        "calls_per_step": 1 + i % 3} for i in range(60)]}


#: Layers ComfyUI recognises a model by (mqo/width_layers.py), and names close to them. The same lists as in
#: tests/dashboard_optimizer.test.js.
WIDTH_NAMES = ["label_emb.0.0", "model.diffusion_model.label_emb.0.0",
               "input_blocks.4.1.transformer_blocks.0.attn2.to_k",
               "model.diffusion_model.input_blocks.7.1.transformer_blocks.0.attn2.to_k",
               "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k", "blocks.0.norm1.linear"]
NOT_WIDTH_NAMES = ["label_emb.0.2", "input_blocks.4.1.transformer_blocks.0.attn2.to_v",
                   "input_blocks.4.1.transformer_blocks.1.attn2.to_k", "transformer_blocks.0.norm1.linear",
                   "blocks.1.norm1.linear", "double_blocks.0.img_mlp.0"]


NODE_SCRIPT = r"""
const fs = require('node:fs'), vm = require('node:vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1].replace('  init();\n})();',
  '  globalThis.api = { state, computeAssignments, computeEstimates, normalizeReport };\n})();');
const elements = {};
const document = { getElementById(id) { return elements[id] ||= { value: '', textContent: '', hidden: false, listeners: {}, addEventListener() {}, classList: { toggle() {} } }; }, querySelectorAll() { return []; } };
const context = { document, window: { addEventListener() {} }, setTimeout() {}, console };
vm.runInNewContext(script, context);
const { state, computeAssignments, computeEstimates, normalizeReport } = context.api;
const cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = cases.map(c => {
  const report = JSON.parse(JSON.stringify(c.report));
  if (normalizeReport(report).error) return { error: true };
  state.report = report; state.overrides = {}; state.mode = 'vram_target'; state.int8Threshold = 0.0018;
  state.metric = c.metric || 'auto'; state.allowSyntheticNvfp4 = !!c.allow_synthetic;
  state.vramTargetGb = c.target / 1e9; state.speedWeight = c.weight; state.isExample = false;
  computeAssignments();
  const est = computeEstimates();
  return { target_bytes: state.vramTargetGb * 1e9, assignments: state.assignments, mixBytes: est.mixBytes,
    bf16Bytes: est.bf16Bytes, sumRelMse: est.sumRelMse, sumModelMse: est.sumModelMse, metric: state.metricActive,
    sum_model_mse5: Number(est.sumModelMse.toFixed(5)), stepMs: est.stepMs, counts: est.counts,
    speed_weight: Number(state.effectiveSpeedWeight.toFixed(4)),
    sum_rel_mse5: Number(est.sumRelMse.toFixed(5)), step_ms1: est.stepMs !== null ? Number(est.stepMs.toFixed(1)) : null };
});
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


def random_report(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 40)
    quant = rng.choice([1, 3, 10])  # coarse values create ties
    layers = []
    for i in range(n):
        allowed = ["bf16", "int8_convrot", "nvfp4"]
        roll = rng.random()
        if roll < .12:
            allowed.remove("int8_convrot")
        elif roll < .22:
            allowed.remove("bf16")
        elif roll < .28:
            allowed.remove("nvfp4")
        rng.shuffle(allowed)
        bf = rng.randint(1, 50) * 1000 * quant
        i8 = bf // 2 + rng.randint(0, 3) * 10
        nv = bf // 4 + rng.randint(0, 3) * 10
        if rng.random() < .1:
            nv = i8 + rng.randint(0, 5)  # nvfp4 not smaller: not a candidate
        err = {"int8_convrot": {"rel_mse": rng.randint(0, 5) * 0.0004},
               "nvfp4": {"rel_mse": rng.randint(0, 8) * 0.0013 / quant}}
        if rng.random() < .1:
            del err["nvfp4"]
        if rng.random() < .05:
            err = {}
        tm = {"bf16": rng.choice([4.0, 6.5, 8.0]), "int8_convrot": rng.choice([2.0, 3.25, 4.0]),
              "nvfp4": rng.choice([1.0, 1.5, 2.0, 3.25, 5.0, 9.0])}
        if rng.random() < .08:
            del tm["nvfp4"]
        t = tm if rng.random() > .04 else None
        l = {"name": f"layer{i}", "allowed": allowed, "bytes": {"bf16": bf, "int8_convrot": i8, "nvfp4": nv},
             "error": err, "time_ms": t}
        if rng.random() < .8:
            l["calls_per_step"] = rng.choice([1, 2, 3, 0.5])
        if t is None:
            del l["time_ms"]
        layers.append(l)
    r = {"schema": "mqo/1", "kind": "report", "model": {"name": "m"}, "layers": layers}
    if rng.random() < .8:
        r["non_quantizable_bytes"] = rng.randint(0, 5000)
    if rng.random() < .9:
        r["baseline_step_ms"] = rng.choice([500.0, 1000.0, 3.0])
    return r


def add_model_fields(report, seed):
    """A copy of report with model_mse values and some made-up-input layers (own rng: random_report is unchanged)."""
    rng = random.Random(seed + 10_000)
    r = copy.deepcopy(report)
    scale = rng.choice([0.05, 0.2, 1.0])
    for l in r["layers"]:
        for fmt in ("int8_convrot", "nvfp4"):
            e = l["error"].get(fmt)
            if e is not None and rng.random() < .85:
                e["model_mse"] = rng.randint(0, 8) * 0.0007 * scale / (1 if fmt == "nvfp4" else 4)
        if rng.random() < .2:
            l["error_source"] = "synthetic"
        elif rng.random() < .5:
            l["error_source"] = "captured"
    return r


def model_report(rows):
    """rows: (name, layer rel_mse of nvfp4, model_mse of nvfp4). Four-byte-equal layers, int8 errors 0."""
    layers = []
    for name, rel, model in rows:
        l = layer(name, 1000, rel, 0)
        l["error"]["int8_convrot"]["model_mse"] = 0
        if model is not None:
            l["error"]["nvfp4"]["model_mse"] = model
        layers.append(l)
    return small_report(layers)


def add_w6a8(report, seed):
    """A copy of report where most layers also allow w6a8 (own rng: the other generators are unchanged)."""
    rng = random.Random(seed + 20_000)
    r = copy.deepcopy(report)
    coarse = rng.choice([True, False])
    for l in r["layers"]:
        if rng.random() < .2:
            continue
        l["allowed"] = l["allowed"] + ["w6a8"]
        rng.shuffle(l["allowed"])
        if rng.random() < .15 and len(l["allowed"]) > 1 and "nvfp4" in l["allowed"]:
            l["allowed"].remove("nvfp4")  # w6a8 as the only smaller format
        i8, nv = l["bytes"]["int8_convrot"], l["bytes"]["nvfp4"]
        roll = rng.random()
        if roll < .55:
            l["bytes"]["w6a8"] = nv + (i8 - nv) // 2 + rng.randint(-2, 2) * 10
        elif roll < .75:
            l["bytes"]["w6a8"] = i8 - rng.randint(0, 3) * 10
        elif roll < .85:
            l["bytes"]["w6a8"] = nv - rng.randint(0, 2) * 10  # not larger than nvfp4
        elif roll < .92:
            l["bytes"]["w6a8"] = i8 + 5  # not smaller than int8: not a target
        e = {}
        if rng.random() < .9:
            e["rel_mse"] = rng.randint(0, 6) * (0.0005 if coarse else 0.00037)
        if rng.random() < .85:
            e["model_mse"] = rng.randint(0, 6) * 0.0001
        if rng.random() < .95:
            l["error"]["w6a8"] = e
        if l.get("time_ms") and rng.random() < .93:
            l["time_ms"]["w6a8"] = rng.choice([1.0, 2.0, 2.0, 3.25, 4.0, 6.0])
    return r


def full_timing(report, seed):
    """A copy of report where every layer has a time for every format, so the speed weight stays in use."""
    rng = random.Random(seed + 40_000)
    r = copy.deepcopy(report)
    for l in r["layers"]:
        t = l.get("time_ms") or {}
        for f, choices in (("bf16", [4.0, 8.0]), ("int8_convrot", [2.0, 3.25, 4.0]),
                           ("w6a8", [1.0, 2.0, 3.25, 4.0, 6.0]), ("nvfp4", [1.0, 1.5, 3.25, 5.0, 9.0])):
            t.setdefault(f, rng.choice(choices))
        l["time_ms"] = t
    return r


def vlayer(name, int8, w6a8=None, nvfp4=None, e_w6a8=None, e_nvfp4=None, allowed=None, times=None):
    """A layer of the shared w6a8 vectors (the same as vlayer() in tests/dashboard_optimizer.test.js)."""
    sizes = {"int8_convrot": int8, "w6a8": w6a8, "nvfp4": nvfp4}
    errors = {"int8_convrot": 0, "w6a8": e_w6a8, "nvfp4": e_nvfp4}
    if allowed is None:
        allowed = ["bf16"] + [f for f, b in sizes.items() if b is not None]
    bytes_ = {"bf16": 2 * int8, **{f: b for f, b in sizes.items() if b is not None}}
    return {"name": name, "block": "b", "kind": "other", "allowed": list(allowed), "bytes": bytes_,
            "error": {f: {"rel_mse": e} for f, e in errors.items() if e is not None},
            "time_ms": {"bf16": 30, **{f: 20 for f in allowed if f != "bf16"}, **(times or {})}, "calls_per_step": 1}


def v1_layers():
    return [vlayer("A", 1000, 800, 600, 1, 8), vlayer("B", 1000, 800, 600, 4, 6), vlayer("C", 1000, None, 600, None, 16)]


def v4_layers():
    return [vlayer("T", 1000, None, 900, None, 0, times={"nvfp4": 4}), vlayer("B", 1000, 800, 600, 1, 4),
            vlayer("C", 2000, None, 1000, None, 12)]


INT8, W6, NV = "int8_convrot", "w6a8", "nvfp4"


class OptimizeTests(unittest.TestCase):
    # ---- cases from tests/dashboard_optimizer.test.js ----

    def test_negative_costs_rank_by_cost_and_positive_moves_are_pruned(self):
        r = small_report([layer("A", 1000, .01, 10), layer("B", 10, .01, 10), layer("F", 10, .5, -10)])
        assert assign(r, 320, .5) == {"A": "nvfp4", "B": "int8_convrot", "F": "int8_convrot"}
        r = small_report([layer("A", 10, .001, -.001), layer("B", 1000, .1, -10)])
        assert assign(r, 210, .25) == {"A": "int8_convrot", "B": "nvfp4"}
        assert assign(r, 210, 0) == {"A": "nvfp4", "B": "nvfp4"}

    def test_weight_is_clamped_to_point_nine(self):
        a, b = layer("A", 100, .01, 5), layer("B", 100, .01, 5)
        a["allowed"] = ["bf16", "nvfp4"]
        a["time_ms"].update(bf16=10, int8_convrot=30, nvfp4=15)
        r = small_report([a, b])
        assert assign(r, 1, 4) == assign(r, 1, 0.9)
        assert make_recipe(r, target_bytes=1, speed_weight=4, output_name="o")["params"]["speed_weight"] == 0.9
        assert make_recipe(r, target_bytes=1, speed_weight=-3, output_name="o")["params"]["speed_weight"] == 0.0
        assert make_recipe(r, target_bytes=1, speed_weight=float("nan"), output_name="o")["params"]["speed_weight"] == 0.0

    def test_start_format_uses_int8_then_bf16_then_first(self):
        c = layer("C", 100, .01, 5)
        c["allowed"] = ["bf16", "int8_convrot"]
        a = layer("A", 100, .01, 5)
        a["allowed"] = ["bf16", "nvfp4"]
        n = layer("N", 100, .01, 5)
        n["allowed"] = ["nvfp4"]
        r = small_report([c, a, n])
        out = assign(r, 10**9, 0)  # target already met: start formats only
        assert out == {"C": "int8_convrot", "A": "bf16", "N": "nvfp4"}

    def test_int8_not_allowed_moves_from_bf16(self):
        a = layer("A", 100, .01, 5)
        a["allowed"] = ["bf16", "nvfp4"]
        r = small_report([a])
        assert assign(r, 100, 0) == {"A": "nvfp4"}
        assert assign(r, 10**6, 0) == {"A": "bf16"}

    def test_bf16_not_allowed_layer(self):
        a = layer("A", 100, .01, 5)
        a["allowed"] = ["int8_convrot", "nvfp4"]
        b = layer("B", 100, .01, 5)
        b["allowed"] = ["nvfp4", "bf16", "nvfp4", "bogus"]  # dedupe, unknown dropped
        r = small_report([a, b])
        assert assign(r, 100, 0) == {"A": "nvfp4", "B": "nvfp4"}
        assert assign(r, 10**6, 0) == {"A": "int8_convrot", "B": "bf16"}

    def test_missing_timing_disables_speed(self):
        r = generated()
        del r["layers"][1]["time_ms"]["nvfp4"]
        target = 60000
        rec = make_recipe(r, target_bytes=target, speed_weight=0.5, output_name="o")
        assert rec["params"]["speed_weight"] == 0.0
        assert rec["layers"] == assign(r, target, 0)
        r2 = generated()
        for l in r2["layers"]:
            l["time_ms"] = None
        assert assign(r2, target, .5) == assign(r2, target, 0)
        assert estimate(r2, assign(r2, target, 0))["step_ms"] is None

    def test_missing_time_ms_key_and_null_time(self):
        r = generated()
        for l in r["layers"]:
            del l["time_ms"]
        e = estimate(r, assign(r, 60000, .25))
        assert e["step_ms"] is None

    def test_unreachable_target_gives_all_nvfp4_candidates(self):
        r = generated()
        out = assign(r, 1, 0)
        assert set(out.values()) == {"nvfp4"}
        out = assign(r, 1, .25)
        assert set(out.values()) <= {"nvfp4", "int8_convrot"}

    def test_target_already_met_changes_nothing(self):
        out = assign(generated(), 10**12, .25)
        assert set(out.values()) == {"int8_convrot"}

    def test_ties_keep_report_order(self):
        layers = [layer(n, 100, .01, 0) for n in "ABCDE"]
        r = small_report(layers)
        # each move saves 100 bytes (int8 200 -> nvfp4 100); total 1000, target 800 -> two moves
        assert assign(r, 800, 0) == {"A": "nvfp4", "B": "nvfp4", "C": "int8_convrot", "D": "int8_convrot",
                                     "E": "int8_convrot"}
        # weight>0 with zero time saved everywhere: no usable time, weight is 0, same order
        assert assign(r, 800, .5) == assign(r, 800, 0)

    def test_missing_error_counts_as_zero(self):
        a = layer("A", 100, .5, 1)
        b = layer("B", 100, .5, 1)
        del a["error"]
        b["error"] = {"int8_convrot": {"rel_mse": 0}}
        r = small_report([a, b])
        assert assign(r, 399, 0) == {"A": "nvfp4", "B": "int8_convrot"}
        assert estimate(r, {"A": "nvfp4", "B": "nvfp4"})["sum_rel_mse"] == 0.0

    def test_default_calls_per_step_is_one(self):
        r1 = generated()
        r2 = copy.deepcopy(r1)
        for l in r1["layers"]:
            l["calls_per_step"] = 1
        for l in r2["layers"]:
            l.pop("calls_per_step")
        assert assign(r1, 50000, .5) == assign(r2, 50000, .5)
        r3 = copy.deepcopy(r1)
        for l in r3["layers"]:
            l["calls_per_step"] = "x"
        assert assign(r1, 50000, .5) == assign(r3, 50000, .5)

    # ---- estimate ----

    def test_estimate_values(self):
        r = small_report([layer("A", 1000, .01, 10), layer("B", 10, .02, 5)], non_quantizable_bytes=7)
        a = {"A": "nvfp4", "B": "int8_convrot"}
        e = estimate(r, a)
        assert e["bytes"] == 7 + 100 + 110
        assert e["bf16_bytes"] == 7 + 1200 + 210
        assert e["sum_rel_mse"] == 0.01
        assert e["step_ms"] == 1000 - ((30 - 10) + (30 - 20))
        assert e["counts"] == {"bf16": 0, "int8_convrot": 1, "nvfp4": 1}

    def test_estimate_nonpositive_step_is_none_and_no_baseline(self):
        r = small_report([layer("A", 1000, .01, 10)], baseline_step_ms=0.01)
        assert estimate(r, {"A": "nvfp4"})["step_ms"] is None
        r = small_report([layer("A", 1000, .01, 10)])
        del r["baseline_step_ms"]
        assert estimate(r, {"A": "nvfp4"})["step_ms"] is None

    def test_estimate_unassigned_layer_uses_first_allowed(self):
        a = layer("A", 1000, .01, 10)
        a["allowed"] = ["nvfp4", "bf16"]
        r = small_report([a])
        assert estimate(r, {})["bytes"] == 100

    # ---- make_recipe ----

    def test_make_recipe_shape(self):
        r = generated()
        rep = copy.deepcopy(r)
        rec = make_recipe(r, target_bytes=60000, speed_weight=0.25, output_name="x.safetensors", report_sha256="deadbeef")
        assert r == rep  # not mutated
        assert list(rec) == ["schema", "kind", "report_sha256", "model", "mode", "params", "default_format",
                             "layers", "output_name", "estimate"]
        assert rec["schema"] == "mqo/1" and rec["kind"] == "recipe" and rec["mode"] == "vram_target"
        assert rec["model"] == {"name": "test"}
        assert rec["params"] == {"target_bytes": 60000, "speed_weight": 0.25, "metric": "layer",
                                 "allow_synthetic_nvfp4": False}
        assert "sum_model_mse" not in rec["estimate"]
        assert rec["default_format"] == "bf16"
        assert set(rec["layers"]) == {l["name"] for l in r["layers"]}
        assert rec["output_name"] == "x.safetensors"
        e = estimate(r, rec["layers"])
        assert rec["estimate"]["bytes"] == e["bytes"]
        assert rec["estimate"]["sum_rel_mse"] == round(e["sum_rel_mse"], 5)
        json.dumps(rec)
        assert "report_sha256" not in make_recipe(r, target_bytes=1, output_name="o")

    def test_make_recipe_model_sha(self):
        r = small_report([layer("A", 10, .01, 1)])
        assert make_recipe(r, target_bytes=1, output_name="o")["model"] == {"name": "test", "sha256": "abc"}

    def test_bad_target(self):
        for bad in (0, -5, float("nan"), float("inf"), None, "9", True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    make_recipe(generated(), target_bytes=bad, output_name="o")
                with self.assertRaises(ValueError):
                    assign(generated(), bad, .25)

    def test_empty_and_malformed_layers(self):
        for r in (small_report([]), {"layers": None}, {}, small_report([{"name": "", "allowed": ["bf16"]}])):
            with self.assertRaises(ValueError):
                make_recipe(r, target_bytes=1, output_name="o")
        with self.assertRaises(ValueError):
            make_recipe(small_report([layer("A", 1, 1, 1), layer("A", 1, 1, 1)]), target_bytes=1, output_name="o")

    def test_layer_without_allowed_format(self):
        for allowed in ([], ["fp8"], None):
            l = layer("A", 10, .01, 1)
            l["allowed"] = allowed
            with self.assertRaises(ValueError):
                make_recipe(small_report([l]), target_bytes=1, output_name="o")

    def test_report_not_mutated(self):
        r = generated()
        r["layers"][0]["allowed"] = ["nvfp4", "nvfp4", "zzz", "bf16"]
        rep = copy.deepcopy(r)
        make_recipe(r, target_bytes=50000, output_name="o")
        assert r == rep

    def test_rounding_helpers(self):
        assert optimize._to_fixed(0.25, 1) == 0.3  # JS toFixed rounds the exact tie up
        assert optimize._to_fixed(0.125, 2) == 0.13
        assert optimize._to_fixed(0.0000049999, 5) == 0.0
        assert optimize._js_round(2.5) == 3
        assert optimize._js_round(-2.5) == -2

    # ---- error score (layer / model output) and made-up inputs ----

    def test_metric_auto_layer_model(self):
        # the layer score ranks A < B < C < D, the model score the other way round
        r = model_report([("A", .01, .04), ("B", .02, .03), ("C", .03, .02), ("D", .04, .01)])
        moved = lambda out: sorted(k for k, v in out.items() if v == "nvfp4")
        assert moved(assign(r, 2400, 0)) == ["C", "D"]                          # auto = model
        assert moved(assign(r, 2400, 0, metric="auto")) == ["C", "D"]
        assert moved(assign(r, 2400, 0, metric="model")) == ["C", "D"]
        assert moved(assign(r, 2400, 0, metric="layer")) == ["A", "B"]
        plain = small_report([layer("A", 1000, .01, 0), layer("B", 1000, .02, 0), layer("C", 1000, .005, 0)])
        assert assign(plain, 2400, 0) == assign(plain, 2400, 0, metric="layer")   # no model_mse: auto = layer
        assert make_recipe(plain, target_bytes=2400, speed_weight=0, output_name="o")["params"]["metric"] == "layer"
        for bad in ("Model", "", 5, "both"):
            with self.assertRaises(ValueError):
                assign(r, 2400, 0, metric=bad)
            with self.assertRaises(ValueError):
                make_recipe(r, target_bytes=2400, output_name="o", metric=bad)
        assert assign(r, 2400, 0, metric=None) == assign(r, 2400, 0)

    def test_model_score_needs_model_mse_for_nvfp4_and_start_format(self):
        m = model_report([("M", .001, None), ("OK", .001, .01)])                   # M: no nvfp4 model score
        n = model_report([("N", .001, .01)]).get("layers")[0]
        del n["error"]["int8_convrot"]["model_mse"]                                # N: none for its start format (int8)
        b = model_report([("B0", .001, .01)]).get("layers")[0]                    # B0: starts at bf16, no int8 allowed
        b["allowed"] = ["bf16", "nvfp4"]
        del b["error"]["int8_convrot"]
        r = small_report(m["layers"] + [n, b])
        assert assign(r, 1, 0) == {"M": "int8_convrot", "OK": "nvfp4", "N": "int8_convrot", "B0": "nvfp4"}
        assert assign(r, 1, 0, metric="layer") == {k: "nvfp4" for k in ("M", "OK", "N", "B0")}
        assert assign(r, 1, .5) == assign(r, 1, 0)  # equal times: no speed signal
        rec = make_recipe(r, target_bytes=1, speed_weight=0, output_name="o")
        assert rec["params"]["metric"] == "model" and rec["layers"] == assign(r, 1, 0)
        # an explicit model on a report with no model_mse at all moves nothing
        plain = small_report([layer("A", 1000, .01, 0), layer("B", 1000, .02, 0)])
        assert set(assign(plain, 1, 0, metric="model").values()) == {"int8_convrot"}

    def test_made_up_inputs_never_move_unless_allowed(self):
        r = small_report([layer("A", 1000, .01, 0), layer("S", 1000, .001, 0), layer("B", 1000, .01, 0)])
        r["layers"][1]["error_source"] = "synthetic"
        assert assign(r, 1, 0) == {"A": "nvfp4", "S": "int8_convrot", "B": "nvfp4"}
        assert assign(r, 1, 0, allow_synthetic_nvfp4=False) == assign(r, 1, 0)
        assert set(assign(r, 1, 0, allow_synthetic_nvfp4=True).values()) == {"nvfp4"}
        r["layers"][1]["error_source"] = "captured"
        assert set(assign(r, 1, 0).values()) == {"nvfp4"}
        for bad in ("false", 1, None):
            with self.assertRaises(ValueError):
                assign(r, 1, 0, allow_synthetic_nvfp4=bad)

    def test_recipe_and_estimate_fields_for_the_model_score(self):
        r = model_report([("A", .01, .04), ("B", .02, .03), ("C", .03, .02), ("D", .04, .01)])
        rec = make_recipe(r, target_bytes=2400, speed_weight=0, output_name="o", allow_synthetic_nvfp4=True)
        assert rec["params"] == {"target_bytes": 2400, "speed_weight": 0.0, "metric": "model", "allow_synthetic_nvfp4": True}
        assert rec["estimate"]["sum_model_mse"] == 0.03       # C and D moved
        assert rec["estimate"]["sum_rel_mse"] == 0.07         # the layer sum is always written
        e = estimate(r, rec["layers"])
        assert e["sum_model_mse"] == 0.02 + 0.01 and e["sum_rel_mse"] == 0.03 + 0.04
        rec = make_recipe(r, target_bytes=2400, speed_weight=0, output_name="o", metric="layer")
        assert rec["params"]["metric"] == "layer" and "sum_model_mse" not in rec["estimate"]
        assert rec["estimate"]["sum_rel_mse"] == 0.03         # A and B moved
        json.dumps(rec)

    def test_old_reports_unchanged_by_the_new_rules(self):
        for seed in range(25):
            r = random_report(seed)
            total = sum(l["bytes"]["bf16"] for l in r["layers"]) + r.get("non_quantizable_bytes", 0)
            for frac in (0.6, 0.3, 0.01):
                base = assign(r, int(total * frac), .25)
                assert base == assign(r, int(total * frac), .25, metric="layer")
                assert base == assign(r, int(total * frac), .25, metric="auto", allow_synthetic_nvfp4=False)
                assert base == assign(r, int(total * frac), .25, allow_synthetic_nvfp4=True)  # nothing is made up

    def test_old_report_cannot_move_a_layer_comfyui_recognises_the_model_by(self):
        r = small_report([layer(n, 1000, .01, 5) for n in WIDTH_NAMES + NOT_WIDTH_NAMES])
        before = copy.deepcopy(r)
        want = {**{n: "int8_convrot" for n in WIDTH_NAMES}, **{n: "nvfp4" for n in NOT_WIDTH_NAMES}}
        assert assign(r, 1) == want
        rec = make_recipe(r, target_bytes=1, output_name="o")
        assert rec["layers"] == want
        assert rec["estimate"]["bytes"] == len(WIDTH_NAMES) * 1100 + len(NOT_WIDTH_NAMES) * 100
        assert r == before
        # without int8 in the report it stays as stored; nvfp4 as the only format is left alone
        l = layer(WIDTH_NAMES[0], 1000, .01, 5)
        l["allowed"] = ["nvfp4", "bf16"]
        assert assign(small_report([l]), 1) == {WIDTH_NAMES[0]: "bf16"}
        l["allowed"] = ["nvfp4"]
        assert assign(small_report([l]), 1) == {WIDTH_NAMES[0]: "nvfp4"}

    # ---- w6a8 (shared vectors with tests/dashboard_optimizer.test.js) ----

    def check(self, layers, target, want, weight=0, **kw):
        got = assign(small_report(layers), target, weight, **kw)
        assert got == dict(zip([l["name"] for l in layers], want)), (target, got)

    def test_w6a8_on_and_off_the_hull(self):
        self.check(v1_layers(), 2800, [W6, INT8, INT8])
        self.check(v1_layers(), 2400, [W6, NV, INT8])
        self.check(v1_layers(), 2300, [NV, NV, INT8])

    def test_w6a8_never_overshoots_the_mix_without_it(self):
        layers = [vlayer("A", 1000, None, 900, None, 10), vlayer("B", 1000, 950, 900, 1, 30)]
        self.check(layers, 1900, [NV, INT8])   # the search with w6a8 ends at error 11, without it at 10
        self.check(layers, 1950, [INT8, W6])

    def test_w6a8_only_layers_and_eligibility(self):
        d = vlayer("D", 1000, 800, 600, 0, 0)
        d["error_source"] = "synthetic"
        layers = [vlayer("A", 1000, 800, None, 2), vlayer("B", 1000, None, 600, None, 2),
                  vlayer("C", 1000, 800, 600, None, 12), d]  # C: w6a8 never measured
        self.check(layers, 3400, [W6, NV, INT8, INT8])
        self.check(layers, 3300, [INT8, NV, NV, INT8])
        self.check(layers, 1, [W6, NV, NV, INT8])
        self.check(layers, 1, [W6, NV, NV, NV], allow_synthetic_nvfp4=True)
        del layers[0]["bytes"]["w6a8"]  # no size either
        self.check(layers, 1, [INT8, NV, NV, INT8])

    def test_w6a8_speed_weight_gives_back(self):
        for target, want in ((2950, [NV, INT8, NV]), (2700, [NV, W6, NV])):
            r = small_report(v4_layers())
            rec = make_recipe(r, target_bytes=target, speed_weight=0.5, output_name="o")
            assert list(rec["layers"].values()) == want and rec["params"]["speed_weight"] == 0.5
        assert estimate(r, {"T": NV, "B": INT8, "C": NV})["bytes"] == 2900
        r = small_report(v4_layers())
        del r["layers"][1]["time_ms"]["w6a8"]
        rec = make_recipe(r, target_bytes=2700, speed_weight=0.5, output_name="o")
        assert list(rec["layers"].values()) == [NV, W6, NV] and rec["params"]["speed_weight"] == 0.0

    def test_w6a8_second_step_ranked_ahead_of_its_first(self):
        layers = [vlayer("A", 1000, 990, 600, 0, 0, times={"w6a8": 19, "nvfp4": 10}), vlayer("B", 1000, 800, None, 1)]
        self.check(layers, 1400, [NV, W6], weight=0.5)

    def test_w6a8_gives_back_both_steps_of_a_layer(self):
        layers = [vlayer("T", 1000, None, 900, None, 0, times={"nvfp4": 4}), vlayer("B", 1000, 800, 600, 1, 4),
                  vlayer("C", 2000, None, 1000, None, 40), vlayer("D", 1000, 800, None, 0, times={"w6a8": 4})]
        self.check(layers, 3700, [NV, INT8, NV, W6], weight=0.5)

    def test_without_w6a8_the_mix_is_what_it_was(self):
        """A digest of the recipes the optimizer made before w6a8 existed, over seeded reports."""
        out = []
        for seed in range(80):
            r = random_report(seed)
            if seed % 2:
                r = add_model_fields(r, seed)
            if seed % 4 == 0:
                r = full_timing(r, seed)
                for l in r["layers"]:
                    del l["time_ms"]["w6a8"]
            total = sum(l["bytes"]["bf16"] for l in r["layers"]) + r.get("non_quantizable_bytes", 0)
            for weight in (0, 0.25, 0.9):
                for frac in (0.6, 0.45, 0.3, 0.01):
                    out.append(make_recipe(r, target_bytes=int(total * frac), speed_weight=weight, output_name="o"))
        digest = hashlib.sha256(json.dumps(out).encode("utf-8")).hexdigest()
        assert digest == "5dc189c7d681ce29cd5cce2efc91f499b4f5212b1d130706090c8abd7dfd1b21"

    def test_w6a8_under_the_model_score(self):
        r = small_report(v1_layers())
        for l in r["layers"]:
            for e in l["error"].values():
                e["model_mse"] = e["rel_mse"]
        r["layers"][1]["error"]["w6a8"]["model_mse"] = 1  # B's w6a8 is now on the hull
        del r["layers"][0]["error"]["w6a8"]["model_mse"]
        assert assign(r, 2400, 0) == {"A": NV, "B": W6, "C": INT8}  # A: no model score for w6a8, so never w6a8

    def test_w6a8_estimate_counts_and_width_layers(self):
        e = estimate(small_report(v1_layers()), {"A": W6, "B": NV, "C": INT8})
        assert e["counts"] == {"bf16": 0, "int8_convrot": 1, "nvfp4": 1, "w6a8": 1}
        l = vlayer(WIDTH_NAMES[0], 1000, 800, 600, 1, 8)
        assert assign(small_report([l]), 1, 0) == {WIDTH_NAMES[0]: INT8}
        l["allowed"] = ["nvfp4", "w6a8"]
        assert assign(small_report([l]), 10**9, 0) == {WIDTH_NAMES[0]: NV}

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_parity_with_dashboard_w6a8(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        script = tmp_path / "run.js"
        script.write_text(NODE_SCRIPT, encoding="utf-8")
        cases = []
        for seed in range(150):
            rng = random.Random(seed + 30_000)
            report = random_report(seed)
            if seed % 2:
                report = add_model_fields(report, seed)
            report = add_w6a8(report, seed)
            if seed % 3 == 0:
                report = full_timing(report, seed)
            if seed % 10 == 0:
                for l, name in zip(report["layers"], WIDTH_NAMES + NOT_WIDTH_NAMES):
                    l["name"] = name
            total = sum(l["bytes"]["bf16"] for l in report["layers"]) + report.get("non_quantizable_bytes", 0)
            for _ in range(16):
                cases.append({"report": report, "weight": rng.choice([0, 0.25, 0.5, 0.9]),
                              "target": float(int(total * rng.choice([0.9, 0.6, 0.45, 0.4, 0.3, 0.2, 0.01]))),
                              "metric": rng.choice(["auto", "layer", "model"]), "allow_synthetic": rng.random() < .5})
        (tmp_path / "in.json").write_text(json.dumps(cases), encoding="utf-8")
        proc = subprocess.run(["node", str(script), str(ROOT / "dashboard" / "index.html"),
                               str(tmp_path / "in.json"), str(tmp_path / "out.json")],
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        js = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
        assert len(js) == len(cases)
        used_w6a8 = weighted = ahead = dropped = 0
        searches = []
        real_search = optimize._search

        def spy(cands, steps, current, target, weight):
            out = real_search(cands, steps, current, target, weight)
            searches.append((steps, out[0], weight))
            return out

        self.addCleanup(setattr, optimize, "_search", real_search)
        optimize._search = spy
        for case, j in zip(cases, js):
            kw = {"metric": case["metric"], "allow_synthetic_nvfp4": case["allow_synthetic"]}
            searches.clear()
            rec = make_recipe(case["report"], target_bytes=j["target_bytes"], speed_weight=case["weight"],
                              output_name="o", **kw)
            steps, moved, weight = searches[0]
            weighted += weight > 0
            ahead += any(s["before"] is not None and s["taken"] and s["pos"] < s["before"]["pos"] for s in steps)
            if weight > 0 and len(searches) == 2 and "w6a8" in moved.values():
                dropped += "w6a8" not in rec["layers"].values()  # the mix without w6a8 won
            assert rec["layers"] == j["assignments"], (case["weight"], case["target"], kw)
            assert list(rec["layers"]) == list(j["assignments"])
            est = estimate(case["report"], rec["layers"])
            assert (est["bytes"], est["sum_rel_mse"], est["sum_model_mse"], est["step_ms"], est["counts"]) == \
                (j["mixBytes"], j["sumRelMse"], j["sumModelMse"], j["stepMs"], j["counts"])
            assert rec["params"]["speed_weight"] == j["speed_weight"] and rec["params"]["metric"] == j["metric"]
            used_w6a8 += "w6a8" in rec["layers"].values()
        assert used_w6a8 > len(cases) // 10
        assert weighted > len(cases) // 8 and ahead > 0 and dropped > 0, (weighted, ahead, dropped)

    # ---- parity with the real dashboard script ----

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_parity_with_dashboard(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        script = tmp_path / "run.js"
        script.write_text(NODE_SCRIPT, encoding="utf-8")
        cases = []
        for seed in range(40):
            report = random_report(seed)
            total = sum(l["bytes"]["bf16"] for l in report["layers"]) + report.get("non_quantizable_bytes", 0)
            for weight in (0, 0.25, 0.5, 0.9):
                for frac in (0.9, 0.6, 0.45, 0.3, 0.01):
                    cases.append({"report": report, "weight": weight, "target": float(int(total * frac))})
        # the new rules: model scores, made-up inputs, every metric choice
        for seed in range(40):
            report = add_model_fields(random_report(seed), seed)
            total = sum(l["bytes"]["bf16"] for l in report["layers"]) + report.get("non_quantizable_bytes", 0)
            for weight in (0, 0.5):
                for frac in (0.6, 0.3, 0.01):
                    for metric in ("auto", "layer", "model"):
                        for allow in (False, True):
                            cases.append({"report": report, "weight": weight, "target": float(int(total * frac)),
                                          "metric": metric, "allow_synthetic": allow})
        # layers ComfyUI recognises a model by, in a report that still lists nvfp4 for them
        names = WIDTH_NAMES + NOT_WIDTH_NAMES
        for seed in range(20):
            report = add_model_fields(random_report(seed), seed) if seed % 2 else random_report(seed)
            for l, name in zip(report["layers"], names):
                l["name"] = name
            total = sum(l["bytes"]["bf16"] for l in report["layers"]) + report.get("non_quantizable_bytes", 0)
            for weight in (0, 0.5):
                for frac in (0.6, 0.3, 0.01):
                    cases.append({"report": report, "weight": weight, "target": float(int(total * frac))})
        cases.append({"report": generated(), "weight": 0.25, "target": 60000.0})
        cases.append({"report": generated(), "weight": 0.9, "target": 45000.0})
        cases.append({"report": generated(), "weight": 0.0, "target": 45000.0})
        (tmp_path / "in.json").write_text(json.dumps(cases), encoding="utf-8")
        proc = subprocess.run(["node", str(script), str(ROOT / "dashboard" / "index.html"),
                               str(tmp_path / "in.json"), str(tmp_path / "out.json")],
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        js = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
        assert len(js) == len(cases)
        moved_total = model_moved = synth_effect = noscore_effect = 0
        for case, j in zip(cases, js):
            kw = {"metric": case.get("metric", "auto"), "allow_synthetic_nvfp4": case.get("allow_synthetic", False)}
            if j.get("error"):
                with self.assertRaises(ValueError):
                    assign(case["report"], case["target"], case["weight"], **kw)
                continue
            target = j["target_bytes"]  # (gb * 1e9) exactly as the dashboard computed it
            got = assign(case["report"], target, case["weight"], **kw)
            assert got == j["assignments"], (case["weight"], case["target"], kw)
            assert list(got) == list(j["assignments"])
            est = estimate(case["report"], got)
            assert est["bytes"] == j["mixBytes"]
            assert est["bf16_bytes"] == j["bf16Bytes"]
            assert est["sum_rel_mse"] == j["sumRelMse"]
            assert est["sum_model_mse"] == j["sumModelMse"]
            assert est["step_ms"] == j["stepMs"]
            assert est["counts"] == j["counts"]
            rec = make_recipe(case["report"], target_bytes=target, speed_weight=case["weight"], output_name="o", **kw)
            assert rec["layers"] == j["assignments"]
            assert rec["params"]["speed_weight"] == j["speed_weight"]
            assert rec["params"]["metric"] == j["metric"]
            assert rec["params"]["allow_synthetic_nvfp4"] == kw["allow_synthetic_nvfp4"]
            assert rec["estimate"]["sum_rel_mse"] == j["sum_rel_mse5"]
            assert rec["estimate"]["step_ms"] == j["step_ms1"]
            if j["metric"] == "model":
                assert rec["estimate"]["sum_model_mse"] == j["sum_model_mse5"]
            else:
                assert "sum_model_mse" not in rec["estimate"]
            n_moved = sum(1 for v in got.values() if v == "nvfp4")
            moved_total += n_moved
            if j["metric"] == "model":
                model_moved += n_moved
            if "metric" in case and not kw["allow_synthetic_nvfp4"]:
                other = assign(case["report"], target, case["weight"], metric=kw["metric"], allow_synthetic_nvfp4=True)
                synth_effect += other != got
            if "metric" in case and j["metric"] == "model":
                noscore_effect += got != assign(case["report"], target, case["weight"], metric="layer",
                                                allow_synthetic_nvfp4=kw["allow_synthetic_nvfp4"])
        assert moved_total > 0  # the cases do exercise moves
        assert model_moved > 0 and synth_effect > 0 and noscore_effect > 0  # ... and the new rules change results


if __name__ == "__main__":
    unittest.main()
