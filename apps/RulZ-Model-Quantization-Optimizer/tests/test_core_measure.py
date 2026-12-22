import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import core_helpers as H  # noqa: F401
import torch

from mqo import formats as F
from mqo import inspect_model as I
from mqo import measure


class TestMeasure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "m.safetensors"
        cls.tensors = H.write_synthetic_model(cls.model)
        cls.insp = I.list_layers(cls.model)
        cls.layers = I.quantizable(cls.insp)
        cls.job = {
            "schema": "mqo/1", "kind": "job", "name": "synthetic-job", "target": "local",
            "model": {"source": "local"},
            "calibration": {"max_tokens_per_layer": 64},
            "measure": {"formats": ["int8_convrot", "nvfp4"], "benchmark": False, "bench_iters": 2},
        }

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _fake_calibration(self, out: Path, skip=(), **meta_extra):
        """Write shards and meta.json the way calibrate does, from random 'activations'."""
        cal = out / "calibration"
        (cal / "shards").mkdir(parents=True)
        g = torch.Generator().manual_seed(7)
        layers = {}
        for i, l in enumerate(self.layers):
            in_f = l["shape"][1]
            if l["name"] in skip:  # hooked but never called: present in meta without a shard
                layers[l["name"]] = {"file": None, "rows": 0, "in_features": in_f, "calls": 0,
                                     "calls_per_step": 0, "tokens_per_call": 0}
                continue
            x = (torch.randn(48, in_f, generator=g) * 2.0).to(torch.bfloat16)
            # 3 calls of 16 rows each; each call's full amax is 1.5x what the sampled rows show
            call = torch.arange(48) // 16
            am = torch.stack([x[call == c].float().abs().amax() * 1.5 for c in range(3)])[call]
            torch.save({"name": l["name"], "x": x, "bucket": torch.zeros(48, dtype=torch.int16),
                        "call": call, "amax": am}, cal / "shards" / f"{i:04d}.pt")
            layers[l["name"]] = {"file": f"shards/{i:04d}.pt", "rows": 48, "in_features": in_f, "calls": 8,
                                 "calls_per_step": 2, "tokens_per_call": 200}
        (cal / "meta.json").write_text(json.dumps({
            "schema": "mqo/1", "kind": "calibration", "baseline_step_ms": 123.4, "layers": layers, "notes": ["from test"],
            **meta_extra,
        }), encoding="utf-8")

    def test_report_is_contract_valid(self):
        out = self.dir / "run1"
        out.mkdir()
        self._fake_calibration(out)
        path = measure.run_measure(self.job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None)
        self.assertEqual(path, out / "report.json")
        rep = json.loads(path.read_text(encoding="utf-8"))
        H.validate_report(self, rep)
        self.assertEqual(rep["job_name"], "synthetic-job")
        self.assertEqual(rep["formats"], ["bf16", "int8_convrot", "nvfp4"])
        self.assertEqual(len(rep["layers"]), 12)
        self.assertEqual(rep["model"]["sha256"], I.file_sha256(self.model))
        self.assertEqual(rep["model"]["total_params"], self.insp["total_params"])
        self.assertEqual(rep["non_quantizable_bytes"], self.insp["non_quantizable_bytes"])
        self.assertIsNone(rep["baseline_step_ms"])  # benchmark off
        self.assertIsNone(rep["layers"][0]["time_ms"])
        self.assertEqual(rep["run"]["gpu"], None)
        self.assertTrue(any("emulation" in n for n in rep["notes"]))
        for l in rep["layers"]:
            self.assertEqual(l["calls_per_step"], 2)
            self.assertEqual(l["error_source"], "captured")
            e8, e4 = l["error"]["int8_convrot"], l["error"]["nvfp4"]
            self.assertLess(e8["rel_mse"], e4["rel_mse"])
            self.assertLess(e8["rel_mse"], 5e-3)
            self.assertGreater(e4["rel_mse"], 1e-3)
            self.assertGreater(e8["cosine"], 0.99)
            self.assertGreater(e4["cosine"], 0.95)
            self.assertEqual(l["bytes"]["int8_convrot"], F.bytes_for(l["shape"], "int8_convrot"))
        # the whole file survives a JSON round trip (no NaN/inf)
        json.loads(json.dumps(rep, allow_nan=False))

    def _report(self, name, benchmark, **meta_extra):
        out = self.dir / name
        out.mkdir()
        self._fake_calibration(out, **meta_extra)
        job = dict(self.job, measure=dict(self.job["measure"], benchmark=benchmark))
        path = measure.run_measure(job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None)
        rep = json.loads(path.read_text(encoding="utf-8"))
        H.validate_report(self, rep)
        return rep

    def test_offloaded_baseline_is_reported_with_a_note(self):
        rep = self._report("off1", True, baseline_offloaded_bytes=6_000_000_000, baseline_model_bytes=18_000_000_000)
        self.assertEqual(rep["baseline_step_ms"], 123.4)
        self.assertEqual(rep["baseline_offloaded_bytes"], 6_000_000_000)
        note = [n for n in rep["notes"] if "RAM and VRAM" in n]
        self.assertEqual(len(note), 1, rep["notes"])
        self.assertIn("pessimistic", note[0])
        self.assertIn("not resident", note[0])

    def test_no_note_when_nothing_or_little_is_offloaded(self):
        rep = self._report("off2", True, baseline_offloaded_bytes=0, baseline_model_bytes=18_000_000_000)
        self.assertEqual(rep["baseline_offloaded_bytes"], 0)
        self.assertFalse(any("RAM and VRAM" in n for n in rep["notes"]))
        rep = self._report("off3", True, baseline_offloaded_bytes=100_000_000, baseline_model_bytes=18_000_000_000)
        self.assertEqual(rep["baseline_offloaded_bytes"], 100_000_000)  # 0.6%: recorded, but not worth a note
        self.assertFalse(any("RAM and VRAM" in n for n in rep["notes"]))

    def test_offloaded_is_null_when_unknown_not_benchmarked_or_no_baseline(self):
        rep = self._report("off4", True, baseline_offloaded_bytes=None)
        self.assertIsNone(rep["baseline_offloaded_bytes"])
        rep = self._report("off5", False, baseline_offloaded_bytes=6_000_000_000, baseline_model_bytes=18_000_000_000)
        self.assertIsNone(rep["baseline_step_ms"])
        self.assertIsNone(rep["baseline_offloaded_bytes"])
        self.assertFalse(any("RAM and VRAM" in n for n in rep["notes"]))
        rep = self._report("off6", True, baseline_step_ms=None, baseline_offloaded_bytes=6_000_000_000,
                           baseline_model_bytes=18_000_000_000)
        self.assertIsNone(rep["baseline_step_ms"])
        self.assertIsNone(rep["baseline_offloaded_bytes"])

    def test_old_meta_without_the_field_still_works(self):
        rep = self._report("off7", True)  # _fake_calibration writes the old meta shape
        self.assertEqual(rep["baseline_step_ms"], 123.4)
        self.assertIsNone(rep["baseline_offloaded_bytes"])
        self.assertFalse(any("RAM and VRAM" in n for n in rep["notes"]))

    def test_error_equals_manual_computation(self):
        out = self.dir / "run2"
        out.mkdir()
        self._fake_calibration(out)
        rep = json.loads(measure.run_measure(self.job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        l = rep["layers"][0]
        w = self.tensors[l["name"] + ".weight"]
        shard = torch.load(out / "calibration" / "shards" / "0000.pt", weights_only=True)
        x = shard["x"]
        b = self.tensors[l["name"] + ".bias"].float()  # this layer has a bias: it is part of both outputs
        ref = x.float() @ w.float().t() + b
        m = F.error_metrics(ref, F.emulated_linear(x, F.quantize_weight(w, F.INT8)).float() + b)
        self.assertAlmostEqual(l["error"]["int8_convrot"]["rel_mse"], m["rel_mse"], places=8)

    def test_missing_calibration_uses_synthetic_inputs_and_says_so(self):
        out = self.dir / "run3"
        out.mkdir()
        rep = json.loads(measure.run_measure(self.job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        H.validate_report(self, rep)
        self.assertTrue(all(l["error_source"] == "synthetic" for l in rep["layers"]))
        self.assertTrue(any("synthetic" in n for n in rep["notes"]))

    def test_layer_without_capture_is_flagged(self):
        out = self.dir / "run4"
        out.mkdir()
        skip = (self.layers[3]["name"],)
        self._fake_calibration(out, skip=skip)
        rep = json.loads(measure.run_measure(self.job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        by = {l["name"]: l for l in rep["layers"]}
        self.assertEqual(by[skip[0]]["error_source"], "synthetic")
        self.assertEqual(by[self.layers[0]["name"]]["error_source"], "captured")

    def test_bias_is_added_to_reference_and_quantized_outputs(self):
        out = self.dir / "run_bias"
        out.mkdir()
        self._fake_calibration(out)
        rep = json.loads(measure.run_measure(self.job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        l = next(x for x in rep["layers"] if x["name"] == "blocks.0.attn.qkv")  # has a bias
        w, b = self.tensors["blocks.0.attn.qkv.weight"], self.tensors["blocks.0.attn.qkv.bias"].float()
        i = [x["name"] for x in self.layers].index("blocks.0.attn.qkv")
        sh = torch.load(out / "calibration" / "shards" / f"{i:04d}.pt", weights_only=True)
        x = sh["x"]
        ref = x.float() @ w.float().t() + b
        o = F.emulated_linear(x, F.quantize_weight(w, F.INT8)).float() + b
        m = F.error_metrics(ref, o)
        self.assertAlmostEqual(l["error"]["int8_convrot"]["rel_mse"], m["rel_mse"], places=8)
        # and differs from the bias-free number
        nb = F.error_metrics(x.float() @ w.float().t(), F.emulated_linear(x, F.quantize_weight(w, F.INT8)).float())
        self.assertNotAlmostEqual(nb["rel_mse"], m["rel_mse"], places=8)

    def test_nvfp4_uses_per_call_full_amax(self):
        out = self.dir / "run_amax"
        out.mkdir()
        self._fake_calibration(out)
        rep = json.loads(measure.run_measure(self.job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        name = "blocks.0.mlp.fc1"  # no bias
        l = next(x for x in rep["layers"] if x["name"] == name)
        i = [x["name"] for x in self.layers].index(name)
        sh = torch.load(out / "calibration" / "shards" / f"{i:04d}.pt", weights_only=True)
        w = self.tensors[name + ".weight"]
        qw = F.quantize_weight(w, F.NVFP4)
        x, call, amax = sh["x"], sh["call"], sh["amax"]
        o = torch.empty(48, w.shape[0])
        for c in range(3):
            idx = (call == c).nonzero().flatten()
            o[idx] = F.emulated_linear(x[idx], qw, act_amax=float(amax[idx[0]])).float()
        m = F.error_metrics(x.float() @ w.float().t(), o)
        self.assertAlmostEqual(l["error"]["nvfp4"]["rel_mse"], m["rel_mse"], places=8)
        # ignoring the call amax (scale from the subsample) gives a different number
        plain = F.error_metrics(x.float() @ w.float().t(), F.emulated_linear(x, qw).float())
        self.assertNotAlmostEqual(plain["rel_mse"], m["rel_mse"], places=9)

    def test_layers_calibration_never_hooked_are_not_offered_quantized(self):
        out = self.dir / "run_unhooked"
        out.mkdir()
        self._fake_calibration(out)
        meta_p = out / "calibration" / "meta.json"
        meta = json.loads(meta_p.read_text())
        dropped = self.layers[0]["name"]
        meta["layers"].pop(dropped)
        meta["coverage"] = {"matched": 11, "total": 12, "fraction": 11 / 12}
        meta_p.write_text(json.dumps(meta))
        rep = json.loads(measure.run_measure(self.job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        self.assertNotIn(dropped, [l["name"] for l in rep["layers"]])
        self.assertEqual(rep["calibration_coverage"]["matched"], 11)
        self.assertEqual(rep["non_quantizable_bytes"], self.insp["non_quantizable_bytes"] + self.layers[0]["bytes"]["bf16"])

    def test_only_requested_formats_reported(self):
        out = self.dir / "run5"
        out.mkdir()
        job = dict(self.job, measure={"formats": ["int8_convrot"], "benchmark": False})
        rep = json.loads(measure.run_measure(job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        H.validate_report(self, rep)
        self.assertEqual(rep["formats"], ["bf16", "int8_convrot"])
        self.assertTrue(all(l["allowed"] == ["bf16", "int8_convrot"] for l in rep["layers"]))

    def test_benchmark_without_cuda_is_null(self):
        out = self.dir / "run6"
        out.mkdir()
        job = dict(self.job, measure={"formats": ["int8_convrot"], "benchmark": True, "bench_iters": 2})
        rep = json.loads(measure.run_measure(job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        self.assertTrue(all(l["time_ms"] is None for l in rep["layers"]))
        self.assertTrue(any("no CUDA" in n for n in rep["notes"]))

    def test_protected_layers_are_not_in_report(self):
        out = self.dir / "run7"
        out.mkdir()
        rep = json.loads(measure.run_measure(self.job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None).read_text())
        names = {l["name"] for l in rep["layers"]}
        self.assertNotIn("final_layer.linear", names)
        self.assertNotIn("img_in", names)


class TestNonFinite(unittest.TestCase):
    """A model that gives NaN or infinity still ends in a report that is valid JSON, with no made-up score."""

    def run_with(self, bad_reference=(), bad_int8=()):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        tensors = H.synthetic_tensors()
        for name in bad_reference:
            tensors[name + ".weight"][0, 0] = float("nan")
        from safetensors.torch import save_file

        save_file(tensors, str(d / "m.safetensors"))
        (d / "calibration").mkdir()
        job = {"name": "nan", "calibration": {"max_tokens_per_layer": 8}, "measure": {"formats": ["int8_convrot", "nvfp4"]}}
        bad_shape = {tuple(tensors[n + ".weight"].shape) for n in bad_int8}

        def output(x, qw, *a):  # stands in for the quantized kernel, which needs ComfyUI
            fmt, w = qw
            out = x.float() @ w.float().t() * 1.01
            if fmt == "int8_convrot" and tuple(w.shape) in bad_shape:
                out[0, 0] = float("inf")
            return out

        with mock.patch.object(measure.comfy_env, "ensure"), \
                mock.patch.object(measure.comfy_env, "torch_device", return_value=torch.device("cpu")), \
                mock.patch.object(measure.formats, "quantize_weight", lambda w, fmt, dev=None: (fmt, w)), \
                mock.patch.object(measure, "_quantized_output", output):
            path = measure.run_measure(job, d, {"model": d / "m.safetensors", "extra_files": []}, d, progress=None)

        def refuse(word):
            raise AssertionError(f"{word} is not valid JSON")

        rep = json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)
        return rep, {l["name"]: l for l in rep["layers"]}

    def test_layer_with_nan_weights_or_inputs_stays_at_bf16_and_is_named(self):
        name = "blocks.0.attn.qkv"
        rep, layers = self.run_with(bad_reference=[name])
        self.assertEqual(layers[name]["allowed"], ["bf16"])
        self.assertEqual(list(layers[name]["error"]), ["bf16"])
        self.assertEqual(list(layers[name]["bytes"]), ["bf16"])
        note = [n for n in rep["notes"] if "NaN" in n]
        self.assertEqual(len(note), 1, rep["notes"])
        self.assertIn(f"1 of {len(layers)} layers", note[0])
        self.assertIn(name, note[0])
        self.assertEqual(layers["blocks.1.attn.qkv"]["allowed"], ["bf16", "int8_convrot", "nvfp4"])

    def test_format_that_overflows_is_not_offered_for_that_layer(self):
        name = "blocks.0.mlp.fc1"
        rep, layers = self.run_with(bad_int8=[name])
        self.assertNotIn("int8_convrot", layers[name]["allowed"])
        self.assertNotIn("int8_convrot", layers[name]["error"])
        self.assertTrue(any("int8_convrot gave NaN" in n and name in n for n in rep["notes"]), rep["notes"])

    def test_healthy_model_has_no_such_note(self):
        rep, _ = self.run_with()
        self.assertFalse([n for n in rep["notes"] if "NaN" in n])

    def test_nan_is_never_a_perfect_cosine(self):
        r = torch.ones(2, 2)
        for a, b in ((r, r * float("nan")), (r * float("nan"), r), (r, r * float("inf"))):
            m = F.error_metrics(a, b)
            self.assertNotEqual(m["cosine"], 1.0)
            self.assertNotEqual(m["rel_mse"], 0.0)

if __name__ == "__main__":
    unittest.main()
