import json
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
