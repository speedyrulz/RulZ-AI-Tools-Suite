"""The w6a8 format: shapes and tag, rules, numerics, the built file in ComfyUI's loader, measure and the
model-output test."""

import json
import logging
import tempfile
import unittest
from pathlib import Path

import core_helpers as H  # noqa: F401  (must be first: sets CUDA_VISIBLE_DEVICES, sys.path)
import torch

from mqo import build, formats as F, measure, pipeline, upload
from mqo import inspect_model as I
from mqo import sensitivity as S
from test_core_build import make_recipe
from test_core_sensitivity import Net, _job, _save_net

TAG = '{"format": "w6a8_int8", "group_size": 32, "convrot": true, "convrot_groupsize": 256}'


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def weight(rows, cols, seed=1):
    return (torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * 0.05).to(torch.bfloat16)


class TestW6A8Format(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()
        cls.w = weight(256, 512)
        cls.x = torch.randn(64, 512, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)

    def test_official_shapes_and_tag(self):
        self.assertEqual(F.comfy_quant_json(F.W6A8, 7168), TAG)
        self.assertEqual(len(TAG), 84)
        self.assertEqual(F.output_spec((5376, 7168), F.W6A8), [
            ("weight", torch.int8, (5376, 5376)),
            ("weight_s_rel", torch.float8_e4m3fn, (5376, 224)),
            ("weight_s_channel", torch.float32, (5376,)),
            ("comfy_quant", torch.uint8, (84,)),
        ])

    def test_allowed_shapes(self):
        name = "blocks.0.attn.proj"
        self.assertEqual(F.ALL_FORMATS, ("bf16", "int8_convrot", "w6a8", "nvfp4"))
        self.assertEqual(F.allowed_formats(name, (5376, 7168)), list(F.ALL_FORMATS))
        self.assertIn(F.W6A8, F.allowed_formats(name, (4097, 17408)))  # rows need not divide by 16
        self.assertNotIn(F.W6A8, F.allowed_formats(name, (4096, 17664)))  # too wide
        self.assertNotIn(F.W6A8, F.allowed_formats(name, (4096, 384)))  # not a multiple of 256
        self.assertNotIn(F.W6A8, F.allowed_formats(name, (63, 4096), strict=False))
        self.assertIn(F.W6A8, F.allowed_formats(name, (64, 4096), strict=False))
        self.assertEqual(F.allowed_formats("final_layer.linear", (4096, 4096)), ["bf16"])

    def test_bytes_for_equals_the_quantized_size(self):
        for shape in [(64, 256), (300, 768), (1024, 512)]:
            qw = F.quantize_weight(weight(*shape), F.W6A8)
            spec = F.output_spec(shape, F.W6A8)
            self.assertEqual([k for k, _, _ in spec], list(qw.tensors), shape)
            for (_, dtype, shp), t in zip(spec, qw.tensors.values()):
                self.assertEqual((t.dtype, tuple(t.shape)), (dtype, tuple(shp)), shape)
            self.assertEqual(F.bytes_for(shape, F.W6A8), qw.nbytes(), shape)
        big = (4096, 4096)
        self.assertLess(F.bytes_for(big, F.NVFP4), F.bytes_for(big, F.W6A8))
        self.assertLess(F.bytes_for(big, F.W6A8), F.bytes_for(big, F.INT8))

    def test_error_lies_between_int8_and_nvfp4(self):
        e = {f: rel(F.dequantize(F.quantize_weight(self.w, f)), self.w) for f in F.QUANT_FORMATS}
        self.assertLess(e[F.INT8], e[F.W6A8])
        self.assertLess(e[F.W6A8], e[F.NVFP4])
        self.assertLess(e[F.W6A8], 0.04)
        ref = self.x.float() @ self.w.float().t()
        o = {f: F.error_metrics(ref, F.emulated_linear(self.x, F.quantize_weight(self.w, f)).float())["rel_mse"]
             for f in F.QUANT_FORMATS}
        self.assertLess(o[F.INT8], o[F.W6A8])
        self.assertLess(o[F.W6A8], o[F.NVFP4])

    def test_emulated_linear_is_comfys_path(self):
        qw = F.quantize_weight(self.w, F.W6A8)
        for dtype in (torch.bfloat16, torch.float32):
            x = self.x.to(dtype)
            qt = F.to_quantized_tensor(qw, "cpu", dtype)
            with torch.inference_mode():
                ref = torch.nn.functional.linear(x, qt)
            out = F.emulated_linear(x, qw)
            self.assertEqual(out.dtype, dtype)
            self.assertTrue(torch.equal(out, ref), dtype)
        three = self.x[:10].reshape(2, 5, 512)
        self.assertEqual(tuple(F.emulated_linear(three, qw).shape), (2, 5, 256))
        # act_amax is nvfp4's: w6a8's activation scales are per row
        self.assertTrue(torch.equal(F.emulated_linear(self.x, qw, act_amax=100.0), F.emulated_linear(self.x, qw)))

    def test_quantizing_twice_gives_the_same_bytes(self):
        a, b = F.quantize_weight(self.w, F.W6A8), F.quantize_weight(self.w.clone(), F.W6A8, "cpu")
        for k, t in a.tensors.items():
            self.assertTrue(torch.equal(t.view(torch.uint8), b.tensors[k].view(torch.uint8)), k)

    def test_zero_weights_and_zero_groups_stay_finite(self):
        half = self.w.clone()
        half[:, :32] = 0  # a zero group inside rows that are not zero
        half[5] = 0
        half[6, 32:64] = 1e-7  # a group far below its row: its relative scale underflows fp8
        for w in (torch.zeros(64, 256, dtype=torch.bfloat16), half):
            qw = F.quantize_weight(w, F.W6A8)
            self.assertTrue(bool(torch.isfinite(qw.tensors["weight_s_rel"].float()).all()))
            self.assertTrue(bool(torch.isfinite(qw.tensors["weight_s_channel"]).all()))
            d = F.dequantize(qw)
            self.assertTrue(bool(torch.isfinite(d).all()))
            x = torch.randn(4, w.shape[1]).to(torch.bfloat16)
            self.assertTrue(bool(torch.isfinite(F.emulated_linear(x, qw)).all()))
        self.assertEqual(float(F.dequantize(F.quantize_weight(torch.zeros(64, 256), F.W6A8)).abs().max()), 0.0)

    def test_refuses_a_width_that_is_not_a_multiple_of_256(self):
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            F.quantize_weight(weight(64, 384), F.W6A8)

    def test_cpu_has_no_real_kernel(self):
        self.assertFalse(F.real_supported(F.W6A8))
        with self.assertRaises(RuntimeError):
            F.real_linear(self.x, F.quantize_weight(self.w, F.W6A8))

    def test_comfyui_recognises_an_sdxl_unet_with_every_allowed_layer_in_w6a8(self):
        import comfy.ops
        from comfy import model_detection
        from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel

        unet = UNetModel(image_size=32, in_channels=4, model_channels=320, out_channels=4, num_res_blocks=[2, 2, 2],
                         channel_mult=[1, 2, 4], num_classes="sequential", adm_in_channels=2816, num_head_channels=64,
                         use_spatial_transformer=True, use_linear_in_transformer=True, context_dim=2048, legacy=False,
                         transformer_depth=[0, 0, 2, 2, 10, 10], transformer_depth_middle=10,
                         transformer_depth_output=[0, 0, 0, 2, 2, 2, 10, 10, 10], dtype=torch.float16, device="meta",
                         operations=comfy.ops.manual_cast)
        sd = unet.state_dict()

        def built(also=()):
            out, n = {}, 0
            for key, t in sd.items():
                name = key.removesuffix(".weight")
                if key != name and t.ndim == 2 and (name in also or F.W6A8 in F.allowed_formats(name, tuple(t.shape))):
                    n += 1
                    for suffix, dtype, shp in F.output_spec(tuple(t.shape), F.W6A8):
                        out[f"{name}.{suffix}"] = torch.empty(shp, dtype=dtype, device="meta")
                else:
                    out[key] = t
            return out, n

        want = model_detection.detect_unet_config(sd, "")
        got, n = built()
        self.assertGreater(n, 200)
        self.assertEqual(model_detection.detect_unet_config(got, ""), want)
        self.assertEqual(type(model_detection.model_config_from_unet(got, "")).__name__, "SDXL")
        logging.disable(logging.ERROR)  # ComfyUI logs "no match" as an error
        self.addCleanup(logging.disable, logging.NOTSET)
        for name in ("label_emb.0.0", "input_blocks.4.1.transformer_blocks.0.attn2.to_k"):
            self.assertIsNone(model_detection.model_config_from_unet(built(also=(name,))[0], ""), name)

    def test_build_references_and_job_targets_take_w6a8(self):
        self.assertEqual(pipeline.reference_formats({"verify": {"references": ["w6a8", "nvfp4", "w6a8"]}}),
                         ["w6a8", "nvfp4"])
        insp = {"layers": [{"name": "a", "allowed": ["bf16", "int8_convrot", "w6a8"]},
                           {"name": "b", "allowed": ["bf16", "int8_convrot"]}]}
        r = pipeline.reference_recipe("w6a8", insp, "/x/model.safetensors", "abc")
        self.assertEqual((r["layers"], r["output_name"]), ({"a": "w6a8"}, "model_mqo_all_w6a8.safetensors"))
        plan = upload.validate_build({"build": {"targets": [{"kind": "all", "format": "w6a8"}]}})
        self.assertEqual(upload.output_name("m", plan["targets"][0]), "m_mqo_all_w6a8.safetensors")


class TestW6A8Build(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.src = cls.dir / "model.safetensors"
        cls.tensors = H.write_synthetic_model(cls.src)
        cls.layers = {
            "blocks.0.attn.qkv": "nvfp4",
            "blocks.0.attn.proj": "w6a8",  # has a bias
            "blocks.0.mlp.fc1": "w6a8",
            "blocks.0.mlp.fc2": "bf16",
        }
        cls.recipe = make_recipe(cls.src, cls.layers, default="int8_convrot")
        cls.out = cls.dir / "mixed.safetensors"
        build.build_model(cls.recipe, cls.src, cls.out, device="cpu", progress=None)
        cls.header, cls.start = I.read_header(cls.out)
        cls.infos = I.tensor_infos(cls.header)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_file_layout(self):
        i = self.infos
        p = "blocks.0.mlp.fc1"  # 1024 x 256
        self.assertEqual((i[p + ".weight"]["dtype"], i[p + ".weight"]["shape"]), ("I8", (1024, 192)))
        self.assertEqual((i[p + ".weight_s_rel"]["dtype"], i[p + ".weight_s_rel"]["shape"]), ("F8_E4M3", (1024, 8)))
        self.assertEqual((i[p + ".weight_s_channel"]["dtype"], i[p + ".weight_s_channel"]["shape"]), ("F32", (1024,)))
        self.assertNotIn(p + ".weight_scale", i)
        from safetensors import safe_open

        with safe_open(str(self.out), "pt") as f:
            self.assertEqual(bytes(f.get_tensor(p + ".comfy_quant").tolist()).decode(), TAG)
        for k, v in i.items():
            self.assertEqual(v["offsets"][0] % min(I.DTYPE_BYTES[v["dtype"]], 8), 0, k)
        # the group scales are among the large one-byte tensors at the front
        first_f32 = min(v["offsets"][0] for v in i.values() if v["dtype"] == "F32")
        self.assertLess(i[p + ".weight_s_rel"]["offsets"][0], first_f32)
        self.assertEqual(json.loads(self.header["__metadata__"]["mqo_layers"]),
                         {"bf16": 1, "int8_convrot": 8, "w6a8": 2, "nvfp4": 1})

    def test_estimate_matches_actual_size(self):
        insp = I.list_layers(self.src)
        by = {l["name"]: l for l in insp["layers"]}
        assign = build.resolve_assignments(self.recipe, insp)
        est = insp["non_quantizable_bytes"] + sum(by[n]["bytes"][f] for n, f in assign.items())
        self.assertEqual(est, self.out.stat().st_size - self.start)

    def test_building_twice_gives_the_same_file(self):
        again = self.dir / "again.safetensors"
        build.build_model(self.recipe, self.src, again, device="cpu", progress=None)
        self.assertEqual(I.file_sha256(again), I.file_sha256(self.out))
        copied = self.dir / "copied.safetensors"  # layers taken from a finished file
        build.build_model(self.recipe, self.src, copied, device="cpu", progress=None,
                          reuse={self.out: pipeline._reusable_formats(False)})
        self.assertEqual(I.file_sha256(copied), I.file_sha256(self.out))

    def test_comfy_loader_runs_the_w6a8_layers(self):
        import comfy.ops
        import comfy.utils
        from comfy_kitchen.tensor import QuantizedTensor

        sd, _ = comfy.utils.load_torch_file(str(self.out), return_metadata=True)
        self.assertEqual(comfy.utils.detect_layer_quantization(sd, ""), {"mixed_ops": True})
        ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
        for name in ("blocks.0.mlp.fc1", "blocks.0.attn.proj"):
            rows, cols = self.tensors[name + ".weight"].shape
            lin = ops.Linear(cols, rows, bias=f"{name}.bias" in sd, device="cpu")
            sub = {k[len(name) + 1:]: v for k, v in sd.items()
                   if k.startswith(name + ".") and k.count(".") == name.count(".") + 1}
            lin.load_state_dict(sub, strict=True)
            self.assertIsInstance(lin.weight.data, QuantizedTensor, name)
            self.assertEqual(lin.quant_format, "w6a8_int8")
            self.assertEqual(lin.weight.data._layout_cls, "AsymW4A8Int8Layout")
            self.assertEqual(lin.weight.data._params.group_size, 32)
            x = torch.randn(4, cols, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
            qw = F.quantize_weight(self.tensors[name + ".weight"], F.W6A8)
            with torch.inference_mode():
                y = lin(x)
            if "bias" in sub:  # the kernel adds the bias before it rounds to bf16
                ref = x.float() @ self.tensors[name + ".weight"].float().t() + sub["bias"].float()
                self.assertLess(rel(y, ref), 0.05, name)
            else:
                self.assertTrue(torch.equal(y, F.emulated_linear(x, qw)), name)

    def test_refuses_w6a8_for_a_width_layer_and_a_narrow_one(self):
        from safetensors.torch import save_file

        name = "model.diffusion_model.label_emb.0.0"
        src = self.dir / "width.safetensors"
        save_file({f"{name}.weight": weight(256, 512), "blocks.0.a.weight": weight(256, 384)}, str(src))
        insp = I.list_layers(src)
        with self.assertRaisesRegex(ValueError, "w6a8 is not allowed for .*label_emb.0.0: ComfyUI reads the width"):
            build.resolve_assignments(make_recipe(src, {name: "w6a8"}), insp)
        with self.assertRaisesRegex(ValueError, "blocks.0.a: format 'w6a8' is not allowed"):
            build.resolve_assignments(make_recipe(src, {"blocks.0.a": "w6a8"}), insp)


class TestW6A8Measure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "m.safetensors"
        H.write_synthetic_model(cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _report(self, run, formats=None):
        job = {"name": "w", "model": {"source": "local"}, "calibration": {"max_tokens_per_layer": 64},
               "measure": {"formats": formats} if formats else {}}
        out = self.dir / run
        out.mkdir()
        path = measure.run_measure(job, self.dir, {"model": self.model, "extra_files": []}, out, progress=None)
        rep = json.loads(path.read_text(encoding="utf-8"))
        H.validate_report(self, rep)
        return rep

    def test_not_measured_unless_listed(self):
        rep = self._report("default")
        self.assertEqual(rep["formats"], ["bf16", "int8_convrot", "nvfp4"])
        for l in rep["layers"]:
            self.assertNotIn("w6a8", l["allowed"])
            self.assertNotIn("w6a8", l["error"])

    def test_measured_when_listed(self):
        rep = self._report("listed", ["int8_convrot", "w6a8", "nvfp4"])
        self.assertEqual(rep["formats"], ["bf16", "int8_convrot", "w6a8", "nvfp4"])
        for l in rep["layers"]:
            self.assertEqual(l["allowed"], ["bf16", "int8_convrot", "w6a8", "nvfp4"])
            e = l["error"]
            self.assertLess(e["int8_convrot"]["rel_mse"], e["w6a8"]["rel_mse"], l["name"])
            self.assertLess(e["w6a8"]["rel_mse"], e["nvfp4"]["rel_mse"], l["name"])
            self.assertEqual(l["bytes"]["w6a8"], F.bytes_for(l["shape"], F.W6A8))
        self.assertTrue(any(n.startswith("w6a8 error measured with CPU") for n in rep["notes"]))


class TestW6A8ModelOutput(unittest.TestCase):
    NO, ALL = ["bf16", "int8_convrot", "nvfp4"], ["bf16", "int8_convrot", "w6a8", "nvfp4"]
    FMTS = ["int8_convrot", "w6a8", "nvfp4"]

    def test_default_formats_leave_w6a8_out(self):
        self.assertEqual(S.validate_config(_job({}))["formats"], ["int8_convrot", "nvfp4"])
        self.assertEqual(S.validate_config(_job({}, formats=self.FMTS))["formats"], self.FMTS)

    def test_a_layer_without_w6a8_does_not_hold_its_group_back(self):
        layers = [{"name": n, "allowed": a} for n, a in (
            ("b.0.attn.q", self.ALL), ("b.0.attn.o", self.NO), ("b.0.mlp.fc1", self.NO), ("b.0.mlp.fc2", self.NO),
            ("b.0.x.a", ["bf16", "int8_convrot", "w6a8"]), ("b.0.x.b", ["bf16", "int8_convrot"]))]
        targets = {"b.0.attn": ["b.0.attn.q", "b.0.attn.o"], "b.0.mlp": ["b.0.mlp.fc1", "b.0.mlp.fc2"],
                   "b.0.x": ["b.0.x.a", "b.0.x.b"]}
        got = S.target_layers(layers, targets, self.FMTS)
        self.assertEqual(got["b.0.attn"], {"int8_convrot": targets["b.0.attn"], "w6a8": ["b.0.attn.q"],
                                           "nvfp4": targets["b.0.attn"]})
        self.assertEqual(list(got["b.0.mlp"]), ["int8_convrot", "nvfp4"])  # no layer takes w6a8
        self.assertEqual(got["b.0.x"], {"int8_convrot": targets["b.0.x"], "w6a8": ["b.0.x.a"]})  # nvfp4 as before

    def test_the_score_is_shared_over_the_w6a8_layers_only(self):
        def layer(name, **mse):
            return {"name": name, "error": {"bf16": {"rel_mse": 0.0}, **{f: {"rel_mse": v} for f, v in mse.items()}}}

        report = [layer("b.0.attn.q", int8_convrot=1e-4, w6a8=1e-3), layer("b.0.attn.o", int8_convrot=3e-4)]
        sens = {"formats": ["int8_convrot", "w6a8"], "steps": [0], "parts": ["output"], "groups": [
            {"name": "b.0.attn", "layers": ["b.0.attn.q", "b.0.attn.o"], "status": "measured",
             "raw": {"int8_convrot": [[0, 0, [0.02]]], "w6a8": [[0, 0, [0.1]]]}}]}
        layers, _ = S.merge_into_report(report, sens)
        by = {l["name"]: l for l in layers}
        self.assertAlmostEqual(by["b.0.attn.q"]["error"]["w6a8"]["model_mse"], 0.01, places=9)
        self.assertNotIn("w6a8", by["b.0.attn.o"]["error"])
        self.assertAlmostEqual(by["b.0.attn.o"]["error"]["int8_convrot"]["model_mse"], 0.0003, places=9)
        self.assertEqual(by["b.0.attn.o"]["model_status"], "measured")

    def _run(self, net, held, formats, tag):
        """One evaluated step of a real SensitivityTest; ``held`` layers do not allow w6a8."""
        import types
        from unittest import mock

        import comfy.model_base as mb
        from safetensors import safe_open

        from mqo import calibrate as C

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"{tag}.safetensors"
            _save_net(net, path)
            layers = [dict(l, allowed=[f for f in l["allowed"] if not (l["name"] in held and f == "w6a8")])
                      for l in I.quantizable(I.list_layers(path))]
            cfg = {"enabled": True, "granularity": "group", "steps": 1, "runs": 1, "formats": formats}
            with mock.patch.object(mb.BaseModel, "apply_model", lambda self, x, t, *a, **k: self.diffusion_model(x)):
                C.Probe.install()
                try:
                    test = S.SensitivityTest(cfg, layers, 2, Path(d))
                    model = types.SimpleNamespace(diffusion_model=net, latent_shapes=None)
                    x = torch.randn(1, 6, 256, generator=torch.Generator().manual_seed(1))
                    with safe_open(str(path), framework="pt", device="cpu") as sf:
                        test.sf, test.keys = sf, set(sf.keys())
                        C.Probe.sensitivity = test
                        test.begin_run(0, 1, "p")
                        with torch.inference_mode():
                            mb.BaseModel.apply_model(model, x, torch.tensor([1.0]), transformer_options={
                                "cond_or_uncond": [0], "sample_sigmas": torch.tensor([1.0, 0.5, 0.0])})
                finally:
                    C.Probe.sensitivity = None
                    C.Probe.uninstall()
            return {g["name"]: g for g in test.summary()["groups"]}

    def test_real_run_quantizes_only_the_w6a8_layers(self):
        held = {"blocks.0.mlp.fc1", "blocks.0.attn.qkv"}
        got = self._run(Net(), held, ["int8_convrot", "w6a8"], "held")
        fc2_only = self._run(Net(), {"blocks.0.mlp.fc1"}, ["w6a8"], "fc2")["blocks.0.mlp"]["w6a8"]["rel_l2"]
        self.assertEqual(got["blocks.0.mlp"]["w6a8"]["rel_l2"], fc2_only)
        self.assertIn("int8_convrot", got["blocks.0.mlp"])
        attn = got["blocks.0.attn"]  # its only layer does not allow w6a8: not tested in it, not failed
        self.assertEqual(attn["status"], "measured")
        self.assertNotIn("w6a8", attn)
        self.assertLess(got["blocks.1.attn"]["int8_convrot"]["rel_l2"], got["blocks.1.attn"]["w6a8"]["rel_l2"])

    def test_w6a8_alone_and_no_layer_takes_it(self):
        # nothing to test for that target: it gets the status a target with no testable format always had
        got = self._run(Net(), {"blocks.0.attn.qkv"}, ["w6a8"], "alone")
        self.assertEqual(got["blocks.0.attn"]["status"], "failed")
        self.assertEqual(got["blocks.0.mlp"]["status"], "measured")

    def test_uncalled_w6a8_layers_do_not_stop_the_other_formats(self):
        # block 1's fc2 never goes through its module; only it takes w6a8, which is tried first
        got = self._run(Net(fused=True), {"blocks.1.mlp.fc1"}, ["w6a8", "int8_convrot"], "fused")
        g = got["blocks.1.mlp"]
        self.assertEqual(g["status"], "measured")
        self.assertIn("int8_convrot", g)
        self.assertNotIn("w6a8", g)


if __name__ == "__main__":
    unittest.main()
