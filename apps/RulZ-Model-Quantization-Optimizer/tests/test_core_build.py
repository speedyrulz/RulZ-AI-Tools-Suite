import json
import os
import tempfile
import unittest
from pathlib import Path

import core_helpers as H  # noqa: F401
import torch

from mqo import build, formats as F
from mqo import inspect_model as I

EXAMPLES = Path(H.COMFY_ROOT) / "models" / "diffusion_models"
INT8_EXAMPLE = EXAMPLES / "qwen_image_2.1_int8_convrot.safetensors"
NVFP4_EXAMPLE = EXAMPLES / "PAN2_nvfp4.safetensors"

DT = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int8: "I8", torch.uint8: "U8",
      torch.float8_e4m3fn: "F8_E4M3"}


def make_recipe(path, layers, default="bf16", sha=None):
    return {
        "schema": "mqo/1", "kind": "recipe",
        "model": {"name": Path(path).name, "sha256": sha or I.file_sha256(path)},
        "mode": "manual", "params": {}, "default_format": default, "layers": layers,
        "output_name": "out_mqo_mix.safetensors",
    }


class TestBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.src = cls.dir / "model.safetensors"
        cls.tensors = H.write_synthetic_model(cls.src)
        cls.layers = {
            "blocks.0.attn.qkv": "nvfp4",
            "blocks.0.attn.proj": "int8_convrot",
            "blocks.1.mlp.fc1": "nvfp4",
        }
        cls.recipe = make_recipe(cls.src, cls.layers, default="int8_convrot")
        cls.out = cls.dir / "mixed.safetensors"
        cls.summary = build.build_model(cls.recipe, cls.src, cls.out, device="cpu", progress=None)
        cls.header, cls.start = I.read_header(cls.out)
        cls.infos = I.tensor_infos(cls.header)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_summary(self):
        self.assertEqual(self.summary["layers"], {"nvfp4": 2, "int8_convrot": 10})
        self.assertEqual(self.summary["quantized_layers"], 12)
        self.assertEqual(self.summary["bytes"], self.out.stat().st_size)
        self.assertLess(self.out.stat().st_size, self.src.stat().st_size)

    def test_header_layout_matches_comfy_files(self):
        i = self.infos
        # int8 layer: weight I8 [r,c], weight_scale F32 [r,1], comfy_quant U8 (JSON)
        self.assertEqual((i["blocks.0.attn.proj.weight"]["dtype"], i["blocks.0.attn.proj.weight"]["shape"]), ("I8", (256, 768)))
        self.assertEqual((i["blocks.0.attn.proj.weight_scale"]["dtype"], i["blocks.0.attn.proj.weight_scale"]["shape"]), ("F32", (256, 1)))
        self.assertEqual(i["blocks.0.attn.proj.comfy_quant"]["dtype"], "U8")
        # nvfp4 layer: weight U8 [r,c/2], weight_scale F8_E4M3 [r,c/16], weight_scale_2 F32 [], comfy_quant U8 [19]
        self.assertEqual((i["blocks.0.attn.qkv.weight"]["dtype"], i["blocks.0.attn.qkv.weight"]["shape"]), ("U8", (768, 128)))
        self.assertEqual((i["blocks.0.attn.qkv.weight_scale"]["dtype"], i["blocks.0.attn.qkv.weight_scale"]["shape"]), ("F8_E4M3", (768, 16)))
        self.assertEqual((i["blocks.0.attn.qkv.weight_scale_2"]["dtype"], i["blocks.0.attn.qkv.weight_scale_2"]["shape"]), ("F32", ()))
        self.assertEqual((i["blocks.0.attn.qkv.comfy_quant"]["dtype"], i["blocks.0.attn.qkv.comfy_quant"]["shape"]), ("U8", (19,)))
        # untouched things keep their keys and dtypes
        self.assertEqual(i["blocks.0.attn.qkv.bias"]["dtype"], "BF16")
        self.assertEqual(i["final_layer.linear.weight"]["dtype"], "BF16")
        self.assertNotIn("final_layer.linear.comfy_quant", i)
        self.assertNotIn("blocks.0.norm1.comfy_quant", i)
        self.assertEqual(set(i) - {k for k in i if k.endswith((".comfy_quant", ".weight_scale", ".weight_scale_2"))},
                         set(self.tensors))

    @unittest.skipUnless(INT8_EXAMPLE.is_file() and NVFP4_EXAMPLE.is_file(), "example files not present")
    def test_layout_equals_real_example_files(self):
        def layer_spec(path, layer):
            h, _ = I.read_header(path)
            inf = I.tensor_infos(h)
            return {k[len(layer) + 1:]: (v["dtype"], v["shape"]) for k, v in inf.items()
                    if k.startswith(layer + ".") and k.count(".") == layer.count(".") + 1 and not k.endswith(".bias")}

        ex8 = layer_spec(INT8_EXAMPLE, "transformer_blocks.0.attn.to_k")
        mine8 = {s: (DT[d], tuple(sh)) for s, d, sh in F.output_spec((4096, 4096), F.INT8)}
        self.assertEqual(mine8, ex8)
        ex4 = layer_spec(NVFP4_EXAMPLE, "transformer_blocks.0.attn.to_k")
        mine4 = {s: (DT[d], tuple(sh)) for s, d, sh in F.output_spec((4096, 4096), F.NVFP4)}
        self.assertEqual(mine4, ex4)
        # the int8 example's metadata is a plain {"format": "pt"}; ours keeps that plus mqo_* keys
        h, _ = I.read_header(INT8_EXAMPLE)
        self.assertEqual(h["__metadata__"], {"format": "pt"})
        self.assertEqual(self.header["__metadata__"]["format"], "pt")

    def test_comfy_quant_json_on_disk(self):
        from safetensors import safe_open

        with safe_open(str(self.out), "pt") as f:
            a = bytes(f.get_tensor("blocks.0.attn.proj.comfy_quant").tolist()).decode()
            b = bytes(f.get_tensor("blocks.0.attn.qkv.comfy_quant").tolist()).decode()
            c = bytes(f.get_tensor("blocks.0.mlp.fc2.comfy_quant").tolist()).decode()  # in=1024 -> 256
        self.assertEqual(json.loads(a), {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256})
        self.assertEqual(json.loads(b), {"format": "nvfp4"})
        self.assertEqual(json.loads(c)["convrot_groupsize"], 256)

    def test_metadata(self):
        m = self.header["__metadata__"]
        self.assertEqual(m["note"], "synthetic")  # source metadata kept
        self.assertEqual(m["mqo_model_sha256"], I.file_sha256(self.src))
        self.assertEqual(json.loads(m["mqo_layers"]), {"bf16": 0, "int8_convrot": 10, "nvfp4": 2})

    def test_untouched_tensors_byte_identical_and_aligned(self):
        from safetensors import safe_open

        with safe_open(str(self.out), "pt") as a, safe_open(str(self.src), "pt") as b:
            for k in ("blocks.0.attn.qkv.bias", "final_layer.linear.weight", "img_in.weight",
                      "token_embedding.weight", "scale_shift_table", "blocks.10.norm1.weight"):
                self.assertTrue(torch.equal(a.get_tensor(k), b.get_tensor(k)), k)
        for k, v in self.infos.items():
            self.assertEqual(v["offsets"][0] % min(I.DTYPE_BYTES[v["dtype"]], 8), 0, k)
        # offsets are contiguous and cover the data
        spans = sorted(v["offsets"] for v in self.infos.values())
        self.assertEqual(spans[0][0], 0)
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            self.assertEqual(a1, b0)
        self.assertEqual(self.start + spans[-1][1], self.out.stat().st_size)

    def test_dequantized_weights_close_to_source(self):
        from safetensors import safe_open

        with safe_open(str(self.out), "pt") as f:
            for name, fmt, tol in (("blocks.0.attn.proj", F.INT8, 0.02), ("blocks.0.attn.qkv", F.NVFP4, 0.25)):
                t = {s: f.get_tensor(f"{name}.{s}") for s in ("weight", "weight_scale", "weight_scale_2", "comfy_quant")
                     if f"{name}.{s}" in f.keys()}
                shape = tuple(self.tensors[name + ".weight"].shape)
                qw = F.QWeight(fmt, shape, t, F.rotation_for(shape[1]) if fmt == F.INT8 else 0)
                w = F.dequantize(qw)
                src = self.tensors[name + ".weight"].float()
                self.assertLess(float((w - src).norm() / src.norm()), tol, name)

    def test_streamed_tensors_equal_direct_quantization(self):
        from safetensors import safe_open

        with safe_open(str(self.out), "pt") as f:
            qw = F.quantize_weight(self.tensors["blocks.1.mlp.fc1.weight"], F.NVFP4)
            for s, t in qw.tensors.items():
                got = f.get_tensor(f"blocks.1.mlp.fc1.{s}")
                self.assertEqual(got.dtype, t.dtype)
                self.assertTrue(torch.equal(got.view(torch.uint8), t.view(torch.uint8)) if t.dim() else got.item() == t.item(), s)

    def test_comfy_loader_reconstructs_quantized_layers(self):
        """ComfyUI's own loading path (comfy.utils + comfy.ops mixed precision) on the CPU."""
        import comfy.ops
        import comfy.utils
        from comfy_kitchen.tensor import QuantizedTensor

        sd, meta = comfy.utils.load_torch_file(str(self.out), return_metadata=True)
        self.assertEqual(comfy.utils.detect_layer_quantization(sd, ""), {"mixed_ops": True})
        ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
        for name, fmt, layout in (("blocks.0.attn.proj", F.INT8, "TensorWiseINT8Layout"),
                                  ("blocks.0.attn.qkv", F.NVFP4, "TensorCoreNVFP4Layout"),
                                  ("blocks.10.mlp.fc2", F.INT8, "TensorWiseINT8Layout")):
            rows, cols = self.tensors[name + ".weight"].shape
            lin = ops.Linear(cols, rows, bias=f"{name}.bias" in sd, device="cpu")
            sub = {k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".") and k.count(".") == name.count(".") + 1}
            lin.load_state_dict(sub, strict=True)
            self.assertIsInstance(lin.weight.data, QuantizedTensor, name)
            self.assertEqual(lin.quant_format, F.COMFY_FORMAT_KEY[fmt])
            self.assertEqual(lin.weight.data._layout_cls, layout)
            self.assertEqual(tuple(lin.weight.data.shape), (rows, cols))
            deq = lin.weight.data.dequantize().float()
            src = self.tensors[name + ".weight"].float()
            self.assertLess(float((deq - src).norm() / src.norm()), 0.25)
            if fmt == F.INT8:
                # int8 runs on the CPU through comfy_kitchen's eager kernel: a full forward works
                x = torch.randn(4, cols).to(torch.bfloat16)
                with torch.inference_mode():
                    y = lin(x)
                ref = x.float() @ src.t()
                self.assertGreater(float(torch.nn.functional.cosine_similarity(y.float().flatten(), (ref + (sub["bias"].float() if "bias" in sub else 0)).flatten(), dim=0)), 0.99)
        # an untouched layer stays a plain tensor
        self.assertEqual(sd["final_layer.linear.weight"].dtype, torch.bfloat16)

    def test_the_source_model_is_never_the_output(self):
        before = I.file_sha256(self.src)
        (self.dir / "sub").mkdir(exist_ok=True)
        for out in (self.src, self.dir / "sub" / ".." / self.src.name):
            with self.subTest(out=out), self.assertRaisesRegex(ValueError, "is the source model itself"):
                build.build_model(self.recipe, self.src, out, device="cpu", progress=None)
        self.assertEqual(I.file_sha256(self.src), before)

    def test_a_recipe_file_that_holds_no_recipe(self):
        path = self.dir / "not_a_recipe.json"
        for text in ("[]", "3", "null", '{"kind": "report"}'):
            path.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "not a recipe.json"):
                build.load_recipe(path)

    def test_refuses_wrong_sha(self):
        bad = make_recipe(self.src, {}, sha="0" * 64)
        with self.assertRaisesRegex(ValueError, "sha256"):
            build.build_model(bad, self.src, self.dir / "bad.safetensors", progress=None)
        self.assertFalse((self.dir / "bad.safetensors").exists())

    def test_refuses_disallowed_format_and_unknown_layer(self):
        with self.assertRaisesRegex(ValueError, "not allowed"):
            build.resolve_assignments(make_recipe(self.src, {"final_layer.linear": "nvfp4"}), I.list_layers(self.src))
        with self.assertRaisesRegex(ValueError, "not a layer"):
            build.resolve_assignments(make_recipe(self.src, {"nope.layer": "bf16"}), I.list_layers(self.src))
        with self.assertRaisesRegex(ValueError, "unknown format"):
            build.resolve_assignments(make_recipe(self.src, {"blocks.0.attn.qkv": "fp8"}), I.list_layers(self.src))

    def test_layers_comfyui_recognises_a_model_by_are_refused_in_nvfp4(self):
        # a recipe from a report made before 0.4.1 can name nvfp4 for them
        from safetensors.torch import save_file

        from mqo import pipeline

        to_k = "model.diffusion_model.input_blocks.{}.1.transformer_blocks.0.attn2.to_k"
        width = ["model.diffusion_model.label_emb.0.0", to_k.format(4), to_k.format(7)]
        other = to_k.format(4).replace("to_k", "to_v")
        g = torch.Generator().manual_seed(3)
        src = self.dir / "sdxl_like.safetensors"
        save_file({f"{n}.weight": (torch.randn(256, 512, generator=g) * 0.05).to(torch.bfloat16)
                   for n in (*width, other)}, str(src))
        insp = I.list_layers(src)
        out = self.dir / "sdxl_like_out.safetensors"
        with self.assertRaises(ValueError) as cm:
            build.build_model(make_recipe(src, {**{n: "nvfp4" for n in width}, other: "nvfp4"}), src, out, progress=None)
        for text in (*width, "ComfyUI reads the width", "int8_convrot or bf16"):
            self.assertIn(text, str(cm.exception))
        self.assertNotIn(other, str(cm.exception))
        self.assertFalse(out.exists())
        with self.assertRaisesRegex(ValueError, "nvfp4 is not allowed for .*label_emb.0.0: ComfyUI reads the width"):
            build.resolve_assignments(make_recipe(src, {width[1]: "bf16", width[2]: "int8_convrot"}, default="nvfp4"), insp)
        # int8 and bf16 are fine, and so is nvfp4 for the layer next to them
        layers = {width[0]: "int8_convrot", width[1]: "int8_convrot", width[2]: "bf16", other: "nvfp4"}
        self.assertEqual(build.resolve_assignments(make_recipe(src, layers), insp)[0], layers)
        # the all-nvfp4 reference leaves them as stored
        ref = pipeline.reference_recipe("nvfp4", insp, src, I.file_sha256(src))
        self.assertEqual(ref["layers"], {other: "nvfp4"})
        build.build_model(ref, src, out, device="cpu", progress=None)
        infos = I.tensor_infos(I.read_header(out)[0])
        self.assertEqual([infos[n + ".weight"]["shape"][1] for n in (*width, other)], [512, 512, 512, 256])

    def test_recipe_needs_sha_unless_allowed(self):
        r = make_recipe(self.src, {"blocks.0.attn.qkv": "nvfp4"}, default="int8_convrot")
        r["model"].pop("sha256")
        out = self.dir / "nosha.safetensors"
        with self.assertRaisesRegex(ValueError, "sha256"):
            build.build_model(r, self.src, out, progress=None)
        self.assertFalse(out.exists())
        build.build_model(r, self.src, out, progress=None, allow_unverified=True)
        self.assertTrue(out.is_file())

    def test_report_sha_checked_only_when_report_given(self):
        r = make_recipe(self.src, {}, default="bf16")
        r["report_sha256"] = "1" * 64
        build.build_model(r, self.src, self.dir / "r1.safetensors", progress=None)  # no report file: not checked
        rep = self.dir / "report.json"
        rep.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "report_sha256"):
            build.build_model(r, self.src, self.dir / "r2.safetensors", progress=None, report_path=rep)
        r["report_sha256"] = I.file_sha256(rep)
        build.build_model(r, self.src, self.dir / "r3.safetensors", progress=None, report_path=rep)

    def test_default_format_not_allowed_names_the_layer(self):
        # default nvfp4 cannot cover a layer whose rows are not divisible by 16
        from safetensors.torch import save_file

        t = dict(self.tensors)
        t["blocks.0.attn.qkv.weight"] = torch.randn(520, 256).to(torch.bfloat16)
        t["blocks.0.attn.qkv.bias"] = torch.randn(520).to(torch.bfloat16)
        p = self.dir / "odd.safetensors"
        save_file(t, str(p))
        with self.assertRaisesRegex(ValueError, "blocks.0.attn.qkv.*default_format"):
            build.build_model(make_recipe(p, {}, default="nvfp4"), p, self.dir / "odd_out.safetensors", progress=None)

    def test_metadata_has_recipe_hash(self):
        self.assertEqual(self.header["__metadata__"]["mqo_recipe_sha256"], build.recipe_sha256(self.recipe))

    def test_all_bf16_recipe_is_a_copy(self):
        out = self.dir / "same.safetensors"
        build.build_model(make_recipe(self.src, {}, default="bf16"), self.src, out, progress=None)
        from safetensors import safe_open

        with safe_open(str(out), "pt") as a, safe_open(str(self.src), "pt") as b:
            self.assertEqual(set(a.keys()), set(b.keys()))
            for k in b.keys():
                self.assertTrue(torch.equal(a.get_tensor(k), b.get_tensor(k)), k)

    def test_estimate_matches_actual_size(self):
        insp = I.list_layers(self.src)
        by = {l["name"]: l for l in insp["layers"]}
        assign, _ = build.resolve_assignments(self.recipe, insp)
        est = insp["non_quantizable_bytes"] + sum(by[n]["bytes"][f] for n, f in assign.items())
        data = self.summary["bytes"] - self.start
        self.assertEqual(est, data)


if __name__ == "__main__":
    unittest.main()
