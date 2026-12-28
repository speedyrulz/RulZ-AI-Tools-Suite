import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import core_helpers as H  # noqa: F401
import torch

from mqo import formats as F
from mqo import inspect_model as I


class TestReadJson(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "job.json"

    def test_a_byte_order_mark_is_fine(self):  # Windows Notepad and PowerShell write one
        self.path.write_bytes(b"\xef\xbb\xbf" + '{"name": "\u00e9"}'.encode("utf-8"))
        self.assertEqual(I.read_json(self.path), {"name": "\u00e9"})

    def test_a_file_that_is_not_json_is_named(self):
        for data in (b'{"a": 1,}', b"", '{"a": "\u00e9"}'.encode("latin-1")):
            self.path.write_bytes(data)
            with self.subTest(data=data), self.assertRaises(ValueError) as caught:
                I.read_json(self.path)
            self.assertTrue(str(caught.exception).startswith(f"{self.path} is not valid JSON: "), caught.exception)


class TestHeader(unittest.TestCase):
    def write(self, header, data=b"\0" * 8, raw=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        text = raw if raw is not None else json.dumps(header).encode()
        path = Path(tmp.name) / "m.safetensors"
        path.write_bytes(struct.pack("<Q", len(text)) + text + data)
        return path

    T = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}

    def test_whole_file(self):
        header, start = I.read_header(self.write({"__metadata__": {"a": "b"}, "x": self.T}))
        self.assertEqual(header["x"], self.T)
        self.assertGreater(start, 8)

    def test_a_cut_off_file_is_refused(self):
        with self.assertRaisesRegex(ValueError, "m.safetensors: the file is incomplete"):
            I.read_header(self.write({"x": self.T}, data=b"\0" * 7))
        path = self.write({"x": self.T})
        path.write_bytes(path.read_bytes()[:20])
        with self.assertRaisesRegex(ValueError, "m.safetensors: the file ends inside"):
            I.read_header(path)

    def test_a_damaged_header_is_refused(self):
        bad = [{"x": {"dtype": "BF16", "shape": [2]}}, {"x": 1}, [1], {"x": dict(self.T, data_offsets=[8, 0])},
               {"x": dict(self.T, data_offsets=[0, "8"])}]
        for header in bad:
            with self.subTest(header=header), self.assertRaisesRegex(ValueError, "header is damaged"):
                I.read_header(self.write(header))
        for raw in (b"{\"x\": ", b"\xff\xfe\x00"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "header is damaged"):
                I.read_header(self.write(None, raw=raw))


class TestInspect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "synthetic.safetensors"
        cls.tensors = H.write_synthetic_model(cls.path)
        cls.res = I.list_layers(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_layers_listed_in_natural_order(self):
        names = [l["name"] for l in self.res["layers"]]
        blocks = [n for n in names if n.startswith("blocks.")]
        self.assertEqual(blocks[:4], ["blocks.0.attn.proj", "blocks.0.attn.qkv", "blocks.0.mlp.fc1", "blocks.0.mlp.fc2"])
        self.assertLess(names.index("blocks.1.attn.qkv"), names.index("blocks.10.attn.qkv"))

    def test_fields(self):
        by = {l["name"]: l for l in self.res["layers"]}
        l = by["blocks.0.attn.qkv"]
        self.assertEqual(l["block"], "blocks.0")
        self.assertEqual(l["kind"], "attn_qkv")
        self.assertEqual(l["shape"], [768, 256])
        self.assertEqual(l["params"], 768 * 256)
        self.assertEqual(l["allowed"], ["bf16", "int8_convrot", "w6a8", "nvfp4"])
        self.assertEqual(l["bytes"]["bf16"], 768 * 256 * 2)
        self.assertEqual(l["bytes"]["int8_convrot"], F.bytes_for((768, 256), "int8_convrot"))
        self.assertEqual(l["bytes"]["nvfp4"], F.bytes_for((768, 256), "nvfp4"))
        self.assertLess(l["bytes"]["nvfp4"], l["bytes"]["int8_convrot"])
        self.assertLess(l["bytes"]["int8_convrot"], l["bytes"]["bf16"])
        self.assertEqual(by["blocks.10.mlp.fc2"]["block"], "blocks.10")

    def test_excluded_and_protected(self):
        by = {l["name"]: l for l in self.res["layers"]}
        self.assertNotIn("token_embedding", by)           # embedding lookup table
        self.assertNotIn("blocks.0.norm1", by)            # 1D
        self.assertEqual(by["final_layer.linear"]["allowed"], ["bf16"])
        self.assertIsNotNone(by["final_layer.linear"]["protected"])
        self.assertEqual(by["final_layer.linear"]["block"], "final_layer")
        self.assertEqual(by["img_in"]["allowed"], ["bf16"])
        q = I.quantizable(self.res)
        self.assertEqual(len(q), 12)

    def test_totals(self):
        total = sum(t.numel() * t.element_size() for t in self.tensors.values())
        self.assertEqual(self.res["total_bytes"], total)
        self.assertEqual(self.res["total_params"], sum(t.numel() for t in self.tensors.values()))
        self.assertEqual(self.res["orig_dtype"], "bf16")
        qb = sum(l["bytes"]["bf16"] for l in I.quantizable(self.res))
        self.assertEqual(self.res["non_quantizable_bytes"], total - qb)
        self.assertEqual(self.res["metadata"].get("note"), "synthetic")

    def test_reads_header_only(self):
        # a file cut right after its header has no tensor data; inspect must still work
        raw = self.path.read_bytes()
        n = int.from_bytes(raw[:8], "little")
        cut = Path(self.tmp.name) / "cut.safetensors"
        cut.write_bytes(raw[: 8 + n])
        res = I.list_layers(cut)
        self.assertEqual(len(res["layers"]), len(self.res["layers"]))

    def test_already_quantized_layers_left_alone(self):
        from safetensors.torch import save_file

        t = dict(self.tensors)
        t["blocks.0.attn.qkv.comfy_quant"] = F.comfy_quant_tensor(F.INT8, 256)
        p = Path(self.tmp.name) / "q.safetensors"
        save_file(t, str(p))
        res = I.list_layers(p)
        self.assertNotIn("blocks.0.attn.qkv", [l["name"] for l in res["layers"]])
        self.assertTrue(res["already_quantized"])

    def test_block_of(self):
        self.assertEqual(I.block_of("double_blocks.0.img_attn.qkv"), "double_blocks.0")
        self.assertEqual(I.block_of("transformer_blocks.12.attn.to_q"), "transformer_blocks.12")
        self.assertEqual(I.block_of("diffusion_model.layers.3.x"), "diffusion_model.layers.3")
        self.assertEqual(I.block_of("final_layer.linear"), "final_layer")
        self.assertEqual(I.block_of("proj"), "other")

    def test_kinds(self):
        table = {
            "double_blocks.0.img_attn.qkv": "attn_qkv",
            "double_blocks.0.img_attn.proj": "attn_out",
            "double_blocks.0.img_mlp.0": "mlp_in",
            "double_blocks.0.img_mlp.2": "mlp_out",
            "double_blocks.0.img_mod.lin": "mod",
            "single_blocks.0.linear1": "mlp_in",
            "single_blocks.0.linear2": "mlp_out",
            "transformer_blocks.0.attn.to_q": "attn_qkv",
            "transformer_blocks.0.attn.add_k_proj": "attn_qkv",
            "transformer_blocks.0.attn.to_out.0": "attn_out",
            "transformer_blocks.0.attn.to_add_out": "attn_out",
            "transformer_blocks.0.img_mlp.net.0.proj": "mlp_in",
            "transformer_blocks.0.img_mlp.net.2": "mlp_out",
            "transformer_blocks.0.img_mod.1": "mod",
            "blocks.3.self_attn.q": "attn_qkv",
            "blocks.3.self_attn.o": "attn_out",
            "blocks.3.ffn.0": "mlp_in",
            "blocks.3.ffn.2": "mlp_out",
            "blocks.3.mlp.fc1": "mlp_in",
            "blocks.3.mlp.fc2": "mlp_out",
            "layers.0.mlp.gate_proj": "mlp_in",
            "layers.0.mlp.up_proj": "mlp_in",
            "layers.0.mlp.down_proj": "mlp_out",
            "layers.0.adaLN_modulation.1": "mod",
            "img_in": "embed",
            "txt_in": "embed",
            "time_in.in_layer": "embed",
            "x_embedder.proj": "embed",
            "final_layer.linear": "other",
            "weird.thing.7.foo": "other",
        }
        for name, kind in table.items():
            self.assertEqual(I.classify_kind(name), kind, name)

    def test_sha256_cache(self):
        c = Path(self.tmp.name) / "sha.json"
        a = I.file_sha256(self.path, c)
        self.assertTrue(c.is_file())
        self.assertEqual(I.file_sha256(self.path, c), a)
        import hashlib

        self.assertEqual(a, hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_detect_arch(self):
        self.assertEqual(I.detect_arch(["double_blocks.0.x", "single_blocks.0.y"]), "flux")
        self.assertEqual(I.detect_arch(["transformer_blocks.0.img_mlp.0.weight"]), "mmdit-transformer")
        self.assertEqual(I.detect_arch(["foo"]), "unknown")


if __name__ == "__main__":
    unittest.main()
