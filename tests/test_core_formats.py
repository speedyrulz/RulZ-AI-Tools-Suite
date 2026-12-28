import unittest

import core_helpers as H  # noqa: F401  (must be first: sets CUDA_VISIBLE_DEVICES, sys.path)
import torch

from mqo import formats as F


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


#: Layers ComfyUI recognises a model by (mqo/width_layers.py): never nvfp4.
WIDTH_NAMES = (
    "label_emb.0.0", "input_blocks.4.1.transformer_blocks.0.attn2.to_k",
    "input_blocks.1.1.transformer_blocks.0.attn2.to_k",
    "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k", "blocks.0.norm1.linear",
)
NOT_WIDTH_NAMES = (
    "label_emb.0.2", "input_blocks.4.1.transformer_blocks.0.attn2.to_v",
    "input_blocks.4.1.transformer_blocks.1.attn2.to_k", "output_blocks.4.1.transformer_blocks.0.attn2.to_k",
    "middle_block.1.transformer_blocks.0.attn2.to_k", "blocks.1.norm1.linear", "blocks.10.norm1.linear",
    "transformer_blocks.0.norm1.linear", "double_blocks.0.img_mlp.0",
)


class TestFormats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()
        g = torch.Generator().manual_seed(1)
        cls.w = (torch.randn(256, 512, generator=g) * 0.05).to(torch.bfloat16)
        cls.x = torch.randn(64, 512, generator=g).to(torch.bfloat16)

    def test_roundtrip_error(self):
        e8 = rel(F.dequantize(F.quantize_weight(self.w, F.INT8)), self.w)
        e4 = rel(F.dequantize(F.quantize_weight(self.w, F.NVFP4)), self.w)
        self.assertLess(e8, 0.02)
        self.assertGreater(e4, 0.03)
        self.assertLess(e4, 0.25)
        self.assertGreater(e4, 3 * e8)

    def test_dequantize_matches_comfy_layout(self):
        # ComfyUI's own QuantizedTensor.dequantize on the very same tensors
        for fmt in F.QUANT_FORMATS:
            qw = F.quantize_weight(self.w, fmt)
            qt = F.to_quantized_tensor(qw, "cpu", torch.float32)
            self.assertLess(rel(qt.dequantize(), F.dequantize(qw)), 1e-6, fmt)

    def test_bytes_for_matches_tensors(self):
        for shape in [(64, 256), (48, 80), (256, 1024), (32, 48), (128, 272)]:
            w = torch.randn(*shape).to(torch.bfloat16)
            for fmt in F.QUANT_FORMATS:
                if fmt == F.NVFP4 and (shape[0] % 16 or shape[1] % 16):
                    continue
                if fmt == F.W6A8 and shape[1] % 256:
                    continue
                qw = F.quantize_weight(w, fmt)
                spec = F.output_spec(shape, fmt)
                self.assertEqual([k for k, _, _ in spec], list(qw.tensors), (shape, fmt))
                for (suffix, dtype, shp), (k, t) in zip(spec, qw.tensors.items()):
                    self.assertEqual(t.dtype, dtype, (shape, fmt, k))
                    self.assertEqual(tuple(t.shape), tuple(shp), (shape, fmt, k))
                self.assertEqual(F.bytes_for(shape, fmt), qw.nbytes(), (shape, fmt))
            self.assertEqual(F.bytes_for(shape, F.BF16), shape[0] * shape[1] * 2)
            self.assertEqual(F.bytes_for(shape, F.BF16, 4), shape[0] * shape[1] * 4)

    def test_comfy_quant_tags_match_real_files(self):
        self.assertEqual(F.comfy_quant_json(F.INT8, 4096),
                         '{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}')
        self.assertEqual(len(F.comfy_quant_json(F.INT8, 4096)), 72)
        self.assertEqual(F.comfy_quant_json(F.NVFP4, 4096), '{"format": "nvfp4"}')
        self.assertEqual(len(F.comfy_quant_json(F.NVFP4, 4096)), 19)
        self.assertEqual(F.rotation_for(4096), 256)
        self.assertEqual(F.rotation_for(80), 16)
        self.assertEqual(F.rotation_for(192), 64)

    def test_allowed_formats(self):
        a = F.allowed_formats("transformer_blocks.3.attn.to_q", (4096, 4096))
        self.assertEqual(a, ["bf16", "int8_convrot", "w6a8", "nvfp4"])
        # width not divisible by 16: nothing
        self.assertEqual(F.allowed_formats("blocks.0.attn.qkv", (512, 300)), ["bf16"])
        # rows not divisible by 16: no nvfp4
        self.assertEqual(F.allowed_formats("blocks.0.attn.qkv", (520, 512)), ["bf16", "int8_convrot", "w6a8"])
        # layers ComfyUI/WAS never quantize
        for name in ("final_layer.linear", "img_in", "blocks.0.adapter.proj", "time_text_embed.linear_1",
                     "blocks.0.router.gate", "blocks.0.rotary.proj", "proj_out"):
            self.assertEqual(F.allowed_formats(name, (4096, 4096)), ["bf16"], name)
        self.assertEqual(F.allowed_formats("blocks.0.x", (128, 4096)), ["bf16"])  # narrow
        self.assertEqual(F.allowed_formats("final_layer.linear", (4096, 4096), strict=False)[1:],
                         ["int8_convrot", "w6a8", "nvfp4"])

    def test_layers_comfyui_recognises_a_model_by_get_no_nvfp4(self):
        shape = (1280, 2048)
        for prefix in ("", "model.diffusion_model.", "diffusion_model."):
            for strict in (True, False):
                for name in WIDTH_NAMES:
                    self.assertEqual(F.allowed_formats(prefix + name, shape, strict=strict),
                                     ["bf16", "int8_convrot"], (prefix + name, strict))
                for name in NOT_WIDTH_NAMES:
                    self.assertEqual(F.allowed_formats(prefix + name, shape, strict=strict),
                                     ["bf16", "int8_convrot", "w6a8", "nvfp4"], (prefix + name, strict))

    def test_comfyui_recognises_an_sdxl_unet_with_every_allowed_layer_in_nvfp4(self):
        # ComfyUI's own detection, on shapes only (meta tensors)
        import logging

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
                if key != name and t.ndim == 2 and (name in also or F.NVFP4 in F.allowed_formats(name, tuple(t.shape))):
                    n += 1
                    for suffix, dtype, shp in F.output_spec(tuple(t.shape), F.NVFP4):
                        out[f"{name}.{suffix}"] = torch.empty(shp, dtype=dtype, device="meta")
                else:
                    out[key] = t
            return out, n

        want = model_detection.detect_unet_config(sd, "")
        got, n = built()
        self.assertGreater(n, 700)
        self.assertEqual(model_detection.detect_unet_config(got, ""), want)
        self.assertEqual(type(model_detection.model_config_from_unet(got, "")).__name__, "SDXL")
        # the rule is needed: each of the two layers alone breaks it
        logging.disable(logging.ERROR)  # ComfyUI logs "no match" as an error
        self.addCleanup(logging.disable, logging.NOTSET)
        for name in ("label_emb.0.0", "input_blocks.4.1.transformer_blocks.0.attn2.to_k"):
            self.assertIsNone(model_detection.model_config_from_unet(built(also=(name,))[0], ""), name)

    def test_emulated_matches_comfy_path_int8(self):
        # on CPU ComfyUI's int8 path is the eager kernel: emulation must match it exactly
        qw = F.quantize_weight(self.w, F.INT8)
        qt = F.to_quantized_tensor(qw, "cpu", torch.bfloat16)
        with torch.inference_mode():
            ref = torch.nn.functional.linear(self.x, qt)
        out = F.emulated_linear(self.x, qw)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, ref))

    def test_emulated_error_levels(self):
        ref = self.x.float() @ self.w.float().t()
        e = {}
        for fmt in F.QUANT_FORMATS:
            out = F.emulated_linear(self.x, F.quantize_weight(self.w, fmt))
            m = F.error_metrics(ref, out.float())
            e[fmt] = m
            self.assertGreater(m["cosine"], 0.97)
        self.assertLess(e[F.INT8]["rel_mse"], 5e-3)
        self.assertGreater(e[F.NVFP4]["rel_mse"], 3 * e[F.INT8]["rel_mse"])

    def test_nvfp4_quantizes_activations(self):
        # emulated output differs from "dequantized weight only" because x is quantized too
        qw = F.quantize_weight(self.w, F.NVFP4)
        out = F.emulated_linear(self.x, qw).float()
        wonly = self.x.float() @ F.dequantize(qw).t()
        self.assertGreater(rel(out, wonly), 1e-3)

    def test_act_amax_overrides_nvfp4_activation_scale_only(self):
        qw = F.quantize_weight(self.w, F.NVFP4)
        own = float(self.x.abs().amax())
        same = F.emulated_linear(self.x, qw, act_amax=own)
        self.assertTrue(torch.equal(same, F.emulated_linear(self.x, qw)))
        self.assertFalse(torch.equal(F.emulated_linear(self.x, qw, act_amax=own * 3), same))
        q8 = F.quantize_weight(self.w, F.INT8)  # int8 scales are per row: act_amax is ignored
        self.assertTrue(torch.equal(F.emulated_linear(self.x, q8, act_amax=own * 3), F.emulated_linear(self.x, q8)))

    def test_3d_input_and_row_padding(self):
        qw = F.quantize_weight(self.w, F.NVFP4)
        x = torch.randn(2, 5, 512).to(torch.bfloat16)  # 10 rows: padded to 16 internally
        out = F.emulated_linear(x, qw)
        self.assertEqual(tuple(out.shape), (2, 5, 256))

    def test_real_linear_needs_cuda(self):
        qw = F.quantize_weight(self.w, F.INT8)
        with self.assertRaises(RuntimeError):
            F.real_linear(self.x, qw)
        self.assertFalse(F.real_supported(F.NVFP4))

    def test_error_metrics(self):
        r = torch.randn(10, 10)
        same = F.error_metrics(r, r)
        self.assertEqual(same["rel_mse"], 0.0)
        self.assertAlmostEqual(same["cosine"], 1.0, places=12)  # last-bit rounding depends on the draw
        m = F.error_metrics(r, r * 1.1)
        self.assertAlmostEqual(m["rel_mse"], 0.01, places=5)

    def test_quantize_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            F.quantize_weight(torch.randn(16, 20), F.INT8)
        with self.assertRaises(ValueError):
            F.quantize_weight(torch.randn(10, 32), F.NVFP4)
        with self.assertRaises(ValueError):
            F.quantize_weight(torch.randn(4), F.INT8)


if __name__ == "__main__":
    unittest.main()
