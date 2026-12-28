"""mqo.blocks: stacks, --drop parsing, pruning a model and renumbering LoRAs (CPU, synthetic files)."""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import core_helpers as H

import torch
from safetensors.torch import load_file, save_file

from mqo import blocks


def model_tensors(n=5, prefix="", stack="blocks"):
    """``n`` blocks with an int8 weight, its scale and an odd-sized comfy_quant tag, plus extras."""
    t = {}
    for b in range(n):
        p = f"{prefix}{stack}.{b}.attn"
        t[f"{p}.weight"] = torch.full((4, 3), b, dtype=torch.int8)
        t[f"{p}.weight_scale"] = torch.full((4, 1), b + 0.5)
        t[f"{p}.comfy_quant"] = torch.arange(7 + b * 2, dtype=torch.uint8)
        t[f"{p}.norm"] = torch.full((3,), b, dtype=torch.bfloat16)
    t[f"{prefix}token_refiner.blocks.0.fc.weight"] = torch.ones(2, 2, dtype=torch.bfloat16)
    t[f"{prefix}final.weight"] = torch.ones(3, dtype=torch.float64)
    return t


class Base(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def save(self, tensors, name="m.safetensors", meta=None):
        path = self.dir / name
        save_file(tensors, str(path), metadata=meta)
        return path

    def stacks(self, tensors):
        return blocks.find_stacks(blocks._read(self.save(tensors, "s.safetensors"))[0])

    def prune(self, src, drop, name="out.safetensors"):
        return blocks.prune_model(src, self.dir / name, drop, progress=None)

    def meta(self, path):
        return blocks._read(path)[1]


class TestStacks(Base):
    def test_nested_ignored_and_container(self):
        for prefix in ("", "diffusion_model.", "model.diffusion_model."):
            t = model_tensors(3, prefix)
            t["text_encoders.layers.5.weight"] = torch.ones(2)
            if not prefix:
                del t["text_encoders.layers.5.weight"]
            (s,) = self.stacks(t)
            self.assertEqual((s["name"], s["prefix"], s["count"]), ("blocks", prefix + "blocks.", 3))
            self.assertEqual(s["bytes"], sum(s["block_bytes"]))
            self.assertEqual(s["block_bytes"][0], 12 + 16 + 7 + 6)

    def test_order(self):
        t = {f"{n}.0.w": torch.ones(2) for n in
             ("single_transformer_blocks", "transformer_blocks", "single_blocks", "double_blocks")}
        self.assertEqual([s["name"] for s in self.stacks(t)],
                         ["transformer_blocks", "double_blocks", "single_blocks", "single_transformer_blocks"])

    def test_non_contiguous(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.stacks(H.synthetic_tensors())  # blocks 0, 1, 10

    def test_parse_drop(self):
        one = self.stacks(model_tensors(20))
        self.assertEqual(blocks.parse_drop(["6-8,13,7"], one), {"blocks": [6, 7, 8, 13]})
        self.assertEqual(blocks.parse_drop(["blocks:1", "blocks: 3 - 4 "], one), {"blocks": [1, 3, 4]})
        for bad in ([], [""], ["x:1"], ["20"], ["5-2"], ["a"], ["1,,2"], ["-1"], ["blocks:"], ["0-19"],
                    ["0-999999999999"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                blocks.parse_drop(bad, one)
        two = self.stacks({f"{n}.{i}.w": torch.ones(1) for n in ("double_blocks", "single_blocks")
                           for i in range(3)})
        with self.assertRaisesRegex(ValueError, "name the stack"):
            blocks.parse_drop(["1"], two)
        self.assertEqual(blocks.parse_drop(["single_blocks:2", "double_blocks:0"], two),
                         {"single_blocks": [2], "double_blocks": [0]})


class TestPrune(Base):
    def test_renumber_bytes_alignment(self):
        t = model_tensors(5, "model.diffusion_model.")
        src = self.save(t, meta={"note": "x"})
        before = src.read_bytes()
        res = self.prune(src, {"blocks": [1, 3]})
        out = Path(res["out"])
        self.assertEqual(src.read_bytes(), before)
        got = load_file(str(out))
        p = "model.diffusion_model."
        for new, old in enumerate((0, 2, 4)):
            for suffix in ("weight", "weight_scale", "comfy_quant", "norm"):
                a, b = got[f"{p}blocks.{new}.attn.{suffix}"], t[f"{p}blocks.{old}.attn.{suffix}"]
                self.assertEqual(a.dtype, b.dtype)
                self.assertTrue(torch.equal(a, b))
        self.assertEqual(len(got), len(t) - 8)
        self.assertIn(p + "token_refiner.blocks.0.fc.weight", got)
        infos, meta, start = blocks._read(out)
        end = 0
        for i in sorted(infos.values(), key=lambda i: i["offsets"]):
            self.assertEqual((start + i["offsets"][0]) % blocks.DTYPE_BYTES[i["dtype"]], 0)
            self.assertEqual(i["offsets"][0], end)
            end = i["offsets"][1]
        self.assertEqual(meta["note"], "x")
        self.assertEqual(meta["mqo_pruned_from_sha256"], res["source_sha256"])
        self.assertEqual(res["source_sha256"], blocks.hashlib.sha256(before).hexdigest())
        self.assertEqual(res["sha256"], blocks.hashlib.sha256(out.read_bytes()).hexdigest())
        self.assertEqual((res["removed_tensors"], res["tensors"], res["bytes"]),
                         (8, len(got), out.stat().st_size))
        self.assertEqual(res["stacks"]["blocks"], {"count": 3, "original": 5, "kept": [0, 2, 4]})
        self.assertEqual(blocks.read_block_map(out), {"blocks": {"original": 5, "kept": [0, 2, 4]}})
        self.assertIsNone(blocks.read_block_map(src))

    def test_compose(self):
        src = self.save(model_tensors(6))
        a = self.prune(src, {"blocks": [1]}, "a.safetensors")["out"]
        b = self.prune(a, {"blocks": [1, 4]}, "b.safetensors")["out"]
        self.assertEqual(blocks.read_block_map(b), {"blocks": {"original": 6, "kept": [0, 3, 4]}})
        self.assertEqual(int(load_file(b)["blocks.1.attn.weight"][0, 0]), 3)

    def test_quantization_metadata(self):
        t = {f"{n}.{i}.img.weight": torch.ones(2, 2) for n in ("double_blocks", "single_blocks")
             for i in range(3)}
        q = {"format_version": "1.0", "layers": {
            "double_blocks.0.img": {"a": 0}, "double_blocks.1.img": {"a": 1}, "double_blocks.2.img": {"a": 2},
            "model.diffusion_model.single_blocks.2.img": {"a": 3}, "final": {"a": 4}}}
        src = self.save(t, meta={"_quantization_metadata": json.dumps(q)})
        out = self.prune(src, {"double_blocks": [1], "single_blocks": [0]})["out"]
        got = json.loads(self.meta(out)["_quantization_metadata"])
        self.assertEqual(got, {"format_version": "1.0", "layers": {
            "double_blocks.0.img": {"a": 0}, "double_blocks.1.img": {"a": 2},
            "model.diffusion_model.single_blocks.1.img": {"a": 3}, "final": {"a": 4}}})
        self.assertEqual(blocks.read_block_map(out)["single_blocks"], {"original": 3, "kept": [1, 2]})

    def test_config_depth(self):
        src = self.save(model_tensors(5), meta={"config": json.dumps(
            {"transformer": {"num_layers": 5, "refiner": {"num_layers": 2}}})})
        out = self.prune(src, {"blocks": [0]})["out"]
        self.assertEqual(json.loads(self.meta(out)["config"])["transformer"],
                         {"num_layers": 4, "refiner": {"num_layers": 2}})
        for n, cfg in enumerate(({"depth": 5}, {"transformer": {"n_layers": 5}}, {"transformer": {"layers": 9}})):
            src = self.save(model_tensors(5), f"c{n}.safetensors", {"config": json.dumps(cfg)})
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "pins config"):
                self.prune(src, {"blocks": [0]}, f"o{n}.safetensors")

    def test_refusals(self):
        src = self.save(model_tensors(3))
        other = self.save({"a": torch.ones(1)}, "other.safetensors")
        link = self.dir / "link.safetensors"
        os.link(src, link)
        for out in (src, link, other, self.dir / "x" / ".." / "m.safetensors"):
            with self.subTest(out=out), self.assertRaises(ValueError):
                blocks.prune_model(src, out, {"blocks": [0]}, progress=None)
        for drop in ({}, {"blocks": []}, {"blocks": [3]}, {"blocks": [0, 1, 2]}, {"layers": [0]}):
            with self.subTest(drop=drop), self.assertRaises(ValueError):
                self.prune(src, drop)
        with self.assertRaisesRegex(ValueError, "mqo_block_map"):
            self.prune(self.save(model_tensors(3), "bad.safetensors", {"mqo_block_map": "{}"}), {"blocks": [0]})
        with self.assertRaisesRegex(ValueError, "does not match"):
            stale = json.dumps({"blocks": {"original": 9, "kept": [0, 1]}})
            self.prune(self.save(model_tensors(3), "st.safetensors", {"mqo_block_map": stale}), {"blocks": [0]})
        cut = self.dir / "cut.safetensors"
        cut.write_bytes(src.read_bytes()[:-5])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.prune(cut, {"blocks": [0]})

    def test_no_file_is_replaced(self):
        src = self.save(model_tensors(3))
        part = self.dir / "out.safetensors.partial"  # someone's file with the name a temporary file might have
        part.write_bytes(b"mine")
        real = blocks._scan

        def scan(path, spans):  # another program writes the output name while the copy is being checked
            if path != src:
                (self.dir / "out.safetensors").write_bytes(b"theirs")
            return real(path, spans)

        with mock.patch.object(blocks, "_scan", scan), self.assertRaisesRegex(ValueError, "appeared while"):
            self.prune(src, {"blocks": [0]})
        self.assertEqual((self.dir / "out.safetensors").read_bytes(), b"theirs")
        self.assertEqual(part.read_bytes(), b"mine")
        self.assertEqual(len(list(self.dir.iterdir())), 3)
        taken = self.dir / "out2.safetensors.12345678.partial"
        taken.write_bytes(b"theirs")
        with mock.patch.object(blocks.secrets, "token_hex", return_value="12345678"), \
                self.assertRaises(FileExistsError):
            self.prune(src, {"blocks": [0]}, "out2.safetensors")
        self.assertEqual(taken.read_bytes(), b"theirs")
        self.assertFalse((self.dir / "out2.safetensors").exists())
        self.prune(src, {"blocks": [0]}, "out2.safetensors")
        self.assertEqual(len(list(self.dir.iterdir())), 5)

    def test_publish_without_windows_rename(self):
        """The branches for Linux, and for a drive without hard links."""
        for n, link in enumerate((os.link, mock.Mock(side_effect=OSError("no hard links")))):
            tmp, out = self.dir / f"t{n}", self.dir / f"o{n}"
            tmp.write_bytes(b"new")
            with self.subTest(n=n), mock.patch.object(blocks, "os", mock.Mock(link=link, replace=os.replace)):
                blocks.os.name = "posix"
                blocks._publish(tmp, out)
                self.assertEqual(out.read_bytes(), b"new")
                tmp.write_bytes(b"newer") if not tmp.exists() else None
                with self.assertRaisesRegex(ValueError, "appeared while"):
                    blocks._publish(tmp, out)
                self.assertEqual(out.read_bytes(), b"new")

    def test_unprunable_models_refused(self):
        extra = {"Mochi": "t5_yproj.weight", "OmniGen2": "time_caption_embed.timestep_embedder.linear_1.bias",
                 "Chroma": "distilled_guidance_layer.norms.0.scale", "SeedVR2": "blocks.1.mlp.all.proj_in_gate.weight",
                 "Fibo 2": "perceiver.latent_queries", "skip connections": "blocks.2.skip_linear.weight",
                 "VACE": "vace_blocks.0.after_proj.weight", "HiDream": "caption_projection.0.linear.weight"}
        for prefix in ("", "model.diffusion_model."):
            for name, key in extra.items():
                src = self.save({**model_tensors(4, prefix), prefix + key: torch.ones(2)}, "u.safetensors")
                with self.subTest(name=name, prefix=prefix), self.assertRaisesRegex(ValueError, name):
                    self.prune(src, {"blocks": [1]})
        self.assertEqual([p.name for p in self.dir.iterdir()], ["u.safetensors"])
        # the same words deeper in a name mean nothing
        self.assertIsNone(blocks.cannot_prune(["blocks.0.vace_blocks.x", "blocks.0.mlp.fc.weight"], {}))

    def test_fixed_depth_models_refused(self):
        src = self.save(model_tensors(4, stack="joint_blocks"), "sd3.safetensors")
        with self.assertRaisesRegex(ValueError, "Stable Diffusion 3"):
            self.prune(src, {"joint_blocks": [1]}, "sd3_out.safetensors")
        tensors = model_tensors(4, stack="visual_transformer_blocks")
        meta = {"kandinsky-imagesr.transformer_config": json.dumps({"num_visual_blocks": 4})}
        src = self.save(tensors, "sr.safetensors", meta)
        with self.assertRaisesRegex(ValueError, "num_visual_blocks"):
            self.prune(src, {"visual_transformer_blocks": [1]}, "sr_out.safetensors")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["sd3.safetensors", "sr.safetensors"])
        # ComfyUI counts the blocks of an ordinary Kandinsky 5 model, so that one is allowed
        plain = self.save(tensors, "k5.safetensors")
        self.prune(plain, {"visual_transformer_blocks": [1]}, "k5_out.safetensors")
        (stack,) = blocks.find_stacks(blocks._read(self.dir / "k5_out.safetensors")[0])
        self.assertEqual((stack["name"], stack["count"]), ("visual_transformer_blocks", 3))

    def test_damaged_header(self):
        for n, raw in enumerate((b"not json", b"[1]", b'{"a":{"dtype":"F32"}}',
                                 b'{"a":{"dtype":"X9","shape":[1],"data_offsets":[0,0]}}')):
            path = self.dir / f"d{n}.safetensors"
            path.write_bytes(len(raw).to_bytes(8, "little") + raw)
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "damaged"):
                blocks._read(path)

    def test_disk_full(self):
        src = self.save(model_tensors(3))
        with mock.patch.object(blocks.shutil, "disk_usage", return_value=mock.Mock(free=10)):
            with self.assertRaisesRegex(RuntimeError, "disk space"):
                self.prune(src, {"blocks": [0]})
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["m.safetensors"])

    def test_corruption_detected(self):
        """A byte that changes on disk between the copy and the check, in the output or the source."""
        for target in ("*.partial", "m.safetensors"):
            with self.subTest(target=target):
                src = self.save(model_tensors(3))
                real = blocks._scan if target == "m.safetensors" else os.fsync

                def flip():
                    (path,) = self.dir.glob(target)
                    data = bytearray(path.read_bytes())
                    data[-1] ^= 1
                    with open(path, "r+b") as f:
                        f.write(data)

                def scan(path, spans):
                    if path == src:
                        flip()
                    return real(path, spans)

                def fsync(fd):
                    real(fd)
                    flip()

                patch = (mock.patch.object(blocks, "_scan", scan) if target == "m.safetensors"
                         else mock.patch.object(blocks.os, "fsync", fsync))
                with patch, self.assertRaisesRegex(RuntimeError, "verification failed"):
                    self.prune(src, {"blocks": [0]})
                self.assertFalse((self.dir / "out.safetensors").exists())
                self.assertEqual(list(self.dir.glob("*.partial")), [])

    def test_no_torch_import(self):
        code = "import sys, mqo.blocks; sys.exit('torch' in sys.modules or 'comfy' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-B", "-c", code], cwd=H.PROJECT).returncode, 0)


MAP = {"blocks": {"original": 6, "kept": [0, 2, 3, 5]}}
FLUX = {"double_blocks": {"original": 8, "kept": [0, 2, 3, 4, 5, 6, 7]},
        "single_blocks": {"original": 24, "kept": [i for i in range(24) if i != 1]}}


class TestLora(Base):
    def lora(self, keys, name="l.safetensors", meta=None):
        return self.save({k: torch.full((2, 2), n, dtype=torch.float32) for n, k in enumerate(keys)}, name, meta)

    def test_styles(self):
        cases = {  # key -> new key (None = removed)
            "diffusion_model.blocks.3.attn.lora_A.weight": "diffusion_model.blocks.2.attn.lora_A.weight",
            "blocks.2.mlp.lokr_w1": "blocks.1.mlp.lokr_w1",
            "model.diffusion_model.blocks.5.x.diff": "model.diffusion_model.blocks.3.x.diff",
            "base_model.model.blocks.5.attn.lora_B.weight": "base_model.model.blocks.3.attn.lora_B.weight",
            "transformer.transformer_blocks.3.attn.to_k.lora_A.weight":
                "transformer.transformer_blocks.2.attn.to_k.lora_A.weight",
            "lora_unet_blocks_3_attn.alpha": "lora_unet_blocks_2_attn.alpha",
            "lycoris_blocks_3_attn_x.lokr_w2": "lycoris_blocks_2_attn_x.lokr_w2",
            "diffusion_model.blocks.1.attn.alpha": None,
            "lora_unet_blocks_4_attn.alpha": None,
        }
        same = ["diffusion_model.blocks.0.a.alpha", "diffusion_model.token_refiner.blocks.0.mlp.lora_A.weight",
                "transformer.text_fusion.layerwise_blocks.1.ff.lora_B.weight",
                "lora_unet_txtfusion_refiner_blocks_1_mlp.alpha", "lora_unet_token_refiner_blocks_1_mlp.alpha",
                "diffusion_model.final_layer.adaLN_modulation.1.lora_up.weight",
                "diffusion_model.text_transformer_blocks.0.attn.lora_A.weight",
                "text_encoder.encoder.layers.3.lora_A.weight", "lora_te_text_model_encoder_layers_1_mlp.alpha"]
        src = self.lora(list(cases) + same, meta={"note": "y"})
        res = blocks.remap_lora(src, self.dir / "o.safetensors", MAP, progress=None)
        self.assertEqual((res["renumbered"], res["removed"], res["unchanged"]), (7, 2, 9))
        got, old = load_file(res["out"]), load_file(str(src))
        want = {**{k: v for k, v in cases.items() if v}, **{k: k for k in same}}
        self.assertEqual(set(got), set(want.values()))
        for a, b in want.items():
            self.assertTrue(torch.equal(got[b], old[a]))
        self.assertEqual(blocks.read_block_map(res["out"]), MAP)
        self.assertEqual(self.meta(res["out"])["note"], "y")
        self.assertIn("mqo_version", self.meta(res["out"]))
        with self.assertRaisesRegex(ValueError, "already renumbered"):
            blocks.remap_lora(res["out"], self.dir / "o2.safetensors", MAP, progress=None)

    def test_flux_aliases(self):
        plan = blocks._plan_lora([
            "transformer.transformer_blocks.3.attn.to_k.lora_A.weight",
            "transformer.single_transformer_blocks.3.proj_mlp.lora_A.weight",
            "lora_unet_double_blocks_2_img_attn_proj.lora_down.weight",
            "lora_transformer_single_transformer_blocks_2_attn.alpha",
            "lora_unet_single_blocks_1_linear1.alpha"], FLUX)
        self.assertEqual(list(plan["keys"].values()), [
            "transformer.transformer_blocks.2.attn.to_k.lora_A.weight",
            "transformer.single_transformer_blocks.2.proj_mlp.lora_A.weight",
            "lora_unet_double_blocks_1_img_attn_proj.lora_down.weight",
            "lora_transformer_single_transformer_blocks_1_attn.alpha"])
        self.assertEqual(plan["removed"], 1)

    def test_refused_keys(self):
        for key in ("unet.model.blocks.3.a.alpha", "dit.blocks.3.a.alpha", "lora_unet_model_blocks_3_a.alpha",
                    "blocks_3.a.alpha", "diffusion_model_blocks_3_a.alpha", "diffusion_model.layers.3.a.alpha",
                    "transformer.single_transformer_blocks.3.a.alpha"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "cannot be placed"):
                blocks._plan_lora([key], MAP)
        with self.assertRaisesRegex(ValueError, "original model has 6"):
            blocks._plan_lora(["blocks.6.a.alpha"], MAP)
        with self.assertRaisesRegex(ValueError, "two LoRA tensors"):
            blocks._plan_lora(["blocks.2.a.alpha", "blocks.02.a.alpha"], MAP)

    def test_nothing_to_do_and_outputs(self):
        src = self.lora(["diffusion_model.final.alpha", "diffusion_model.token_refiner.blocks.0.a.alpha"])
        res = blocks.remap_lora(src, self.dir / "o.safetensors", MAP, progress=None)
        self.assertIsNone(res["out"])
        self.assertIn("as it is", res["notes"][-1])
        self.assertFalse((self.dir / "o.safetensors").exists())
        src = self.lora(["blocks.3.a.alpha"], "k.safetensors")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            blocks.remap_lora(src, src, MAP, progress=None)

    def test_cli(self):
        ap = argparse.ArgumentParser()
        blocks.add_parser(ap.add_subparsers())
        src = self.save(model_tensors(4))
        pruned = self.dir / "p.safetensors"
        lora = self.lora(["blocks.3.a.alpha"])

        def run(*argv):
            args = ap.parse_args(["blocks", *map(str, argv)])
            with contextlib.redirect_stdout(io.StringIO()) as o, contextlib.redirect_stderr(io.StringIO()):
                with mock.patch.object(blocks, "_progress", lambda *a, **k: None):
                    self.assertEqual(args.fn(args), 0)
            return o.getvalue()

        self.assertIn("4 blocks", run("list", src))
        self.assertEqual(json.loads(run("list", src, "--json"))[0]["count"], 4)
        self.assertEqual(json.loads(run("prune", src, "--drop", "1", "--out", pruned))["removed_tensors"], 4)
        res = json.loads(run("lora", lora, "--model", pruned, "--out-dir", self.dir))
        self.assertEqual(Path(res["out"]).name, "l_pruned.safetensors")
        self.assertIn("blocks.2.a.alpha", load_file(res["out"]))
        with self.assertRaisesRegex(ValueError, "no mqo_block_map"):
            run("lora", lora, "--model", src, "--out", self.dir / "z.safetensors")


class TestComfyDepth(Base):
    def test_count_blocks(self):
        try:
            H.setup_cpu()
            from comfy.model_detection import count_blocks
        except ImportError as e:
            self.skipTest(f"ComfyUI not importable: {e}")
        out = self.prune(self.save(model_tensors(7, "diffusion_model.")), {"blocks": [0, 4]})["out"]
        keys = list(load_file(out))
        self.assertEqual(count_blocks(keys, "diffusion_model.blocks.{}."), 5)


if __name__ == "__main__":
    unittest.main()
