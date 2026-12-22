import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import core_helpers as H  # noqa: F401
import torch

from mqo import calibrate as C
from mqo import inspect_model as I


class TestHooksAndReservoir(unittest.TestCase):
    def test_capture_groups(self):
        self.assertEqual(C.capture_groups(8, 4), [0, 2, 5, 7])
        self.assertEqual(C.capture_groups(3, 8), [0, 1, 2])
        self.assertEqual(C.capture_groups(10, 1), [5])
        self.assertEqual(C.capture_groups(1, 4), [0])

    def test_reservoir_bounded_and_uniform(self):
        gen = torch.Generator().manual_seed(0)
        r = C.Reservoir(50, 3, gen)
        stream = torch.arange(1000, dtype=torch.float32).repeat_interleave(3).reshape(1000, 3)
        for i in range(0, 1000, 37):
            r.add(stream[i:i + 37].to(torch.bfloat16))
        self.assertEqual(r.filled, 50)
        self.assertEqual(r.seen, 1000)
        vals = r.data()[:, 0].float()
        self.assertEqual(r.data().shape, (50, 3))
        # a uniform sample of 0..999 has mean near 500 and covers the whole range
        self.assertTrue(300 < float(vals.mean()) < 700)
        self.assertGreater(float(vals.max()), 700)
        self.assertLess(float(vals.min()), 300)

    def test_reservoir_is_row_uniform_across_calls(self):
        # a 300-row call and a 700-row call: rows must be kept in proportion to row counts
        for order in ("small_first", "large_first"):
            kept_small = 0
            trials = 120
            for seed in range(trials):
                r = C.Reservoir(100, 1, torch.Generator().manual_seed(seed))
                small = torch.zeros(300, 1, dtype=torch.bfloat16)
                large = torch.ones(700, 1, dtype=torch.bfloat16)
                for rows, cid in ((small, 1), (large, 2)) if order == "small_first" else ((large, 2), (small, 1)):
                    r.add(rows, call=cid, amax=float(cid))
                self.assertEqual(r.filled, 100)
                kept_small += int((r.data()[:, 0] == 0).sum())
                # call ids and amax travel with the rows
                self.assertTrue(bool(((r.call[:100] == 1) == (r.data()[:, 0] == 0)).all()))
                self.assertTrue(bool((r.amax[:100] == r.call[:100].float()).all()))
            mean = kept_small / trials
            self.assertTrue(26 < mean < 34, (order, mean))  # expected 30 of 100

    def test_reservoir_collisions_resolved_in_stream_order(self):
        r = C.Reservoir(4, 1, torch.Generator().manual_seed(0))
        plan = r.plan(4)
        self.assertEqual(plan, {0: 0, 1: 1, 2: 2, 3: 3})
        for _ in range(50):
            plan = r.plan(1000)
            self.assertTrue(all(0 <= slot < 4 and 0 <= j < 1000 for slot, j in plan.items()))
            self.assertLessEqual(len(plan), 4)

    def test_hooks_hold_no_strong_reference_to_models(self):
        import gc
        import weakref

        net = self._tiny()
        col = C.Collector(["blocks.0.fc1", "blocks.0.fc2", "blocks.1.fc1", "blocks.1.fc2"])
        self.assertEqual(col.maybe_attach(net), 4)
        ref = weakref.ref(net)
        del net
        gc.collect()
        self.assertIsNone(ref())
        col.close()
        self.assertEqual(col.handles, [])

    def test_only_nn_linear_modules_are_hooked(self):
        class Fake(torch.nn.Module):  # 2D weight, not an nn.Linear
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(4, 4))

        net = torch.nn.Module()
        net.a = Fake()
        net.b = torch.nn.Linear(4, 4)
        col = C.Collector(["a", "b"], min_fraction=0.0)
        self.assertEqual(col.attach(net), 1)
        self.assertEqual(list(col.stats), ["b"])

    def test_map_module_names(self):
        m, p = C.map_module_names(["blocks.0.a", "blocks.1.a", "x"], ["diffusion_model.blocks.0.a", "diffusion_model.blocks.1.a"])
        self.assertEqual(p, "diffusion_model.")
        self.assertEqual(m, {"blocks.0.a": "diffusion_model.blocks.0.a", "blocks.1.a": "diffusion_model.blocks.1.a"})
        m, p = C.map_module_names(["blocks.0.a"], ["blocks.0.a"])
        self.assertEqual(p, "")

    def _tiny(self):
        net = torch.nn.Module()
        net.blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
        for b in net.blocks:
            b.fc1 = torch.nn.Linear(32, 64)
            b.fc2 = torch.nn.Linear(64, 32)
        net.out = torch.nn.Linear(32, 4)  # not in the layer list
        return net

    def test_hooks_capture_and_subsample(self):
        net = self._tiny()
        names = ["blocks.0.fc1", "blocks.0.fc2", "blocks.1.fc1", "blocks.1.fc2"]
        col = C.Collector(names, max_tokens_per_layer=20, timestep_samples=2, steps=4, seed=3)
        self.assertEqual(col.attach(net), 4)
        self.assertEqual(col.capture, [0, 3])
        col.begin_run()
        with torch.inference_mode():
            for step in range(4):
                t = 1.0 - step * 0.25
                for _cfg in range(2):  # cond and uncond: same timestep, two calls
                    col.call_start(t)
                    x = torch.randn(2, 30, 32)  # 60 rows per call
                    h = net.blocks[0].fc2(net.blocks[0].fc1(x))
                    net.blocks[1].fc2(net.blocks[1].fc1(h))
                    net.out(h)
                    col.call_end()
        col.end_run()
        self.assertEqual(col.groups_total, 4)
        out = Path(tempfile.mkdtemp())
        meta = col.finish(out)
        self.assertEqual(sorted(meta), sorted(names))
        for n, m in meta.items():
            self.assertEqual(m["calls"], 8)
            self.assertEqual(m["calls_per_step"], 2)
            self.assertEqual(m["tokens_per_call"], 60)
            self.assertLessEqual(m["rows"], 20)
            self.assertGreater(m["rows"], 0)
            d = torch.load(out / m["file"], weights_only=True)
            self.assertEqual(d["x"].dtype, torch.bfloat16)
            self.assertEqual(d["x"].shape, (m["rows"], m["in_features"]))
            self.assertEqual(set(d["bucket"].tolist()), {0, 1})  # both capture groups represented
        self.assertIsNotNone(col.baseline_step_ms())
        col.close()
        # hooks are gone
        before = meta["blocks.0.fc1"]["calls"]
        net.blocks[0].fc1(torch.randn(1, 32))
        self.assertEqual(col.stats["blocks.0.fc1"].calls, before)

    def test_rows_are_real_layer_inputs(self):
        net = self._tiny()
        col = C.Collector(["blocks.0.fc1"], max_tokens_per_layer=8, timestep_samples=1, steps=1, seed=0)
        col.attach(net)
        col.begin_run()
        x = torch.randn(1, 40, 32)
        col.call_start(0.5)
        with torch.inference_mode():
            net.blocks[0].fc1(x)
        col.call_end()
        col.end_run()
        rows = col.stats["blocks.0.fc1"].buckets[0].data().float()
        self.assertEqual(rows.shape[0], 8)
        xb = x.reshape(40, 32).to(torch.bfloat16).float()
        for r in rows:  # every captured row is one of the input rows
            self.assertTrue(bool((xb == r).all(dim=1).any()))

    def test_model_with_few_matches_is_ignored(self):
        net = self._tiny()
        col = C.Collector(["other.layer.%d" % i for i in range(10)] + ["blocks.0.fc1"])
        self.assertEqual(col.attach(net), 0)
        self.assertEqual(col.ignored_models, 1)

    def test_new_pass_resets_group_index(self):
        col = C.Collector(["a"], timestep_samples=1, steps=2)
        col.begin_run()
        for t in (1.0, 0.5, 0.0, 1.0, 0.5):  # second pass starts when t goes up again
            col.call_start(t)
            col.call_end()
        col.end_run()
        self.assertEqual([g["idx"] for g in col.group_log], [0, 1, 2, 0, 1])


WORKFLOW = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "old.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "te.safetensors"}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["2", 0]}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["2", 0]}},
    "5": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["3", 0], "guidance": 3.5}},
    "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["4", 0],
                                               "seed": 5, "steps": 20, "cfg": 1.0, "latent_image": ["7", 0]}},
    "7": {"class_type": "EmptyLatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
    "8": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "x"}},
    "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": 7}},
}


class TestPatchWorkflow(unittest.TestCase):
    def test_substitutes(self):
        wf, info = C.patch_workflow(WORKFLOW, prompt="a fox", seed=99, steps=4, model_name="m.safetensors")
        self.assertEqual(wf["1"]["inputs"]["unet_name"], "m.safetensors")
        self.assertEqual(wf["3"]["inputs"]["text"], "a fox")          # reached through FluxGuidance
        self.assertEqual(wf["4"]["inputs"]["text"], "blurry")         # negative left alone
        self.assertEqual(wf["6"]["inputs"]["seed"], 99)
        self.assertEqual(wf["9"]["inputs"]["noise_seed"], 99)
        self.assertEqual(wf["6"]["inputs"]["steps"], 4)
        self.assertEqual(WORKFLOW["6"]["inputs"]["steps"], 20)        # input not mutated
        self.assertEqual(info["model_node"], "1")
        self.assertEqual(info["text_inputs"], [("3", "text")])

    def test_model_node_override(self):
        wf = json.loads(json.dumps(WORKFLOW))
        wf["10"] = {"class_type": "MyCustomLoader", "inputs": {"model_name": "x.safetensors"}}
        out, info = C.patch_workflow(wf, model_name="z.safetensors", model_node=10)
        self.assertEqual(out["10"]["inputs"]["model_name"], "z.safetensors")
        self.assertEqual(out["1"]["inputs"]["unet_name"], "old.safetensors")
        with self.assertRaises(ValueError):
            C.patch_workflow(wf, model_name="z", model_node="99")

    def test_no_sampler_falls_back_to_text_encoders(self):
        wf = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "x", "clip": ["2", 0]}}}
        out, info = C.patch_workflow(wf, prompt="p")
        self.assertEqual(out["1"]["inputs"]["text"], "p")
        self.assertTrue(info["notes"])

    def _through_controlnet(self):
        wf = json.loads(json.dumps(WORKFLOW))
        wf["11"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": ["5", 0], "negative": ["4", 0], "strength": 1.0}}
        wf["6"]["inputs"].update(positive=["11", 0], negative=["11", 1])
        return wf

    def test_negative_prompt_survives_a_node_with_both_prompts(self):
        out, info = C.patch_workflow(self._through_controlnet(), prompt="a fox")
        self.assertEqual(out["3"]["inputs"]["text"], "a fox")
        self.assertEqual(out["4"]["inputs"]["text"], "blurry")
        self.assertEqual(info["text_inputs"], [("3", "text")])

    def test_encoders_with_one_text_per_model(self):
        for keys in (("clip_l", "t5xxl"), ("clip_l", "clip_g", "t5xxl"), ("clip_l", "clip_g", "t5xxl", "llama"),
                     ("clip_l", "qwen25_7b"), ("user_prompt",)):
            wf = json.loads(json.dumps(WORKFLOW))
            for nid in ("3", "4"):
                wf[nid] = {"class_type": "Encoder", "inputs": {"clip": ["2", 0], **{k: "old " + nid for k in keys}}}
            out, info = C.patch_workflow(wf, prompt="a fox")
            self.assertEqual([out["3"]["inputs"][k] for k in keys], ["a fox"] * len(keys))
            self.assertEqual([out["4"]["inputs"][k] for k in keys], ["old 4"] * len(keys))

    def test_linked_text_beside_a_literal_one_is_patched_too(self):
        wf = json.loads(json.dumps(WORKFLOW))
        wf["3"] = {"class_type": "CLIPTextEncodeFlux", "inputs": {"clip": ["2", 0], "clip_l": ["12", 0], "t5xxl": "old"}}
        wf["12"] = {"class_type": "TextBox", "inputs": {"text": "old"}}
        out, _ = C.patch_workflow(wf, prompt="a fox")
        self.assertEqual((out["3"]["inputs"]["t5xxl"], out["12"]["inputs"]["text"]), ("a fox", "a fox"))

    def _filled(self, wf):
        out, info = C.patch_workflow(wf, prompt="NEW")
        self.assertEqual(info["notes"], [])
        return [nid for nid, node in out.items() if "NEW" in node["inputs"].values()]

    def test_text_of_a_detector_beside_the_prompt_is_left_alone(self):
        for key in ("image", "mask"):
            wf = self._through_controlnet()
            wf["11"]["inputs"][key] = ["12", 0]
            wf["12"] = {"class_type": "GroundingDinoSAMSegment", "inputs": {"prompt": "face"}}
            self.assertEqual(self._filled(wf), ["3"])
            wf["12"] = {"class_type": "SAM3_Detect", "inputs": {"conditioning": ["13", 0]}}
            wf["13"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "face", "clip": ["2", 0]}}
            self.assertEqual(self._filled(wf), ["3"])

    def test_walk_passes_switches_and_falls_back_to_other_inputs(self):
        wf = self._through_controlnet()
        wf["11"]["inputs"]["positive"] = ["12", 0]
        wf["12"] = {"class_type": "Switch", "inputs": {"condition": ["13", 0], "if_true": ["5", 0]}}
        wf["13"] = {"class_type": "Compare", "inputs": {"a": 1}}
        self.assertEqual(self._filled(wf), ["3"])
        wf["3"] = {"class_type": "MyEncoder", "inputs": {"conditioning": ["14", 0], "caption": ["15", 0]}}
        wf["14"] = {"class_type": "EmptyConditioning", "inputs": {}}
        wf["15"] = {"class_type": "TextBox", "inputs": {"text": "old"}}
        self.assertEqual(self._filled(wf), ["15"])

    def test_text_computed_by_another_node_is_replaced(self):
        wf = json.loads(json.dumps(WORKFLOW))
        wf["3"]["inputs"]["text"] = ["12", 0]
        wf["12"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "old"}}
        self.assertEqual(self._filled(wf), ["3"])
        wf["12"] = {"class_type": "Describe", "inputs": {"prompt": "describe the image", "image": ["7", 0]}}
        self.assertEqual(self._filled(wf), ["3"])
        # a text box the negative encoder reads too must keep its text
        wf["12"] = {"class_type": "TextBox", "inputs": {"text": "old"}}
        wf["4"]["inputs"]["text"] = ["12", 0]
        self.assertEqual(self._filled(wf), ["3"])

    def test_only_the_sampler_decides_which_prompt_is_positive(self):
        wf = self._through_controlnet()
        wf["12"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["13", 0], "negative": ["4", 0]}}
        wf["13"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "other", "clip": ["2", 0]}}
        wf["6"]["inputs"]["negative"] = ["12", 1]
        self.assertEqual(self._filled(wf), ["3"])

    def test_extra_positive_input_keeps_its_text(self):
        # positive_pose of WanAnimate2ToVideo describes the motion, not the picture
        wf = self._through_controlnet()
        wf["11"]["class_type"] = "WanAnimate2ToVideo"
        wf["11"]["inputs"] = {"positive_pose": ["12", 0], **wf["11"]["inputs"]}
        wf["12"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "the person dances", "clip": ["2", 0]}}
        self.assertEqual(self._filled(wf), ["3"])

    def test_dual_cfg_guider(self):
        wf = json.loads(json.dumps(WORKFLOW))
        wf["6"] = {"class_type": "DualCFGGuider", "inputs": {"model": ["1", 0], "cond1": ["5", 0], "cond2": ["10", 0],
                                                             "negative": ["4", 0]}}
        wf["10"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}}
        self.assertEqual(self._filled(wf), ["3"])

    def test_missing_pieces_raise(self):
        with self.assertRaises(ValueError):
            C.patch_workflow({"1": {"class_type": "EmptyLatentImage", "inputs": {}}}, prompt="p")
        with self.assertRaises(ValueError):
            C.patch_workflow({"1": {"class_type": "EmptyLatentImage", "inputs": {}}}, model_name="m")


class TestExecutorIntegration(unittest.TestCase):
    """The whole path: workflow patching, ComfyUI's executor on the CPU, hooks on a real
    comfy BaseModel.apply_model call path, shards on disk. Uses fake nodes and a tiny net."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model_path = cls.dir / "tiny_dit.safetensors"
        H.write_synthetic_model(cls.model_path)
        cls.restore = H.install_fake_nodes()

    @classmethod
    def tearDownClass(cls):
        C.Probe.uninstall()
        cls.restore()
        cls.tmp.cleanup()

    def test_run_calibration(self):
        wf = H.FAKE_WORKFLOW
        (self.dir / "wf.json").write_text(json.dumps(wf), encoding="utf-8")
        job = {
            "schema": "mqo/1", "kind": "job", "name": "tiny", "workflow": "wf.json",
            "calibration": {"prompts": ["a", "b"], "seeds": [1, 2], "steps": 4, "max_tokens_per_layer": 16,
                            "timestep_samples": 2},
        }
        insp = I.list_layers(self.model_path)
        layers = [l for l in I.quantizable(insp) if l["block"] == "blocks.0"]
        self.assertEqual(len(layers), 4)
        out = self.dir / "run"
        meta = C.run_calibration(job, self.dir, {"model": self.model_path, "extra_files": []}, out, layers)
        self.assertEqual(meta["groups_total"], 8)  # 2 runs x 4 steps
        self.assertEqual(sorted(meta["layers"]), sorted(l["name"] for l in layers))
        for n, m in meta["layers"].items():
            self.assertEqual(m["calls"], 16)
            self.assertEqual(m["calls_per_step"], 2)
            self.assertEqual(m["tokens_per_call"], 8)
            self.assertTrue(0 < m["rows"] <= 16, m)
            x = C.load_shard(out / "calibration", m)
            self.assertEqual(tuple(x.shape), (m["rows"], m["in_features"]))
        self.assertIsNotNone(meta["baseline_step_ms"])
        self.assertTrue((out / "calibration" / "meta.json").is_file())
        # the executor really ran the substituted values
        self.assertEqual([r["prompt"] for r in meta["runs"]], ["a", "b"])
        self.assertIsNone(C.Probe.active)
        self.assertEqual(meta["coverage"], {"matched": 4, "total": 4, "fraction": 1.0})
        d = C.load_shard_full(out / "calibration", meta["layers"]["blocks.0.attn.qkv"])
        self.assertEqual(set(d), {"name", "x", "bucket", "call", "amax"})
        self.assertEqual(d["call"].shape[0], d["x"].shape[0])
        self.assertTrue(bool((d["amax"] > 0).all()))
        # amax is the amax of the whole call, never below the amax of a captured row
        self.assertTrue(bool((d["x"].float().abs().amax(dim=1) <= d["amax"] + 1e-2).all()))

    def test_low_coverage_fails_unless_allowed(self):
        wf = H.FAKE_WORKFLOW
        (self.dir / "wf2.json").write_text(json.dumps(wf), encoding="utf-8")
        insp = I.list_layers(self.model_path)
        real = [l for l in I.quantizable(insp) if l["block"] == "blocks.0"]
        bogus = [dict(l, name="other." + l["name"]) for l in I.quantizable(insp) if l["block"] != "blocks.0"]
        job = {"workflow": "wf2.json", "calibration": {"prompts": ["a"], "seeds": [1], "steps": 2,
                                                       "timestep_samples": 1, "max_tokens_per_layer": 8}}
        files = {"model": self.model_path, "extra_files": []}
        with self.assertRaisesRegex(RuntimeError, "hooked only"):
            C.run_calibration(job, self.dir, files, self.dir / "lc1", real + bogus)
        job["calibration"]["allow_low_coverage"] = True
        meta = C.run_calibration(job, self.dir, files, self.dir / "lc2", real + bogus)
        self.assertEqual(meta["coverage"]["matched"], 4)
        self.assertEqual(meta["coverage"]["total"], len(real + bogus))
        self.assertTrue(any("hook coverage" in n for n in meta["notes"]))


class TestBaselineUnits(unittest.TestCase):
    def _timed(self, col, ms_and_off):
        """One group per entry: sleep ``ms``, report ``offloaded`` (None = unknown)."""
        import time

        col.begin_run()
        for i, (ms, off) in enumerate(ms_and_off):
            col.call_start(1.0 - i * 0.1)
            time.sleep(ms / 1000.0)
            col.call_end()
            if off is not None:
                col.note_offload(off, 1000)
        col.end_run()

    def test_timing_run_drops_its_first_group(self):
        col = C.Collector(["a"], timestep_samples=2, steps=2)  # both groups are capture groups
        self._timed(col, [(0, None)] * 2)
        self.assertIsNone(col.baseline_step_ms())  # the bug: nothing uncaptured to average
        col.begin_timing_run()
        self._timed(col, [(80, None), (1, None), (1, None)])
        self.assertEqual(len(col.timing_log), 3)
        ms = col.baseline_step_ms()
        self.assertLess(ms, 40)  # the 80 ms warm-up group is not in the mean
        self.assertEqual(col.groups_total, 2)  # the calibration counters did not move
        self.assertEqual(len(col.group_log), 2)
        # a timing run with one group keeps it
        col2 = C.Collector(["a"], timestep_samples=1, steps=1)
        self._timed(col2, [(0, None)])
        col2.begin_timing_run()
        self._timed(col2, [(5, None)])
        self.assertGreaterEqual(col2.baseline_step_ms(), 4)

    def test_offload_is_the_maximum_over_the_baseline_groups(self):
        col = C.Collector(["a"], timestep_samples=1, steps=4)  # capture group 2 only
        self._timed(col, [(0, 900), (0, 100), (0, 300), (0, 200)])
        # baseline groups: idx 0 (warm-up, dropped), 1, 3 (idx 2 is captured): max(100, 200)
        self.assertEqual(col.baseline_offload(), (200, 1000))

    def test_offload_unknown_when_never_read(self):
        col = C.Collector(["a"], timestep_samples=1, steps=3)
        self._timed(col, [(0, None)] * 3)
        self.assertIsNotNone(col.baseline_step_ms())
        self.assertEqual(col.baseline_offload(), (None, None))

    def test_begin_timing_run_blocks_rehooking(self):
        net = torch.nn.Module()
        net.fc = torch.nn.Linear(4, 4)
        col = C.Collector(["fc"])
        self.assertEqual(col.maybe_attach(net), 1)
        col.begin_timing_run()
        self.assertEqual(len(net.fc._forward_pre_hooks), 0)
        self.assertEqual(col.maybe_attach(net), 0)
        other = torch.nn.Module()
        other.fc = torch.nn.Linear(4, 4)  # a model object ComfyUI loaded afresh
        self.assertEqual(col.maybe_attach(other), 0)
        self.assertEqual(len(other.fc._forward_pre_hooks), 0)

    def test_read_offload_reads_the_patcher_and_fails_soft(self):
        class M:
            pass

        m = M()
        self.assertIsNone(C.read_offload(m))  # no current_patcher
        m.current_patcher = None
        self.assertIsNone(C.read_offload(m))
        m.current_patcher = object()  # lacks the methods
        self.assertIsNone(C.read_offload(m))
        m.current_patcher = H.FakePatcher(1000, 250)
        self.assertEqual(C.read_offload(m), (750, 1000))
        m.current_patcher = H.FakePatcher(1000, 2000)  # loaded > size: never negative
        self.assertEqual(C.read_offload(m), (0, 1000))

        class Boom:
            def model_size(self):
                raise RuntimeError("x")

        m.current_patcher = Boom()
        self.assertIsNone(C.read_offload(m))


    def test_one_unreadable_group_makes_the_offload_unknown(self):
        col = C.Collector(["a"], timestep_samples=1, steps=4)  # capture group 2 only
        # baseline groups are idx 1 and 3 (idx 0 is the dropped warm-up); idx 1 is a known zero
        self._timed(col, [(0, 500), (0, 0), (0, 300), (0, None)])
        off, size = col.baseline_offload()
        self.assertIsNone(off)  # a known zero must not hide the unknown group
        self.assertEqual(size, 1000)

    def test_an_unreadable_call_makes_its_group_unknown(self):
        col = C.Collector(["a"], timestep_samples=1, steps=3)
        col.begin_run()
        for i in range(3):
            col.call_start(1.0 - i * 0.1)
            col.call_end()
            col.note_offload(0, 1000)
            col.note_offload(None, None)  # the second (cfg) call could not be read
        col.end_run()
        self.assertTrue(all(g["offloaded"] is None for g in col.group_log))
        self.assertEqual(col.baseline_offload()[0], None)

    def test_none_timestep_followed_by_a_number_does_not_raise(self):
        col = C.Collector(["a"], timestep_samples=1, steps=8)
        col.begin_run()
        for t in (None, 0.5, None, None, 0.7, 0.2):
            col.call_start(t)
            col.call_end()
        col.end_run()
        self.assertEqual(len(col.group_log), 6)  # a call without a timestep is its own group

    def test_none_timestep_groups_are_separate_in_timing_mode_too(self):
        for timing in (False, True):
            col = C.Collector(["a"], timestep_samples=1, steps=8)
            if timing:
                col.begin_timing_run()
            col.begin_run()
            for t in (None, None, 0.5, None):
                col.call_start(t)
                col.call_end()
            col.end_run()
            log = col.timing_log if timing else col.group_log
            self.assertEqual(len(log), 4, timing)


class TestTimingRun(unittest.TestCase):
    """``timestep_samples >= steps`` makes every group a capture group: the baseline must come
    from one extra run that captures nothing."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model_path = cls.dir / "tiny_dit.safetensors"
        H.write_synthetic_model(cls.model_path)
        cls.restore = H.install_fake_nodes()
        (cls.dir / "wf.json").write_text(json.dumps(H.FAKE_WORKFLOW), encoding="utf-8")
        insp = I.list_layers(cls.model_path)
        cls.layers = [l for l in I.quantizable(insp) if l["block"] == "blocks.0"]

    @classmethod
    def tearDownClass(cls):
        C.Probe.uninstall()
        cls.restore()
        cls.tmp.cleanup()

    def _run(self, name, *, benchmark=True, samples=4, patcher=None, fail_on_sample=None):
        state = H.reset_fake_state(patcher, fail_on_sample)
        job = {
            "schema": "mqo/1", "kind": "job", "name": "t", "workflow": "wf.json",
            "calibration": {"prompts": ["a", "b"], "seeds": [1, 2], "steps": 4, "max_tokens_per_layer": 16,
                            "timestep_samples": samples},
            "measure": {"benchmark": benchmark},
        }
        out = self.dir / name
        meta = C.run_calibration(job, self.dir, {"model": self.model_path, "extra_files": []}, out, self.layers)
        return meta, out, dict(state, hook_counts=list(state["hook_counts"]))

    def test_all_groups_captured_gives_a_baseline_and_changes_nothing_else(self):
        with_t, out_a, st_a = self._run("t_on", benchmark=True)
        without, out_b, st_b = self._run("t_off", benchmark=False)
        self.assertIsNotNone(with_t["baseline_step_ms"])
        self.assertGreater(with_t["baseline_step_ms"], 0)
        self.assertIsNone(without["baseline_step_ms"])
        self.assertEqual(st_a["samples"], 3)  # two calibration runs + the timing run
        self.assertEqual(st_b["samples"], 2)  # benchmark off: no extra run
        # hooks attach on the first model call (so run 1 starts with none), stay on for run 2 and are
        # really gone for the timing run
        self.assertEqual(st_a["hook_counts"], [0, 4, 0])
        self.assertEqual(st_b["hook_counts"], [0, 4])
        for k in ("groups_total", "steps", "capture_groups", "runs", "coverage"):
            self.assertEqual(with_t[k], without[k], k)
        self.assertEqual(with_t["groups_total"], 8)
        self.assertEqual(sorted(with_t["layers"]), sorted(without["layers"]))
        for n, m in with_t["layers"].items():
            o = without["layers"][n]
            for k in ("calls", "calls_per_step", "rows", "tokens_per_call", "in_features", "file"):
                self.assertEqual(m[k], o[k], (n, k))
            self.assertEqual(m["calls"], 16)
            self.assertEqual(m["calls_per_step"], 2)
            a = C.load_shard_full(out_a / "calibration", m)
            b = C.load_shard_full(out_b / "calibration", o)
            for k in ("x", "bucket", "call", "amax"):
                self.assertTrue(torch.equal(a[k], b[k]), (n, k))
        on_disk = json.loads((out_a / "calibration" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["baseline_step_ms"], with_t["baseline_step_ms"])
        self.assertTrue(any("extra run" in n for n in with_t["notes"]))
        self.assertIsNone(C.Probe.active)

    def test_no_extra_run_when_some_groups_are_uncaptured(self):
        meta, _, st = self._run("t_unc", benchmark=True, samples=2)
        self.assertEqual(st["samples"], 2)
        self.assertEqual(st["hook_counts"], [0, 4])
        self.assertIsNotNone(meta["baseline_step_ms"])
        self.assertEqual(meta["groups_total"], 8)
        self.assertFalse(any("extra run" in n or "timing run" in n for n in meta["notes"]))

    def test_a_failing_timing_run_keeps_the_calibration(self):
        meta, out, st = self._run("t_fail", benchmark=True, fail_on_sample=3)
        self.assertEqual(st["samples"], 3)
        self.assertIsNone(meta["baseline_step_ms"])
        self.assertIsNone(meta["baseline_offloaded_bytes"])
        self.assertTrue(any(n.startswith("timing run failed:") and "no baseline step time" in n and "boom" in n
                            for n in meta["notes"]), meta["notes"])
        on_disk = json.loads((out / "calibration" / "meta.json").read_text(encoding="utf-8"))
        self.assertIsNone(on_disk["baseline_step_ms"])
        self.assertEqual(on_disk["groups_total"], 8)
        for n, m in on_disk["layers"].items():
            self.assertEqual(m["calls"], 16)
            self.assertTrue((out / "calibration" / m["file"]).is_file())
        self.assertIsNone(C.Probe.active)

    def test_offload_is_recorded_for_the_timing_run(self):
        meta, _, _ = self._run("t_off1", patcher=H.FakePatcher(1000, 400))
        self.assertEqual(meta["baseline_offloaded_bytes"], 600)
        self.assertEqual(meta["baseline_model_bytes"], 1000)

    def test_offload_is_recorded_for_the_normal_baseline_too(self):
        meta, _, _ = self._run("t_off2", samples=2, patcher=H.FakePatcher(1000, 400))
        self.assertEqual(meta["baseline_offloaded_bytes"], 600)

    def test_offload_zero_and_unknown(self):
        meta, _, _ = self._run("t_off3", patcher=H.FakePatcher(1000, 1000))
        self.assertEqual(meta["baseline_offloaded_bytes"], 0)
        meta, _, _ = self._run("t_off4", patcher=None)  # no patcher on the model
        self.assertIsNotNone(meta["baseline_step_ms"])
        self.assertIsNone(meta["baseline_offloaded_bytes"])
        meta, _, _ = self._run("t_off5", patcher=object())  # a patcher without the methods
        self.assertIsNone(meta["baseline_offloaded_bytes"])
        meta, _, _ = self._run("t_off6", benchmark=False, samples=2, patcher=H.FakePatcher(1000, 400))
        self.assertEqual(meta["baseline_offloaded_bytes"], 600)  # meta always records it; the report gates on benchmark


    def _run_job(self, name, *, layers=None, on_sample=None, benchmark=True):
        H.reset_fake_state(None, None, on_sample)
        job = {
            "schema": "mqo/1", "kind": "job", "name": "t", "workflow": "wf.json",
            "calibration": {"prompts": ["a", "b"], "seeds": [1, 2], "steps": 4, "max_tokens_per_layer": 16,
                            "timestep_samples": 4},
            "measure": {"benchmark": benchmark},
        }
        out = self.dir / name
        return out, lambda: C.run_calibration(job, self.dir, {"model": self.model_path, "extra_files": []}, out,
                                              layers or self.layers)

    def _snapshot_at_timing_run(self, out):
        """``on_sample`` hook: at the 3rd sampler start (the timing run) record what is on disk."""
        snap = {}

        def on_sample(n):
            if n != 3:
                return
            p = out / "calibration" / "meta.json"
            snap["exists"] = p.is_file()
            if p.is_file():
                m = json.loads(p.read_text(encoding="utf-8"))
                snap["meta"] = m
                snap["shards"] = all((out / "calibration" / l["file"]).is_file()
                                     for l in m["layers"].values() if l["file"])
            snap["buckets"] = sum(len(st.buckets) for st in C.Probe.active.stats.values())

        return snap, on_sample

    def test_meta_and_shards_are_on_disk_and_reservoirs_freed_before_the_timing_run(self):
        out = self.dir / "t_pre"
        snap, on_sample = self._snapshot_at_timing_run(out)
        out_, go = self._run_job("t_pre", on_sample=on_sample)
        meta = go()
        self.assertTrue(snap["exists"])
        self.assertIsNone(snap["meta"]["baseline_step_ms"])
        self.assertEqual(snap["meta"]["groups_total"], 8)
        self.assertEqual(len(snap["meta"]["layers"]), 4)
        self.assertTrue(snap["shards"])
        self.assertEqual(snap["buckets"], 0)  # activation reservoirs were released before the timing run
        final = json.loads((out / "calibration" / "meta.json").read_text(encoding="utf-8"))
        self.assertIsNotNone(final["baseline_step_ms"])  # rewritten afterwards
        self.assertEqual(final["layers"], meta["layers"])
        for k in ("groups_total", "runs", "coverage", "steps"):
            self.assertEqual(snap["meta"][k], final[k], k)

    def test_a_crash_in_the_timing_run_keeps_a_usable_calibration(self):
        class Die(BaseException):
            pass

        out = self.dir / "t_die"

        def on_sample(n):
            if n == 3:
                raise Die()

        out_, go = self._run_job("t_die", on_sample=on_sample)
        with self.assertRaises(Die):
            go()
        meta = json.loads((out / "calibration" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["kind"], "calibration")
        self.assertIsNone(meta["baseline_step_ms"])
        self.assertEqual(meta["groups_total"], 8)
        for l in meta["layers"].values():
            self.assertEqual(l["calls"], 16)
            self.assertEqual(tuple(C.load_shard(out / "calibration", l).shape), (l["rows"], l["in_features"]))
        self.assertIsNone(C.Probe.active)

    def test_no_timing_run_when_coverage_is_too_low(self):
        insp = I.list_layers(self.model_path)
        bogus = [dict(l, name="other." + l["name"]) for l in I.quantizable(insp) if l["block"] != "blocks.0"]
        out, go = self._run_job("t_lowcov", layers=self.layers + bogus)
        with self.assertRaisesRegex(RuntimeError, "hooked only"):
            go()
        self.assertEqual(H.FAKE_STATE["samples"], 2)  # no extra render for a run that is refused
        meta = json.loads((out / "calibration" / "meta.json").read_text(encoding="utf-8"))
        self.assertIsNone(meta["baseline_step_ms"])
        self.assertLess(meta["coverage"]["fraction"], 0.5)


class TestCalibrationMemory(unittest.TestCase):
    """A real Flux2-shaped model through ComfyUI's UNETLoader / CFGGuider / SamplerCustomAdvanced.

    Regression for the 70 GB blow-up: calibration reset the executor after every run, the dropped
    model sat in reference cycles and nothing collected it, so one more copy stayed alive per run.
    Automatic gc is off here, so only mqo's own clean-up can free a model.
    """

    N_RUNS = 5

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model_path = cls.dir / "tiny_flux2.safetensors"
        H.write_flux2_tiny(cls.model_path)
        (cls.dir / "wf.json").write_text(json.dumps(H.flux2_workflow(cls.model_path.name)), encoding="utf-8")
        cls.layers = I.quantizable(I.list_layers(cls.model_path))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _job(self, prompts=None, workflow="wf.json"):
        return {
            "schema": "mqo/1", "kind": "job", "name": "mem", "workflow": workflow, "model_node": "1",
            "calibration": {"prompts": prompts or [f"p{i}" for i in range(self.N_RUNS)], "seeds": [1], "steps": 1,
                            "max_tokens_per_layer": 8, "timestep_samples": 1, "allow_low_coverage": True},
        }

    def _calibrate(self, name, fail_on_run=None, prompts=None, workflow="wf.json"):
        """Run calibration with gc off; returns ``(counter, live_at_run_start, outcome)``."""
        import gc

        restore, state = H.install_flux2_fakes(fail_on_run)
        counter = H.BaseModelCounter()
        at_start = []
        orig_begin = C.Collector.begin_run

        def begin_run(col):
            at_start.append(counter.live)
            return orig_begin(col)

        C.Collector.begin_run = begin_run
        gc.collect()
        gc.disable()
        outcome = None
        try:
            try:
                outcome = C.run_calibration(self._job(prompts, workflow), self.dir, {"model": self.model_path, "extra_files": []},
                                            self.dir / name, self.layers)
            except RuntimeError as e:
                outcome = e
            live_after = counter.live  # measured with gc still off: only mqo's own clean-up counts
        finally:
            if gc.isenabled() is False:
                gc.enable()
            C.Collector.begin_run = orig_begin
            C.Probe.uninstall()
            counter.close()
            restore()
            gc.collect()
        return counter, at_start, outcome, live_after, state

    def test_one_model_at_a_time_and_none_left(self):
        counter, at_start, outcome, live_after, state = self._calibrate("ok")
        self.assertIsInstance(outcome, dict, outcome)
        self.assertEqual(len(at_start), self.N_RUNS)
        self.assertEqual(state["outputs"], self.N_RUNS)
        self.assertTrue(all(n <= 1 for n in at_start), f"live models at the start of each run: {at_start}")
        self.assertEqual(live_after, 0, "a model is still alive after run_calibration")
        self.assertGreaterEqual(len(counter.refs), 1)

    def test_identical_runs_still_execute_the_sampler(self):
        """Same prompt and seed every run: without a reset the executor would serve runs 2..N from
        its cache, capture nothing, and still record them."""
        counter, at_start, outcome, live_after, state = self._calibrate("same", prompts=["same"] * 4)
        self.assertIsInstance(outcome, dict, outcome)
        self.assertEqual(outcome["groups_total"], 4 * 1)  # runs x steps
        self.assertEqual(len(outcome["runs"]), 4)
        self.assertEqual(state["outputs"], 4)
        self.assertTrue(all(n <= 1 for n in at_start), at_start)
        self.assertEqual(live_after, 0)

    def test_a_run_that_captures_nothing_is_an_error(self):
        runner = mock.Mock()
        runner.run.return_value = {}
        col = C.Collector([], steps=1)
        with self.assertRaisesRegex(RuntimeError, "never evaluated the model"):
            C.execute_run(runner, col, {}, "1", "calibration run 2/3")

    def test_text_encoder_is_created_once_and_freed(self):
        (self.dir / "wf_clip.json").write_text(json.dumps(H.flux2_workflow(self.model_path.name, with_clip=True)),
                                               encoding="utf-8")
        counter, at_start, outcome, live_after, state = self._calibrate("clip", workflow="wf_clip.json")
        self.assertIsInstance(outcome, dict, outcome)
        self.assertEqual(state["encoders_created"], 1, "the encoder was loaded again for a later run")
        self.assertEqual(sum(r() is not None for r in state["encoders"]), 0, "the encoder is still alive")
        self.assertTrue(all(n <= 1 for n in at_start), at_start)
        self.assertEqual(live_after, 0)

    def test_nothing_left_when_a_run_raises(self):
        counter, at_start, outcome, live_after, state = self._calibrate("fail", fail_on_run=3)
        self.assertIsInstance(outcome, RuntimeError)
        self.assertIn("boom", str(outcome))  # the original error, not a clean-up error
        self.assertEqual(len(at_start), 3)
        self.assertTrue(all(n <= 1 for n in at_start), at_start)
        self.assertEqual(live_after, 0, "a model is still alive after a failed run_calibration")


GB = 10 ** 9


class TestSamplingVramBookkeeping(unittest.TestCase):
    """The plain-int maths of Collector.vram_begin / vram_end / vram_summary (no CUDA)."""

    def _eval(self, col, prev_peak, start, peak, loaded, size, counted=True):
        col.vram_begin(prev_peak, start)
        col.vram_end(peak, loaded, size, counted=counted)

    def test_other_models_resident_are_not_part_of_the_diffusion_figure(self):
        col = C.Collector([])
        self._eval(col, 0, 10 * GB, 12 * GB, 7 * GB, 9 * GB)  # a 10 GB text encoder is still on the GPU
        r = col.vram_summary()
        self.assertEqual(r["working_bytes"], 2 * GB)
        self.assertEqual(r["diffusion_bytes"], 9 * GB)  # 7 loaded + 2 working, not 12
        self.assertEqual(r["peak_bytes"], 12 * GB)
        self.assertEqual(r["weights_bytes"], 7 * GB)
        self.assertEqual(r["model_bytes"], 9 * GB)
        self.assertEqual(r["offloaded_bytes"], 2 * GB)

    def test_maximum_over_evaluations_and_working_never_negative(self):
        col = C.Collector([])
        self._eval(col, 0, 5, 8, 6, 6)  # working 3, diffusion 9
        self._eval(col, 8, 9, 4, 7, 7)  # peak below the start (an oddity): working 0, diffusion 7
        r = col.vram_summary()
        self.assertEqual((r["working_bytes"], r["diffusion_bytes"], r["weights_bytes"], r["peak_bytes"]), (3, 9, 7, 8))
        self.assertEqual(r["offloaded_bytes"], 0)

    def test_an_unreadable_patcher_makes_the_patcher_figures_null_but_keeps_the_peaks(self):
        col = C.Collector([])
        self._eval(col, 0, 10, 20, 5, 5)
        self._eval(col, 0, 10, 30, None, None)  # one reading failed
        self._eval(col, 0, 10, 15, 5, 5)  # a later good one must not hide it
        r = col.vram_summary()
        for k in ("weights_bytes", "diffusion_bytes", "model_bytes", "offloaded_bytes"):
            self.assertIsNone(r[k], k)
        self.assertEqual((r["peak_bytes"], r["working_bytes"]), (30, 20))

    def test_nothing_measured_is_none(self):
        self.assertIsNone(C.Collector([]).vram_summary())

    def test_whole_workflow_peak_survives_the_resets(self):
        col = C.Collector([])
        col.vram_begin(100, 10)  # the text encoder pushed the counter to 100 before the first reset
        col.vram_end(30, 5, 5)
        col.vram_begin(30, 10)
        col.vram_end(40, 5, 5)
        self.assertEqual(col.whole_peak(25), 100)
        self.assertEqual(col.whole_peak(None), 100)
        self.assertEqual(col.whole_peak(150), 150)  # the decode after sampling can be the largest

    def test_a_failed_evaluation_is_not_counted_but_its_peak_is_not_lost(self):
        col = C.Collector([])
        self._eval(col, 0, 10, 99, 5, 5, counted=False)
        self.assertIsNone(col.vram_summary())
        self.assertEqual(col.whole_peak(0), 99)


class FakeCuda:
    """Minimal stand-in for the torch.cuda memory API with a controllable counter."""

    def __init__(self, delay=0.0):
        self.peak = self.alloc = 0
        self.resets = 0
        self.log = []
        self.delay = delay

    def synchronize(self, d=None):
        pass

    def max_memory_allocated(self, d=None):
        self.log.append("max")
        return self.peak

    def reset_peak_memory_stats(self, d=None):
        import time

        self.log.append("reset")
        time.sleep(self.delay)
        self.resets += 1
        self.peak = self.alloc

    def memory_allocated(self, d=None):
        self.log.append("alloc")
        return self.alloc


class TestSamplingVramProbe(unittest.TestCase):
    """Probe.apply_model with torch.cuda mocked and a cuda-like x."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu()

    def _probe(self, fake, body, *, track=True, patcher=None):
        import types

        import comfy.model_base as mb

        self.addCleanup(setattr, C.Probe, "active", None)
        patch = mock.patch.object(mb.BaseModel, "apply_model", body)
        patch.start()
        self.addCleanup(patch.stop)
        C.Probe.install()
        self.addCleanup(C.Probe.uninstall)
        col = C.Collector([], timestep_samples=1, steps=4)
        col.track_vram = track
        col.capture = []
        C.Probe.active = col
        model = types.SimpleNamespace(diffusion_model=None, current_patcher=patcher)
        x = types.SimpleNamespace(is_cuda=True, device="cuda:0")
        cuda = [mock.patch.object(torch.cuda, n, getattr(fake, n)) for n in
                ("synchronize", "max_memory_allocated", "reset_peak_memory_stats", "memory_allocated")]
        for p in cuda:
            p.start()
            self.addCleanup(p.stop)
        col.begin_run()
        return col, model, x, mb

    def test_other_resident_models_and_whole_peak(self):
        fake = FakeCuda()
        fake.peak, fake.alloc = 15 * GB, 10 * GB  # text encoding left 10 GB allocated, peak was 15

        def body(self, x, t, *a, **k):
            fake.peak = 12 * GB
            return "out"

        col, model, x, mb = self._probe(fake, body, patcher=H.FakePatcher(9 * GB, 7 * GB))
        self.assertEqual(mb.BaseModel.apply_model(model, x, torch.tensor([0.5])), "out")
        r = col.vram_summary()
        self.assertEqual((r["working_bytes"], r["diffusion_bytes"], r["peak_bytes"]), (2 * GB, 9 * GB, 12 * GB))
        self.assertEqual(fake.resets, 1)
        self.assertEqual(col.whole_peak(fake.peak), 15 * GB)  # the true whole-workflow peak survived the reset

    def test_a_raising_evaluation_is_not_counted_and_its_exception_propagates(self):
        fake = FakeCuda()
        fake.alloc = 10

        def body(self, x, t, *a, **k):
            fake.peak = 50
            raise KeyError("sampler")

        col, model, x, mb = self._probe(fake, body, patcher=H.FakePatcher(9, 7))
        with self.assertRaisesRegex(KeyError, "sampler"):
            mb.BaseModel.apply_model(model, x, torch.tensor([0.5]))
        self.assertIsNone(col.vram_summary())
        self.assertEqual(col.whole_peak(0), 50)

    def test_a_failing_reset_never_raises(self):
        fake = FakeCuda()

        def bad_reset(d=None):
            raise RuntimeError("cuda gone")

        fake.reset_peak_memory_stats = bad_reset

        def ok(self, x, t, *a, **k):
            return "out"

        col, model, x, mb = self._probe(fake, ok, patcher=H.FakePatcher(9, 7))
        self.assertEqual(mb.BaseModel.apply_model(model, x, torch.tensor([0.5])), "out")
        self.assertIsNone(col.vram_summary())  # nothing armed, nothing counted

    def test_a_failing_read_after_a_failed_evaluation_does_not_mask_its_exception(self):
        fake = FakeCuda()
        real_max = fake.max_memory_allocated
        calls = []

        def flaky_max(d=None):
            calls.append(1)
            if len(calls) > 1:  # the read after the evaluation
                raise RuntimeError("cuda gone")
            return real_max(d)

        fake.max_memory_allocated = flaky_max

        def boom(self, x, t, *a, **k):
            raise KeyError("original")

        col, model, x, mb = self._probe(fake, boom, patcher=H.FakePatcher(9, 7))
        with self.assertRaisesRegex(KeyError, "original"):
            mb.BaseModel.apply_model(model, x, torch.tensor([0.5]))
        self.assertGreaterEqual(len(calls), 2)  # the after-read really ran and failed

    def test_a_failing_read_after_a_good_evaluation_returns_its_result(self):
        fake = FakeCuda()
        real_max = fake.max_memory_allocated
        calls = []

        def flaky_max(d=None):
            calls.append(1)
            if len(calls) > 1:
                raise RuntimeError("cuda gone")
            return real_max(d)

        fake.max_memory_allocated = flaky_max

        def ok(self, x, t, *a, **k):
            return "out"

        col, model, x, mb = self._probe(fake, ok, patcher=H.FakePatcher(9, 7))
        self.assertEqual(mb.BaseModel.apply_model(model, x, torch.tensor([0.5])), "out")
        self.assertIsNone(col.vram_summary())

    def test_one_unmeasured_evaluation_drops_the_record_and_keeps_the_earlier_peak(self):
        for broken in ("max_memory_allocated", "memory_allocated", "reset_peak_memory_stats"):
            with self.subTest(broken=broken):
                fake = FakeCuda()
                fake.peak, fake.alloc = 15 * GB, 10 * GB
                real, state = getattr(fake, broken), {"fail": True}

                def flaky(d=None, real=real, state=state):
                    if state["fail"]:
                        raise RuntimeError("cuda gone")
                    return real(d)

                setattr(fake, broken, flaky)

                def body(self, x, t, *a, **k):
                    return "out"

                col, model, x, mb = self._probe(fake, body, patcher=H.FakePatcher(9 * GB, 7 * GB))
                self.assertEqual(mb.BaseModel.apply_model(model, x, torch.tensor([0.9])), "out")
                state["fail"] = False
                self.assertEqual(mb.BaseModel.apply_model(model, x, torch.tensor([0.5])), "out")
                self.assertEqual(col._ev_n, 1)  # the second one was measured...
                self.assertIsNone(col.vram_summary())  # ...but the record would be incomplete
                self.assertEqual(col.whole_peak(fake.peak), 15 * GB)
                C.Probe.uninstall()

    def test_calibration_default_makes_no_peak_stat_calls(self):
        fake = FakeCuda()

        def ok(self, x, t, *a, **k):
            return "out"

        col, model, x, mb = self._probe(fake, ok, track=False, patcher=H.FakePatcher(9, 7))
        self.assertFalse(C.Collector([]).track_vram)
        mb.BaseModel.apply_model(model, x, torch.tensor([0.5]))
        self.assertEqual(fake.log, [])  # neither reset_peak_memory_stats nor max_memory_allocated
        self.assertIsNone(col.vram_summary())

    def test_the_step_time_excludes_the_measurement(self):
        import time

        fake = FakeCuda(delay=0.15)  # a slow reset must not show up in the step time

        def body(self, x, t, *a, **k):
            time.sleep(0.01)
            return "out"

        col, model, x, mb = self._probe(fake, body, patcher=H.FakePatcher(9, 7))
        mb.BaseModel.apply_model(model, x, torch.tensor([0.5]))
        col.end_run()
        ms = col.group_log[0]["ms"]
        self.assertGreaterEqual(ms, 9)
        self.assertLess(ms, 100)


class TestRunnerResultShapes(unittest.TestCase):
    """``WorkflowRunner.run`` reads the result from a returned PromptRun (new ComfyUI) or from the
    executor itself (old ComfyUI)."""

    def _runner(self, executor):
        import types

        r = object.__new__(C.WorkflowRunner)
        r.executor = executor

        async def validate_prompt(pid, prompt, _):
            return True, None, ["9"], {}

        r._execution = types.SimpleNamespace(validate_prompt=validate_prompt)
        return r

    def test_new_style_run_object(self):
        import types

        class Exec:
            def execute(self, prompt, pid, extra, outputs):
                return types.SimpleNamespace(success=True, status_messages=[],
                                             history_result={"outputs": {"9": {"images": [1]}}})

        self.assertEqual(self._runner(Exec()).run({"9": {}}), {"9": {"images": [1]}})

        class Failing:
            def execute(self, prompt, pid, extra, outputs):
                return types.SimpleNamespace(success=False, history_result={},
                                             status_messages=[("execution_error", {"exception_message": "bad"})])

        with self.assertRaisesRegex(RuntimeError, "workflow failed: .*bad"):
            self._runner(Failing()).run({"9": {}})

    def test_old_style_executor_holds_the_fields(self):
        class Exec:
            success = True
            status_messages = []
            history_result = {"outputs": {"9": "x"}}

            def execute(self, prompt, pid, extra, outputs):
                return None

        self.assertEqual(self._runner(Exec()).run({"9": {}}), {"9": "x"})
        ex = Exec()
        ex.success = False
        ex.status_messages = [("execution_error", "old boom")]
        with self.assertRaisesRegex(RuntimeError, "old boom"):
            self._runner(ex).run({"9": {}})


class TestRejectionMessage(unittest.TestCase):
    ERR = {"type": "missing_node_type", "message": "Node 'X' not found.",
           "extra_info": {"node_id": "154", "class_type": "ResizeImageV2Advanced", "node_title": "Resize"}}

    def test_missing_node_without_custom_nodes_names_the_switch(self):
        msg = C.rejection_message(self.ERR, {}, False)
        self.assertIn("node 154 (Resize, class ResizeImageV2Advanced)", msg)
        self.assertIn("Load my custom nodes", msg)

    def test_missing_node_with_custom_nodes_says_not_installed(self):
        msg = C.rejection_message(self.ERR, {}, True)
        self.assertIn("not installed", msg)
        self.assertNotIn("Load my custom nodes", msg)

    def test_other_errors_pass_through(self):
        msg = C.rejection_message({"type": "prompt_outputs_failed_validation"}, {"3": "bad"}, False)
        self.assertIn("prompt_outputs_failed_validation", msg)
        self.assertIn("'3': 'bad'", msg)

    def test_validation_errors_are_readable_and_sorted(self):
        errors = {"2": {"class_type": "Other", "errors": [{"message": "missing", "extra_info": {"input_name": "steps"}}]},
                  "1": {"class_type": "LoraLoaderModelOnly", "errors": [
                      {"type": "value_not_in_list", "details": "raw list", "extra_info": {"input_name": "lora_name", "received_value": "real.safetensors"}},
                      {"details": "invalid value", "extra_info": {"input_name": "strength"}}]}}
        self.assertEqual(C.rejection_message({"type": "prompt_outputs_failed_validation"}, errors, False),
                         "workflow rejected by ComfyUI: node 1 (LoraLoaderModelOnly): lora_name 'real.safetensors' is not on this machine; node 1 (LoraLoaderModelOnly): strength: invalid value; node 2 (Other): steps: missing")


def fake_folder_paths():
    """ComfyUI's folder_paths rules that matter here: folders in order, the first one that has the name wins."""
    fp = types.ModuleType("folder_paths")
    fp.folders, fp.filename_list_cache = {}, {}
    fp.map_legacy = lambda f: {"unet": "diffusion_models", "clip": "text_encoders"}.get(f, f)

    def add(folder, path, is_default=False):
        paths = fp.folders.setdefault(fp.map_legacy(folder), [])
        if path in paths:
            if is_default:
                paths.remove(path)
                paths.insert(0, path)
        else:
            paths.insert(0 if is_default else len(paths), path)

    def get_full_path(folder, name):
        for d in fp.folders.get(fp.map_legacy(folder), []):
            if os.path.isfile(os.path.join(d, name)):
                return os.path.join(d, name)
        return None

    fp.add_model_folder_path, fp.get_full_path = add, get_full_path
    return fp


class TestRegisterJobFiles(unittest.TestCase):
    """The file ComfyUI loads for a bare name is the job's file, also when its folders hold another one."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fp = fake_folder_paths()
        p = mock.patch.dict(sys.modules, {"folder_paths": self.fp})
        p.start()
        self.addCleanup(p.stop)
        for f in ("diffusion_models", "checkpoints", "text_encoders", "loras"):
            self.fp.add_model_folder_path(f, str(self.root / f))

    def file(self, rel):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel, encoding="utf-8")
        return p

    def loads(self, folder, name):
        return Path(self.fp.get_full_path(folder, name)).read_text(encoding="utf-8")

    def test_the_chosen_file_wins_over_one_in_the_standard_folder(self):
        for rel in ("diffusion_models/m.safetensors", "text_encoders/t5.safetensors", "loras/d.safetensors"):
            self.file(rel)
        model = self.file("diffusion_models/sub/m.safetensors")
        extras = [{"comfy_folder": "clip", "name": "t5.safetensors", "path": self.file("text_encoders/flux/t5.safetensors")},
                  {"comfy_folder": "loras", "name": "d.safetensors", "path": self.file("loras/styles/d.safetensors")}]
        C.register_job_files({"model": model, "extra_files": extras})
        self.assertEqual(self.loads("diffusion_models", "m.safetensors"), "diffusion_models/sub/m.safetensors")
        self.assertEqual(self.loads("text_encoders", "t5.safetensors"), "text_encoders/flux/t5.safetensors")
        self.assertEqual(self.loads("loras", "d.safetensors"), "loras/styles/d.safetensors")

    def test_original_reference_and_mix_take_turns(self):
        original = self.file("diffusion_models/m.safetensors")
        ref, mix = self.file("ref/m.safetensors"), self.file("run/m.safetensors")
        for p in (original, ref, mix, original, mix):
            C.register_job_files({"model": p, "extra_files": []})
            self.assertEqual(self.loads("diffusion_models", "m.safetensors"), p.relative_to(self.root).as_posix())
            self.assertEqual(self.loads("checkpoints", "m.safetensors"), p.relative_to(self.root).as_posix())

    def test_folder_order_is_kept_when_nothing_is_hidden(self):
        # a file the workflow names but the job does not list keeps coming from the standard folder
        self.file("loras/unlisted.safetensors")
        self.file("loras/styles/unlisted.safetensors")
        extra = {"comfy_folder": "loras", "name": "d.safetensors", "path": self.file("loras/styles/d.safetensors")}
        C.register_job_files({"model": self.file("diffusion_models/m.safetensors"), "extra_files": [extra]})
        self.assertEqual(self.loads("loras", "d.safetensors"), "loras/styles/d.safetensors")
        self.assertEqual(self.loads("loras", "unlisted.safetensors"), "loras/unlisted.safetensors")

    def test_folders_that_hide_each_other_in_a_row_are_ordered(self):
        self.file("loras/a.safetensors")
        a, b = self.file("loras/1/a.safetensors"), self.file("loras/2/b.safetensors")
        self.file("loras/b.safetensors")
        self.file("loras/1/b.safetensors")  # so folder 2 must come before 1, and 1 before the standard one
        extras = [{"comfy_folder": "loras", "name": p.name, "path": p} for p in (b, a)]
        C.register_job_files({"model": self.file("diffusion_models/m.safetensors"), "extra_files": extras})
        self.assertEqual(self.loads("loras", "a.safetensors"), "loras/1/a.safetensors")
        self.assertEqual(self.loads("loras", "b.safetensors"), "loras/2/b.safetensors")

    def test_no_possible_order_is_refused(self):
        a, b = self.file("loras/1/a.safetensors"), self.file("loras/2/b.safetensors")
        self.file("loras/1/b.safetensors")
        self.file("loras/2/a.safetensors")
        extras = [{"comfy_folder": "loras", "name": p.name, "path": p} for p in (a, b)]
        with self.assertRaisesRegex(ValueError, "ComfyUI would load .* instead of"):
            C.register_job_files({"model": self.file("diffusion_models/m.safetensors"), "extra_files": extras})

    def test_same_name_in_sub_folders_named_with_their_folder_is_fine(self):
        extras = [{"comfy_folder": "loras", "name": f"{d}/x.safetensors", "path": self.file(f"loras/{d}/x.safetensors")}
                  for d in ("a", "b")]
        C.register_job_files({"model": self.file("diffusion_models/m.safetensors"), "extra_files": extras})
        self.assertEqual(self.loads("loras", "b/x.safetensors"), "loras/b/x.safetensors")

    def test_a_set_keeps_finding_the_second_diffusion_model(self):
        low = self.file("diffusion_models/wan/low.safetensors")
        extras = [{"comfy_folder": "diffusion_models", "name": low.name, "path": low}]
        self.file("diffusion_models/high.safetensors")
        mix = self.file("run/high.safetensors")
        self.file("run/low.safetensors")
        self.file("diffusion_models/low.safetensors")
        C.register_job_files({"model": mix, "extra_files": extras})
        self.assertEqual(self.loads("diffusion_models", "high.safetensors"), "run/high.safetensors")
        self.assertEqual(self.loads("diffusion_models", "low.safetensors"), "diffusion_models/wan/low.safetensors")

if __name__ == "__main__":
    unittest.main()
