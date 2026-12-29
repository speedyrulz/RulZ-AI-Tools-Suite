"""The model-output test (measure.sensitivity): config, targets, steps, the runner, the merge."""

import contextlib
import io
import json
import math
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import core_helpers as H
import torch

from mqo import calibrate as C
from mqo import inspect_model as I
from mqo import measure
from mqo import sensitivity as S


def _job(sens=None, *, steps=8, prompts=("a", "b"), seeds=(1, 2), formats=None):
    job = {"calibration": {"steps": steps, "prompts": list(prompts), "seeds": list(seeds)},
           "measure": {"formats": formats or ["int8_convrot", "nvfp4"]}}
    if sens is not None:
        job["measure"]["sensitivity"] = sens
    return job


def _layers(names):
    return [{"name": n, "block": I.block_of(n)} for n in names]


class TestConfig(unittest.TestCase):
    def test_off(self):
        for sens in (None, False, {"enabled": False}):
            self.assertIsNone(S.validate_config(_job(sens)), sens)
        self.assertIsNone(S.validate_config({}))
        self.assertIsNone(S.plan_count(_job(), []))

    def test_defaults_and_formats(self):
        cfg = S.validate_config(_job({"enabled": True}))
        self.assertEqual(cfg, {"enabled": True, "granularity": "group", "steps": 4, "runs": 1,
                               "formats": ["int8_convrot", "nvfp4"]})
        self.assertEqual(S.validate_config(_job({}, steps=2))["steps"], 2)  # min(4, calibration.steps)
        cfg = S.validate_config(_job({"granularity": "block", "steps": 8, "runs": 2},
                                     formats=["bf16", "nvfp4", "nvfp4", "bogus"]))
        self.assertEqual((cfg["granularity"], cfg["steps"], cfg["runs"], cfg["formats"]), ("block", 8, 2, ["nvfp4"]))
        # absent measure.formats: the same default run_measure uses
        job = _job({"steps": 1})
        del job["measure"]["formats"]
        self.assertEqual(S.validate_config(job)["formats"], ["int8_convrot", "nvfp4"])

    def test_invalid_values(self):
        bad = [
            "yes", {"enabled": "true"}, {"granularity": "sublayer"}, {"steps": 0}, {"steps": 9}, {"steps": 2.0},
            {"steps": True}, {"runs": 0}, {"runs": 3}, {"stepz": 2},
        ]
        for sens in bad:
            with self.assertRaises(ValueError, msg=sens):
                S.validate_config(_job(sens))
        with self.assertRaises(ValueError):
            S.validate_config(_job({}, formats=["bf16"]))
        with self.assertRaises(ValueError):
            S.plan_count(_job({"runs": 5}), [])


class TestTargets(unittest.TestCase):
    H3 = ["blocks.5.attn.qkv_proj", "blocks.5.attn.out_proj", "blocks.5.mlp.fc1", "blocks.5.mlp.fc2",
          "token_refiner.blocks.0.attn.qkv", "condition_proj"]
    FLUX = ["double_blocks.0.img_attn.qkv", "double_blocks.0.img_attn.proj", "double_blocks.0.img_mlp.0",
            "double_blocks.0.img_mlp.2", "double_blocks.0.txt_attn.qkv", "double_blocks.0.txt_mlp.0",
            "single_blocks.3.linear1", "single_blocks.3.linear2"]

    def test_group(self):
        self.assertEqual(S.targets_for(_layers(self.H3), "group"), {
            "blocks.5.attn": ["blocks.5.attn.qkv_proj", "blocks.5.attn.out_proj"],
            "blocks.5.mlp": ["blocks.5.mlp.fc1", "blocks.5.mlp.fc2"],
            "token_refiner.blocks.0.attn": ["token_refiner.blocks.0.attn.qkv"],
            "condition_proj": ["condition_proj"],  # block "other": a target of its own
        })
        self.assertEqual(S.targets_for(_layers(self.FLUX), "group"), {
            "double_blocks.0.img_attn": ["double_blocks.0.img_attn.qkv", "double_blocks.0.img_attn.proj"],
            "double_blocks.0.img_mlp": ["double_blocks.0.img_mlp.0", "double_blocks.0.img_mlp.2"],
            "double_blocks.0.txt_attn": ["double_blocks.0.txt_attn.qkv"],
            "double_blocks.0.txt_mlp": ["double_blocks.0.txt_mlp.0"],
            "single_blocks.3.linear1": ["single_blocks.3.linear1"],
            "single_blocks.3.linear2": ["single_blocks.3.linear2"],
        })

    def test_layer_outside_its_block(self):
        layers = [{"name": "final.linear", "block": "blocks.1"}, {"name": "blocks.1.attn.qkv", "block": "blocks.1"}]
        for g in ("group", "block"):
            self.assertIn("final.linear", S.targets_for(layers, g), g)
        self.assertEqual(S.targets_for(layers, "block")["blocks.1"], ["blocks.1.attn.qkv"])

    def test_linear_and_block(self):
        self.assertEqual(list(S.targets_for(_layers(self.H3), "linear")), self.H3)
        self.assertEqual(S.targets_for(_layers(self.FLUX), "block"), {
            "double_blocks.0": self.FLUX[:6], "single_blocks.3": self.FLUX[6:]})
        with self.assertRaises(ValueError):
            S.targets_for([], "sublayer")

    def test_plan_count_skips_disallowed_formats(self):
        layers = _layers(self.H3[:4])
        for l in layers:
            l["allowed"] = ["bf16", "int8_convrot", "nvfp4"]
        layers[1]["allowed"] = ["bf16", "int8_convrot"]  # attn: no nvfp4 for the group
        p = S.plan_count(_job({"steps": 3, "runs": 2}), layers)
        self.assertEqual(p, {"targets": 2, "formats": 2, "steps": 3, "runs": 2, "evaluations": (2 + 1) * 3 * 2})

    def test_a_width_layer_does_not_keep_its_group_out_of_nvfp4(self):
        block = "input_blocks.4.1.transformer_blocks"
        names = [f"{block}.0.attn2.to_k", f"{block}.0.attn2.to_v", f"{block}.1.attn2.to_k", "label_emb.0.0"]
        layers = _layers(names)
        for l in layers:
            l["allowed"] = ["bf16", "int8_convrot", "nvfp4"]
        for i in (0, 3):  # as formats.allowed_formats gives them
            layers[i]["allowed"] = ["bf16", "int8_convrot"]
        both = ["int8_convrot", "nvfp4"]
        targets = S.targets_for(layers, "group")
        self.assertEqual(S.target_layers(layers, targets, both), {
            "input_blocks.4.1": {"int8_convrot": names[:3], "nvfp4": names[1:3]},
            "label_emb.0.0": {"int8_convrot": [names[3]]}})  # alone: nothing to test in nvfp4
        self.assertEqual(S.target_formats(layers, targets, both),
                         {"input_blocks.4.1": both, "label_emb.0.0": ["int8_convrot"]})
        layers[2]["allowed"] = ["bf16", "int8_convrot"]  # another reason: still skipped
        self.assertEqual(S.target_formats(layers, targets, both)["input_blocks.4.1"], ["int8_convrot"])


class TestStepsAndParts(unittest.TestCase):
    def test_select_steps(self):
        self.assertEqual(S.select_steps(8, 4), [0, 2, 5, 7])
        self.assertEqual(S.select_steps(8, 1), [0])  # the first step, not the middle one
        self.assertEqual(S.select_steps(1, 3), [0])
        self.assertEqual(S.select_steps(5, 5), [0, 1, 2, 3, 4])
        self.assertEqual(S.select_steps(10, 2), [0, 9])
        self.assertEqual(S.select_steps(3, 9), [0, 1, 2])

    def test_split_packed_output(self):
        shapes = [torch.Size([1, 4, 2, 3, 3]), torch.Size([1, 8, 5])]
        packed = torch.arange(72 + 40, dtype=torch.float32).reshape(1, 1, -1)
        parts = S.split_parts(S.output_parts(packed), shapes)
        self.assertEqual([p.numel() for p in parts], [72, 40])
        self.assertEqual(float(parts[1][0, 0]), 72.0)
        self.assertEqual(len(S.split_parts([packed], [torch.Size([1, 4]), torch.Size([1, 5])])), 1)  # sizes differ
        self.assertEqual(len(S.split_parts([packed], [shapes[0]])), 1)  # one latent: nothing to split
        self.assertEqual(len(S.split_parts(S.output_parts([torch.zeros(2), (torch.zeros(3),)]), shapes)), 2)
        self.assertEqual(S.part_names(1), ["output"])
        self.assertEqual(S.part_names(2), ["video", "audio"])
        self.assertEqual(S.part_names(3), ["part0", "part1", "part2"])


class TestAggregateAndMerge(unittest.TestCase):
    def test_aggregate(self):
        raw = [[0, 0, [0.1, 0.3]], [1, 0, [0.2, 0.2]], [0, 5, [0.4, 0.0]]]
        a = S.aggregate(raw, [0, 5, 7], 2)
        vals = [0.2, 0.2, 0.2]
        self.assertAlmostEqual(a["rel_l2"], math.sqrt(sum(v * v for v in vals) / 3), places=6)
        self.assertEqual(a["by_step"][0], 0.2)
        self.assertAlmostEqual(a["by_step"][1], 0.2, places=6)
        self.assertIsNone(a["by_step"][2])
        self.assertAlmostEqual(a["by_part"][0], math.sqrt((0.01 + 0.04 + 0.16) / 3), places=6)
        self.assertAlmostEqual(a["by_part"][1], math.sqrt((0.09 + 0.04) / 3), places=6)
        self.assertIsNone(S.aggregate([], [0], 1))

    def _report_layers(self):
        def layer(name, i8, f4):
            return {"name": name, "error": {"bf16": {"rel_mse": 0.0, "cosine": 1.0},
                                            "int8_convrot": {"rel_mse": i8, "cosine": 0.99},
                                            "nvfp4": {"rel_mse": f4, "cosine": 0.98}}}

        return [layer("b.0.attn.q", 1e-4, 0.01), layer("b.0.attn.o", 3e-4, 0.03), layer("b.0.mlp.fc1", 0.0, 0.0),
                layer("b.0.mlp.fc2", 0.0, 0.0), layer("b.1.attn.q", 2e-4, 0.02)]

    def _sens(self):
        return {"schema": "mqo/1", "kind": "sensitivity", "complete": True, "granularity": "group",
                "formats": ["int8_convrot", "nvfp4"], "steps": [0, 3], "total_steps": 4,
                "runs": [{"seed": 1, "prompt": "a"}], "parts": ["output"], "output": "diffusion_model",
                "real_kernel": {"int8_convrot": False, "nvfp4": False}, "evaluations": 8, "duration_s": 1.0,
                "quantize_s": 0.1, "eval_s": 0.5, "notes": [],
                "groups": [
                    {"name": "b.0.attn", "layers": ["b.0.attn.q", "b.0.attn.o"], "status": "measured",
                     "raw": {"int8_convrot": [[0, 0, [0.02]], [0, 3, [0.04]]], "nvfp4": [[0, 0, [0.1]], [0, 3, [0.3]]]}},
                    {"name": "b.0.mlp", "layers": ["b.0.mlp.fc1", "b.0.mlp.fc2"], "status": "measured",
                     "raw": {"int8_convrot": [[0, 0, [0.05]], [0, 3, [0.05]]]}},
                    {"name": "b.1.attn", "layers": ["b.1.attn.q"], "status": "not_called", "raw": {}},
                ]}

    def test_merge_math(self):
        layers_in = self._report_layers()
        before = json.dumps(layers_in, sort_keys=True)
        layers, summary = S.merge_into_report(layers_in, self._sens())
        self.assertEqual(json.dumps(layers_in, sort_keys=True), before)  # inputs untouched
        by = {l["name"]: l for l in layers}
        groups = {g["name"]: g for g in summary["groups"]}
        for k in ("schema", "kind", "complete"):
            self.assertNotIn(k, summary)
        self.assertNotIn("raw", groups["b.0.attn"])
        g = groups["b.0.attn"]
        self.assertAlmostEqual(g["int8_convrot"]["rel_l2"], math.sqrt((0.02 ** 2 + 0.04 ** 2) / 2), places=6)
        self.assertEqual(g["nvfp4"]["by_step"], [0.1, 0.3])
        for fmt in ("int8_convrot", "nvfp4"):
            total = sum(by[n]["error"][fmt]["model_mse"] for n in g["layers"])
            self.assertAlmostEqual(total / g[fmt]["rel_l2"] ** 2, 1.0, places=5)
        # shares follow rel_mse: o has 3x the error of q
        self.assertAlmostEqual(by["b.0.attn.o"]["error"]["nvfp4"]["model_mse"]
                               / by["b.0.attn.q"]["error"]["nvfp4"]["model_mse"], 3.0, places=4)
        # all rel_mse 0: equal shares; nvfp4 not measured for the group: no model_mse
        m = groups["b.0.mlp"]["int8_convrot"]["rel_l2"] ** 2
        self.assertAlmostEqual(by["b.0.mlp.fc1"]["error"]["int8_convrot"]["model_mse"], m / 2, places=9)
        self.assertNotIn("model_mse", by["b.0.mlp.fc1"]["error"]["nvfp4"])
        for n in ("b.0.attn.q", "b.0.mlp.fc2"):
            self.assertEqual(by[n]["error"]["bf16"]["model_mse"], 0.0)
            self.assertEqual(by[n]["model_status"], "measured")
        nc = by["b.1.attn.q"]
        self.assertEqual((nc["model_group"], nc["model_status"]), ("b.1.attn", "not_called"))
        self.assertFalse(any("model_mse" in e for e in nc["error"].values()))

    def test_never_fired_layers_get_no_share(self):
        sens = self._sens()
        sens["groups"][0]["not_called_layers"] = ["b.0.attn.o"]
        layers, summary = S.merge_into_report(self._report_layers(), sens)
        by = {l["name"]: l for l in layers}
        o, q = by["b.0.attn.o"], by["b.0.attn.q"]
        self.assertEqual((o["model_status"], q["model_status"]), ("not_called", "measured"))
        self.assertFalse(any("model_mse" in e for e in o["error"].values()))
        g = {g["name"]: g for g in summary["groups"]}["b.0.attn"]
        self.assertAlmostEqual(q["error"]["nvfp4"]["model_mse"] / g["nvfp4"]["rel_l2"] ** 2, 1.0, places=5)

    def test_no_non_finite_number_comes_out(self):
        nan, inf = float("nan"), float("inf")
        self.assertIsNone(S._sig(nan))
        self.assertIsNone(S._sig(inf))
        self.assertEqual(S._sig(0.0), 0.0)
        self.assertEqual(S.aggregate([[0, 0, [0.1]], [0, 1, [nan]]], [0, 1], 1),
                         {"rel_l2": 0.1, "by_step": [0.1, None], "by_part": [0.1]})
        self.assertIsNone(S.aggregate([[0, 0, [inf]]], [0], 1))
        sens = self._sens()
        sens["groups"][0]["raw"]["nvfp4"] = [[0, 0, [nan]], [0, 3, [inf]]]  # every nvfp4 value is non-finite
        sens["groups"][1]["raw"] = None
        sens["groups"][1]["int8_convrot"] = {"rel_l2": nan, "by_step": [nan, 0.1], "by_part": [inf]}
        sens["noise_floor"] = {"rel_l2": nan, "by_step": [inf]}
        rep = self._report_layers()
        rep[0]["error"]["int8_convrot"]["rel_mse"] = nan
        layers, summary = S.merge_into_report(rep, sens)

        def strict(c):
            raise ValueError(f"invalid JSON constant {c}")

        # what the merge emits: the summary and every model_mse (the NaN rel_mse is the input's own)
        json.loads(json.dumps(summary), parse_constant=strict)
        for l in layers:
            for e in l["error"].values():
                if "model_mse" in e:
                    self.assertTrue(math.isfinite(e["model_mse"]), l["name"])
        by = {l["name"]: l for l in layers}
        g = {g["name"]: g for g in summary["groups"]}
        self.assertNotIn("nvfp4", g["b.0.attn"])
        self.assertNotIn("model_mse", by["b.0.attn.q"]["error"]["nvfp4"])
        self.assertNotIn("int8_convrot", g["b.0.mlp"])  # a non-finite score is dropped
        self.assertNotIn("model_mse", by["b.0.mlp.fc1"]["error"]["int8_convrot"])
        # a NaN rel_mse counts as 0: the other layer of the group takes the whole score
        sq = g["b.0.attn"]["int8_convrot"]["rel_l2"] ** 2
        self.assertAlmostEqual(by["b.0.attn.o"]["error"]["int8_convrot"]["model_mse"] / sq, 1.0, places=5)
        self.assertEqual(by["b.0.attn.q"]["error"]["int8_convrot"]["model_mse"], 0.0)
        self.assertEqual(summary["noise_floor"], {"rel_l2": None, "by_step": [None]})

    def test_small_scores_keep_significant_digits(self):
        sens = self._sens()
        sens["groups"][0]["raw"]["int8_convrot"] = [[0, 0, [1e-5]], [0, 3, [1e-5]]]
        layers, _ = S.merge_into_report(self._report_layers(), sens)
        self.assertGreater(layers[0]["error"]["int8_convrot"]["model_mse"], 0.0)  # 1e-10 * 0.25, not rounded to 0


# --- a tiny diffusion model driven through the real Probe ---------------------------------------------
class Net(torch.nn.Module):
    """Two blocks (attn.qkv, mlp.fc1, mlp.fc2), float32.

    ``fused``: block 0's fc2 is called through its module only when ``comfy_force_forward`` is set
    (like ComfyUI's fused path); block 1's fc2 never goes through its module. ``dead``: block 0's
    attention output is multiplied by 0. ``two_parts``: the output is a list of two tensors.
    """

    def __init__(self, fused=False, dead=False, two_parts=False, first_half_only=False, ignore_all=False,
                 noisy=False):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.blocks = torch.nn.ModuleList()
        for _ in range(2):
            b = torch.nn.Module()
            b.attn = torch.nn.Module()
            b.attn.qkv = torch.nn.Linear(256, 256, bias=True)
            b.mlp = torch.nn.Module()
            b.mlp.fc1 = torch.nn.Linear(256, 512, bias=False)
            b.mlp.fc2 = torch.nn.Linear(512, 256, bias=False)
            for p in b.parameters():
                p.data = (torch.randn(p.shape, generator=g) * 0.05).to(torch.bfloat16).float()
            self.blocks.append(b)
        self.fused, self.dead, self.two_parts = fused, dead, two_parts
        self.first_half_only = first_half_only  # block 1's attention only touches the first half of the batch
        self.ignore_all = ignore_all  # the output is the input: no layer has any effect
        self.noisy = noisy  # forward draws from the global torch RNG

    def forward(self, x):
        h = x
        for i, b in enumerate(self.blocks):
            a = b.attn.qkv(h)
            if self.first_half_only and i == 1:
                mask = torch.zeros(a.shape[0], 1, 1, dtype=a.dtype)
                mask[: a.shape[0] // 2] = 1
                a = a * mask
            h = h + (0 * a if (self.dead and i == 0) else a)
            g = torch.nn.functional.gelu(b.mlp.fc1(h))
            if self.fused and (i == 1 or not getattr(b.mlp.fc2, "comfy_force_forward", False)):
                y = torch.nn.functional.linear(g, b.mlp.fc2.weight)
            else:
                y = b.mlp.fc2(g)
            h = h + y
        if self.ignore_all:
            h = x + 0 * h
        if self.noisy:
            h = h + 1e-3 * torch.rand(h.shape)
        return [h[..., :128], h[..., 128:]] if self.two_parts else h


def _save_net(net, path):
    from safetensors.torch import save_file

    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in net.state_dict().items()}, str(path))


class TestRunnerWithProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _setup(self, net, body, *, granularity="group", steps=2, total=4, formats=("int8_convrot", "nvfp4"), tag="m"):
        import comfy.model_base as mb

        path = self.dir / f"{tag}.safetensors"
        _save_net(net, path)
        layers = I.quantizable(I.list_layers(path))
        patch = mock.patch.object(mb.BaseModel, "apply_model", body)
        patch.start()
        self.addCleanup(patch.stop)
        C.Probe.install()
        self.addCleanup(C.Probe.uninstall)
        cfg = {"enabled": True, "granularity": granularity, "steps": steps, "runs": 1, "formats": list(formats)}
        cal_dir = self.dir / tag
        cal_dir.mkdir(exist_ok=True)
        test = S.SensitivityTest(cfg, layers, total, cal_dir)
        model = types.SimpleNamespace(diffusion_model=net, latent_shapes=None)
        return test, model, path, mb

    @contextlib.contextmanager
    def _armed(self, test, path):
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as sf:
            test.sf, test.keys = sf, set(sf.keys())
            C.Probe.sensitivity = test
            test.begin_run(0, 1, "p")
            try:
                yield
            finally:
                C.Probe.sensitivity = None

    def _sample(self, mb, model, steps, *, cfg_passes=(0, 1), sigmas=True, **kw):
        """A plain sampler loop; returns the list of apply_model outputs."""
        sig = torch.linspace(1.0, 0.0, steps + 1)
        x = torch.randn(1, 6, 256, generator=torch.Generator().manual_seed(1))
        outs = []
        with torch.inference_mode():
            for i in range(steps):
                for c in cfg_passes:
                    topts = {"cond_or_uncond": [c]}
                    if sigmas:
                        topts["sample_sigmas"] = sig
                    outs.append(mb.BaseModel.apply_model(model, x, sig[i:i + 1], transformer_options=topts, **kw))
                o = outs[-1]
                o = torch.cat(o, dim=-1) if isinstance(o, list) else o
                x = x + 0.1 * o.reshape(x.shape)
        return outs

    def test_it_says_how_far_it_is(self):
        net = Net()
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x), steps=2, total=4, tag="far")
        with mock.patch.object(S, "SAY_EVERY_S", 0), contextlib.redirect_stdout(io.StringIO()) as out, self._armed(test, path):
            self._sample(mb, model, 4)
        said = [line for line in out.getvalue().splitlines() if line.startswith("[mqo] step: ")]
        self.assertEqual(said, [f"[mqo] step: testing {n}/16 evaluations" for n in range(0, 16, 2)])  # 4 groups x 2 formats x 2 steps

    def test_steps_cond_pass_and_output_unchanged(self):
        net = Net()
        calls = []

        def body(self, x, t, *a, **k):
            calls.append(k["transformer_options"]["cond_or_uncond"][0])
            return self.diffusion_model(x)

        test, model, path, mb = self._setup(net, body, steps=3, total=99, tag="steps")
        with self._armed(test, path):
            outs = self._sample(mb, model, 8, cfg_passes=(1, 0, 0))  # uncond first, then cond twice
        C.Probe.sensitivity = None
        plain = self._sample(mb, model, 8, cfg_passes=(1, 0, 0))
        for a, b in zip(outs, plain):
            self.assertTrue(torch.equal(a, b))  # the sampler's output is the normal one
        self.assertEqual(test.total, 8)  # from sample_sigmas, not the configured 99
        self.assertEqual(test.steps, [0, 4, 7])
        summary = test.summary()
        self.assertEqual(summary["output"], "diffusion_model")
        self.assertEqual(summary["parts"], ["output"])
        groups = {g["name"]: g for g in summary["groups"]}
        self.assertEqual(set(groups), {"blocks.0.attn", "blocks.0.mlp", "blocks.1.attn", "blocks.1.mlp"})
        for g in groups.values():
            self.assertEqual(g["status"], "measured")
            for f in ("int8_convrot", "nvfp4"):
                self.assertEqual(len(g[f]["by_step"]), 3)
                self.assertTrue(all(v is not None and v > 0 for v in g[f]["by_step"]), g)
                self.assertLess(g[f]["rel_l2"], 0.5)
            self.assertLess(g["int8_convrot"]["rel_l2"], g["nvfp4"]["rel_l2"])  # int8 is the gentler format
        steps_seen = {s for g in test.groups.values() for r in g["raw"].values() for _, s, _ in r}
        self.assertEqual(steps_seen, {0, 4, 7})
        self.assertEqual(test.evaluations, 4 * 2 * 3)  # only the first conditional call of a step
        self.assertEqual(test.measured, 3)
        self.assertEqual(summary["real_kernel"], {"int8_convrot": False, "nvfp4": False})
        on_disk = json.loads((self.dir / "steps" / "sensitivity.json").read_text(encoding="utf-8"))
        self.assertFalse(on_disk["complete"])  # written after each step; only run_in_calibration completes it

    def test_without_sigmas_steps_are_counted_by_timestep(self):
        net = Net()
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=2, total=5, formats=("int8_convrot",), tag="count")
        with self._armed(test, path):
            self._sample(mb, model, 5, sigmas=False)
        self.assertEqual(test.steps, [0, 4])
        self.assertEqual(test.measured, 2)

    def test_two_part_output_and_bias(self):
        net = Net(two_parts=True)
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=1, formats=("int8_convrot",), tag="parts")
        with self._armed(test, path):
            self._sample(mb, model, 2)
        s = test.summary()
        self.assertEqual(s["parts"], ["video", "audio"])
        g = s["groups"][0]
        self.assertEqual(len(g["int8_convrot"]["by_part"]), 2)
        self.assertTrue(all(v > 0 for v in g["int8_convrot"]["by_part"]))

    def test_packed_apply_model_fallback(self):
        net = Net(two_parts=True)
        shapes = [torch.Size([1, 6, 128]), torch.Size([1, 6, 128])]

        def body(self, x, t, *a, **k):
            parts = self.diffusion_model.forward(x)  # bypasses the module call: no raw output to read
            return torch.cat([p.reshape(1, 1, -1) for p in parts], dim=-1)

        test, model, path, mb = self._setup(net, body, steps=1, formats=("int8_convrot",), tag="packed")
        with self._armed(test, path):
            self._sample(mb, model, 2, latent_shapes=shapes)
        s = test.summary()
        self.assertEqual(s["output"], "apply_model")
        self.assertEqual(s["parts"], ["video", "audio"])
        self.assertTrue(any("apply_model output" in n for n in s["notes"]))
        self.assertTrue(all(g["status"] == "measured" for g in s["groups"]))

    def test_fused_path_and_force_forward(self):
        net = Net(fused=True)
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            granularity="linear", steps=1, formats=("int8_convrot",), tag="fused")
        with self._armed(test, path):
            self._sample(mb, model, 2)
        groups = {g["name"]: g for g in test.summary()["groups"]}
        # block 0's fc2 honours comfy_force_forward, so its hook fired; block 1's never goes through the module
        self.assertEqual(groups["blocks.0.mlp.fc2"]["status"], "measured")
        self.assertEqual(groups["blocks.1.mlp.fc2"]["status"], "not_called")
        self.assertNotIn("int8_convrot", groups["blocks.1.mlp.fc2"])  # no score, never 0
        for m in net.modules():
            self.assertNotIn("comfy_force_forward", m.__dict__)  # restored: the attribute was not set before
            self.assertEqual(len(m._forward_hooks), 0)

    def test_a_bypassed_layer_inside_a_measured_group(self):
        net = Net(fused=True)
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            granularity="group", steps=1, formats=("int8_convrot",), tag="fused3")
        with self._armed(test, path):
            self._sample(mb, model, 1)
        s = test.summary()
        g = {g["name"]: g for g in s["groups"]}
        self.assertEqual(g["blocks.1.mlp"]["status"], "measured")  # fc1 ran
        self.assertEqual(g["blocks.1.mlp"]["not_called_layers"], ["blocks.1.mlp.fc2"])
        self.assertNotIn("not_called_layers", g["blocks.0.mlp"])
        self.assertTrue(any("never ran" in n for n in s["notes"]))

    def test_a_width_layer_stays_unquantized_while_its_group_is_tested(self):
        held = "blocks.0.mlp.fc2"  # stands in for one of mqo.width_layers
        body = lambda self, x, t, *a, **k: self.diffusion_model(x)  # noqa: E731
        got = {}
        for tag, gran, fmts in (("wl", "linear", ("nvfp4",)), ("wg", "group", ("int8_convrot", "nvfp4")),
                                ("wn", "group", ("nvfp4",))):
            test, model, path, mb = self._setup(Net(), body, granularity=gran, steps=1, formats=fmts, tag=tag)
            layers = [dict(l, allowed=["bf16", "int8_convrot"]) if l["name"] == held else l for l in test.layers]
            with mock.patch.object(S, "reads_width", lambda n: n == held):
                test = S.SensitivityTest(test.cfg, layers, 4, test.cal_dir)
            with self._armed(test, path):
                self._sample(mb, model, 1)
            got[tag] = {g["name"]: g for g in test.summary()["groups"]}
            self.doCleanups()  # the probe and the stand-in model call, before the next setup
        alone = got["wl"]["blocks.0.mlp.fc1"]["nvfp4"]["rel_l2"]
        self.assertGreater(alone, 0)
        for tag in ("wg", "wn"):
            g = got[tag]["blocks.0.mlp"]
            self.assertEqual(g["status"], "measured", tag)
            self.assertEqual(g["nvfp4"]["rel_l2"], alone, tag)  # only fc1 was quantized
            self.assertNotIn("not_called_layers", g, tag)
        self.assertIn("int8_convrot", got["wg"]["blocks.0.mlp"])
        # in the report the whole nvfp4 score goes to the layers that can be nvfp4
        report = [{"name": "blocks.0.mlp.fc1", "error": {"bf16": {}, "nvfp4": {"rel_mse": 0.01}}},
                  {"name": held, "error": {"bf16": {}}}]
        merged, _ = S.merge_into_report(report, {"formats": ["nvfp4"], "steps": [0], "parts": ["output"],
                                                 "groups": [got["wn"]["blocks.0.mlp"]]})
        self.assertAlmostEqual(merged[0]["error"]["nvfp4"]["model_mse"], alone ** 2, delta=alone ** 2 * 1e-4)
        self.assertNotIn("nvfp4", merged[1]["error"])

    def _batched_call(self, mb, model, x, cou):
        """One measured call at step 0 (sample_sigmas given) with ``cond_or_uncond`` ``cou``."""
        sig = torch.linspace(1.0, 0.0, 3)
        with torch.inference_mode():
            return mb.BaseModel.apply_model(model, x, sig[0:1],
                                            transformer_options={"cond_or_uncond": cou, "sample_sigmas": sig})

    def _xs(self):
        g = torch.Generator().manual_seed(5)
        return torch.randn(1, 6, 256, generator=g), torch.randn(1, 6, 256, generator=g)  # uncond, cond

    def test_batched_call_scores_only_the_cond_rows(self):
        net = Net(first_half_only=True)
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=1, formats=("int8_convrot",), tag="batch_uncond")
        xu, xc = self._xs()
        with self._armed(test, path):
            out = self._batched_call(mb, model, torch.cat([xu, xc]), [1, 0])  # uncond rows first
        self.assertEqual(out.shape[0], 2)  # the sampler still gets the whole batch
        g = {g["name"]: g for g in test.summary()["groups"]}
        self.assertEqual(g["blocks.0.attn"]["status"], "measured")
        self.assertGreater(g["blocks.0.attn"]["int8_convrot"]["rel_l2"], 0.0)
        # block 1's attention only changes the uncond rows: nothing on the cond pass
        self.assertEqual(g["blocks.1.attn"]["status"], "measured")
        self.assertEqual(g["blocks.1.attn"]["int8_convrot"]["rel_l2"], 0.0)

    def test_batched_call_equals_the_cond_only_call(self):
        xu, xc = self._xs()
        results = {}
        for tag, x, cou in (("cond_only", xc, [0]), ("batched", torch.cat([xc, xu]), [0, 1])):
            net = Net()
            test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                                steps=1, formats=("int8_convrot",), tag="eq_" + tag)
            with self._armed(test, path):
                self._batched_call(mb, model, x, cou)
            results[tag] = {g["name"]: g["int8_convrot"]["rel_l2"] for g in test.summary()["groups"]}
            C.Probe.uninstall()
            mock.patch.stopall()
        for name, v in results["cond_only"].items():
            self.assertGreater(v, 0.0)
            self.assertAlmostEqual(results["batched"][name] / v, 1.0, places=4, msg=name)

    def test_indivisible_batch_compares_the_whole_part(self):
        net = Net()
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=1, formats=("int8_convrot",), tag="indiv")
        xu, xc = self._xs()
        with self._armed(test, path):
            self._batched_call(mb, model, torch.cat([xu, xc, xc]), [1, 0])
        s = test.summary()
        self.assertTrue(any("not divisible" in n for n in s["notes"]), s["notes"])
        self.assertTrue(all(g["status"] == "measured" for g in s["groups"]))

    def test_force_forward_own_value_is_restored(self):
        net = Net(fused=True)
        fc2 = net.blocks[0].mlp.fc2
        fc2.comfy_force_forward = False  # the module had its own value
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            granularity="linear", steps=1, formats=("int8_convrot",), tag="fused2")
        with self._armed(test, path):
            self._sample(mb, model, 1)
        self.assertIs(fc2.__dict__["comfy_force_forward"], False)
        self.assertEqual({g["name"]: g["status"] for g in test.summary()["groups"]}["blocks.0.mlp.fc2"], "measured")

    def test_zero_effect_stops_the_test(self):
        net = Net(ignore_all=True)  # no target changes anything: the quantized weights look unused
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=1, tag="dead_all")
        with self._armed(test, path):
            with self.assertRaises(S.ZeroEffect):
                self._sample(mb, model, 2)
        self.assertIsInstance(test.error, S.ZeroEffect)
        self.assertEqual(test.measured, 0)
        self.assertEqual(test.evaluations, 4 * 2)  # every target was measured before the check
        for m in net.modules():
            self.assertEqual(len(m._forward_hooks), 0)

    def test_one_target_with_zero_effect_is_a_valid_score(self):
        net = Net(dead=True)  # block 0's attention output is multiplied by 0
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=1, formats=("int8_convrot",), tag="dead_one")
        with self._armed(test, path):
            self._sample(mb, model, 2)
        self.assertIsNone(test.error)
        g = {g["name"]: g for g in test.summary()["groups"]}
        self.assertEqual(g["blocks.0.attn"]["status"], "measured")
        self.assertEqual(g["blocks.0.attn"]["int8_convrot"]["rel_l2"], 0.0)
        self.assertGreater(g["blocks.0.mlp"]["int8_convrot"]["rel_l2"], 0.0)

    def test_rng_is_restored_and_noise_floor(self):
        net = Net(noisy=True)
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=2, formats=("int8_convrot",), tag="rng")
        torch.manual_seed(123)
        with self._armed(test, path):
            outs = self._sample(mb, model, 4)
        after = torch.rand(3)
        C.Probe.sensitivity = None
        torch.manual_seed(123)
        plain = self._sample(mb, model, 4)
        self.assertTrue(torch.equal(torch.rand(3), after))  # the test consumed no random numbers of the run
        for a, b in zip(outs, plain):
            self.assertTrue(torch.equal(a, b))
        s = test.summary()
        nf = s["noise_floor"]
        self.assertGreater(nf["rel_l2"], 0.0)  # the repeat drew different noise: that is the floor
        self.assertEqual(len(nf["by_step"]), 2)
        self.assertEqual(s["evaluations"], 4 * 2)  # the repeats are not evaluations

    def test_deterministic_model_has_a_zero_noise_floor(self):
        net = Net()
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=1, formats=("int8_convrot",), tag="floor0")
        with self._armed(test, path):
            self._sample(mb, model, 2)
        self.assertEqual(test.summary()["noise_floor"], {"rel_l2": 0.0, "by_step": [0.0]})
        fresh = S.SensitivityTest({"granularity": "group", "steps": 1, "runs": 1, "formats": ["nvfp4"]}, [], 4)
        self.assertIsNone(fresh.summary()["noise_floor"])

    def test_non_finite_scores_are_errors_not_values(self):
        net = Net()
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=1, tag="nan")
        from mqo import formats as F

        real = F.emulated_linear

        def overflow(x, qw, *a, **k):
            y = real(x, qw, *a, **k)
            return torch.full_like(y, float("inf")) if qw.fmt == "nvfp4" else y

        with mock.patch.object(F, "emulated_linear", overflow):
            with self._armed(test, path):
                self._sample(mb, model, 1)
        s = test.summary()
        for g in s["groups"]:
            self.assertEqual(g["status"], "measured")
            self.assertIn("int8_convrot", g)
            self.assertNotIn("nvfp4", g)
            self.assertEqual(test.groups[g["name"]]["errors"], 1)
        self.assertTrue(any("non-finite" in n for n in s["notes"]))

        def strict(c):
            raise ValueError(f"invalid JSON constant {c}")

        json.loads((self.dir / "nan" / "sensitivity.json").read_text(encoding="utf-8"), parse_constant=strict)

    def test_a_target_error_marks_it_failed_and_continues(self):
        net = Net()
        test, model, path, mb = self._setup(net, lambda self, x, t, *a, **k: self.diffusion_model(x),
                                            steps=1, formats=("int8_convrot",), tag="err")
        from mqo import formats as F

        real = F.quantize_weight

        def flaky(w, fmt, device=None):
            if w.shape == (256, 256) and w.flatten()[0] == net.blocks[1].attn.qkv.weight.flatten()[0].to(w.dtype):
                raise RuntimeError("no memory")
            return real(w, fmt, device)

        with mock.patch.object(F, "quantize_weight", flaky):
            with self._armed(test, path):
                self._sample(mb, model, 1)
        groups = {g["name"]: g for g in test.summary()["groups"]}
        self.assertEqual(groups["blocks.1.attn"]["status"], "failed")
        self.assertEqual(groups["blocks.1.mlp"]["status"], "measured")
        self.assertTrue(any("blocks.1.attn failed" in n and "no memory" in n for n in test.notes))


# --- the whole path: calibrate (fake nodes, real executor) and measure ----------------------------------
class TestCalibrationAndMeasure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model_path = cls.dir / "tiny_dit.safetensors"
        H.write_synthetic_model(cls.model_path)
        cls.restore = H.install_fake_nodes()
        (cls.dir / "wf.json").write_text(json.dumps(H.FAKE_WORKFLOW), encoding="utf-8")
        cls.layers = I.quantizable(I.list_layers(cls.model_path))

    @classmethod
    def tearDownClass(cls):
        C.Probe.uninstall()
        cls.restore()
        cls.tmp.cleanup()

    def _job(self, sens):
        job = {"schema": "mqo/1", "kind": "job", "name": "sens", "workflow": "wf.json",
               "calibration": {"prompts": ["a", "b"], "seeds": [1, 2], "steps": 4, "max_tokens_per_layer": 16,
                               "timestep_samples": 2},
               "measure": {"formats": ["int8_convrot", "nvfp4"], "benchmark": False}}
        if sens is not None:
            job["measure"]["sensitivity"] = sens
        return job

    def _calibrate(self, name, sens):
        state = H.reset_fake_state()
        out = self.dir / name
        meta = C.run_calibration(self._job(sens), self.dir, {"model": self.model_path, "extra_files": []}, out,
                                 self.layers)
        return meta, out, dict(state, latents=list(state["latents"]))  # FAKE_STATE is shared: a snapshot

    def _measure(self, out, sens):
        path = measure.run_measure(self._job(sens), self.dir, {"model": self.model_path, "extra_files": []}, out,
                                   progress=None)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_end_to_end(self):
        sens = {"granularity": "group", "steps": 2, "runs": 1}
        plain, out_p, st_p = self._calibrate("plain", None)
        meta, out, st = self._calibrate("sens", sens)
        self.assertEqual(st["samples"], 3)  # 2 calibration runs + 1 test run
        self.assertTrue(torch.equal(st["latents"][2], st["latents"][0]))  # the test run sampled the same result
        self.assertEqual(st_p["samples"], 2)
        # the calibration itself is unchanged
        for k in ("groups_total", "steps", "capture_groups", "coverage"):
            self.assertEqual(meta[k], plain[k], k)
        self.assertEqual(set(meta), set(plain))
        for n, m in meta["layers"].items():
            for k in ("calls", "calls_per_step", "rows", "tokens_per_call"):
                self.assertEqual(m[k], plain["layers"][n][k], (n, k))
        self.assertFalse(any("model-output" in n for n in meta["notes"]), meta["notes"])
        self.assertIsNone(C.Probe.active)
        self.assertIsNone(C.Probe.sensitivity)
        doc = json.loads((out / "calibration" / "sensitivity.json").read_text(encoding="utf-8"))
        self.assertEqual((doc["schema"], doc["kind"], doc["complete"]), ("mqo/1", "sensitivity", True))
        self.assertEqual(doc["steps"], [0, 3])
        self.assertEqual(doc["total_steps"], 4)
        self.assertEqual(doc["runs"], [{"seed": 1, "prompt": "a"}])
        for k in ("quantize_s", "eval_s", "duration_s", "evaluations", "real_kernel", "output", "parts"):
            self.assertIn(k, doc)
        status = {g["name"]: g["status"] for g in doc["groups"]}
        # the fake net only runs block 0: the other blocks' layers are never called
        self.assertEqual(status, {"blocks.0.attn": "measured", "blocks.0.mlp": "measured",
                                  "blocks.1.attn": "not_called", "blocks.1.mlp": "not_called",
                                  "blocks.10.attn": "not_called", "blocks.10.mlp": "not_called"})
        # measured targets: 2 formats x 2 steps; a target whose hooks never ran skips its second format
        self.assertEqual(doc["evaluations"], 2 * 2 * 2 + 4 * 1 * 2)

        rep = self._measure(out, sens)
        H.validate_report(self, rep)
        s = rep["sensitivity"]
        self.assertIsNotNone(s)
        for k in ("schema", "kind", "complete"):
            self.assertNotIn(k, s)
        by = {l["name"]: l for l in rep["layers"]}
        for g in s["groups"]:
            self.assertNotIn("raw", g)
            for n in g["layers"]:
                self.assertEqual((by[n]["model_group"], by[n]["model_status"]), (g["name"], g["status"]))
            if g["status"] != "measured":
                self.assertFalse(any("model_mse" in e for n in g["layers"] for e in by[n]["error"].values()))
                continue
            for f in ("int8_convrot", "nvfp4"):
                total = sum(by[n]["error"][f]["model_mse"] for n in g["layers"])
                self.assertAlmostEqual(total / g[f]["rel_l2"] ** 2, 1.0, places=4)
            for n in g["layers"]:
                self.assertEqual(by[n]["error"]["bf16"]["model_mse"], 0.0)
        self.assertIsNone(self._measure(out_p, None)["sensitivity"])

    def test_a_failure_in_the_test_keeps_the_calibration(self):
        def boom(self, *a, **k):
            raise RuntimeError("boom in the test")

        with mock.patch.object(S.SensitivityTest, "_measure_step", boom):
            meta, out, st = self._calibrate("fail", {"steps": 1})
        self.assertTrue(any(n.startswith("model-output test failed") and "boom in the test" in n
                            for n in meta["notes"]), meta["notes"])
        on_disk = json.loads((out / "calibration" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["kind"], "calibration")
        self.assertEqual(on_disk["groups_total"], 8)
        self.assertEqual(on_disk["notes"], meta["notes"])
        for l in on_disk["layers"].values():
            if l["file"]:
                self.assertTrue((out / "calibration" / l["file"]).is_file())
        doc = json.loads((out / "calibration" / "sensitivity.json").read_text(encoding="utf-8"))
        self.assertFalse(doc["complete"])
        self.assertTrue(any("boom in the test" in n for n in doc["notes"]))
        self.assertIsNone(C.Probe.sensitivity)
        rep = self._measure(out, {"steps": 1})
        self.assertIsNone(rep["sensitivity"])
        self.assertTrue(any("did not complete" in n for n in rep["notes"]))
        self.assertFalse(any("model_group" in l for l in rep["layers"]))

    def test_measure_ignores_the_file_when_the_test_is_off(self):
        sens = {"steps": 1}
        meta, out, st = self._calibrate("off_later", sens)
        self.assertTrue(json.loads((out / "calibration" / "sensitivity.json").read_text(encoding="utf-8"))["complete"])
        rep = self._measure(out, None)  # a standalone measure after the test was switched off
        self.assertIsNone(rep["sensitivity"])
        self.assertTrue(any("was ignored" in n for n in rep["notes"]), rep["notes"])
        self.assertFalse(any("model_group" in l for l in rep["layers"]))
        rep = self._measure(out, {"enabled": False})
        self.assertIsNone(rep["sensitivity"])
        self.assertIsNotNone(self._measure(out, sens)["sensitivity"])

    def test_measure_ignores_a_file_made_with_other_settings(self):
        sens = {"steps": 1}
        meta, out, st = self._calibrate("other_settings", sens)
        for changed in ({"steps": 2}, {"steps": 1, "granularity": "block"}):
            with self.subTest(changed=changed):
                rep = self._measure(out, changed)  # a standalone measure after the test settings changed
                self.assertIsNone(rep["sensitivity"])
                self.assertTrue(any("other model-output test settings" in n for n in rep["notes"]), rep["notes"])
                self.assertFalse(any("model_group" in l for l in rep["layers"]))
        self.assertIsNotNone(self._measure(out, sens)["sensitivity"])

    def test_settings_mismatch(self):
        cfg = {"granularity": "group", "formats": ["int8_convrot", "nvfp4"], "steps": 2, "runs": 1}
        good = {"granularity": "group", "formats": ["nvfp4", "int8_convrot"], "steps": [0, 3], "total_steps": 4,
                "runs": [{"seed": 1, "prompt": "a"}]}
        self.assertIsNone(S.settings_mismatch(good, cfg))
        for key, bad in (("granularity", "linear"), ("formats", ["nvfp4"]), ("steps", [0, 2]),
                         ("total_steps", None), ("runs", [])):
            with self.subTest(key=key):
                self.assertIsNotNone(S.settings_mismatch(dict(good, **{key: bad}), cfg))

    def test_measure_survives_a_malformed_complete_file(self):
        meta, out, st = self._calibrate("malformed", None)
        path = out / "calibration" / "sensitivity.json"
        for doc in ([1, 2], {"kind": "sensitivity", "complete": True, "formats": ["nvfp4"], "groups": [7]},
                    {"kind": "sensitivity", "complete": True, "groups": "x"}, "not json {"):
            with self.subTest(doc=doc):
                path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
                rep = self._measure(out, {"steps": 1})
                self.assertIsNone(rep["sensitivity"])
                self.assertTrue(any("model-output test" in n and "no model scores" in n for n in rep["notes"]),
                                rep["notes"])

    def test_invalid_config_fails_before_any_model_loads(self):
        with self.assertRaises(ValueError):
            self._calibrate("bad", {"steps": 5})
        self.assertEqual(H.FAKE_STATE["samples"], 0)

    def test_stale_file_is_removed(self):
        cal = self.dir / "stale" / "calibration"
        cal.mkdir(parents=True)
        (cal / "sensitivity.json").write_text(json.dumps({"kind": "sensitivity", "complete": True, "groups": []}),
                                              encoding="utf-8")
        self._calibrate("stale", None)
        self.assertFalse((cal / "sensitivity.json").exists())


class TestRealComfyPath(unittest.TestCase):
    """A tiny Flux2 through ComfyUI's real UNETLoader / CFGGuider / SamplerCustomAdvanced: the
    transformer_options (sample_sigmas, cond_or_uncond) and the diffusion_model call are ComfyUI's own."""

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
        C.Probe.uninstall()
        cls.tmp.cleanup()

    def test_flux2(self):
        restore, state = H.install_flux2_fakes()
        self.addCleanup(restore)
        job = {"schema": "mqo/1", "kind": "job", "name": "flux", "workflow": "wf.json", "model_node": "1",
               "calibration": {"prompts": ["p"], "seeds": [1], "steps": 3, "max_tokens_per_layer": 8,
                               "timestep_samples": 1, "allow_low_coverage": True},
               "measure": {"formats": ["int8_convrot", "nvfp4"], "benchmark": False,
                           "sensitivity": {"granularity": "group", "steps": 2, "runs": 1}}}
        out = self.dir / "run"
        meta = C.run_calibration(job, self.dir, {"model": self.model_path, "extra_files": []}, out, self.layers)
        self.assertEqual(state["outputs"], 2)  # the calibration run and the test run
        self.assertFalse(any("model-output" in n for n in meta["notes"]), meta["notes"])
        doc = json.loads((out / "calibration" / "sensitivity.json").read_text(encoding="utf-8"))
        self.assertTrue(doc["complete"], doc["notes"])
        self.assertEqual(doc["output"], "diffusion_model")
        self.assertEqual((doc["total_steps"], doc["steps"]), (3, [0, 2]))
        self.assertFalse(any("distinct timesteps" in n for n in doc["notes"]), doc["notes"])  # sigmas were read
        groups = {g["name"]: g for g in doc["groups"]}
        for name in ("double_blocks.0.img_attn", "double_blocks.0.txt_mlp", "single_blocks.1.linear1"):
            g = groups[name]
            self.assertEqual(g["status"], "measured", g)
            self.assertNotIn("not_called_layers", g)
            for f in ("int8_convrot", "nvfp4"):
                if name == "double_blocks.0.txt_mlp":
                    # The tiny model's effect of this layer can fall below float32 resolution (exactly 0.0).
                    self.assertTrue(math.isfinite(g[f]["rel_l2"]) and g[f]["rel_l2"] >= 0.0, g[f])
                else:
                    self.assertGreater(g[f]["rel_l2"], 0.0)
                self.assertEqual(len(g[f]["by_step"]), 2)
        self.assertIsNone(C.Probe.sensitivity)


if __name__ == "__main__":
    unittest.main()
