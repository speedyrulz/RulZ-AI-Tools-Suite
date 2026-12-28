"""The block-removal test (mqo.depth): config, plan, ranking, sets, skipping, the runner, real models."""

import argparse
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
from mqo import depth as D
from mqo import sensitivity as S


def _job(block=None, *, steps=4, prompts=("a", "b"), seeds=(1, 2)):
    job = {"calibration": {"steps": steps, "prompts": list(prompts), "seeds": list(seeds)}}
    if block is not None:
        job["depth"] = block
    return job


class TestConfig(unittest.TestCase):
    def test_off_and_defaults(self):
        for block in (None, False, {"enabled": False}):
            self.assertIsNone(D.validate_config(_job(block)), block)
        cfg = D.validate_config(_job({}, steps=8))
        self.assertEqual(cfg, {"enabled": True, "steps": 4, "runs": 1, "set_runs": 1, "max_drop": 16,
                               "stacks": None, "protect": {"blocks": [0]}, "sets": []})
        self.assertEqual(D.validate_config(_job({}, steps=2))["steps"], 2)
        self.assertEqual(D.command_config(_job()), D.validate_config(_job({})))
        with self.assertRaisesRegex(ValueError, "turned off"):
            D.command_config(_job({"enabled": False}))

    def test_invalid(self):
        ok = {"name": "x", "drop": {"blocks": [1]}}
        for block, key in (([], "depth"), ({"bogus": 1}, "bogus"), ({"enabled": 1}, "enabled"),
                           ({"steps": 5}, "depth.steps"), ({"steps": True}, "depth.steps"), ({"runs": 3}, "depth.runs"),
                           ({"runs": 0}, "depth.runs"), ({"set_runs": 3}, "set_runs"), ({"max_drop": -1}, "max_drop"),
                           ({"stacks": []}, "stacks"), ({"stacks": ["token_refiner"]}, "stacks"),
                           ({"stacks": ["blocks", "blocks"]}, "stacks"), ({"protect": {"nope": [0]}}, "protect"),
                           ({"protect": {"blocks": [-1]}}, "protect"), ({"protect": {"blocks": [1, 1]}}, "protect"),
                           ({"protect": [0]}, "protect"), ({"sets": {}}, "sets"), ({"sets": [{"name": "x"}]}, "sets"),
                           ({"sets": [ok, ok]}, "twice"), ({"sets": [dict(ok, name="balanced-2")]}, "name"),
                           ({"sets": [dict(ok, name="a b")]}, "name"), ({"sets": [dict(ok, drop={})]}, "drop"),
                           ({"sets": [dict(ok, drop={"blocks": []})]}, "drop"),
                           ({"stacks": ["layers"], "sets": [ok]}, "stacks"), ({"set_runs": 0, "sets": [ok]}, "set_runs")):
            with self.assertRaisesRegex(ValueError, key, msg=str(block)):
                D.validate_config(_job(block))

    def test_plan_count(self):
        cfg = D.validate_config(_job({"max_drop": 6, "sets": [{"name": "x", "drop": {"blocks": [1]}}]}))
        plan = D.plan_count(cfg, {"blocks": 50})
        self.assertEqual(plan, {"singles": 50, "sets": 7, "evaluations": 4 * (1 + 50) + 4 * (1 + 7)})
        cfg = D.validate_config(_job({"set_runs": 0, "stacks": ["single_blocks"]}))
        self.assertEqual(D.plan_count(cfg, {"double_blocks": 5, "single_blocks": 20}),
                         {"singles": 20, "sets": 0, "evaluations": 4 * 21})

    def test_set_run_indices(self):
        cfg = {"runs": 1, "set_runs": 1}
        self.assertEqual(D.set_run_indices(cfg, 2), ([1], False))
        self.assertEqual(D.set_run_indices(cfg, 1), ([0], True))


class TestRankingAndSets(unittest.TestCase):
    def test_scores(self):
        scores = D.rank_scores({"a": [1.0, 0.1], "b": [3.0, 0.3], "c": [2.0, None]})
        self.assertEqual(set(scores), {"a", "b"})
        self.assertAlmostEqual(scores["a"][0], 0.5)
        self.assertAlmostEqual(scores["b"][1], 1.5)
        scores = D.rank_scores({"a": [1.0, 0.0], "b": [3.0, 0.0]})  # a part nothing changes
        self.assertEqual(scores["a"], (0.25, 0.5))

    def test_sets_protect_dedupe_and_never_a_whole_stack(self):
        counts = {"double_blocks": 2, "single_blocks": 4}
        d, s = "double_blocks", "single_blocks"
        # (balanced, careful): the two rankings agree on the first two and then differ
        scores = {(d, 0): (0.1, 0.1), (d, 1): (0.2, 0.2), (s, 0): (0.05, 0.05), (s, 1): (0.3, 0.9),
                  (s, 2): (0.4, 0.4), (s, 3): (0.5, 0.5)}
        named = [{"name": "mine", "drop": {s: [0], d: [0]}}, {"name": "all", "drop": {d: [0, 1]}}]
        sets = D.build_sets(scores, counts, {(s, 2)}, 16, named, 2)
        by_name = {n: x["keys"] for x in sets for n in x["names"]}
        self.assertEqual(by_name["balanced-2"], ((d, 0), (s, 0)))  # d.1 would empty the stack: skipped
        self.assertEqual(by_name["careful-2"], by_name["balanced-2"])
        self.assertEqual(sets[0]["names"], ["balanced-2", "careful-2", "mine"])
        self.assertEqual(by_name["balanced-4"], ((d, 0), (s, 0), (s, 1), (s, 3)))  # s.2 is protected
        self.assertEqual(by_name["all"], ((d, 0), (d, 1)))  # a named set may drop a whole stack
        self.assertEqual(len({x["keys"] for x in sets}), len(sets))
        for n, keys in by_name.items():
            if n.startswith(("balanced", "careful")):
                self.assertNotIn((s, 2), keys)
                self.assertLess(sum(k[0] == d for k in keys), 2)
        one_part = D.build_sets(scores, counts, set(), 3, [], 1)
        self.assertEqual([x["names"] for x in one_part], [["balanced-2"]])
        self.assertEqual(D.build_sets(scores, counts, set(), 0, [], 2), [])


# --- synthetic models -------------------------------------------------------------------------------
class Block(torch.nn.Module):
    def __init__(self, seed, scale):
        super().__init__()
        self.lin = torch.nn.Linear(16, 16, bias=False)
        self.lin.weight.data = torch.randn(16, 16, generator=torch.Generator().manual_seed(seed)) * scale
        self.ran = 0

    def forward(self, x, extra=None):
        self.ran += 1
        x += torch.tanh(self.lin(x))  # in place, like Qwen-Image 2.1's blocks
        return x


class Net(torch.nn.Module):
    """``blocks``: n residual blocks, block i weighted by ``scales[i]``."""

    def __init__(self, scales=(0.3, 0.01, 0.2, 0.02, 0.1), *, two_parts=False, noisy=False, ignore_all=False):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(i, s) for i, s in enumerate(scales)])
        self.two_parts, self.noisy, self.ignore_all = two_parts, noisy, ignore_all

    def forward(self, x):
        h = x * 1.0
        for b in self.blocks:
            h = b(h, extra=1)
        if self.ignore_all:
            h = x + 0 * h
        if self.noisy:
            h = h + 1e-4 * torch.rand(h.shape)
        return [h[..., :8], h[..., 8:]] if self.two_parts else h


class Double(torch.nn.Module):
    def forward(self, img, txt, vec=None):
        return img + 0.2 * txt.mean(1, keepdim=True), txt * 1.1


class FluxLike(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.double_blocks = torch.nn.ModuleList([Double(), Double()])
        self.single_blocks = torch.nn.ModuleList([Block(1, 0.1), Block(2, 0.2)])
        self.token_refiner = torch.nn.Module()
        self.token_refiner.blocks = torch.nn.ModuleList([Block(3, 0.1)])  # not a direct child

    def forward(self, x):
        img, txt = x * 1.0, x[:, :2] * 1.0
        for b in self.double_blocks:
            img, txt = b(img=img, txt=txt, vec=None)
        h = torch.cat((txt, img), 1)
        for b in self.single_blocks:
            h = b(h)
        return h


class TestSkipping(unittest.TestCase):
    def test_skip_really_skips_and_always_restores(self):
        net = Net()
        block = net.blocks[1]
        x = torch.randn(1, 4, 16)
        fired = [0]
        with D.patched_forwards([(block, D.skip_forward(None, fired))]):
            out = net(x)
        self.assertEqual((fired[0], block.ran), (1, 0))
        self.assertNotIn("forward", block.__dict__)
        kept, net.blocks = net.blocks, torch.nn.ModuleList([b for i, b in enumerate(net.blocks) if i != 1])
        self.assertTrue(torch.equal(out, net(x)))
        net.blocks = kept
        with self.assertRaises(KeyError), D.patched_forwards([(block, D.skip_forward(None, fired))]):
            raise KeyError("x")
        self.assertNotIn("forward", block.__dict__)
        own = block.forward = lambda x, extra=None: x  # an instance forward someone else set stays
        with D.patched_forwards([(block, D.skip_forward(None, fired))]):
            pass
        self.assertIs(block.__dict__["forward"], own)

    def test_identity_signature(self):
        a, b = torch.zeros(1, 2, 4), torch.zeros(1, 3, 4)
        block = Double()
        sig = D._signature(block, (), {"img": a, "txt": b}, (a + 1, b + 1))
        img, txt = D._identity((), {"img": a, "txt": b}, sig)
        self.assertTrue(img is a and txt is b)
        self.assertIsNone(D._signature(block, (a,), {}, a + 1))
        self.assertIs(D._identity((), {"x": a}, None), a)
        for args, kwargs, out in (((a,), {}, b), ((a,), {}, (a, a)), ((), {"img": a}, (a, b)), ((a,), {}, {"img": a}),
                                  ((b,), {"img": a}, b), ((), {}, a)):
            with self.assertRaisesRegex(RuntimeError, "blocks of type Double are not supported"):
                D._signature(block, args, kwargs, out)

    def test_compiler_flags_and_prefix_cache_restored(self):
        H.setup_cpu()
        from comfy.cli_args import args

        dm = types.SimpleNamespace(prefix_cache_enabled=True)
        before = (args.disable_comfy_compiler, args.disable_cuda_graphs)
        with self.assertRaises(KeyError), D.plain_evaluation(dm):
            self.assertEqual((args.disable_comfy_compiler, args.disable_cuda_graphs, dm.prefix_cache_enabled),
                             (True, True, False))
            raise KeyError("x")
        self.assertEqual((args.disable_comfy_compiler, args.disable_cuda_graphs), before)
        self.assertTrue(dm.prefix_cache_enabled)

    def test_stacks_are_direct_children(self):
        self.assertEqual(list(D.model_stacks(FluxLike())), ["double_blocks", "single_blocks"])
        self.assertEqual(list(D.model_stacks(FluxLike(), ["single_blocks"])), ["single_blocks"])


# --- the test object behind the real Probe ------------------------------------------------------------
class TestWithProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()

    def _run(self, net, *, body=None, steps=2, total=4, cfg=None, sets=True, cfg_passes=(0, 1), out_path=None):
        """Drive a DepthTest through Probe with a plain sampler loop; ``(test, sampler outputs, plain)``."""
        import comfy.model_base as mb

        body = body or (lambda self, x, t, *a, **k: self.diffusion_model(x))
        config = D.validate_config(_job(dict({"steps": steps, "protect": {}}, **(cfg or {}))))
        test = D.DepthTest(config, total, out_path)
        model = types.SimpleNamespace(diffusion_model=net, latent_shapes=None)
        sig = torch.linspace(1.0, 0.0, total + 1)

        def sample():
            x = torch.randn(1, 6, 16, generator=torch.Generator().manual_seed(1))
            torch.manual_seed(5)
            outs = []
            with torch.inference_mode():
                for i in range(total):
                    for c in cfg_passes:
                        o = mb.BaseModel.apply_model(model, x, sig[i:i + 1],
                                                     transformer_options={"cond_or_uncond": [c], "sample_sigmas": sig})
                        outs.append(o)
                    o = torch.cat(o, dim=-1) if isinstance(o, list) else o
                    x = x + 0.1 * o[:, -6:]
            return outs, torch.get_rng_state()

        def one(phase):
            C.Probe.sensitivity = test
            test.begin_phase_run(phase, 1, "p")
            try:
                return sample()
            finally:
                C.Probe.sensitivity = None

        with mock.patch.object(mb.BaseModel, "apply_model", body):
            C.Probe.install()
            try:
                got = one("singles")
                if sets:
                    test.start_sets()
                    one("sets")
                return test, got, sample()
            finally:
                C.Probe.uninstall()

    def test_singles_sets_and_unchanged_sampling(self):
        net = Net(two_parts=True, noisy=True)
        named = [{"name": "mine", "drop": {"blocks": [0, 2]}}]
        test, (outs, rng), (plain, plain_rng) = self._run(net, cfg={"sets": named, "max_drop": 4,
                                                                    "protect": {"blocks": [3]}})
        for a, b in zip(outs, plain):
            self.assertTrue(all(torch.equal(p, q) for p, q in zip(a, b)))
        self.assertTrue(torch.equal(rng, plain_rng))
        self.assertNotIn("forward", net.blocks[0].__dict__)
        doc = test.document(complete=True)
        json.loads(json.dumps(doc, allow_nan=False))
        self.assertEqual((doc["kind"], doc["stacks"], doc["parts"], doc["steps"], doc["total_steps"]),
                         ("depth", {"blocks": 5}, ["video", "audio"], [0, 3], 4))
        rel = {e["index"]: e["rel_l2"] for e in doc["blocks"]}
        self.assertLess(rel[1], rel[3])
        self.assertLess(rel[3], rel[4])
        self.assertLess(rel[4], rel[0])
        self.assertGreater(doc["noise_floor"]["rel_l2"], 0)
        self.assertLess(doc["noise_floor"]["rel_l2"], rel[1])
        self.assertEqual(len(doc["noise_floor"]["by_part"]), 2)
        sets = {n: s for s in doc["sets"] for n in s["names"]}
        self.assertEqual(sets["balanced-2"]["drop"], {"blocks": [1, 4]})  # 3 is protected
        self.assertEqual((sets["mine"]["size"], sets["mine"]["drop"]), (2, {"blocks": [0, 2]}))
        self.assertGreater(sets["mine"]["rel_l2"], sets["balanced-2"]["rel_l2"])
        self.assertGreater(sets["mine"]["speedup"], 0)
        self.assertEqual(doc["evaluations"], 2 * (1 + 5) + 2 * (1 + len(doc["sets"])))
        self.assertLessEqual(doc["evaluations"], D.plan_count(test.cfg, {"blocks": 5})["evaluations"])
        self.assertEqual(doc["protected"], {"blocks": [3]})
        table = D.format_table(doc)
        self.assertLess(table.index("blocks.1 "), table.index("blocks.0 "))
        self.assertIn("balanced-2", table)

    def test_double_blocks(self):
        test, _, _ = self._run(FluxLike())
        doc = test.document(complete=True)
        self.assertEqual(doc["stacks"], {"double_blocks": 2, "single_blocks": 2})
        self.assertTrue(all(e["rel_l2"] > 0 for e in doc["blocks"]), doc["blocks"])
        for s in doc["sets"]:
            self.assertEqual(s["size"], 2)

    def test_zero_effect_guard(self):
        with self.assertRaises(S.ZeroEffect):
            self._run(Net(ignore_all=True))

    def test_non_finite_is_not_recorded(self):
        net = Net()
        net.blocks[2].lin.weight.data *= 0

        class Guard(torch.nn.Module):  # NaN exactly when block 2 is skipped
            def __init__(self):
                super().__init__()
                self.blocks = net.blocks

            def forward(self, x):
                before = net.blocks[2].ran
                out = net(x)
                return out if net.blocks[2].ran > before else out * float("nan")

        test, _, _ = self._run(Guard(), sets=False)
        doc = test.document(complete=True)
        json.dumps(doc, allow_nan=False)
        self.assertIsNone(doc["blocks"][2]["rel_l2"])
        self.assertTrue(any("non-finite" in n for n in doc["notes"]), doc["notes"])

    def test_a_model_loaded_from_another_file_is_not_tested(self):
        with tempfile.TemporaryDirectory() as tmp:
            mine, other = Path(tmp) / "low.safetensors", Path(tmp) / "high.safetensors"
            mine.write_bytes(b"a")
            other.write_bytes(b"b")

            def model(path):
                return types.SimpleNamespace(current_patcher=types.SimpleNamespace(
                    cached_patcher_init=(None, (str(path), {}))))

            test = D.DepthTest(D.validate_config(_job({})), 4, model_path=mine)
            test.begin_phase_run("singles")
            self.assertIsNone(test.before(model(other), torch.zeros(1), torch.ones(1), (), {}))
            self.assertEqual((test.calls, test.total), (0, None))
            self.assertTrue(any("high.safetensors" in n for n in test.notes), test.notes)
            self.assertIsNotNone(test.before(model(mine), torch.zeros(1), torch.ones(1), (), {}))

    def test_bad_index_is_refused_before_any_evaluation(self):
        net = Net()
        for cfg, text in (({"protect": {"blocks": [5]}}, "depth.protect"),
                          ({"sets": [{"name": "x", "drop": {"blocks": [9]}}]}, "depth.sets 'x'"),
                          ({"sets": [{"name": "x", "drop": {"layers": [0]}}]}, "no stack"),
                          ({"stacks": ["layers"]}, "no block stack")):
            net.blocks[0].ran = 0
            with self.assertRaisesRegex(ValueError, text):
                self._run(net, cfg=cfg)
            self.assertEqual(net.blocks[0].ran, 1, text)  # only the normal call

    def test_blocks_that_change_the_shape_are_refused_before_any_skip(self):
        class Halve(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return x[..., :8]

        class Narrow(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([Halve()])

            def forward(self, x):
                return self.blocks[0](x)

        net = Narrow()
        with self.assertRaisesRegex(RuntimeError, "blocks of type Halve are not supported"):
            self._run(net)
        self.assertEqual(net.blocks[0].calls, 2)  # the normal call and the repeat
        self.assertNotIn("forward", net.blocks[0].__dict__)

    def test_flags_off_in_extra_evaluations_only(self):
        from comfy.cli_args import args

        seen = []

        def body(self, x, t, *a, **k):
            seen.append((args.disable_comfy_compiler, args.disable_cuda_graphs))
            return self.diffusion_model(x)

        before = (args.disable_comfy_compiler, args.disable_cuda_graphs)
        with mock.patch.object(args, "disable_comfy_compiler", False), \
                mock.patch.object(args, "disable_cuda_graphs", False):
            self._run(Net(), body=body, steps=1, total=1, cfg_passes=(0,), sets=False)
            self.assertEqual((args.disable_comfy_compiler, args.disable_cuda_graphs), (False, False))
        self.assertEqual(seen, [(False, False)] + [(True, True)] * 6 + [(False, False)])  # last: the plain sampling
        self.assertEqual((args.disable_comfy_compiler, args.disable_cuda_graphs), before)


# --- run_depth and the command through the real executor ----------------------------------------------
class TestRunDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)

    def setUp(self):
        import comfy.model_base as mb
        import nodes
        from safetensors.torch import save_file

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "tiny_depth.safetensors"
        save_file({k: v.contiguous() for k, v in Net().state_dict().items()}, str(self.path))
        (self.dir / "wf.json").write_text(json.dumps(H.FAKE_WORKFLOW), encoding="utf-8")
        state = self.state = {"samples": 0, "fail_on": None, "seeds": [], "latents": []}

        class Loader:
            @classmethod
            def INPUT_TYPES(s):
                return {"required": {"unet_name": ("STRING", {"default": ""})}}
            RETURN_TYPES = ("MODEL",)
            FUNCTION = "f"
            CATEGORY = "mqo/test"

            def f(self, unet_name):
                obj = object.__new__(mb.BaseModel)
                torch.nn.Module.__init__(obj)
                obj.diffusion_model = Net()
                obj.current_patcher = None
                return (obj,)

        class Sampler:
            @classmethod
            def INPUT_TYPES(s):
                return {"required": {"model": ("MODEL",), "positive": ("COND",), "seed": ("INT", {"default": 0}),
                                     "steps": ("INT", {"default": 4})}}
            RETURN_TYPES = ("LATENT",)
            FUNCTION = "f"
            CATEGORY = "mqo/test"

            def f(self, model, positive, seed, steps):
                state["samples"] += 1
                state["seeds"].append(seed)
                if state["samples"] == state["fail_on"]:
                    raise RuntimeError("boom in the sampler")
                x = torch.randn(1, 6, 16, generator=torch.Generator().manual_seed(seed))
                sig = torch.linspace(1.0, 0.0, steps + 1)
                for i in range(steps):
                    with torch.inference_mode():
                        o = model.apply_model(x, sig[i:i + 1], transformer_options={"cond_or_uncond": [0],
                                                                                   "sample_sigmas": sig})
                        x = x + 0.1 * o
                return ({"samples": x},)

        class Text:
            @classmethod
            def INPUT_TYPES(s):
                return {"required": {"text": ("STRING", {"default": ""})}}
            RETURN_TYPES = ("COND",)
            FUNCTION = "f"
            CATEGORY = "mqo/test"

            def f(self, text):
                return (text,)

        class Save:
            OUTPUT_NODE = True

            @classmethod
            def INPUT_TYPES(s):
                return {"required": {"latent": ("LATENT",), "filename_prefix": ("STRING", {"default": "x"})}}
            RETURN_TYPES = ()
            FUNCTION = "f"
            CATEGORY = "mqo/test"

            def f(self, latent, filename_prefix):
                return {}

        fakes = {"MQOFakeUNETLoader": Loader, "MQOFakeText": Text, "MQOFakeSampler": Sampler, "MQOFakeSave": Save}
        for patch in (mock.patch.dict(nodes.NODE_CLASS_MAPPINGS, fakes),
                      mock.patch.object(mb.BaseModel, "apply_model", lambda s, x, t, *a, **k: s.diffusion_model(x))):
            patch.start()
            self.addCleanup(patch.stop)

    def _job(self, **block):
        return dict(_job(block, prompts=("a", "b"), seeds=(11, 22)), kind="job", name="t", workflow="wf.json",
                    model={"name": "tiny", "source": str(self.path)})

    def test_run_and_crash(self):
        out = self.dir / "run"
        with contextlib.redirect_stdout(io.StringIO()):
            path = D.run_depth(self._job(steps=2, max_drop=2), self.dir, {"model": self.path}, out)
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(path, out / "depth.json")
        self.assertTrue(doc["complete"])
        self.assertEqual(doc["model"], {"name": self.path.name, "source": str(self.path)})
        self.assertEqual(doc["runs"], [{"seed": 11, "prompt": "a", "phase": "singles"},
                                       {"seed": 22, "prompt": "b", "phase": "sets"}])
        self.assertEqual(self.state["seeds"], [11, 22])
        self.assertEqual([s["names"] for s in doc["sets"]], [["balanced-2"]])
        self.assertIsNone(C.Probe._orig)

        self.state.update(samples=0, fail_on=2)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "boom"):
            D.run_depth(self._job(steps=2), self.dir, {"model": self.path}, out)
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(doc["complete"])
        self.assertTrue(all(e["rel_l2"] is not None for e in doc["blocks"]))
        self.assertTrue(any("the test stopped" in n for n in doc["notes"]))
        self.assertIsNone(C.Probe._orig)

    def test_test_error_comes_out_of_the_workflow(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "depth.protect"):
            D.run_depth(self._job(protect={"blocks": [7]}), self.dir, {"model": self.path}, self.dir / "bad")

    def test_a_model_that_cannot_lose_blocks_is_refused_before_it_is_loaded(self):
        from safetensors.torch import save_file

        tensors = {k: v.contiguous() for k, v in Net().state_dict().items()}
        for extra, meta, text in (({"t5_yproj.weight": torch.zeros(2, 2)}, None, "looks like Mochi"),
                                  ({}, {"config": json.dumps({"num_visual_blocks": 5})}, "Kandinsky")):
            with self.subTest(text):
                save_file({**tensors, **extra}, str(self.path), metadata=meta)
                out = self.dir / "refused"
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, text):
                    D.run_depth(self._job(steps=2), self.dir, {"model": self.path}, out)
                self.assertEqual(self.state["samples"], 0)
                self.assertFalse((out / "depth.json").exists())

    def test_dry_run_command(self):
        (self.dir / "job.json").write_text(json.dumps(self._job()), encoding="utf-8")
        parser = argparse.ArgumentParser()
        D.add_parser(parser.add_subparsers())
        args = parser.parse_args(["depth", str(self.dir / "job.json"), "--dry-run"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(args.fn(args), 0)
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["stacks"], {"blocks": 5})
        self.assertEqual(plan["plan"]["singles"], 5)


# --- the real UNETLoader / sampler path with a tiny Flux2 model ----------------------------------------
class TestRunDepthFlux2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)

    def test_run_through_comfy(self):
        import comfy.model_base as mb
        import comfy.model_management as mm

        restore, _ = H.install_flux2_fakes()
        self.addCleanup(restore)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / "tiny_depth_flux2.safetensors"
            H.write_flux2_tiny(path)
            (tmp / "wf.json").write_text(json.dumps(H.flux2_workflow("x")), encoding="utf-8")
            job = dict(_job({"steps": 2, "protect": {}, "max_drop": 2}, steps=2, prompts=("a",), seeds=(1, 2)),
                       kind="job", name="t", workflow="wf.json", model={"name": "tiny", "source": str(path)})
            seen, orig = [], D.DepthTest._measure_step

            def measure(test, model, *a):
                seen.append(type(model).__name__)  # no reference: the model must be freed
                orig(test, model, *a)
                blocks = [b for m in D.model_stacks(model.diffusion_model).values() for b in m]
                self.assertTrue(all("forward" not in b.__dict__ for b in blocks))

            apply_model = mb.BaseModel.apply_model
            with mock.patch.object(D.DepthTest, "_measure_step", measure), contextlib.redirect_stdout(io.StringIO()):
                out = D.run_depth(job, tmp, {"model": path}, tmp / "run")
            doc = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(doc["complete"], doc["notes"])
        self.assertEqual(seen, ["Flux2"] * 4)  # 2 steps of each phase, through the real apply_model
        self.assertIs(mb.BaseModel.apply_model, apply_model)
        self.assertEqual(mm.current_loaded_models, [])
        self.assertEqual(doc["stacks"], {"double_blocks": 2, "single_blocks": 2})
        self.assertTrue(all(e["rel_l2"] > 0 for e in doc["blocks"]), doc["blocks"])
        self.assertLess(doc["noise_floor"]["rel_l2"], 1e-5)
        self.assertEqual([s["size"] for s in doc["sets"]], [2] * len(doc["sets"]))
        self.assertTrue(doc["sets"] and all(s["rel_l2"] > 0 for s in doc["sets"]))
        self.assertFalse([n for n in doc["notes"] if "offloaded" in n or "failed" in n], doc["notes"])


# --- tiny real ComfyUI models: a skipped block equals a removed block ---------------------------------
def _fill(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    for t in list(model.parameters()) + list(model.buffers()):
        t.data = torch.randn(t.shape, generator=g) * 0.1
    return model.eval().requires_grad_(False)  # the fused kernels refuse autograd


def _rand(*shape, seed=1):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _minimax(ops):
    from comfy.ldm.minimax.model import MiniMaxH3Model

    m = MiniMaxH3Model(hidden_size=64, num_layers=3, token_refiner_num_layers=1, num_attention_heads=2,
                       attention_head_dim=32, ffn_hidden_size=96, latents_dim=4, audio_latents_dim=4, text_dim=32,
                       timestep_input_dim=32, time_embed_hidden_size=64, time_embed_dim=32, rope_inv_freq_len=4,
                       dtype=torch.float32, operations=ops)
    return m, lambda: m([_rand(1, 4, 2, 4, 4), _rand(1, 4, 2, 6, seed=2)], torch.tensor([600.0]),
                        context=_rand(1, 5, 64, seed=3), transformer_options={})


def _flux(ops, **kw):
    from comfy.ldm.flux.model import Flux

    params = dict(in_channels=16, out_channels=16, vec_in_dim=None, context_in_dim=32, hidden_size=64, mlp_ratio=2.0,
                  num_heads=2, depth=3, depth_single_blocks=3, axes_dim=[8, 8, 8, 8], theta=2000, patch_size=1,
                  qkv_bias=False, guidance_embed=False, txt_ids_dims=[3], global_modulation=True, mlp_silu_act=True,
                  ops_bias=False)
    params.update(kw)
    m = Flux(dtype=torch.float32, operations=ops, **params)
    y = None if params["vec_in_dim"] is None else _rand(1, params["vec_in_dim"], seed=4)
    return m, lambda: m(_rand(1, 16, 4, 4), torch.tensor([0.6]), _rand(1, 5, 32, seed=3), y=y, transformer_options={})


def _flux1(ops):
    return _flux(ops, vec_in_dim=16, global_modulation=False, mlp_silu_act=False, ops_bias=True, qkv_bias=True,
                 txt_ids_dims=[])


def _krea2(ops):
    from comfy.ldm.krea2.model import SingleStreamDiT

    m = SingleStreamDiT(features=64, tdim=32, txtdim=32, heads=4, kvheads=2, multiplier=2, layers=3, channels=4,
                        txtlayers=2, txtheads=2, txtkvheads=2, dtype=torch.float32, operations=ops)
    return m, lambda: m(_rand(1, 4, 8, 8), torch.tensor([0.6]), _rand(1, 5, 64, seed=3), transformer_options={})


def _ideogram4(ops):
    from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel

    m = Ideogram4Transformer2DModel(in_channels=16, num_layers=3, num_attention_heads=2, attention_head_dim=32,
                                    intermediate_size=96, adaln_dim=32, llm_features_dim=32, mrope_section=(6, 5, 5),
                                    dtype=torch.float32, operations=ops)
    return m, lambda: m(_rand(1, 16, 4, 4), torch.tensor([0.6]), context=_rand(1, 5, 32, seed=3),
                        transformer_options={})


def _qwen(ops, transformer_options=None):
    from comfy.ldm.qwen_image21.model import QwenImage21Transformer2DModel

    m = QwenImage21Transformer2DModel(in_channels=4, out_channels=4, num_layers=3, attention_head_dim=32,
                                      num_attention_heads=2, context_in_dim=32, axes_dims_rope=(8, 12, 12),
                                      dtype=torch.float32, operations=ops)
    return m, lambda: m(_rand(1, 4, 4, 4), torch.tensor([0.6]), _rand(1, 5, 32, seed=3),
                        transformer_options=dict(transformer_options or {}))


def _moss(ops):
    from comfy.ldm.moss_image.model import MOSSImage

    m = MOSSImage(dim=64, ffn_dim=96, num_heads=2, num_layers=3, text_dim=32, latent_channels=4,
                  dtype=torch.float32, operations=ops)
    return m, lambda: m(_rand(1, 4, 4, 4), torch.tensor([0.6]), _rand(1, 5, 32, seed=3), transformer_options={})


def _signatures(stacks, run):
    signatures = {}

    def recorder(key, block):
        forward = block.forward

        def record(*a, **k):
            out = forward(*a, **k)
            signatures[key] = D._signature(block, a, k, out)
            return out

        return record

    with D.patched_forwards([(m[i], recorder((s, i), m[i])) for s, m in stacks.items() for i in range(len(m))]):
        out = S.output_parts(run())
    return signatures, out


class TestRealModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()

    def _removed(self, model, run, stack, index):
        blocks = model._modules[stack]
        model._modules[stack] = torch.nn.ModuleList([b for i, b in enumerate(blocks) if i != index])
        try:
            return S.output_parts(run())
        finally:
            model._modules[stack] = blocks

    def _check(self, build, expected):
        import comfy.ops

        model, run = build(comfy.ops.disable_weight_init)
        _fill(model)
        with torch.inference_mode():
            stacks = D.model_stacks(model)
            self.assertEqual({s: len(m) for s, m in stacks.items()}, expected)
            signatures, full = _signatures(stacks, run)
            self.assertEqual(len(signatures), sum(expected.values()))
            self.assertTrue(all(torch.isfinite(p).all() for p in full))
            for stack, blocks in stacks.items():
                for i in range(len(blocks)):
                    fired = [0]
                    with D.patched_forwards([(blocks[i], D.skip_forward(signatures[(stack, i)], fired))]):
                        skipped = S.output_parts(run())
                    removed = self._removed(model, run, stack, i)
                    self.assertEqual(fired[0], 1)
                    for a, b, ref in zip(skipped, removed, full):
                        self.assertTrue(torch.equal(a, b), f"{stack}.{i}")
                        self.assertFalse(torch.equal(a, ref), f"{stack}.{i} changed nothing")

    def test_minimax_h3(self):
        self._check(_minimax, {"blocks": 3})

    def test_flux2_klein(self):
        self._check(_flux, {"double_blocks": 3, "single_blocks": 3})

    def test_flux1(self):
        self._check(_flux1, {"double_blocks": 3, "single_blocks": 3})

    def test_krea2(self):
        self._check(_krea2, {"blocks": 3})

    def test_ideogram4(self):
        self._check(_ideogram4, {"layers": 3})

    def test_qwen_image21(self):
        self._check(_qwen, {"transformer_blocks": 3})

    def test_moss_image(self):
        self._check(_moss, {"layers": 3})

    def test_qwen_prefix_cache_is_left_alone(self):
        import comfy.ops

        model, run = _qwen(comfy.ops.disable_weight_init, {"qwen_image21_cache": {"device": "cpu"}})
        _fill(model)
        model.current_patcher = types.SimpleNamespace(get_free_memory=lambda d: 1 << 40, is_dynamic=lambda: False,
                                                      hook_patches={})
        model.reset_prefix_cache(True)
        block = model.transformer_blocks[1]
        with torch.inference_mode(), mock.patch("comfy.model_management.ensure_pin_budget", lambda *a, **k: True):
            run()  # fills the cache, as the normal call does
            slot = model.prefix_cache.slot
            before = {i: t.clone() for i, t in slot["blocks"].items()}
            self.assertEqual(len(before), 3)
            with D.plain_evaluation(model), D.patched_forwards([(block, D.skip_forward(None, [0]))]):
                skipped = run()
                removed = self._removed(model, run, "transformer_blocks", 1)[0]
            self.assertTrue(torch.equal(skipped, removed))
            self.assertTrue(model.prefix_cache_enabled)
            self.assertIs(model.prefix_cache.slot, slot)
            self.assertTrue(all(torch.equal(t, slot["blocks"][i]) for i, t in before.items()))


if __name__ == "__main__":
    unittest.main()
