import json
import tempfile
import unittest
from pathlib import Path

import core_helpers as H  # noqa: F401
import torch

from mqo import verify as V


class TestVerifyMetrics(unittest.TestCase):
    def test_ssim_identical_is_one(self):
        g = torch.Generator().manual_seed(0)
        img = torch.rand(3, 64, 48, generator=g)
        self.assertEqual(V.ssim(img, img.clone()), 1.0)
        self.assertAlmostEqual(V.ssim(torch.zeros(3, 32, 32), torch.zeros(3, 32, 32)), 1.0, places=9)

    def test_ssim_decreases_with_noise(self):
        g = torch.Generator().manual_seed(1)
        img = torch.rand(3, 64, 64, generator=g)
        s_small = V.ssim(img, (img + 0.02 * torch.randn(img.shape, generator=g)).clamp(0, 1))
        s_big = V.ssim(img, (img + 0.3 * torch.randn(img.shape, generator=g)).clamp(0, 1))
        self.assertLess(s_small, 1.0)
        self.assertGreater(s_small, s_big)
        self.assertGreater(s_small, 0.85)
        self.assertLess(s_big, s_small - 0.1)
        self.assertLess(V.ssim(img, 1 - img), 0.2)

    def test_ssim_matches_reference_value(self):
        # a constant shift of a constant image: closed form (2*mu_a*mu_b + C1) / (mu_a^2 + mu_b^2 + C1)
        a, b = torch.full((1, 16, 16), 0.2), torch.full((1, 16, 16), 0.6)
        c1 = 0.01 ** 2
        expect = (2 * 0.2 * 0.6 + c1) / (0.2 ** 2 + 0.6 ** 2 + c1)
        self.assertAlmostEqual(V.ssim(a, b), expect, places=6)

    def test_ssim_small_images_and_shape_check(self):
        self.assertAlmostEqual(V.ssim(torch.rand(3, 5, 7), torch.rand(3, 5, 7)) <= 1.0, True)
        with self.assertRaises(ValueError):
            V.ssim(torch.rand(3, 8, 8), torch.rand(3, 8, 9))
        self.assertEqual(V.ssim(torch.ones(8, 8), torch.ones(8, 8)), 1.0)  # 2D input

    def test_load_png_roundtrip(self):
        from PIL import Image
        import numpy as np

        with tempfile.TemporaryDirectory() as d:
            arr = (np.random.RandomState(0).rand(20, 30, 3) * 255).astype("uint8")
            p = Path(d) / "a.png"
            Image.fromarray(arr).save(p)
            t = V.load_png(p)
            self.assertEqual(tuple(t.shape), (3, 20, 30))
            self.assertEqual(V.ssim(t, V.load_png(p)), 1.0)
            self.assertTrue(torch.allclose(t, torch.from_numpy(arr).permute(2, 0, 1).float() / 255))

    def test_lpips_optional(self):
        fn, why = V.make_lpips()
        if fn is None:
            self.assertIsInstance(why, str)  # null in verify.json
        else:
            a = torch.rand(3, 64, 64)
            self.assertAlmostEqual(fn(a, a), 0.0, places=4)


class TestVerifyEndToEnd(unittest.TestCase):
    """run_verify through ComfyUI's executor on the CPU with the fake nodes."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.base = cls.dir / "base.safetensors"
        H.write_synthetic_model(cls.base, seed=0)
        cls.other = cls.dir / "other.safetensors"
        H.write_synthetic_model(cls.other, seed=5)
        cls.restore = H.install_fake_nodes()
        (cls.dir / "wf.json").write_text(json.dumps(H.FAKE_WORKFLOW), encoding="utf-8")
        cls.job = {
            "schema": "mqo/1", "kind": "job", "name": "v", "workflow": "wf.json",
            "calibration": {"prompts": ["a", "b"], "seeds": [1], "steps": 3},
            "verify": {"enabled": True, "seeds": [11, 12], "lpips": False},
        }

    @classmethod
    def tearDownClass(cls):
        from mqo import calibrate

        calibrate.Probe.uninstall()
        cls.restore()
        cls.tmp.cleanup()

    def _run(self, mixed, out):
        recipe = {"output_name": mixed.name, "mode": "manual"}
        p = V.run_verify(self.job, self.dir, {"model": self.base, "extra_files": []}, recipe, mixed, out)
        return json.loads(p.read_text(encoding="utf-8"))

    def test_identical_model_gives_ssim_one(self):
        out = self.dir / "same"
        v = self._run(self.base, out)
        self.assertEqual(v["kind"], "verify")
        self.assertEqual([s["seed"] for s in v["samples"]], [11, 12])
        for s in v["samples"]:
            self.assertEqual(s["ssim"], 1.0)
            self.assertIsNone(s["lpips"])
            self.assertTrue((out / s["baseline"]).is_file())
            self.assertTrue((out / s["mixed"]).is_file())
        self.assertEqual(v["samples"][0]["baseline"], "verify/11_bf16.png")
        self.assertEqual(v["samples"][0]["mixed"], "verify/11_mix.png")
        self.assertEqual([s["prompt"] for s in v["samples"]], ["a", "b"])
        self.assertEqual(v["mean"], {"ssim": 1.0, "lpips": None})
        self.assertEqual(v["model_bytes"], self.base.stat().st_size)
        self.assertEqual(v["original_bytes"], self.base.stat().st_size)
        self.assertIsNone(v["speed"]["peak_vram_bytes"]["bf16"])  # CPU run
        self.assertEqual(v["speed"]["sampling_vram"], {"bf16": None, "mixed": None})  # CPU: not measured
        self.assertEqual(v["references"], [])
        self.assertIsNotNone(v["speed"]["mixed_step_ms"])
        self.assertIsNotNone(v["speed"]["baseline_step_ms"])

    def test_different_model_gives_lower_ssim(self):
        out = self.dir / "diff"
        v = self._run(self.other, out)
        for s in v["samples"]:
            self.assertLess(s["ssim"], 1.0)
        self.assertLess(v["mean"]["ssim"], 1.0)
        self.assertTrue(any("lpips" in n for n in v["notes"]))


class TestVerifyReleasesModels(unittest.TestCase):
    """The original and the mixed model are never alive together, also when a render fails."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "tiny_flux2.safetensors"
        H.write_flux2_tiny(cls.model, seed=0)
        (cls.dir / "mix").mkdir()
        cls.mixed = cls.dir / "mix" / "tiny_flux2_mix.safetensors"
        H.write_flux2_tiny(cls.mixed, seed=5)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _sets(self, name, plan, fail_on_run=None, release=None):
        """Render ``plan`` = [(model path, tag, seeds, prompts)] one set after another with gc off.

        Returns ``(results, at_start, live_after_each_set, error, state)``; ``at_start`` is the
        number of live BaseModel objects at the start of every run.
        """
        import contextlib
        import gc
        from unittest import mock

        from mqo import calibrate

        restore, state = H.install_flux2_fakes(fail_on_run)
        counter = H.BaseModelCounter()
        at_start, live_after, results, err = [], [], [], None
        orig_begin = calibrate.Collector.begin_run

        def begin_run(col):
            at_start.append(counter.live)
            return orig_begin(col)

        out = self.dir / name
        out.mkdir(exist_ok=True)
        wf = H.flux2_workflow(self.model.name)
        runner = calibrate.WorkflowRunner(out / "tmp")
        calibrate.Collector.begin_run = begin_run
        patch = mock.patch.object(calibrate, "release_models", release) if release else contextlib.nullcontext()
        gc.collect()
        gc.disable()
        try:
            with patch:
                try:
                    for path, tag, seeds, prompts in plan:
                        items = V._seed_items(seeds, prompts, tag)
                        results.append(V._render_set(runner, wf, {"model_node": "1"}, path, tag, items, 1, out))
                        live_after.append(counter.live)
                except RuntimeError as e:
                    err = e
                    live_after.append(counter.live)
        finally:
            gc.enable()
            calibrate.Collector.begin_run = orig_begin
            calibrate.Probe.uninstall()
            counter.close()
            restore()
            gc.collect()
        return results, at_start, live_after, err, state, out

    def test_original_then_mixed_never_alive_together(self):
        from mqo import inspect_model as I

        plan = [(self.model, "bf16", [1, 2], ["a"]), (self.mixed, "mix", [1, 2], ["a"]),
                (self.model, "bf16", [1], ["a"])]
        results, at_start, live_after, err, state, out = self._sets("two", plan)
        self.assertIsNone(err)
        self.assertEqual(live_after, [0, 0, 0], "a model survived the end of its set")
        self.assertEqual(at_start, [0, 1, 0, 1, 0])  # one copy within a set, none carried over
        (b, _, _, _), (m, _, _, _), (b_again, _, _, _) = results
        png = lambda path: path.read_bytes()  # noqa: E731
        self.assertNotEqual(png(b[0][1]), png(m[0][1]), "mixed model rendered the original's image")
        self.assertNotEqual(png(b[0][1]), png(b[1][1]), "seeds 1 and 2 gave the same image")
        self.assertEqual(png(b[0][1]), png(b_again[0][1]), "the original, rendered again, changed")
        self.assertEqual([p.name for _, p in (b[0], b[1])], ["1_bf16.png", "2_bf16.png"])
        self.assertEqual(m[0][1].name, "1_mix.png")

    def test_negative_control_without_the_release_a_model_survives(self):
        """The check above has teeth: with the release between sets removed the first set's model is alive."""
        from mqo import calibrate

        def no_release(runner=None, collector=None, *, strict=False):
            calibrate.Probe.uninstall()
            return []

        plan = [(self.model, "bf16", [1], ["a"]), (self.mixed, "mix", [1], ["a"])]
        _, at_start, live_after, err, _, _ = self._sets("noroll", plan, release=no_release)
        self.assertIsNone(err)
        self.assertGreaterEqual(live_after[0], 1)
        self.assertEqual(at_start[1], 1)  # the mixed model's load starts with the original still alive

    def test_repeated_seeds_each_render_with_their_own_prompt(self):
        plan = [(self.model, "bf16", [7, 7], ["a", "b"])]
        results, _, _, err, state, out = self._sets("dup", plan)
        self.assertIsNone(err)
        images = results[0][0]
        self.assertEqual(state["outputs"], 2)  # the second run was not served from the cache
        self.assertEqual(sorted(images), [0, 1])
        self.assertNotEqual(images[0][1], images[1][1])
        self.assertTrue(images[0][1].is_file() and images[1][1].is_file())
        self.assertEqual([images[0][0], images[1][0]], ["a", "b"])

    def test_failed_render_frees_its_model(self):
        plan = [(self.model, "bf16", [1, 2, 3], ["a"])]
        _, _, live_after, err, _, _ = self._sets("fail", plan, fail_on_run=1)
        self.assertIsNotNone(err)
        self.assertIn("boom", str(err))
        self.assertEqual(live_after, [0])


class TestReleaseModels(unittest.TestCase):
    """release_models reports failures, never masks an error in flight, and checks the result."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)

    def _release(self, **kw):
        import io
        from contextlib import redirect_stderr

        from mqo import calibrate

        buf = io.StringIO()
        with redirect_stderr(buf):
            try:
                return calibrate.release_models(**kw), None, buf.getvalue()
            except RuntimeError as e:
                return None, e, buf.getvalue()

    def test_clean_state_is_ok_and_strict_passes(self):
        errors, exc, warn = self._release(strict=True)
        self.assertEqual((errors, exc, warn), ([], None, ""))

    def test_failed_step_is_warned_about_and_raises_only_when_strict(self):
        from unittest import mock

        class Bad:
            def release(self):
                raise OSError("clean-up failed")

        errors, exc, warn = self._release(runner=Bad(), strict=False)
        self.assertIsNone(exc)
        self.assertEqual(len(errors), 1)
        self.assertEqual(warn.count("warning"), 1)
        self.assertIn("clean-up failed", warn)
        errors, exc, warn = self._release(runner=Bad(), strict=True)
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("clean-up failed", str(exc))

    def test_every_step_runs_even_when_earlier_ones_fail(self):
        from unittest import mock

        from mqo import calibrate

        class Bad:
            def release(self):
                raise OSError("a")

        class BadCol:
            def close(self):
                raise OSError("b")

        seen = []

        def bad_collect(*a):
            seen.append(1)
            raise OSError("gc")

        with mock.patch.object(calibrate.Probe, "uninstall", side_effect=OSError("probe")), \
                mock.patch.object(calibrate.gc, "collect", side_effect=bad_collect):
            errors, exc, warn = self._release(runner=Bad(), collector=BadCol())
        self.assertIsNone(exc)
        self.assertEqual(len(seen), 2)  # both collections were attempted
        self.assertEqual(len(errors), 5)  # probe, hooks, caches, gc, gc
        self.assertEqual(warn.count("warning"), 5)

    def test_a_model_still_listed_by_comfy_fails_strictly(self):
        from unittest import mock

        import comfy.model_management as mm

        with mock.patch.object(mm, "unload_all_models"), mock.patch.object(mm, "current_loaded_models", [object()]):
            errors, exc, warn = self._release(strict=False)
            self.assertEqual(len(errors), 1)
            self.assertIn("still loaded", warn)
            errors, exc, warn = self._release(strict=True)
            self.assertIsInstance(exc, RuntimeError)

    def test_never_masks_the_original_error(self):
        from mqo import calibrate

        class Bad:
            def release(self):
                raise OSError("clean-up failed")

        import io
        from contextlib import redirect_stderr

        with redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(KeyError, "original"):
                try:
                    raise KeyError("original")
                finally:
                    calibrate.release_models(Bad(), strict=False)


class TestComfySizeAccounting(unittest.TestCase):
    """patcher.model_size() counts quantized layers at their file size; unquantized ones in the compute dtype."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.src = cls.dir / "tiny_flux2.safetensors"
        H.write_flux2_tiny(cls.src, seed=0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _build(self, fmt):
        from mqo import build, pipeline
        from mqo import inspect_model as I

        recipe = pipeline.reference_recipe(fmt, I.list_layers(self.src), self.src, I.file_sha256(self.src))
        out = self.dir / recipe["output_name"]
        if not out.exists():
            build.build_model(recipe, self.src, out, progress=None)
        header = I.read_header(out)[0]
        tensor_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k != "__metadata__")
        return out, tensor_bytes

    def _load(self, path):
        import comfy.sd

        return comfy.sd.load_diffusion_model(str(path))

    def test_close_to_the_file_on_a_bf16_capable_card(self):
        from unittest import mock

        import comfy.model_management as mm

        for fmt in ("int8_convrot", "nvfp4"):
            path, tensor_bytes = self._build(fmt)
            with mock.patch.object(mm, "should_use_bf16", return_value=True), \
                    mock.patch.object(mm, "should_use_fp16", return_value=False):
                size = self._load(path).model_size()
            self.assertLess(abs(size - tensor_bytes) / tensor_bytes, 0.02, (fmt, size, tensor_bytes))
            _, bf16_bytes = path, self.src.stat().st_size
            self.assertLess(size, 0.9 * bf16_bytes, fmt)  # clearly not the bf16 size

    def test_equals_the_real_tensors_on_the_cpu_where_unquantized_layers_are_fp32(self):
        path, tensor_bytes = self._build("int8_convrot")
        patcher = self._load(path)
        sd = patcher.model.state_dict()  # the stored tensors (int8 weights, scales, fp32 unquantized)
        real = sum(t.numel() * t.element_size() for t in sd.values())
        self.assertEqual(patcher.model_size(), real)
        self.assertTrue(any(t.dtype == torch.int8 for t in sd.values()))
        self.assertTrue(any(t.dtype == torch.float32 and t.numel() > 1000 for t in sd.values()))  # bf16 file tensors, now fp32
        self.assertGreater(real, tensor_bytes)


class TestVerifyReferences(unittest.TestCase):
    """build_and_verify with job.verify.references on the tiny flux2 path (real executor, CPU)."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "tiny_flux2.safetensors"
        H.write_flux2_tiny(cls.model, seed=0)
        (cls.dir / "wf.json").write_text(json.dumps(H.flux2_workflow(cls.model.name)), encoding="utf-8")
        from mqo import inspect_model as I

        cls.sha = I.file_sha256(cls.model)
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _recipe(self, name="mix.safetensors"):
        p = self.dir / "recipe.json"
        p.write_text(json.dumps({"schema": "mqo/1", "kind": "recipe", "model": {"name": self.model.name, "sha256": self.sha},
                                 "mode": "manual", "default_format": "int8_convrot",
                                 "layers": {"final_layer.linear": "bf16"}, "output_name": name}), encoding="utf-8")
        return p

    def _job(self, out, references):
        ver = {"enabled": True, "seeds": [1, 2], "lpips": False}
        if references is not None:
            ver["references"] = references
        return {"schema": "mqo/1", "kind": "job", "name": "r", "workflow": "wf.json", "model_node": "1",
                "calibration": {"prompts": ["a"], "steps": 1}, "verify": ver, "output": {"dir": str(out)}}

    def _run(self, references, recipe_name="mix.safetensors", tag=None):
        from unittest import mock

        from mqo import build, calibrate, pipeline

        type(self).n += 1
        out = self.dir / (tag or f"out{self.n}")
        out.mkdir(exist_ok=True)
        restore, state = H.install_flux2_fakes()
        counter = H.BaseModelCounter()
        events, live_after, at_start = [], [], []
        orig_render, orig_build, orig_begin = V._render_set, build.build_model, calibrate.Collector.begin_run

        def render(runner, wf, job, path, t, *a, **k):
            events.append(("render", t))
            r = orig_render(runner, wf, job, path, t, *a, **k)
            live_after.append(counter.live)
            return r

        def build_wrap(recipe, *a, **k):
            events.append(("build", recipe.get("output_name")))
            return orig_build(recipe, *a, **k)

        def begin(col):
            at_start.append(counter.live)
            return orig_begin(col)

        err = None
        calibrate.Collector.begin_run = begin
        try:
            with mock.patch.object(V, "_render_set", render), mock.patch.object(build, "build_model", build_wrap):
                try:
                    pipeline.build_and_verify(self._job(out, references), self.dir, {"model": self.model, "extra_files": []},
                                              out, self._recipe(recipe_name))
                except Exception as e:  # noqa: BLE001
                    err = e
        finally:
            calibrate.Collector.begin_run = orig_begin
            calibrate.Probe.uninstall()
            counter.close()
            restore()
        v = json.loads((out / "verify.json").read_text(encoding="utf-8")) if (out / "verify.json").is_file() else None
        return out, v, events, live_after, at_start, err

    def test_three_sets_builds_first_one_model_at_a_time(self):
        out, v, events, live_after, at_start, err = self._run(["int8_convrot", "nvfp4"])
        self.assertIsNone(err)
        builds = [i for i, e in enumerate(events) if e[0] == "build"]
        renders = [i for i, e in enumerate(events) if e[0] == "render"]
        self.assertEqual(len(builds), 3)  # mix + two references
        self.assertLess(max(builds), min(renders))  # every build before the first render
        self.assertEqual([events[i][1] for i in renders], ["bf16", "int8_convrot", "nvfp4", "mix"])
        self.assertEqual(live_after, [0, 0, 0, 0])  # released between sets
        self.assertTrue(all(n <= 1 for n in at_start), at_start)
        for t in ("bf16", "int8_convrot", "nvfp4", "mix"):
            self.assertTrue((out / "verify" / f"1_{t}.png").is_file(), t)
        self.assertEqual([r["format"] for r in v["references"]], ["int8_convrot", "nvfp4"])
        r = v["references"][0]
        self.assertEqual(r["output_name"], "tiny_flux2_mqo_all_int8_convrot.safetensors")
        self.assertEqual(r["model_bytes"], (out / r["output_name"]).stat().st_size)
        self.assertGreater(r["layers"]["int8_convrot"], 0)
        self.assertIsNotNone(r["step_ms"])
        self.assertIsNone(r["peak_vram_bytes"])  # CPU
        self.assertIsNone(r["sampling_vram"])
        self.assertEqual([s["image"] for s in r["samples"]], ["verify/1_int8_convrot.png", "verify/2_int8_convrot.png"])
        for s in r["samples"]:
            self.assertTrue(0.0 <= s["ssim"] <= 1.0)
            self.assertIsNone(s["lpips"])
        self.assertIsNotNone(r["mean"]["ssim"])
        self.assertIsNone(r["mean"]["lpips"])
        self.assertEqual(v["speed"]["sampling_vram"], {"bf16": None, "mixed": None})  # CPU: not measured
        self.assertEqual(len(v["samples"]), 2)  # the mix is still compared with the original

    def test_default_has_two_sets_and_no_reference_files(self):
        out, v, events, live_after, _, err = self._run(None)
        self.assertIsNone(err)
        self.assertEqual([e[1] for e in events if e[0] == "render"], ["bf16", "mix"])
        self.assertEqual([e[0] for e in events].count("build"), 1)
        self.assertEqual(v["references"], [])
        self.assertEqual(sorted(p.name for p in (out / "verify").iterdir()),
                         ["1_bf16.png", "1_mix.png", "2_bf16.png", "2_mix.png"])
        self.assertFalse(list(out.glob("*_mqo_all_*")))

    def test_up_to_date_references_are_reused(self):
        out, v, events, *_ = self._run(["int8_convrot"], tag="reuse")
        self.assertEqual([e[0] for e in events].count("build"), 2)
        ref = out / "tiny_flux2_mqo_all_int8_convrot.safetensors"
        t0 = ref.stat().st_mtime_ns
        out, v, events, *_ = self._run(["int8_convrot"], tag="reuse")
        self.assertEqual([e for e in events if e[0] == "build"], [])  # mix and reference both kept
        self.assertEqual(ref.stat().st_mtime_ns, t0)

    def test_refusal_happens_before_any_build_or_render(self):
        for refs, pat in ((["fp8"], "unknown"), ("int8_convrot", "list")):
            out, v, events, *_ , err = self._run(refs, tag="bad")
            self.assertIsInstance(err, ValueError)
            self.assertRegex(str(err), pat)
            self.assertEqual(events, [])
        # the mix would land on the reference's path
        out, v, events, *_, err = self._run(["nvfp4"], recipe_name="tiny_flux2_mqo_all_nvfp4.safetensors", tag="clash")
        self.assertRegex(str(err), "mixed model's path")
        self.assertEqual(events, [])
        self.assertFalse(list((self.dir / "clash").glob("*.safetensors")))
        # a foreign file sits on the reference's path
        (self.dir / "foreign").mkdir(exist_ok=True)
        (self.dir / "foreign" / "tiny_flux2_mqo_all_int8_convrot.safetensors").write_bytes(b"not ours")
        out, v, events, *_, err = self._run(["int8_convrot"], tag="foreign")
        self.assertRegex(str(err), "not written by mqo")
        self.assertEqual(events, [])

    def _cli_verify(self, name, refs):
        from mqo import calibrate, cli

        out = self.dir / name
        job = self._job(out, refs)
        job.update(model={"source": self.model.name}, local={"comfy_root": H.COMFY_ROOT, "cuda_device": None})
        jp = self.dir / f"{name}_job.json"
        jp.write_text(json.dumps(job), encoding="utf-8")
        rp = self._recipe(f"{name}_mix.safetensors")
        restore, _ = H.install_flux2_fakes()
        try:
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli.main(["verify", str(jp), "--recipe", str(rp)])
        finally:
            calibrate.Probe.uninstall()
            restore()
        self.assertEqual(rc, 0)
        return out, json.loads((out / "verify.json").read_text(encoding="utf-8"))

    def test_cmd_verify_passes_the_references(self):
        out, v = self._cli_verify("cliref", ["int8_convrot"])
        self.assertEqual([r["format"] for r in v["references"]], ["int8_convrot"])
        for t in ("bf16", "int8_convrot", "mix"):
            self.assertTrue((out / "verify" / f"1_{t}.png").is_file(), t)
        self.assertTrue((out / "tiny_flux2_mqo_all_int8_convrot.safetensors").is_file())

    def test_cmd_verify_default_has_no_references(self):
        out, v = self._cli_verify("clinoref", None)
        self.assertEqual(v["references"], [])
        self.assertFalse(list(out.glob("*_mqo_all_*")))

    def test_identical_reference_scores_one(self):
        import shutil

        from mqo import calibrate

        out = self.dir / "ident"
        out.mkdir(exist_ok=True)
        copy = self.dir / "ident_copy.safetensors"
        shutil.copyfile(self.model, copy)
        restore, _ = H.install_flux2_fakes()
        try:
            p = V.run_verify(self._job(out, None), self.dir, {"model": self.model, "extra_files": []},
                             {"output_name": "m", "mode": "manual"}, self.model, out,
                             references=[{"format": "int8_convrot", "path": copy, "layers": {}}])
        finally:
            calibrate.Probe.uninstall()
            restore()
        v = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual([s["ssim"] for s in v["references"][0]["samples"]], [1.0, 1.0])
        self.assertEqual(v["references"][0]["mean"]["ssim"], 1.0)
        self.assertEqual(v["references"][0]["output_name"], copy.name)


class TestValidateFloor(unittest.TestCase):
    def v(self, **ver):
        return {"verify": ver}

    def test_off_gives_none(self):
        self.assertIsNone(V.validate_floor({}))
        self.assertIsNone(V.validate_floor(self.v(enabled=True)))
        self.assertIsNone(V.validate_floor(self.v(seed_floor=False, floor_seed_offset=0)))
        self.assertIsNone(V.validate_floor(self.v(seed_floor=None)))

    def test_on_gives_the_offset(self):
        self.assertEqual(V.validate_floor(self.v(seed_floor=True)), {"offset": 1000})
        self.assertEqual(V.validate_floor(self.v(seed_floor=True, floor_seed_offset=-5, seeds=[1, 2])), {"offset": -5})

    def test_bad_offset_is_a_value_error(self):
        for bad in (0, True, 1.5, "1000", None, [1]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                V.validate_floor(self.v(seed_floor=True, floor_seed_offset=bad))

    def test_floor_seed_equal_to_a_verify_seed_is_a_value_error(self):
        with self.assertRaises(ValueError) as cm:
            V.validate_floor(self.v(seed_floor=True, floor_seed_offset=1, seeds=[11, 12, 13]))
        self.assertIn("equal to a verify seed", str(cm.exception))
        with self.assertRaises(ValueError):  # the default seeds are checked when seeds is absent
            V.validate_floor(self.v(seed_floor=True, floor_seed_offset=2))
        V.validate_floor(self.v(seed_floor=True, floor_seed_offset=1, seeds=[11, 20]))

    def test_non_bool_switch_is_a_value_error(self):
        with self.assertRaises(ValueError):
            V.validate_floor(self.v(seed_floor="yes"))

    def test_item_names(self):
        self.assertEqual(V._seed_items([7, 8, 7], ["a", "b"], "bf16"),
                         [(7, "a", "7_bf16.png"), (8, "b", "8_bf16.png"), (7, "a", "7_2_bf16.png")])
        self.assertEqual(V._seed_items([7, 7], ["a", "b"], "floor", 1000),
                         [(1007, "a", "7_floor.png"), (1007, "b", "7_1_floor.png")])


class TestVerifyFloor(unittest.TestCase):
    """run_verify with verify.seed_floor on the tiny flux2 path (real executor, CPU)."""

    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "tiny_flux2.safetensors"
        H.write_flux2_tiny(cls.model, seed=0)
        cls.mixed = cls.dir / "tiny_flux2_mix.safetensors"
        H.write_flux2_tiny(cls.mixed, seed=5)
        (cls.dir / "wf.json").write_text(json.dumps(H.flux2_workflow(cls.model.name)), encoding="utf-8")
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run(self, seeds=(1, 2), prompts=("a",), **ver):
        from unittest import mock

        from mqo import calibrate

        type(self).n += 1
        out = self.dir / f"floor{self.n}"
        out.mkdir()
        job = {"schema": "mqo/1", "kind": "job", "name": "f", "workflow": "wf.json", "model_node": "1",
               "calibration": {"prompts": list(prompts), "steps": 1},
               "verify": {"enabled": True, "seeds": list(seeds), "lpips": False, **ver}}
        restore, state = H.install_flux2_fakes()
        counter = H.BaseModelCounter()
        sets, at_start = [], []
        orig_render, orig_begin = V._render_set, calibrate.Collector.begin_run

        def render(runner, wf, j, path, tag, items, *a, **k):
            sets.append((tag, [(x[0], x[1], x[2]) for x in items]))
            return orig_render(runner, wf, j, path, tag, items, *a, **k)

        def begin(col):
            at_start.append(counter.live)
            return orig_begin(col)

        calibrate.Collector.begin_run = begin
        try:
            with mock.patch.object(V, "_render_set", render):
                p = V.run_verify(job, self.dir, {"model": self.model, "extra_files": []},
                                 {"output_name": "m", "mode": "manual"}, self.mixed, out)
        finally:
            calibrate.Collector.begin_run = orig_begin
            calibrate.Probe.uninstall()
            counter.close()
            restore()
        return out, json.loads(p.read_text(encoding="utf-8")), sets, at_start, state

    def test_floor_images_named_and_scored(self):
        out, v, sets, at_start, state = self._run(seed_floor=True)
        f = v["floor"]
        self.assertEqual(f["seed_offset"], 1000)
        self.assertEqual([(s["seed"], s["floor_seed"], s["prompt"], s["image"]) for s in f["samples"]],
                         [(1, 1001, "a", "verify/1_floor.png"), (2, 1002, "a", "verify/2_floor.png")])
        for s in f["samples"]:
            self.assertTrue((out / s["image"]).is_file())
            self.assertLess(s["ssim"], 1.0)  # a different seed is a different image
            self.assertIsNone(s["lpips"])
        self.assertEqual(f["mean"]["ssim"], round(sum(s["ssim"] for s in f["samples"]) / 2, 6))
        self.assertIsNone(f["mean"]["lpips"])
        # scored against the original image of the same seed, with the same code as the other scores
        a, b = V.load_png(out / "verify/1_bf16.png"), V.load_png(out / "verify/1_floor.png")
        self.assertEqual(f["samples"][0]["ssim"], round(V.ssim(a, b), 6))
        # the normal result is unchanged
        self.assertEqual([s["baseline"] for s in v["samples"]], ["verify/1_bf16.png", "verify/2_bf16.png"])
        self.assertEqual(len(v["samples"]), 2)

    def test_no_extra_model_load_for_the_floor(self):
        out, v, sets, at_start, state = self._run(seed_floor=True)
        self.assertEqual([t for t, _ in sets], ["bf16", "mix"])  # two sets: the floor is in the original's set
        self.assertEqual(sets[0][1], [(1, "a", "1_bf16.png"), (2, "a", "2_bf16.png"),
                                      (1001, "a", "1_floor.png"), (1002, "a", "2_floor.png")])
        self.assertEqual(sets[1][1], [(1, "a", "1_mix.png"), (2, "a", "2_mix.png")])  # the mix has no floor
        self.assertEqual(state["outputs"], 6)
        self.assertTrue(all(n <= 1 for n in at_start), at_start)

    def test_floor_is_null_when_off(self):
        for ver in ({}, {"seed_floor": False}):
            out, v, sets, _, _ = self._run(**ver)
            self.assertIn("floor", v)
            self.assertIsNone(v["floor"])
            self.assertFalse(list((out / "verify").glob("*_floor.png")))
            self.assertEqual(len(sets[0][1]), 2)

    def test_custom_offset_and_repeated_seeds(self):
        out, v, sets, _, _ = self._run(seeds=(7, 7), prompts=("a", "b"), seed_floor=True, floor_seed_offset=-3)
        f = v["floor"]
        self.assertEqual(f["seed_offset"], -3)
        self.assertEqual([(s["seed"], s["floor_seed"], s["prompt"], s["image"]) for s in f["samples"]],
                         [(7, 4, "a", "verify/7_floor.png"), (7, 4, "b", "verify/7_1_floor.png")])
        self.assertEqual(sorted(p.name for p in (out / "verify").glob("*_floor.png")), ["7_1_floor.png", "7_floor.png"])
        self.assertEqual([s["baseline"] for s in v["samples"]], ["verify/7_bf16.png", "verify/7_1_bf16.png"])

    def test_wiring_with_fake_render_sets(self):
        """run_verify's floor wiring without the executor: names, order, scoring pairs, JSON."""
        import numpy as np
        from PIL import Image
        from unittest import mock

        out = self.dir / "fakewire"
        out.mkdir()
        sets = []

        def fake_render(runner, wf, job, path, tag, items, steps, out_dir, extra_files=()):
            sets.append((tag, list(items)))
            imgs = {}
            for i, (seed, prompt, name) in enumerate(items):
                dst = Path(out_dir) / "verify" / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                rng = np.random.RandomState(seed + (7 if tag == "mix" else 0))
                Image.fromarray((rng.rand(16, 16, 3) * 255).astype("uint8")).save(dst)
                imgs[i] = (prompt, dst)
            return imgs, 1.5, None, None

        (self.dir / "wf.json").write_text("{}", encoding="utf-8")
        job = {"workflow": "wf.json", "calibration": {"prompts": ["a", "b"], "steps": 1},
               "verify": {"seeds": [3, 3, 4], "lpips": False, "seed_floor": True, "floor_seed_offset": 10}}
        with mock.patch.object(V, "_render_set", fake_render), mock.patch.object(V.comfy_env, "ensure"), \
                mock.patch.object(V.calibrate, "register_job_files"), mock.patch.object(V.calibrate, "WorkflowRunner"):
            p = V.run_verify(job, self.dir, {"model": self.model, "extra_files": []}, {}, self.mixed, out)
        v = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual([t for t, _ in sets], ["bf16", "mix"])
        self.assertEqual([i[2] for i in sets[0][1]], ["3_bf16.png", "3_1_bf16.png", "4_bf16.png",
                                                      "3_floor.png", "3_1_floor.png", "4_floor.png"])
        self.assertEqual([i[0] for i in sets[0][1]], [3, 3, 4, 13, 13, 14])
        self.assertEqual([i[1] for i in sets[0][1]], ["a", "b", "a", "a", "b", "a"])
        self.assertEqual(len(sets[1][1]), 3)
        f = v["floor"]
        self.assertEqual([(s["seed"], s["floor_seed"], s["image"]) for s in f["samples"]],
                         [(3, 13, "verify/3_floor.png"), (3, 13, "verify/3_1_floor.png"), (4, 14, "verify/4_floor.png")])
        a, b = V.load_png(out / "verify/3_1_bf16.png"), V.load_png(out / "verify/3_1_floor.png")
        self.assertEqual(f["samples"][1]["ssim"], round(V.ssim(a, b), 6))
        self.assertEqual(len(v["samples"]), 3)


    def test_bad_floor_fails_before_any_render(self):
        from unittest import mock

        job = {"workflow": "wf.json", "verify": {"seeds": [11, 12], "seed_floor": True, "floor_seed_offset": 1}}
        with mock.patch.object(V, "_render_set") as r, mock.patch.object(V.comfy_env, "ensure") as ens:
            with self.assertRaises(ValueError):
                V.run_verify(job, self.dir, {"model": self.model, "extra_files": []}, {}, self.mixed, self.dir / "x")
        r.assert_not_called()
        ens.assert_not_called()


class TestOffloadNote(unittest.TestCase):
    def test_note_only_above_one_percent(self):
        r = {"offloaded_bytes": 6 * 10 ** 9, "model_bytes": 18 * 10 ** 9}
        n = V._offload_note("the original model", r)
        self.assertIn("6.0 GB", n)
        self.assertIn("streamed from RAM", n)
        self.assertIn("step time includes the streaming", n)
        self.assertIsNone(V._offload_note("x", {"offloaded_bytes": 100, "model_bytes": 18 * 10 ** 9}))
        self.assertIsNone(V._offload_note("x", {"offloaded_bytes": None, "model_bytes": None}))
        self.assertIsNone(V._offload_note("x", None))


if __name__ == "__main__":
    unittest.main()
