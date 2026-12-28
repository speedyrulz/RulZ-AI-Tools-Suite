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

import core_helpers as H  # noqa: F401
import torch

from mqo import cli, pipeline
from mqo import inspect_model as I


def write_job(d: Path, **over) -> Path:
    (d / "wf.json").write_text(json.dumps(H.FAKE_WORKFLOW), encoding="utf-8")
    job = {
        "schema": "mqo/1", "kind": "job", "name": "e2e", "target": "local",
        "model": {"source": "m.safetensors"},          # relative to the job file
        "workflow": "wf.json",
        "calibration": {"prompts": ["a", "b"], "seeds": [1, 2], "steps": 4, "max_tokens_per_layer": 16,
                        "timestep_samples": 2},
        "measure": {"formats": ["int8_convrot", "nvfp4"], "benchmark": False},
        "verify": {"enabled": False},
        "output": {"dir": "runs/e2e"},
        "local": {"comfy_root": H.COMFY_ROOT, "cuda_device": None},
    }
    job.update(over)
    p = d / "job.json"
    p.write_text(json.dumps(job), encoding="utf-8")
    return p


class TestCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "m.safetensors"
        H.write_synthetic_model(cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_cli(self, *argv) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(list(argv))
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_inspect_text_and_json(self):
        out = self.run_cli("inspect", str(self.model))
        self.assertIn("12 quantizable", out)
        self.assertIn("blocks.0.attn.qkv", out)
        self.assertIn("kept:", out)  # protected layers say why
        data = json.loads(self.run_cli("inspect", str(self.model), "--json"))
        self.assertEqual(len(data["layers"]), 14)
        self.assertEqual(data["layers"][0]["name"], "blocks.0.attn.proj")

    def test_build_command(self):
        H.setup_cpu()
        recipe = {"schema": "mqo/1", "kind": "recipe", "model": {"name": "m.safetensors", "sha256": I.file_sha256(self.model)},
                  "mode": "manual", "default_format": "int8_convrot", "layers": {"blocks.0.attn.qkv": "nvfp4"},
                  "output_name": "x.safetensors"}
        rp = self.dir / "recipe.json"
        rp.write_text(json.dumps(recipe), encoding="utf-8")
        out = self.dir / "mixed.safetensors"
        res = json.loads(self.run_cli("build", str(rp), "--model", str(self.model), "--out", str(out)))
        self.assertEqual(res["layers"], {"nvfp4": 1, "int8_convrot": 11})
        self.assertTrue(out.is_file())

    def test_bad_recipe_gives_error_exit_code(self):
        H.setup_cpu()
        rp = self.dir / "bad.json"
        rp.write_text(json.dumps({"kind": "recipe", "model": {"sha256": "0" * 64}}), encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cli.main(["build", str(rp), "--model", str(self.model), "--out", str(self.dir / "no.safetensors")])
        self.assertEqual(rc, 2)
        self.assertIn("sha256", err.getvalue())

    def test_dry_run_does_not_import_comfy(self):
        jp = write_job(self.dir)
        code = (
            "import sys, json\n"
            "from mqo import cli\n"
            "rc = cli.main(['run', sys.argv[1], '--dry-run'])\n"
            "print('COMFY_IMPORTED', any(m == 'comfy' or m.startswith('comfy.') or m in ('nodes', 'folder_paths') for m in sys.modules))\n"
            "sys.exit(rc)\n"
        )
        env = dict(os.environ, PYTHONPATH=H.PROJECT, CUDA_VISIBLE_DEVICES="-1")
        r = subprocess.run([sys.executable, "-c", code, str(jp)], capture_output=True, text=True, env=env, cwd=H.PROJECT)
        self.assertEqual(r.returncode, 0, r.stderr)
        body, _, tail = r.stdout.rpartition("COMFY_IMPORTED")
        self.assertIn("False", tail)
        plan = json.loads(body)
        self.assertEqual(plan["name"], "e2e")
        self.assertEqual(plan["workflow"]["model_node"], "1")
        self.assertEqual(plan["workflow"]["text_inputs"], [["2", "text"]])
        self.assertTrue(plan["run_dir"].endswith(os.path.join("runs", "e2e")))
        self.assertIn("calibrate: 2 runs x 4 steps", " ".join(plan["steps"]))
        self.assertIsNone(plan["sensitivity"])
        self.assertNotIn("model-output test", " ".join(plan["steps"]))
        self.assertFalse((self.dir / "runs").exists())  # nothing was created

    def test_dry_run_counts_the_model_output_test(self):
        job, job_dir = pipeline.load_job(write_job(self.dir))
        job.setdefault("measure", {})["sensitivity"] = {"enabled": True, "steps": 2}
        plan = pipeline.plan(job, job_dir)
        text = " ".join(plan["steps"])
        self.assertIn("model-output test (in calibrate): group targets", text)
        # m.safetensors is a real local file here, so its header is read and the evaluations are counted
        self.assertGreater(plan["sensitivity"]["targets"], 0)
        self.assertEqual(plan["sensitivity"]["evaluations"], plan["sensitivity"]["targets"] * 2 * 2 * 1)
        self.assertIn(f"{plan['sensitivity']['evaluations']} evaluations", text)
        job["measure"]["sensitivity"]["steps"] = 99
        with self.assertRaises(ValueError):
            pipeline.plan(job, job_dir)

    def test_vast_target_dry_run_dispatches_to_run_vast(self):
        try:
            import mqo.remote.vast  # noqa: F401
        except Exception as e:
            self.skipTest(f"mqo.remote.vast not importable here: {e}")
        from unittest import mock

        jp = write_job(self.dir, target="vast")
        with mock.patch("mqo.remote.vast.run_vast", return_value=Path("x")) as m:
            self.run_cli("run", str(jp), "--dry-run")
        m.assert_called_once()
        self.assertTrue(m.call_args.kwargs["dry_run"])


class TestWindowsPathCheck(unittest.TestCase):
    def job(self, **sections):
        return dict({"kind": "job"}, **sections)

    def test_linux_paths_are_refused_on_windows(self):
        for sec, key in (("local", "comfy_root"), ("output", "dir"), ("output", "model_dir")):
            with self.assertRaises(ValueError) as cm:
                pipeline.check_local_paths(self.job(**{sec: {key: "/home/me/ComfyUI/x"}}), windows=True)
            msg = str(cm.exception)
            self.assertIn(f"{sec}.{key}", msg)
            self.assertIn("/home/me/ComfyUI/x", msg)
            self.assertIn("Linux path", msg)
            self.assertIn("C:/ai/ComfyUI", msg)

    def test_fine_paths_and_odd_jobs_pass_on_windows(self):
        ok = [{"local": {"comfy_root": "C:/ai/ComfyUI"}}, {"output": {"dir": "runs/x"}},
              {"output": {"dir": "//server/share/x"}}, {"local": {"comfy_root": "D:\\ComfyUI"}},
              {"local": {}}, {"local": None}, {"local": "bad"}, {"output": [1]}, {}]
        for sections in ok:
            pipeline.check_local_paths(self.job(**sections), windows=True)

    def test_linux_paths_pass_off_windows(self):
        pipeline.check_local_paths(self.job(local={"comfy_root": "/home/me/ComfyUI"}), windows=False)

    def test_load_job_drops_spaces_and_quotes_around_sources(self):
        pasted = {"model": {"source": "hf:o/r/m.safetensors "}, "extra_files": [{"source": " hf:o/r/e.safetensors\n", "name": "e"}, 5],
                  "input_files": [{"source": '"C:/my pics/a.png"', "name": "a.png"}],
                  "compare": {"models": [{"tag": "a", "source": "\u00a0hf:o/r/c.safetensors"}]}}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "job.json"
            p.write_text(json.dumps(self.job(**pasted)), encoding="utf-8")
            before = p.read_bytes()
            job, _ = pipeline.load_job(p)
            self.assertEqual(p.read_bytes(), before)
        self.assertEqual(job["model"]["source"], "hf:o/r/m.safetensors")
        self.assertEqual(job["extra_files"], [{"source": "hf:o/r/e.safetensors", "name": "e"}, 5])
        self.assertEqual(job["input_files"][0]["source"], "C:/my pics/a.png")
        self.assertEqual(job["compare"]["models"][0]["source"], "hf:o/r/c.safetensors")

    def test_load_job_runs_the_check_including_vast_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "job.json"
            p.write_text(json.dumps(self.job(target="vast", local={"comfy_root": "/home/me/ComfyUI"})), encoding="utf-8")
            with mock.patch.object(pipeline, "_is_windows", return_value=True):
                with self.assertRaises(ValueError):
                    pipeline.load_job(p)
            with mock.patch.object(pipeline, "_is_windows", return_value=False):
                pipeline.load_job(p)


def valid_safetensors_without_meta(d: Path) -> bytes:
    from safetensors.torch import save_file

    p = d / "plain.safetensors"
    save_file({"a": torch.zeros(2)}, str(p))
    return p.read_bytes()


class TestReferenceRecipes(unittest.TestCase):
    INSP = {"layers": [
        {"name": "a", "allowed": ["bf16", "int8_convrot"]},
        {"name": "b", "allowed": ["bf16", "nvfp4"]},
        {"name": "c", "allowed": ["bf16", "int8_convrot", "nvfp4"]},
        {"name": "d", "allowed": ["bf16"]},
    ]}

    def test_every_layer_that_allows_the_format_gets_it_and_the_rest_stay_bf16(self):
        r = pipeline.reference_recipe("int8_convrot", self.INSP, "/x/model.safetensors", "abc")
        self.assertEqual(r["layers"], {"a": "int8_convrot", "c": "int8_convrot"})  # b allows no int8: stays bf16
        self.assertEqual(r["default_format"], "bf16")
        self.assertEqual(r["model"]["sha256"], "abc")
        self.assertEqual(r["output_name"], "model_mqo_all_int8_convrot.safetensors")
        from mqo import build

        assign = build.resolve_assignments(r, self.INSP)  # the build accepts it
        self.assertEqual(assign, {"a": "int8_convrot", "b": "bf16", "c": "int8_convrot"})
        r4 = pipeline.reference_recipe("nvfp4", self.INSP, "/x/model.safetensors", "abc")
        self.assertEqual(r4["layers"], {"b": "nvfp4", "c": "nvfp4"})

    def test_recipe_is_deterministic(self):
        from mqo import build

        a = pipeline.reference_recipe("nvfp4", self.INSP, "/x/model.safetensors", "abc")
        b = pipeline.reference_recipe("nvfp4", self.INSP, "/y/model.safetensors", "abc")
        self.assertEqual(build.recipe_sha256(a), build.recipe_sha256(b))

    def test_reference_formats(self):
        f = pipeline.reference_formats
        self.assertEqual(f({}), [])
        self.assertEqual(f({"verify": {}}), [])
        self.assertEqual(f({"verify": {"references": []}}), [])
        self.assertEqual(f({"verify": {"references": ["nvfp4", "int8_convrot", "nvfp4"]}}), ["nvfp4", "int8_convrot"])
        for bad in (["bf16"], ["int8"], "nvfp4", [["nvfp4"]], [None], 3):
            with self.assertRaises(ValueError, msg=repr(bad)):
                f({"verify": {"references": bad}})


class TestLoadJob(unittest.TestCase):
    def test_a_file_that_is_no_job(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "job.json"
            for text in ("[]", "null", '{"kind": "recipe"}'):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, "is not a job.json"):
                    pipeline.load_job(path)

    def test_a_job_without_a_model_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            for model in (None, "m.safetensors", {}, {"source": ""}):
                job, job_dir = pipeline.load_job(write_job(Path(d), model=model))
                with self.subTest(model=model):
                    with self.assertRaisesRegex(ValueError, "job.model is required"):
                        pipeline.plan(job, job_dir)
                    with self.assertRaisesRegex(ValueError, "job.model is required"):
                        pipeline.run_local(job, job_dir)


class TestRunLocalEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu(nodes=True)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "m.safetensors"
        H.write_synthetic_model(cls.model)
        cls.restore = H.install_fake_nodes()

    @classmethod
    def tearDownClass(cls):
        from mqo import calibrate

        calibrate.Probe.uninstall()
        cls.restore()
        cls.tmp.cleanup()

    def test_run_local(self):
        recipe = {"schema": "mqo/1", "kind": "recipe", "model": {"name": "m.safetensors", "sha256": I.file_sha256(self.model)},
                  "mode": "manual", "default_format": "int8_convrot", "layers": {"blocks.0.attn.qkv": "nvfp4"},
                  "output_name": "e2e_mix.safetensors"}
        (self.dir / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
        jp = write_job(self.dir, recipe="recipe.json")
        job, job_dir = pipeline.load_job(jp)
        out = pipeline.run_local(job, job_dir)
        self.assertEqual(out, self.dir.resolve() / "runs" / "e2e")
        rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
        H.validate_report(self, rep)
        by = {l["name"]: l for l in rep["layers"]}
        self.assertEqual(by["blocks.0.attn.qkv"]["calls_per_step"], 2)
        self.assertEqual(by["blocks.0.attn.qkv"]["error_source"], "captured")
        self.assertEqual(by["blocks.1.attn.qkv"]["calls_per_step"], 0)  # not in the fake net
        self.assertEqual(by["blocks.1.attn.qkv"]["error_source"], "synthetic")
        self.assertTrue((out / "inspect.json").is_file())
        self.assertTrue((out / "calibration" / "meta.json").is_file())
        mixed = out / "e2e_mix.safetensors"
        self.assertTrue(mixed.is_file())
        h, _ = I.read_header(mixed)
        self.assertIn("blocks.0.attn.qkv.weight_scale_2", h)       # nvfp4 layer
        self.assertIn("blocks.1.attn.proj.comfy_quant", h)         # int8 default
        self.assertNotIn("final_layer.linear.comfy_quant", h)      # protected stays bf16

    def test_a_recipe_that_cannot_be_built_stops_the_run_before_the_calibration(self):
        from mqo import calibrate

        good = {"schema": "mqo/1", "kind": "recipe", "model": {"name": "m.safetensors", "sha256": I.file_sha256(self.model)},
                "default_format": "int8_convrot", "layers": {}, "output_name": "early.safetensors"}
        before = I.file_sha256(self.model)
        output = {"dir": "runs/early", "model_dir": "."}
        for change, over, error, text in (
                (None, {}, FileNotFoundError, "Recipe file not found: .*early.json"),
                ({"kind": "report"}, {}, ValueError, "not a recipe.json"),
                ({"model": {"sha256": "0" * 64}}, {}, ValueError, "recipe was made for model sha256 0"),
                ({"model": {}}, {}, ValueError, "no model.sha256"),
                ({"layers": {"no.such.layer": "nvfp4"}}, {}, ValueError, "no.such.layer"),
                ({"output_name": "m.safetensors"}, {}, ValueError, "is the source model itself"),
                ({"output_name": "m_mqo_all_nvfp4.safetensors"}, {"verify": {"enabled": True, "references": ["nvfp4"]}},
                 ValueError, "mixed model's path")):
            path = self.dir / "early.json"
            path.unlink(missing_ok=True)
            if change is not None:
                path.write_text(json.dumps({**good, **change}), encoding="utf-8")
            job, job_dir = pipeline.load_job(write_job(self.dir, recipe="early.json", output=output, **over))
            with self.subTest(text=text), mock.patch.object(calibrate, "run_calibration") as cal:
                with self.assertRaisesRegex(error, text):
                    pipeline.run_local(job, job_dir)
                cal.assert_not_called()
        self.assertEqual(I.file_sha256(self.model), before)
        with mock.patch.object(pipeline, "prepare") as prepare, self.assertRaises(FileNotFoundError):
            pipeline.run_local(dict(job, recipe="missing.json"), job_dir)
        prepare.assert_not_called()  # so a missing one costs no download either

    def test_the_plan_says_what_is_wrong_with_the_recipe(self):
        job, job_dir = pipeline.load_job(write_job(self.dir, recipe="plan_recipe.json"))
        self.assertIn("Recipe file not found", pipeline.plan(job, job_dir)["recipe"]["error"])
        (self.dir / "plan_recipe.json").write_text('{"kind": "recipe"}', encoding="utf-8")
        self.assertEqual(pipeline.plan(job, job_dir)["recipe"], {"path": str(job_dir / "plan_recipe.json")})

    def test_build_is_skipped_only_when_recipe_and_model_match(self):
        from mqo import pipeline as P

        recipe = {"schema": "mqo/1", "kind": "recipe", "model": {"name": "m.safetensors", "sha256": I.file_sha256(self.model)},
                  "mode": "manual", "default_format": "int8_convrot", "layers": {}, "output_name": "skip_test.safetensors"}
        rp = self.dir / "recipe_skip.json"
        rp.write_text(json.dumps(recipe), encoding="utf-8")
        jp = write_job(self.dir)
        job, job_dir = pipeline.load_job(jp)
        job["output"] = {"dir": "runs/skip", "model_dir": "models_out"}   # relative to the job file
        files = {"model": self.model, "extra_files": []}
        out_dir = P.run_dir_for(job, job_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = P.build_and_verify(job, job_dir, files, out_dir, rp, do_verify=False)
        self.assertEqual(target, job_dir / "models_out" / "skip_test.safetensors")
        t0 = target.stat().st_mtime_ns
        P.build_and_verify(job, job_dir, files, out_dir, rp, do_verify=False)
        self.assertEqual(target.stat().st_mtime_ns, t0)            # same recipe + model: kept
        recipe["layers"] = {"blocks.0.attn.qkv": "nvfp4"}
        rp.write_text(json.dumps(recipe), encoding="utf-8")
        P.build_and_verify(job, job_dir, files, out_dir, rp, do_verify=False)
        self.assertNotEqual(target.stat().st_mtime_ns, t0)         # recipe changed: rebuilt
        h, _ = I.read_header(target)
        self.assertIn("blocks.0.attn.qkv.weight_scale_2", h)
        target.write_bytes(b"junk")                                # stale/foreign file: rebuilt
        P.build_and_verify(job, job_dir, files, out_dir, rp, do_verify=False)
        self.assertIn("blocks.0.attn.qkv.weight_scale_2", I.read_header(target)[0])

    def _ref_job(self, name, refs):
        return write_job(self.dir, output={"dir": f"runs/{name}"},
                         verify={"enabled": True, "seeds": [11], "lpips": False, "references": refs})

    def _ref_recipe(self, name):
        rp = self.dir / f"{name}_recipe.json"
        rp.write_text(json.dumps({"schema": "mqo/1", "kind": "recipe",
                                  "model": {"name": "m.safetensors", "sha256": I.file_sha256(self.model)},
                                  "mode": "manual", "default_format": "int8_convrot", "layers": {"blocks.0.attn.qkv": "nvfp4"},
                                  "output_name": f"{name}_mix.safetensors"}), encoding="utf-8")
        return rp

    def test_dry_run_plan_mentions_the_references(self):
        jp = self._ref_job("plan", ["int8_convrot", "nvfp4"])
        job, job_dir = pipeline.load_job(jp)
        job["recipe"] = "recipe.json"
        text = " ".join(pipeline.plan(job, job_dir)["steps"])
        self.assertIn("all-int8_convrot reference", text)
        self.assertIn("all-nvfp4 reference", text)
        self.assertNotIn("different-seed floor", text)
        job["verify"]["seed_floor"] = True
        self.assertIn("seed+1000 (different-seed floor)", " ".join(pipeline.plan(job, job_dir)["steps"]))
        job["verify"]["floor_seed_offset"] = 0
        with self.assertRaises(ValueError):
            pipeline.plan(job, job_dir)
        job["verify"]["floor_seed_offset"] = 1000
        job["verify"]["references"] = ["fp8"]
        with self.assertRaises(ValueError):
            pipeline.plan(job, job_dir)

    def test_refusals_and_outdated_references(self):
        from unittest import mock

        from mqo import build
        from mqo import pipeline as P

        jp = self._ref_job("refuse", ["int8_convrot"])
        job, job_dir = pipeline.load_job(jp)
        out = P.run_dir_for(job, job_dir)
        out.mkdir(parents=True, exist_ok=True)
        files = {"model": self.model, "extra_files": []}
        sha = I.file_sha256(self.model)
        mixed = out / "x_mix.safetensors"
        ref = out / "m_mqo_all_int8_convrot.safetensors"
        ref.write_bytes(b"not an mqo file")
        with self.assertRaisesRegex(ValueError, "not written by mqo"):
            P.plan_references(job, job_dir, files, out, mixed, sha)
        ref.write_bytes(valid_safetensors_without_meta(self.dir))
        with self.assertRaisesRegex(ValueError, "not written by mqo"):
            P.plan_references(job, job_dir, files, out, mixed, sha)
        ref.unlink()
        with self.assertRaisesRegex(ValueError, "mixed model's path"):
            P.plan_references(job, job_dir, files, out, ref, sha)
        with mock.patch.object(P, "mixed_output_path", return_value=Path(self.model)):
            with self.assertRaisesRegex(ValueError, "overwrite the source"):
                P.plan_references(job, job_dir, files, out, mixed, sha)
        # an mqo-written but outdated reference is rebuilt, not refused
        old = P.reference_recipe("int8_convrot", I.list_layers(self.model), self.model, sha)
        old["layers"] = dict(list(old["layers"].items())[:2])
        build.build_model(old, self.model, ref, progress=None)
        plans = P.plan_references(job, job_dir, files, out, mixed, sha)
        self.assertEqual(len(plans), 1)
        self.assertFalse(P._up_to_date(plans[0]["path"], plans[0]["recipe"], sha))
        size0 = ref.stat().st_size
        P.build_references(plans, files, out / "model.sha256.json")
        self.assertNotEqual(ref.stat().st_size, size0)
        self.assertTrue(P._up_to_date(plans[0]["path"], plans[0]["recipe"], sha))

    def test_missing_workflow_inputs_fail_clearly(self):
        job = {"workflow": "wf.json", "calibration": {}}
        (self.dir / "bad_wf.json").write_text(json.dumps({"1": {"class_type": "EmptyLatentImage", "inputs": {}}}), encoding="utf-8")
        from mqo import calibrate

        job = {"workflow": "bad_wf.json", "calibration": {"prompts": ["x"], "seeds": [1]}}
        with self.assertRaises(ValueError):
            calibrate.run_calibration(job, self.dir, {"model": self.model, "extra_files": []}, self.dir / "r2", [])


P = pipeline


class FakeBucket:
    """In-memory bucket API (no network)."""

    def __init__(self, files=None, write_ok=True, fail_names=(), lie_size=None):
        self.files, self.write_ok, self.fail_names, self.lie_size = dict(files or {}), write_ok, set(fail_names), lie_size
        self.adds, self.deletes = [], []

    def get_bucket_paths_info(self, bucket_id, paths):
        from types import SimpleNamespace
        return [SimpleNamespace(path=p, size=self.files[p]) for p in paths if p in self.files]

    def batch_bucket_files(self, bucket_id, *, add=None, delete=None):
        for data, remote in add or []:
            if not self.write_ok or Path(remote).name in self.fail_names:
                raise PermissionError("denied")
            self.adds.append(remote)
            size = len(data) if isinstance(data, bytes) else Path(data).stat().st_size
            self.files[remote] = size if self.lie_size is None or remote.startswith(".mqo-") else self.lie_size
        for remote in delete or []:
            self.deletes.append(remote)
            del self.files[remote]


class TestBuildBlock(unittest.TestCase):
    """job["build"], with fakes for the model, calibration, measure, build and the bucket."""

    def setUp(self):
        from unittest import mock

        self.mock = mock
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.model = self.dir / "m.safetensors"
        self.model.write_bytes(b"model")
        self.out = self.dir / "run"
        self.out.mkdir()
        self.calls = []
        self.layers = {"layers": [{"name": "a", "allowed": ["bf16", "int8_convrot", "nvfp4"]}]}
        self.job = {"name": "t", "output": {"dir": "run"}, "build": {"targets": [
            {"kind": "all", "format": "int8_convrot"}, {"kind": "vram_target", "target_gb": 18.5}],
            "upload": "hf-bucket:me/bkt/pre"}}

        def make_recipe(report, *, target_bytes, speed_weight=0.25, output_name, report_sha256=None,
                        metric="auto", allow_synthetic_nvfp4=False):
            self.calls.append(("make_recipe", target_bytes, speed_weight, output_name, report_sha256))
            self.calls.append(("score", metric, allow_synthetic_nvfp4))
            return {"schema": "mqo/1", "kind": "recipe", "model": {"name": "m.safetensors", "sha256": "0" * 64},
                    "mode": "vram_target", "default_format": "bf16", "layers": {}, "output_name": output_name,
                    "estimate": {"bytes": self.estimate_bytes, "step_ms": 1.0, "sum_rel_mse": 0.1}}

        def build_model(recipe, model_path, out_path, *, sha_cache=None, **kw):
            self.calls.append(("build", Path(out_path).name))
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_bytes(b"BUILT" + recipe["output_name"].encode())
            return {"out": str(out_path), "bytes": Path(out_path).stat().st_size}
        self.estimate_bytes = 10 * 10 ** 9
        self.api = FakeBucket()
        for p in (mock.patch("mqo.optimize.make_recipe", side_effect=make_recipe),
                  mock.patch("mqo.build.build_model", side_effect=build_model),
                  mock.patch.object(P, "list_layers", return_value=self.layers),
                  mock.patch("mqo.upload.make_api", side_effect=lambda token: self.api),
                  mock.patch("mqo.upload.load_secrets", return_value={"HF_TOKEN": "hf_secret"}),
                  mock.patch("mqo.upload.time.sleep")):
            p.start()
            self.addCleanup(p.stop)
        self.files = {"model": self.model, "extra_files": []}
        self.report = self.out / "report.json"
        self.report.write_text(json.dumps({"run": {}, "layers": []}), encoding="utf-8")

    def run_all(self, job=None):
        job = job or self.job
        state = P.prepare_builds(job, self.dir, self.files, self.out)
        return P.run_builds(state, self.files, self.out, self.report)

    def uploads(self):
        return json.loads((self.out / "uploads.json").read_text(encoding="utf-8"))

    def test_builds_uploads_verifies_size_and_deletes_local_files(self):
        entries = self.run_all()
        self.assertEqual([e["status"] for e in entries], ["uploaded", "uploaded"])
        self.assertEqual(sorted(self.api.files), ["pre/m_mqo_18p5gb_mix.safetensors", "pre/m_mqo_all_int8_convrot.safetensors"])
        self.assertEqual(self.api.deletes, [d for d in self.api.deletes if d.startswith("pre/.mqo-write-check-")])
        self.assertEqual(len(self.api.deletes), 1)
        self.assertEqual(list((self.out / "build").iterdir()), [])  # local copies are gone after the size matched
        doc = self.uploads()
        self.assertEqual((doc["schema"], doc["kind"], doc["bucket"]), ("mqo/1", "uploads", "me/bkt"))
        mix = doc["files"][1]
        self.assertEqual(mix["remote_path"], "pre/m_mqo_18p5gb_mix.safetensors")
        self.assertEqual(len(mix["sha256"]), 64)
        self.assertEqual(mix["recipe"], "recipes/m_mqo_18p5gb_mix.json")
        self.assertEqual(mix["estimate"]["bytes"], 10 * 10 ** 9)
        self.assertNotIn("target_missed", mix)
        self.assertTrue((self.out / "recipes" / "m_mqo_all_int8_convrot.json").is_file())
        self.assertIn(("make_recipe", 18_500_000_000, 0.25, "m_mqo_18p5gb_mix.safetensors", P.file_sha256(self.report)), self.calls)
        self.assertIn(("score", "auto", False), self.calls)  # the defaults reach the optimizer
        self.assertNotIn("hf_secret", json.dumps(doc))

    def test_score_settings_of_a_target_reach_the_optimizer(self):
        self.job["build"]["targets"][1].update(metric="layer", allow_synthetic_nvfp4=True)
        self.run_all()
        self.assertIn(("score", "layer", True), self.calls)

    def test_mix_that_misses_its_size_is_built_and_marked(self):
        self.estimate_bytes = 20 * 10 ** 9
        entries = self.run_all()
        self.assertTrue(entries[1]["target_missed"])
        self.assertEqual(entries[1]["status"], "uploaded")

    def test_no_upload_keeps_files_in_build_dir(self):
        del self.job["build"]["upload"]
        self.job["output"]["build_dir"] = "elsewhere"
        entries = self.run_all()
        self.assertEqual([e["status"] for e in entries], ["built", "built"])
        self.assertEqual(sorted(p.name for p in (self.dir / "elsewhere").iterdir()),
                         ["m_mqo_18p5gb_mix.safetensors", "m_mqo_all_int8_convrot.safetensors"])
        self.assertEqual(self.api.adds, [])
        self.assertIsNone(self.uploads()["bucket"])

    def test_probe_failure_stops_before_anything_else(self):
        self.api.write_ok = False
        with self.assertRaises(RuntimeError) as cm:
            P.prepare_builds(self.job, self.dir, self.files, self.out)
        self.assertNotIn("hf_secret", str(cm.exception))
        self.assertEqual([c for c in self.calls if c[0] == "build"], [])

    def test_run_local_stops_before_calibration_on_probe_failure_or_existing_name(self):
        from mqo import calibrate

        for api in (FakeBucket(write_ok=False), FakeBucket({"pre/m_mqo_all_int8_convrot.safetensors": 3})):
            self.api = api
            before = dict(api.files)
            with self.mock.patch.object(P, "prepare", return_value=(self.files, self.out)), \
                    self.mock.patch.object(calibrate, "run_calibration") as cal, \
                    self.assertRaises((RuntimeError, FileExistsError)):
                P.run_local(self.job, self.dir)
            cal.assert_not_called()
            self.assertEqual(api.files, before)  # nothing overwritten, nothing deleted
            self.assertEqual([d for d in api.deletes if "write-check" not in d], [])

    def test_existing_bucket_name_is_refused_and_untouched(self):
        self.api = FakeBucket({"pre/m_mqo_18p5gb_mix.safetensors": 3})
        with self.assertRaises(FileExistsError):
            P.prepare_builds(self.job, self.dir, self.files, self.out)
        self.assertEqual(self.api.files, {"pre/m_mqo_18p5gb_mix.safetensors": 3})

    def test_name_appearing_after_the_check_is_not_overwritten(self):
        state = P.prepare_builds(self.job, self.dir, self.files, self.out)
        self.api.files["pre/m_mqo_all_int8_convrot.safetensors"] = 3  # someone else wrote it meanwhile
        with self.assertRaises(RuntimeError):
            P.run_builds(state, self.files, self.out, self.report)
        self.assertEqual(self.api.files["pre/m_mqo_all_int8_convrot.safetensors"], 3)
        docs = {e["name"]: e["status"] for e in self.uploads()["files"]}
        self.assertEqual(docs, {"m_mqo_all_int8_convrot.safetensors": "failed", "m_mqo_18p5gb_mix.safetensors": "uploaded"})

    def test_size_mismatch_is_an_error_and_the_local_file_is_kept(self):
        self.api.lie_size = 1
        with self.assertRaises(RuntimeError):
            self.run_all()
        self.assertEqual(sorted(p.name for p in (self.out / "build").iterdir()),
                         ["m_mqo_18p5gb_mix.safetensors", "m_mqo_all_int8_convrot.safetensors"])
        self.assertEqual({e["status"] for e in self.uploads()["files"]}, {"failed"})

    def test_one_failed_upload_does_not_lose_the_rest(self):
        self.api.fail_names = {"m_mqo_all_int8_convrot.safetensors"}
        with self.assertRaisesRegex(RuntimeError, "1 of 2"):
            self.run_all()
        status = {e["name"]: e["status"] for e in self.uploads()["files"]}
        self.assertEqual(status, {"m_mqo_all_int8_convrot.safetensors": "failed", "m_mqo_18p5gb_mix.safetensors": "uploaded"})
        self.assertIn("pre/m_mqo_18p5gb_mix.safetensors", self.api.files)
        self.assertTrue((self.out / "build" / "m_mqo_all_int8_convrot.safetensors").is_file())  # kept for a retry
        self.assertFalse((self.out / "build" / "m_mqo_18p5gb_mix.safetensors").exists())

    def test_without_a_build_block_nothing_happens(self):
        del self.job["build"]
        self.assertIsNone(P.prepare_builds(self.job, self.dir, self.files, self.out))
        self.assertFalse((self.out / "uploads.json").exists())
        self.assertEqual(self.calls, [])


class TestRunLocalBuildOrder(unittest.TestCase):
    def test_builds_run_after_measure_and_without_build_nothing_extra_runs(self):
        from unittest import mock

        from mqo import calibrate

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        out = d / "run"
        out.mkdir()
        (d / "m.safetensors").write_bytes(b"m")
        report = out / "report.json"
        report.write_text(json.dumps({"run": {}}), encoding="utf-8")
        files = {"model": d / "m.safetensors", "extra_files": []}
        order = []
        for with_build in (True, False):
            order.clear()
            job = {"name": "t", "output": {"dir": "run"}}
            if with_build:
                job["build"] = {"targets": [{"kind": "all", "format": "nvfp4"}]}
            with mock.patch.object(P, "prepare", return_value=(files, out)), \
                    mock.patch.object(P, "list_layers", return_value={"layers": []}), \
                    mock.patch.object(calibrate, "run_calibration", side_effect=lambda *a, **k: order.append("cal")), \
                    mock.patch("mqo.measure.run_measure", side_effect=lambda *a, **k: order.append("measure") or report), \
                    mock.patch.object(P, "run_builds", side_effect=lambda *a, **k: order.append("builds")):
                P.run_local(job, d)
            self.assertEqual(order, ["cal", "measure", "builds"] if with_build else ["cal", "measure"])


class TestInputFiles(unittest.TestCase):
    def setUp(self):
        import sys
        from unittest import mock

        self.mock = mock
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "ref.png").write_bytes(b"png")
        self.fp = mock.MagicMock()
        self.setup = mock.patch.object(P.comfy_env, "setup")
        self.resolve = mock.patch.object(P, "resolve_files", return_value={"model": self.dir / "m", "extra_files": []})
        self.modules = mock.patch.dict(sys.modules, {"folder_paths": self.fp})
        for p in (self.setup, self.resolve, self.modules):
            p.start()
            self.addCleanup(p.stop)
        self.job = {"name": "t", "output": {"dir": "run"}, "local": {"comfy_root": str(self.dir / "comfy")}}

    def test_files_are_staged_in_the_run_dir_and_the_input_dir_is_pointed_there(self):
        self.job["input_files"] = [{"source": "ref.png", "name": "reference.png"}]
        _, out = P.prepare(self.job, self.dir, init_nodes=False)
        staged = out / "comfy_input" / "reference.png"
        self.assertEqual(staged.read_bytes(), b"png")
        self.fp.set_input_directory.assert_called_once_with(str(out / "comfy_input"))
        self.assertFalse((self.dir / "comfy" / "input").exists())

    def test_remote_sources_go_through_sources(self):
        self.job["input_files"] = [{"source": "hf-bucket:o/b/x.png", "name": "x.png"}]
        with self.mock.patch("mqo.sources.resolve_source") as rs:
            P.prepare(self.job, self.dir, init_nodes=False)
        self.assertEqual(rs.call_args.args[0], "hf-bucket:o/b/x.png")
        self.assertEqual(rs.call_args.args[1:], (self.dir / "run" / "comfy_input", "x.png"))

    def test_missing_input_fails_before_any_model_is_resolved(self):
        self.job["input_files"] = [{"source": "nope.png", "name": "n.png"}]
        with self.assertRaises(FileNotFoundError):
            P.prepare(self.job, self.dir, init_nodes=False)
        self.resolve.target  # noqa: B018  (patcher kept for clarity)
        P.resolve_files.assert_not_called()
        self.fp.set_input_directory.assert_not_called()

    def test_bad_input_name_or_build_block_fails_before_any_model_is_resolved(self):
        for over in ({"input_files": [{"source": "ref.png", "name": "../x.png"}]},
                     {"build": {"targets": [{"kind": "all", "format": "bad"}]}},
                     {"verify": {"seeds": [11, 12], "seed_floor": True, "floor_seed_offset": 1}},
                     {"verify": {"seed_floor": True, "floor_seed_offset": 0}}):
            with self.subTest(over=over), self.assertRaises(ValueError):
                P.prepare(dict(self.job, **over), self.dir, init_nodes=False)
        P.resolve_files.assert_not_called()

    def test_jobs_without_input_files_are_unchanged(self):
        _, out = P.prepare(self.job, self.dir, init_nodes=False)
        self.assertFalse((out / "comfy_input").exists())
        self.fp.set_input_directory.assert_not_called()


class TestRemotePrefixes(unittest.TestCase):
    def test_bucket_prefix_counts_as_remote(self):
        self.assertIn("hf-bucket:", P._REMOTE_PREFIXES)
        job = {"model": {"source": "hf-bucket:o/b/m.safetensors"}}
        self.assertEqual(P._absolute_sources(job, "/job")["model"]["source"], "hf-bucket:o/b/m.safetensors")
        with self.assertRaises(RuntimeError):
            P._resolve_local_only(job, "/models")


if __name__ == "__main__":
    unittest.main()
