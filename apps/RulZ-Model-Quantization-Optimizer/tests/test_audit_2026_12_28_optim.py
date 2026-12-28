"""Speed audit of 2026-12-28, the engine: work that is not done twice, with the same bytes as before.

CPU only, no network. Without ComfyUI a stand-in for its quantizer is used, so these tests need only torch."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import core_helpers as H
import torch

from mqo import build, cli, comfy_env, formats, pipeline, sources
from mqo import inspect_model as I


def fake_quantize(weight, fmt, device=None):
    """Tensors with the planned names, dtypes and shapes, whose bytes come from the weight."""
    seed = hashlib.sha256(weight.contiguous().view(torch.uint8).numpy().tobytes() + fmt.encode()).digest()
    tensors = {}
    for suffix, dtype, shape in formats.output_spec(weight.shape, fmt):
        size = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
        raw = bytes((seed * (size // len(seed) + 1))[:size])
        tensors[suffix] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype).reshape(shape)
    tensors["comfy_quant"] = formats.comfy_quant_tensor(fmt, weight.shape[1])
    return formats.QWeight(fmt, tuple(weight.shape), tensors)


class ReuseTest(unittest.TestCase):
    """The all-int8 reference takes the layers the mix already has as int8 from the mix."""

    MIX = {"blocks.0.attn.qkv": "nvfp4", "blocks.0.mlp.fc1": "bf16", "blocks.10.mlp.fc2": "nvfp4"}

    def quantizer(self):
        return fake_quantize

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.src = self.dir / "model.safetensors"
        H.write_synthetic_model(self.src)
        self.made = []
        real = self.quantizer()

        def quantize(weight, fmt, device=None):
            self.made.append(fmt)
            return real(weight, fmt, device)

        for p in (patch.object(formats, "quantize_weight", quantize), patch.object(comfy_env, "ensure", lambda *a, **k: None)):
            p.start()
            self.addCleanup(p.stop)
        self.insp = I.list_layers(self.src)
        self.sha = I.file_sha256(self.src)

    def recipe(self, layers, default="int8_convrot"):
        return {"schema": "mqo/1", "kind": "recipe", "model": {"name": self.src.name, "sha256": self.sha}, "mode": "manual",
                "params": {}, "default_format": default, "layers": layers, "output_name": "out.safetensors"}

    def build(self, recipe, name, **kw):
        self.made.clear()
        out = self.dir / name
        build.build_model(recipe, self.src, out, device="cpu", progress=None, **kw)
        return out, list(self.made)

    def test_the_references_are_the_same_files_with_less_work(self):
        mix, made = self.build(self.recipe(self.MIX), "mix.safetensors")
        self.assertEqual(sorted(made), ["int8_convrot"] * 9 + ["nvfp4"] * 2)
        for fmt, left in (("int8_convrot", 3), ("nvfp4", 10)):
            ref = pipeline.reference_recipe(fmt, self.insp, self.src, self.sha)
            plain, made = self.build(ref, f"plain_{fmt}.safetensors")
            self.assertEqual(made, [fmt] * 12)
            reused, made = self.build(ref, f"reused_{fmt}.safetensors", reuse={mix: ("int8_convrot", "nvfp4")})
            self.assertEqual(made, [fmt] * left)
            self.assertEqual(reused.read_bytes(), plain.read_bytes())

    def test_only_a_file_of_this_version_and_model_and_only_the_named_formats(self):
        ref = pipeline.reference_recipe("int8_convrot", self.insp, self.src, self.sha)
        want, _ = self.build(ref, "want.safetensors")
        mix, _ = self.build(self.recipe(self.MIX), "mix.safetensors")
        good = mix.read_bytes()
        self.assertEqual(len(self.build(ref, "a.safetensors", reuse={mix: ("nvfp4",)})[1]), 12)
        for key, value in (("mqo_version", "0.0.0"), ("mqo_model_sha256", "0" * 64)):
            self.change_header(mix, good, lambda h, k=key, v=value: h["__metadata__"].update({k: v}))
            out, made = self.build(ref, "b.safetensors", reuse={mix: ("int8_convrot",)})
            self.assertEqual(len(made), 12, key)
            self.assertEqual(out.read_bytes(), want.read_bytes())

    def test_a_layer_that_is_not_as_planned_is_made_again(self):
        ref = pipeline.reference_recipe("int8_convrot", self.insp, self.src, self.sha)
        want, _ = self.build(ref, "want.safetensors")
        mix, _ = self.build(self.recipe(self.MIX), "mix.safetensors")
        good = mix.read_bytes()
        header, start = I.read_header(mix)
        tag = start + header["blocks.1.attn.proj.comfy_quant"]["data_offsets"][0]
        damaged = {
            "another tag": lambda: mix.write_bytes(good[:tag] + b"[" + good[tag + 1:]),
            "another shape": lambda: self.change_header(
                mix, good, lambda h: h["blocks.1.attn.proj.weight"].update(shape=[768, 256])),
            "not there": lambda: self.change_header(mix, good, lambda h: h.pop("blocks.1.attn.proj.weight_scale")),
        }
        for what, damage in damaged.items():
            damage()
            out, made = self.build(ref, "c.safetensors", reuse={mix: ("int8_convrot",)})
            self.assertEqual(len(made), 4, what)
            self.assertEqual(out.read_bytes(), want.read_bytes(), what)
        for data in (good[:-1000], b"no model", None):  # cut off, another file, gone
            mix.unlink()
            if data is not None:
                mix.write_bytes(data)
            out, made = self.build(ref, "d.safetensors", reuse={mix: ("int8_convrot",)})
            self.assertEqual(len(made), 12)
            self.assertEqual(out.read_bytes(), want.read_bytes())

    @staticmethod
    def change_header(path, data, change):
        size = int.from_bytes(data[:8], "little")
        header = json.loads(data[8:8 + size])
        change(header)
        text = json.dumps(header, separators=(",", ":")).encode("utf-8")
        path.write_bytes(len(text).to_bytes(8, "little") + text + data[8 + size:])

    def test_a_job_reuses_the_mix_and_a_kept_mix_only_for_int8(self):
        recipe_path = self.dir / "recipe.json"
        recipe_path.write_text(json.dumps(self.recipe(self.MIX)), encoding="utf-8")
        job = {"build": {"out": "mix.safetensors"}, "verify": {"references": ["int8_convrot", "nvfp4"]}}

        def run(out_dir):
            self.made.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                _, target, refs = pipeline.build_all(job, self.dir, {"model": self.src}, out_dir, recipe_path)
            self.assertEqual(len(refs), 2)
            return target, [p["path"] for p in refs], list(self.made)

        target, refs, made = run(self.dir / "run")
        # 11 layers of the mix, then the 3 of all-int8 and the 10 of all-nvfp4 it does not have
        self.assertEqual((made.count("int8_convrot"), made.count("nvfp4")), (9 + 3, 2 + 10))
        first = [p.read_bytes() for p in refs]
        for p in refs:
            p.unlink()
        # The mix is from an earlier run now: its nvfp4 may come from another device.
        _, refs, made = run(self.dir / "run")
        self.assertEqual((made.count("int8_convrot"), made.count("nvfp4")), (3, 12))
        self.assertEqual([p.read_bytes() for p in refs], first)

    def test_a_job_with_several_builds_reuses_the_ones_that_are_still_there(self):
        report = self.dir / "report.json"
        report.write_text("{}", encoding="utf-8")
        targets = [{"kind": "all", "format": "int8_convrot"}, {"kind": "vram_target", "target_gb": 1, "speed_weight": 0}]
        uploader = MagicMock()
        uploader.upload.return_value = "there"
        written = []
        for name, up in (("here", None), ("uploaded", uploader)):
            items = [{"target": t, "name": f"{i}.safetensors", "path": self.dir / name / "build" / f"{i}.safetensors"}
                     for i, t in enumerate(targets)]
            uploader.upload.side_effect = lambda path, _name: written.append(Path(path).read_bytes()) or "there"
            self.made.clear()
            with patch("mqo.optimize.make_recipe", return_value=self.recipe(self.MIX)), \
                    contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_builds({"plan": {"upload": None if up is None else {"bucket": "b", "prefix": "p"}},
                                     "items": items, "uploader": up}, {"model": self.src}, self.dir / name, report)
            # The mix has 9 int8 layers of the file before it, which is gone when it was uploaded.
            self.assertEqual((self.made.count("int8_convrot"), self.made.count("nvfp4")), (12 if up is None else 12 + 9, 2))
        self.assertEqual([(self.dir / "here" / "build" / f"{i}.safetensors").read_bytes() for i in (0, 1)], written)


def has_kitchen():
    try:
        H.setup_cpu()
        return importlib.util.find_spec("comfy_kitchen") is not None
    except Exception:
        return False


HAS_KITCHEN = has_kitchen()


@unittest.skipUnless(HAS_KITCHEN, "needs ComfyUI and comfy_kitchen")
class ReuseWithComfyTest(ReuseTest):
    """The same with ComfyUI's own quantizer."""

    def quantizer(self):
        return formats.quantize_weight


def old_int8(weight):
    """The codes and scales as they were computed until 0.4.6."""
    from comfy_kitchen.tensor import int8_utils

    group = formats.rotation_for(weight.shape[1])
    exact = weight.detach().to("cpu", torch.float32)
    exact = int8_utils._rotate_weight(exact, int8_utils._build_hadamard(group, device="cpu", dtype=torch.float32), group)
    largest = exact.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    scale = (largest * (1.0 / 127.0)).clamp(min=1e-30)
    return torch.round(exact / scale).clamp(-127, 127).to(torch.int8), scale


class Int8Test(unittest.TestCase):
    def setUp(self):
        if HAS_KITCHEN:
            return

        def rotate(weight, h, group):
            return (weight.reshape(-1, group) @ h).reshape(weight.shape)

        def hadamard(n, device="cpu", dtype=torch.float32):
            h = torch.ones(1, 1, device=device, dtype=dtype)
            while h.shape[0] < n:
                h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
            return h / n ** 0.5

        utils = types.ModuleType("comfy_kitchen.tensor.int8_utils")
        utils._rotate_weight, utils._build_hadamard = rotate, hadamard
        tensor = types.ModuleType("comfy_kitchen.tensor")
        tensor.int8_utils = utils
        kitchen = types.ModuleType("comfy_kitchen")
        kitchen.tensor = tensor
        for p in (patch.dict(sys.modules, {"comfy_kitchen": kitchen, "comfy_kitchen.tensor": tensor,
                                           "comfy_kitchen.tensor.int8_utils": utils}),
                  patch.object(formats, "_comfy", lambda: None)):
            p.start()
            self.addCleanup(p.stop)

    def weights(self):
        gen = torch.Generator().manual_seed(5)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for rows, cols in ((64, 256), (33, 768), (5, 48)):
                w = (torch.randn(rows, cols, generator=gen) * 0.05).to(dtype)
                w[0] = 0
                w[1, 3] = float("nan")
                w[2, 5] = float("inf")
                w[3] = float("-inf")
                w[4] = -w[4].abs()
                yield w

    def test_the_same_bits_as_before_and_the_weight_stays_as_it_is(self):
        for w in self.weights():
            before = w.clone()
            got = formats.quantize_weight(w, "int8_convrot").tensors
            codes, scale = old_int8(w)
            self.assertTrue(torch.equal(got["weight"], codes))
            self.assertTrue(torch.equal(got["weight_scale"].view(torch.int32), scale.view(torch.int32)))  # NaN too
            self.assertTrue(torch.equal(w.view(torch.uint8), before.view(torch.uint8)))

    def test_after_the_rotation_no_more_copies_of_the_whole_weight(self):
        from comfy_kitchen.tensor import int8_utils
        from torch.utils._python_dispatch import TorchDispatchMode

        w = torch.randn(64, 512)
        stores, rotated = set(), []
        whole = w.numel() * 4

        class Watch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                for t in out if isinstance(out, (tuple, list)) else (out,):
                    if rotated and isinstance(t, torch.Tensor) and t.untyped_storage().nbytes() >= whole:
                        kept.append(t)  # a freed block would give its address to the next one
                        stores.add(t.untyped_storage().data_ptr())
                return out

        kept = []
        rotate = int8_utils._rotate_weight

        def noted(*a):
            rotated.append(rotate(*a))
            return rotated[-1]

        with patch.object(int8_utils, "_rotate_weight", noted), Watch():
            formats.quantize_weight(w, "int8_convrot")
        self.assertLessEqual(stores, {rotated[0].untyped_storage().data_ptr()})


class Reads:
    """Counts the bytes that were hashed."""

    def __init__(self):
        self.bytes = 0

    def sha256(self, data=b""):
        h = hashlib.sha256()
        outer = self

        class Counted:
            def update(self, block):
                outer.bytes += len(block)
                h.update(block)

            def hexdigest(self):
                return h.hexdigest()

        c = Counted()
        if data:
            c.update(data)
        return c


@contextlib.contextmanager
def count_reads():
    reads = Reads()
    fake = types.SimpleNamespace(sha256=reads.sha256)
    with patch.object(I, "hashlib", fake), contextlib.ExitStack() as stack:
        if hasattr(sources, "hashlib"):
            stack.enter_context(patch.object(sources, "hashlib", fake))
        yield reads


class CivitaiTest(unittest.TestCase):
    CONTENT = b"weights" * 1000

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "a.safetensors"

    def resolve(self, downloads=0):
        info = MagicMock()
        info.json.return_value = {
            "files": [{"name": "a.safetensors", "hashes": {"SHA256": hashlib.sha256(self.CONTENT).hexdigest().upper()}}],
            "downloadUrl": "https://civitai.com/api/download/models/123"}
        data = MagicMock()
        data.iter_content.return_value = [self.CONTENT]
        data.__enter__.return_value = data
        with patch.object(sources, "load_secrets", return_value={"CIVITAI_TOKEN": ""}), \
                patch.object(sources.requests, "get", side_effect=[info] + [data] * downloads) as get:
            path = sources.resolve_source("civitai:123", self.root)
        self.assertEqual(get.call_count, 1 + downloads)
        self.assertEqual(path.read_bytes(), self.CONTENT)
        return path

    def test_a_file_that_is_there_is_read_once_and_not_at_every_run(self):
        self.path.write_bytes(self.CONTENT)
        with count_reads() as reads:
            for run in range(3):
                path = self.resolve()
                I.file_sha256(path, self.root / f"run{run}" / "model.sha256.json")
        self.assertEqual(reads.bytes, len(self.CONTENT))
        self.assertTrue((self.root / "run2" / "model.sha256.json").is_file())
        self.assertEqual([p.name for p in self.root.glob("*.*") if p.is_file()], ["a.safetensors"])

    def test_a_download_is_read_once_for_its_check(self):
        with count_reads() as reads:
            path = self.resolve(downloads=1)
            self.resolve()
            I.file_sha256(path, self.root / "run" / "model.sha256.json")
        self.assertEqual(reads.bytes, len(self.CONTENT))

    def test_a_changed_file_is_read_again_and_replaced(self):
        self.path.write_bytes(self.CONTENT)
        self.resolve()
        self.path.write_bytes(b"damaged")
        self.resolve(downloads=1)
        self.path.write_bytes(self.CONTENT[::-1])  # the same size
        os.utime(self.path, (1_600_000_000, 1_600_000_000))
        self.resolve(downloads=1)

    def test_without_a_cache_file_the_note_is_not_trusted(self):
        self.path.write_bytes(self.CONTENT)
        self.resolve()
        with count_reads() as reads:
            I.file_sha256(self.path)
        self.assertEqual(reads.bytes, len(self.CONTENT))

    def test_a_folder_that_takes_no_note_is_no_error(self):
        self.path.write_bytes(self.CONTENT)
        (self.root / ".cache").write_text("a file, not a folder", encoding="utf-8")
        self.resolve()
        self.resolve()


class BuildCommandTest(unittest.TestCase):
    def call(self, *extra):
        with patch.object(build, "build_model", return_value={}) as made, patch.object(comfy_env, "ensure"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["build", "r.json", "--model", "m.safetensors", "--out", "o.safetensors", *extra]), 0)
        return made.call_args.kwargs

    def test_the_checksum_file(self):
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "report.json"
            kept = Path(d) / "model.sha256.json"
            # Without one the argument is left out: Model Merger's wrapper fills it in only then.
            self.assertNotIn("sha_cache", self.call())
            self.assertNotIn("sha_cache", self.call("--report", str(report)))
            self.assertEqual(self.call("--sha-cache", "c.json")["sha_cache"], "c.json")
            kept.write_text("{}", encoding="utf-8")
            self.assertEqual(self.call("--report", str(report))["sha_cache"], kept)
            self.assertEqual(self.call("--report", str(report), "--sha-cache", "c.json")["sha_cache"], "c.json")

    def test_a_second_build_does_not_read_the_model_for_its_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "m.safetensors"
            model.write_bytes(b"x" * 5000)
            with count_reads() as reads:
                first = I.file_sha256(model, Path(d) / "kept" / "c.json")
                self.assertEqual(I.file_sha256(model, Path(d) / "kept" / "c.json"), first)
            self.assertEqual(reads.bytes, 5000)


class OneCopyTest(unittest.TestCase):
    def test_lpips_is_made_in_one_place(self):
        from mqo import compare, verify

        moved = []
        net = MagicMock(side_effect=lambda a, b: (a - b).abs())
        net.eval.return_value = net
        net.to.side_effect = lambda device: moved.append(device) or net
        a, b = torch.zeros(3, 4, 4), torch.ones(3, 4, 4)
        with patch.dict(sys.modules, {"lpips": types.SimpleNamespace(LPIPS=lambda **k: net)}):
            for make in (verify.make_lpips, compare.make_lpips):
                f, why = make()
                self.assertEqual((f(a, b), why, moved), (2.0, None, []))
            f, _ = compare.make_lpips("cpu")
            self.assertEqual((f(a, b), moved), (2.0, ["cpu"]))
        with patch.dict(sys.modules, {"lpips": None}):
            self.assertEqual(compare.make_lpips(), (None, "lpips not available (ModuleNotFoundError)"))

    def test_lpips_weights_in_the_old_file_format(self):
        """torch 2.16 refuses the weights file inside the lpips package by default; the score must still work."""
        import pickle
        from mqo import verify

        state = {f"lin{i}.model.1.weight": torch.full((1, 2, 1, 1), float(i)) for i in range(5)}
        loaded, made = [], []

        def lpips_class(net, verbose, pretrained=True):
            made.append(pretrained)
            if pretrained:
                raise pickle.UnpicklingError("not in the zipfile format")
            m = MagicMock(side_effect=lambda a, b: (a - b).abs())
            m.eval.return_value = m
            m.load_state_dict.side_effect = lambda s, strict: loaded.append(sorted(s))
            return m

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "weights" / "v0.1"
            folder.mkdir(parents=True)
            fake = types.SimpleNamespace(LPIPS=lpips_class, __file__=str(Path(d) / "__init__.py"))
            for content in (state, {}):
                torch.save(content, folder / "alex.pth", _use_new_zipfile_serialization=False)
                with patch.dict(sys.modules, {"lpips": fake}):
                    f, why = verify.make_lpips()
                if content:
                    self.assertEqual((f(torch.zeros(3, 4, 4), torch.ones(3, 4, 4)), why), (2.0, None))
                else:  # never a score from random weights
                    self.assertIsNone(f)
                    self.assertIn("lin0", why)
        self.assertEqual((loaded, made), ([sorted(state)], [True, False] * 2))

    def test_checks_of_sources_and_comparisons_do_not_load_torch(self):
        code = "import sys, mqo.sources, mqo.compare, mqo.app.server; sys.exit('torch' in sys.modules)"
        r = subprocess.run([sys.executable, "-c", code], cwd=H.PROJECT, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
