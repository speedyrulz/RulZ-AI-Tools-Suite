"""Tests of the stand-in for torch in ``mqo_run.py inspect``. Run: ``python engine/win/test_mqo_inspect.py`` (any system).

The bundled engine must read a file without torch, and with the same output as with the real one (that test is skipped
where torch is not installed). The rerun with torch is tested on copies of the engine that ask for more of it.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WIN_DIR = Path(__file__).resolve().parent
ENGINE_DIR = WIN_DIR.parent
SIZES = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1}

# A torch that is no more than a mark on stderr and what formats.py needs to be imported and to size a tensor.
FAKE_TORCH = """
import sys
from types import SimpleNamespace
print("REAL TORCH", file=sys.stderr)
Tensor = object
SIZES = dict(uint8=1, int8=1, float8_e4m3fn=1, float16=2, bfloat16=2, float32=4, float64=8)
class dtype(str):
    pass
for name in SIZES:
    globals()[name] = dtype(name)
def empty(shape, *, dtype):
    return SimpleNamespace(element_size=lambda: SIZES[dtype])
"""


def write_model(path: Path) -> None:
    """A Flux-like header with nothing behind it (a sparse file), with types of every size."""
    header: dict = {"__metadata__": {"format": "pt"}}
    at = 0

    def add(name, dtype, *shape):
        nonlocal at
        size = SIZES[dtype]
        for n in shape:
            size *= n
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + size]}
        at += size

    add("img_in.weight", "BF16", 1024, 64)
    add("time_in.in_layer.weight", "F32", 1024, 256)
    add("tag", "U8", 7)
    for i in range(3):
        for part, rows, cols in (("img_attn.qkv", 3072, 1024), ("img_mlp.0", 4096, 1024), ("txt_mlp.2", 1024, 4096)):
            add(f"double_blocks.{i}.{part}.weight", "BF16", rows, cols)
            add(f"double_blocks.{i}.{part}.bias", "BF16", rows)
        add(f"single_blocks.{i}.linear1.weight", "F16", 7168, 1024)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        f.truncate(8 + len(text) + at)


class InspectTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.model = self.dir / "model.safetensors"
        write_model(self.model)
        self.libs = self.dir / "libs"
        self.libs.mkdir()

    def run_py(self, *args, path=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("RULZ_")}
        env.update(CUDA_VISIBLE_DEVICES="-1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", RULZ_MQO_USER_DIR=str(self.dir / "user"))
        env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (path or []))
        r = subprocess.run([sys.executable, *map(str, args)], cwd=self.dir, env=env, capture_output=True, text=True,
                           encoding="utf-8", timeout=300, stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout, r.stderr

    def engine_copy(self, name: str, line: str, extra: str) -> Path:
        """An engine whose formats.py has ``extra`` right after ``line``; returns its mqo_run.py."""
        root = self.dir / name
        shutil.copytree(ENGINE_DIR / "mqo", root / "mqo", ignore=shutil.ignore_patterns("__pycache__"))
        (root / "win").mkdir()
        shutil.copy(WIN_DIR / "mqo_run.py", root / "win" / "mqo_run.py")
        formats = root / "mqo" / "formats.py"
        text = formats.read_text(encoding="utf-8")
        self.assertEqual(text.count(f"\n{line}\n"), 1)
        formats.write_text(text.replace(f"\n{line}\n", f"\n{line}\n{extra}\n"), encoding="utf-8")
        return root / "win" / "mqo_run.py"

    def test_the_bundled_engine_reads_a_file_without_torch(self):
        (self.libs / "torch.py").write_text("raise RuntimeError('torch was imported')", encoding="utf-8")
        for args in (["--json"], ["--all", "--json"], [], ["--all", "--limit", "3"]):
            with self.subTest(args):
                code, out, err = self.run_py(WIN_DIR / "mqo_run.py", "inspect", self.model, *args, path=[self.libs])
                self.assertEqual((code, err), (0, ""))
                if args == ["--json"]:
                    self.assertEqual(sum(len(layer["allowed"]) > 1 for layer in json.loads(out)["layers"]), 12)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_the_output_is_the_same_as_with_the_real_torch(self):
        # Torch imported first: run_cli then takes no stand-in.
        real = self.dir / "real.py"
        real.write_text(f"import sys, torch\nsys.path.insert(0, {str(WIN_DIR)!r})\nimport mqo_run\nsys.exit(mqo_run.main())\n", encoding="utf-8")
        for args in ([self.model, "--json"], [self.model, "--all", "--json"], [self.model], [self.model, "--all", "--limit", "3"],
                     [self.dir / "gone.safetensors", "--json"], [real, "--json"], []):
            with self.subTest(args):
                self.assertEqual(self.run_py(WIN_DIR / "mqo_run.py", "inspect", *args), self.run_py(real, "inspect", *args))

    def test_an_engine_that_needs_more_of_torch_gets_the_real_one(self):
        (self.libs / "torch").mkdir()
        (self.libs / "torch" / "__init__.py").write_text(FAKE_TORCH, encoding="utf-8")
        (self.libs / "torch" / "nn.py").write_text("Linear = object\n", encoding="utf-8")
        code, expected, _ = self.run_py(WIN_DIR / "mqo_run.py", "inspect", self.model, "--json")
        self.assertEqual(code, 0)
        load = "import torch"
        cases = {
            "attribute": (load, "torch.Tensor"),
            "submodule": (load, "import torch.nn as nn"),
            "from_import": (load, "from torch import nn"),
            "caught": (load, "try:\n    torch.Tensor\nexcept Exception:\n    raise SystemExit(9)"),
            "late": ("def _dtype_for_itemsize(n: int) -> torch.dtype:", "    torch.SIZES"),
        }
        for name, (line, extra) in cases.items():
            with self.subTest(name):
                code, out, err = self.run_py(self.engine_copy(name, line, extra), "inspect", self.model, "--json", path=[self.libs])
                self.assertEqual((code, err), (0, "REAL TORCH\n"))
                self.assertEqual(out, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
