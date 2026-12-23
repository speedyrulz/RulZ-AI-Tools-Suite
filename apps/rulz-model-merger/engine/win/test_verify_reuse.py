"""Tests of verify_reuse.py on hand-made safetensors headers (no model, no GPU).

    <ComfyUI python> engine\\win\\test_verify_reuse.py      (with CUDA_VISIBLE_DEVICES=-1)
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WIN_DIR = Path(__file__).resolve().parent
SCRIPT = WIN_DIR / "verify_reuse.py"
SHA = "a" * 64
RECIPE = {"schema": "mqo/1", "kind": "recipe", "model": {"sha256": SHA}, "layers": {"l0": "int8_convrot"}}


def recipe_sha(recipe: dict) -> str:
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def write_safetensors(path: Path, metadata: dict) -> None:
    header = json.dumps({"__metadata__": metadata}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def run(run_dir: Path, name: str, sha: str = SHA, recipe: str = "recipe.json") -> subprocess.CompletedProcess:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    return subprocess.run([sys.executable, str(SCRIPT), str(run_dir), name, sha, recipe], cwd=run_dir, env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)


def answer(r: subprocess.CompletedProcess) -> str:
    lines = [l for l in r.stdout.splitlines() if l.startswith("RULZ_UPTODATE=")]
    return lines[-1].split("=", 1)[1] if lines else ""


class VerifyReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "recipe.json").write_text(json.dumps(RECIPE), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_matching_file_is_reused(self):
        write_safetensors(self.dir / "out.safetensors", {"mqo_recipe_sha256": recipe_sha(RECIPE), "mqo_model_sha256": SHA})
        before = (self.dir / "out.safetensors").read_bytes()
        r = run(self.dir, "out.safetensors")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(answer(r), "1", r.stdout + r.stderr)
        self.assertEqual((self.dir / "out.safetensors").read_bytes(), before)  # read only

    def test_other_recipe_or_model_is_not(self):
        write_safetensors(self.dir / "out.safetensors", {"mqo_recipe_sha256": "0" * 64, "mqo_model_sha256": SHA})
        self.assertEqual(answer(run(self.dir, "out.safetensors")), "0")
        write_safetensors(self.dir / "out.safetensors", {"mqo_recipe_sha256": recipe_sha(RECIPE), "mqo_model_sha256": "b" * 64})
        self.assertEqual(answer(run(self.dir, "out.safetensors")), "0")

    def test_missing_or_broken_file_is_never_up_to_date(self):
        self.assertEqual(answer(run(self.dir, "missing.safetensors")), "0")
        (self.dir / "bad.safetensors").write_bytes(b"\x01")
        self.assertEqual(answer(run(self.dir, "bad.safetensors")), "0")

    def test_bad_input_cannot_answer(self):
        write_safetensors(self.dir / "out.safetensors", {"mqo_recipe_sha256": recipe_sha(RECIPE), "mqo_model_sha256": SHA})
        for args in ({"name": "..\\out.safetensors"}, {"name": "sub/out.safetensors"}, {"sha": "XYZ"}, {"recipe": "nothing.json"}):
            r = run(self.dir, args.get("name", "out.safetensors"), sha=args.get("sha", SHA), recipe=args.get("recipe", "recipe.json"))
            self.assertEqual(answer(r), "?", (args, r.stdout, r.stderr))
            self.assertIn("RULZ_UPTODATE_WHY=", r.stdout)
        (self.dir / "recipe.json").write_text(json.dumps({"kind": "job"}), encoding="utf-8")
        self.assertEqual(answer(run(self.dir, "out.safetensors")), "?")


if __name__ == "__main__":
    unittest.main(verbosity=2)
