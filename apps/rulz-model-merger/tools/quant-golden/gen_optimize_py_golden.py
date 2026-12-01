"""Golden recipes from mqo/optimize.py (vram_target, no pins) for the Model Merger vitest parity tests.

python -I tools/quant-golden/gen_optimize_py_golden.py <mqo checkout> <fixtures dir: tests/fixtures/quant>
Reads flux2-klein-9b-report.json and generated-report.json from the fixtures dir, writes optimize-py-golden.json.
"""
import json
import sys
from pathlib import Path

if len(sys.argv) != 3:
    sys.exit("usage: python -I gen_optimize_py_golden.py <mqo checkout> <fixtures dir>")
sys.path.insert(0, sys.argv[1])
from mqo import optimize  # noqa: E402

fx = Path(sys.argv[2])
reports = {
    "flux": json.loads((fx / "flux2-klein-9b-report.json").read_text(encoding="utf-8")),
    "generated": json.loads((fx / "generated-report.json").read_text(encoding="utf-8")),
}
cases = [
    ("flux", 7.0, 0.0), ("flux", 7.0, 0.25), ("flux", 7.5, 0.25), ("flux", 8.0, 0.25), ("flux", 6.5, 0.9), ("flux", 1.0, 0.25),
    ("generated", 0.00005, 0.25), ("generated", 0.000062, 0.0), ("generated", 0.000075, 0.5), ("generated", 0.00004, 1.0),
]
out = []
for key, gb, w in cases:
    recipe = optimize.make_recipe(reports[key], target_bytes=gb * 1e9, speed_weight=w, output_name="my_mix.safetensors",
                                  report_sha256="a" * 64)
    out.append({"report": key, "targetGb": gb, "speedWeight": w, "recipe": recipe})
(fx / "optimize-py-golden.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(len(out), "cases")
