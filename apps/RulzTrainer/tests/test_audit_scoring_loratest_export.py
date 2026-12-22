"""LoRA test export bugs found by the audit."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("matplotlib")

from openpyxl import load_workbook  # noqa: E402
from test_loratest_export import _synthetic_test_dir  # noqa: E402

from rulztrainer import loratest_export as LE  # noqa: E402


def _edit(path: Path, **changes):
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_strength_zero_rendered_once_has_one_column(tmp_path):
    """without_once: only the first contestant has a strength-0 column; the others' are not missing pictures."""
    test = _synthetic_test_dir(tmp_path)
    _edit(test / "spec.json", strengths=[0.0, 0.8], without_once=True)
    ws = load_workbook(LE.export_xlsx(test))["Columns"]
    assert [(r[0].value, r[2].value) for r in ws.iter_rows(min_row=2)] == \
        [("c1", 0.0), ("c1", 0.8), ("c2", 0.8), ("s1", 0.8)]
    _edit(test / "spec.json", without_once=False)
    ws = load_workbook(LE.export_xlsx(test))["Columns"]
    assert ws.max_row == 7
