"""Run report bugs found by the audit."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("matplotlib")

from test_runreport import _job  # noqa: E402

from rulztrainer import runreport as R  # noqa: E402


@pytest.mark.parametrize("caption", [r"tok $\foo$ x", "tok $#%$ x", "tok a$b_{c$"])
def test_dollar_signs_in_a_caption_do_not_stop_the_report(tmp_path, caption):
    job = _job(tmp_path, maps=False)
    for f in (tmp_path / "install" / "datasets" / "people").glob("*.txt"):
        f.write_text(caption, encoding="utf-8")
    assert all(path.is_file() for path in R.generate(job).values())
