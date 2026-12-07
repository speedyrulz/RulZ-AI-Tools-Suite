"""The classic Train tab's Model rules still behave as recorded in tests/golden/model_rules.json: the recorder builds
the real page headless (NiceGUI's user simulation, no GPU), replays its scenarios and compares. It runs in its own
process: it sets up NiceGUI's test mode, a temporary home and working folder, and webui's state files before it imports
them, which this test session has already imported its own way."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDER = ROOT / "tests" / "golden" / "record_model_rules.py"
REGENERATE = ("An intended change to the model rules: run `python tests/golden/record_model_rules.py --write` and "
              "review the golden's diff in the PR.")


def test_model_rules_match_the_golden():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    try:
        done = subprocess.run([sys.executable, str(RECORDER), "--check"], cwd=str(ROOT), env=env, timeout=600,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as e:
        raise AssertionError(f"the recorder took over {e.timeout} s") from None
    if done.returncode != 0:
        # the differences are on stdout; stderr's end holds a crash's traceback (and the import warnings)
        stderr = "\n".join((done.stderr or "").splitlines()[-40:])
        raise AssertionError(f"The Model rules differ from tests/golden/model_rules.json (exit {done.returncode}):\n"
                             f"{done.stdout}\n--- stderr (end)\n{stderr}\n\n{REGENERATE}")
