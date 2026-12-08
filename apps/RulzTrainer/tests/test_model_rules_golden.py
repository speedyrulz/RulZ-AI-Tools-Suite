"""The classic Train tab's Model rules still behave as recorded in tests/golden/model_rules.json: the recorder builds
the real page headless (NiceGUI's user simulation, no GPU), replays its scenarios and compares. It runs in its own
process: it sets up NiceGUI's test mode, a temporary home and working folder, and webui's state files before it imports
them, which this test session has already imported its own way.

The second test replays the same scenarios on webui.headless_form() (the Form and its rules engine over
rulztrainer.app.rules.Control stand-ins, built from rulztrainer/app/form_controls.json): what the new UI's Train page
will use. Both must match the one golden."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDER = ROOT / "tests" / "golden" / "record_model_rules.py"
REGENERATE = ("An intended change to the model rules: run `python tests/golden/record_model_rules.py --write` and "
              "review the golden's diff in the PR.")


HEADLESS = ("The page still matches the golden but the headless form does not: a value-changing handler or binding was "
            "added to or changed on the classic page outside the rules engine (move it into rulztrainer/app/rules.py "
            "and wire it with f.rules.wire), or the page's controls changed (run `python "
            "tests/golden/record_model_rules.py --dump-controls` and review rulztrainer/app/form_controls.json's "
            "diff).")


def run_recorder(*args: str):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    try:
        return subprocess.run([sys.executable, str(RECORDER), "--check", *args], cwd=str(ROOT), env=env, timeout=600,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as e:
        raise AssertionError(f"the recorder took over {e.timeout} s") from None


def failure(done, what: str, advice: str) -> str:
    # the differences are on stdout; stderr's end holds a crash's traceback (and the import warnings)
    stderr = "\n".join((done.stderr or "").splitlines()[-40:])
    return (f"{what} differ from tests/golden/model_rules.json (exit {done.returncode}):\n{done.stdout}\n"
            f"--- stderr (end)\n{stderr}\n\n{advice}")


def test_model_rules_match_the_golden():
    """The real page. It also checks that rulztrainer/app/form_controls.json still describes the page's controls."""
    done = run_recorder()
    if done.returncode != 0:
        raise AssertionError(failure(done, "The Model rules", REGENERATE))


def test_headless_form_matches_the_golden():
    done = run_recorder("--headless")
    if done.returncode != 0:
        raise AssertionError(failure(done, "The headless form's Model rules", f"{HEADLESS}\n\n{REGENERATE}"))
