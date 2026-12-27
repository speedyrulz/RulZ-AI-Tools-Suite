"""The tests with which an app checks itself against another app's files, for a change to those files.

The Apps workflow builds and tests only the apps a pull request changes. Which apps' tests read another app's folder is
in DEPENDS of tested_before.py; how to run just those tests, on Linux and without a build, is in CHECKS here. A new test
file that reads another app belongs in CHECKS too (without it, only a change to its own app runs it).

    git diff --name-only ... | python cross_app_tests.py --picked '["rulz-trainer"]'

prints a JSON list of the app ids to check: they read a changed file and are not picked, so they are not tested anyway.

    python cross_app_tests.py --run music-trainer

installs what those tests of one app need and runs them.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in .github/scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tested_before import DEPENDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SELF = ".github/scripts/cross_app_tests.py"
TORCH = ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"]
# App id -> its folder in apps/, the pip installs (none: npm ci), the test files, and what goes with them on the command line.
CHECKS = {
    "music-trainer": ("rulz-music-trainer", [["pytest", "pyyaml"]],
                      ["test_copied_drift.py", "test_vast_copied.py", "test_vast_boot_timer.py", "test_vast_market.py"], []),
    "trainer-optimizer": ("RulZ-AI-Trainer-Optimizer", [["-r", "requirements.txt", "pytest"]],
                          ["test_alpha_lr.py", "test_audit_2026_12_26.py", "test_audit_2026_12_r2_bridge.py", "test_audit_2026_12_r2_shell.py",
                           "test_comfy_copy.py", "test_framing.py", "test_history_helper.py", "test_klein_sampling.py",
                           "test_memory_2026_12.py", "test_real_knowledge.py", "test_speed_2026_12_r2.py"], []),
    "image-preparer": ("RulZ-Image-Preparer", [["pytest", "numpy", "opencv-python-headless"]], ["test_checks.py"], []),
    "llm-trainer": ("rulz-llm-trainer", [["pytest"]], ["test_datainspect.py"], ["-k", "llm_suite"]),
    "rulz-trainer": ("RulzTrainer", [TORCH, ["pytest", "numpy", "pyyaml", "pillow", "safetensors"]],
                     ["test_wan22_14b_seams.py"], ["-k", "optimizer"]),
    "llm-suite": ("rulz-llm-suite", None, ["guided-acts-canon.test.ts"], ["--project", "unit"]),
    "studio-android": ("rulz-studio-android", None, ["shared.test.ts", "forms.test.ts"], []),
}
NO_TESTS = 5  # pytest's exit code when it finds none


def to_check(changed: list[str], picked: list[str]) -> list[str]:
    """The apps that read one of the changed files and are not tested anyway."""
    found = []
    for app, (folder, *_) in CHECKS.items():
        paths = [p.rstrip("/") for p in DEPENDS[folder]]
        if app not in picked and any(c == SELF or c in paths or c.startswith(tuple(f"{p}/" for p in paths)) for c in changed):
            found.append(app)
    return found


def run(app: str) -> int:
    folder, installs, files, options = CHECKS[app]
    cwd = ROOT / "apps" / folder
    tests = [f"tests/{name}" for name in files if (cwd / "tests" / name).is_file()]
    if len(tests) != len(files):  # renamed in its app: not this change's fault, and tests/appsPlan.test.ts says so
        print(f"::warning::{SELF} names test files that are not in apps/{folder}/tests.", flush=True)
    if not tests:
        return 0
    if installs is None:
        commands = [["npm", "ci", "--no-audit", "--no-fund"], ["npx", "vitest", "run", *options, *tests]]
    else:
        commands = [[sys.executable, "-m", "pip", "install", "--quiet", *packages] for packages in installs]
        commands.append([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *options, *tests])
    for command in commands:
        print("$", *command, flush=True)
        code = subprocess.run(command, cwd=cwd).returncode
        if code == NO_TESTS and command is commands[-1] and installs is not None:
            print(f"::warning::No test of apps/{folder} matches {' '.join(options)} ({SELF}).", flush=True)
        elif code:
            return code
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picked", default="[]", help="JSON list of the app ids that are tested anyway; the changed files come on stdin")
    ap.add_argument("--run", choices=CHECKS, metavar="APP", help="install and run the tests of this app")
    ap.add_argument("--list", action="store_true", help="print the test files per app folder")
    args = ap.parse_args()
    if args.run:
        return run(args.run)
    if args.list:
        print(json.dumps({folder: files for folder, _, files, _ in CHECKS.values()}))
        return 0
    print(json.dumps(to_check(sys.stdin.read().splitlines(), json.loads(args.picked)), separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
