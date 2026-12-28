"""Print the test files of one app that belong to one CI shard.

The Apps workflow runs the pytest suites of RulZ AI Trainer, RulZ Music Trainer, RulZ LLM Trainer and RulZ Simple
Video Clip Extractor in several parallel jobs each. Every tests/**/test_*.py file lands in exactly one shard.

A run waits for its slowest shard. For an app in trainer_shard_seconds.json (folder name -> test file -> seconds) the
files are dealt by what they cost: the slowest first, each to the shard with the least work so far. The numbers only
have to be roughly right. They are from one CI run (Windows, December 2026) and hold the files of about 10 seconds and
more; every other file, a new one too, counts as OTHER_SECONDS. A file that became slow is added by hand, from the
"slowest durations" list in its shard's log. For an app that is not in there, file i of the sorted list goes to shard
(i mod COUNT) + 1. Every job works the split out for itself, so it may only depend on committed files.

    python trainer_shard.py --shard 2 --of 6                       # RulZ AI Trainer, one path per line
    python trainer_shard.py --dir apps/rulz-music-trainer --shard 1 --of 3
    python trainer_shard.py --dir . --shard 1 --of 3               # the app folder a CI job runs in

--dir is the app folder (default: apps/RulzTrainer, next to this script). The paths are relative to that folder (for
example tests/test_hfzip.py), the folder the CI job runs pytest in. The file is still called trainer_shard.py because
the Trainer jobs and the plan job's picker refer to it by that name.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TRAINER_DIR = Path(__file__).resolve().parents[2] / "apps" / "RulzTrainer"
SECONDS_FILE = Path(__file__).resolve().with_name("trainer_shard_seconds.json")
OTHER_SECONDS = 2  # what a file that is not in SECONDS_FILE takes on average


def list_test_files(app_dir: Path = TRAINER_DIR) -> list[str]:
    """Every test file under tests/ (subfolders included), as sorted posix paths relative to app_dir.

    The same names pytest collects by default (python_files = test_*.py *_test.py; none of these apps changes
    that), so no file that `pytest tests` would run is left out of every shard."""
    tests = app_dir / "tests"
    found = set(tests.rglob("test_*.py")) | set(tests.rglob("*_test.py"))
    files = [p.relative_to(app_dir).as_posix() for p in found if "__pycache__" not in p.parts]
    return sorted(files)


def shard_files(files: list[str], shard: int, count: int, seconds: dict[str, int] | None = None) -> list[str]:
    """The files of shard number `shard` (1-based) out of `count` shards, in the order of `files` (sorted by path).

    `seconds` is what the slow files take; without it the files are dealt round-robin."""
    if count < 1:
        raise ValueError("the shard count must be at least 1")
    if not 1 <= shard <= count:
        raise ValueError(f"shard must be between 1 and {count}, got {shard}")
    if not seconds:
        return [f for i, f in enumerate(files) if i % count == shard - 1]
    work = [0] * count
    mine = set()
    for f in sorted(files, key=lambda f: (-seconds.get(f, OTHER_SECONDS), f)):
        lightest = work.index(min(work))
        work[lightest] += seconds.get(f, OTHER_SECONDS)
        if lightest == shard - 1:
            mine.add(f)
    return [f for f in files if f in mine]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, required=True, help="this shard, 1-based")
    ap.add_argument("--of", dest="count", type=int, required=True, help="how many shards there are")
    ap.add_argument("--dir", "--trainer-dir", dest="app_dir", type=Path, default=TRAINER_DIR,
                    help="the app folder whose tests/ to shard (default: apps/RulzTrainer, next to this script)")
    args = ap.parse_args(argv)
    app_dir = args.app_dir.resolve()
    files = list_test_files(app_dir)
    if not files:
        print(f"No test_*.py files found under {args.app_dir / 'tests'}", file=sys.stderr)
        return 2
    try:
        seconds = json.loads(SECONDS_FILE.read_text(encoding="utf-8")).get(app_dir.name)
        mine = shard_files(files, args.shard, args.count, seconds)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    if not mine:
        print(f"Shard {args.shard} of {args.count} has no test files ({len(files)} in total).", file=sys.stderr)
        return 2
    print(f"Shard {args.shard} of {args.count}: {len(mine)} of {len(files)} test files.", file=sys.stderr)
    for f in mine:
        print(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
