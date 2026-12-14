"""Print the RulZ AI Trainer test files that belong to one CI shard.

The Apps workflow runs the Trainer's pytest suite in several parallel jobs. Every tests/**/test_*.py file is listed,
sorted by path, and file i goes to shard (i mod COUNT) + 1. Round-robin spreads the alphabetical clusters of slow
files (test_app_*, test_race_*, test_vast_*, test_wizard_*) over all shards. Every file lands in exactly one shard.

    python trainer_shard.py --shard 2 --of 4        # one path per line, relative to apps/RulzTrainer

The paths are relative to apps/RulzTrainer (for example tests/test_hfzip.py), the folder the CI job runs pytest in.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TRAINER_DIR = Path(__file__).resolve().parents[2] / "apps" / "RulzTrainer"


def list_test_files(trainer_dir: Path = TRAINER_DIR) -> list[str]:
    """Every test file under tests/ (subfolders included), as sorted posix paths relative to trainer_dir.

    The same names pytest collects by default (python_files = test_*.py *_test.py; the Trainer has no pytest config),
    so no file that `pytest tests` would run is left out of every shard."""
    tests = trainer_dir / "tests"
    found = set(tests.rglob("test_*.py")) | set(tests.rglob("*_test.py"))
    files = [p.relative_to(trainer_dir).as_posix() for p in found if "__pycache__" not in p.parts]
    return sorted(files)


def shard_files(files: list[str], shard: int, count: int) -> list[str]:
    """The files of shard number `shard` (1-based) out of `count` shards."""
    if count < 1:
        raise ValueError("the shard count must be at least 1")
    if not 1 <= shard <= count:
        raise ValueError(f"shard must be between 1 and {count}, got {shard}")
    return [f for i, f in enumerate(files) if i % count == shard - 1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, required=True, help="this shard, 1-based")
    ap.add_argument("--of", dest="count", type=int, required=True, help="how many shards there are")
    ap.add_argument("--trainer-dir", type=Path, default=TRAINER_DIR, help="apps/RulzTrainer (default: next to this script)")
    args = ap.parse_args(argv)
    files = list_test_files(args.trainer_dir)
    if not files:
        print(f"No test_*.py files found under {args.trainer_dir / 'tests'}", file=sys.stderr)
        return 2
    try:
        mine = shard_files(files, args.shard, args.count)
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
