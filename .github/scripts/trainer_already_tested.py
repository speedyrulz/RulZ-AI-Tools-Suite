"""Did main already pass the Trainer test shards for this commit?

A release tag points at the merge commit on main, and the push to main started its own Apps run for that same commit
a few seconds earlier. This asks GitHub for that run, waits while it is still going, and checks that its jobs
`trainer-tests (1)` .. `trainer-tests (N)` all concluded `success`. The answer goes to stdout as workflow outputs:

    passed=true|false
    run_id=<id of the main run, when one was found>
    run_url=<its URL>

It can only turn tests off when the same commit verifiably passed them. Anything else (no run, a failed or cancelled
shard, a main run from before the shards existed, a lookup error, a timeout) gives passed=false, and this script
always exits 0, so it never fails or blocks the tag run. Progress goes to stderr.

    python trainer_already_tested.py --sha <sha> --repo owner/name --shards 4

For a local test, --jobs-json FILE skips GitHub: the file holds the jobs of one completed run (the JSON of
`gh api repos/O/R/actions/runs/ID/jobs`, or just its "jobs" list), and --wait-seconds 0 never waits.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

JOB_NAME = "trainer-tests"
PER_PAGE = 100


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def gh_json(path: str) -> dict:
    """GET one API path through the gh CLI (GH_TOKEN comes from the environment)."""
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True, encoding="utf-8", timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"gh api {path} failed: {out.stderr.strip()[:300]}")
    return json.loads(out.stdout)


def find_runs(repo: str, workflow: str, sha: str) -> list[dict]:
    """Push runs of this workflow on main for this exact commit (a tag run's head_branch is the tag, so it is excluded)."""
    data = gh_json(f"repos/{repo}/actions/workflows/{workflow}/runs?head_sha={sha}&event=push&branch=main&per_page={PER_PAGE}")
    return [r for r in data.get("workflow_runs", []) if r.get("head_sha") == sha and r.get("event") == "push" and r.get("head_branch") == "main"]


def fetch_jobs(repo: str, run_id: int) -> list[dict]:
    """Every job of a run, paged: an all-apps run has far more than 30 jobs."""
    jobs: list[dict] = []
    page = 1
    while True:
        data = gh_json(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page={PER_PAGE}&page={page}")
        batch = data.get("jobs", [])
        jobs.extend(batch)
        if len(batch) < PER_PAGE:
            return jobs
        page += 1


def shards_passed(jobs: list[dict], shards: int) -> bool:
    """True only when jobs named 'trainer-tests (1)' .. '(N)' all exist and each concluded success on one of GitHub's
    runners: a release does not rest on a shard that ran on the owner's own PC (pick_runners.py)."""
    by_name = {j.get("name"): j for j in jobs}
    for n in range(1, shards + 1):
        job = by_name.get(f"{JOB_NAME} ({n})")
        if not job or job.get("conclusion") != "success" or "self-hosted" in (job.get("labels") or []):
            return False
    return True


def check(repo: str, workflow: str, sha: str, shards: int, interval: float, wait_seconds: float, jobs_json: Path | None) -> tuple[bool, dict | None]:
    if jobs_json is not None:
        data = json.loads(jobs_json.read_text(encoding="utf-8"))
        jobs = data["jobs"] if isinstance(data, dict) else data
        return shards_passed(jobs, shards), None
    deadline = time.monotonic() + wait_seconds
    while True:
        runs = find_runs(repo, workflow, sha)
        if not runs:
            log(f"No main push run of {workflow} found for {sha}: the shards run as usual.")
            return False, None
        pending = [r for r in runs if r.get("status") != "completed"]
        for r in runs:
            if r.get("status") == "completed" and shards_passed(fetch_jobs(repo, r["id"]), shards):
                return True, r
        if not pending:
            log("Every main run of this commit has finished, and none passed all the shards.")
            return False, None
        if time.monotonic() >= deadline:
            log(f"Main run {pending[0]['id']} was still going after {wait_seconds:.0f} s: the shards run as usual.")
            return False, None
        log(f"Main run {pending[0]['id']} is still {pending[0].get('status')}; checking again in {interval:.0f} s.")
        time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--repo", required=True, help="owner/name")
    ap.add_argument("--shards", type=int, required=True, help="how many trainer-tests shards a run has")
    ap.add_argument("--workflow", default="apps.yml", help="workflow file name (default apps.yml)")
    ap.add_argument("--interval", type=float, default=30, help="seconds between polls (default 30)")
    ap.add_argument("--wait-seconds", type=float, default=90 * 60, help="give up waiting after this many seconds (default 5400)")
    ap.add_argument("--jobs-json", type=Path, help="test hook: read the jobs of a completed run from this file instead of GitHub")
    args = ap.parse_args(argv)
    passed, run = False, None
    try:
        passed, run = check(args.repo, args.workflow, args.sha, args.shards, args.interval, args.wait_seconds, args.jobs_json)
    except Exception as e:  # never fail or block the run: the shards just run
        log(f"Lookup failed ({type(e).__name__}: {e}): the shards run as usual.")
        passed, run = False, None
    if passed and run:
        log(f"The same commit already passed all {args.shards} shards in run {run['id']}: {run.get('html_url')}")
    print(f"passed={'true' if passed else 'false'}")
    if run:
        print(f"run_id={run['id']}")
        print(f"run_url={run.get('html_url', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
