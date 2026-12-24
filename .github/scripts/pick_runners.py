"""Which test shards of this Apps run go to the owner's own two Windows runners. Run by the plan job of apps.yml.

GitHub cannot fall back from its own runners to self-hosted ones: a job's runner is fixed when the job is made. So the
plan job looks at the queue first. Up to --queue-limit waiting runs, every job stays on GitHub's runners. Above it, as
many shards as the owner's PC has free places (--slots, less the jobs already sent there) go to the PC, the rest stay.

Only an app's CPU-only tests can go (SHARDS), never a build or a release, and only for main and for pull requests from a branch
of this repository: the repository is public, and a fork's code must not run on the owner's PC.

GITHUB_TOKEN may not list runners, so this cannot see whether the PC is on. Jobs sent to a PC that is off wait there
and keep its places taken, so at most --slots jobs or so get stuck. The way out: cancel the run and re-run its failed
jobs (a re-run always uses GitHub's runners), and set the repository variable LOCAL_RUNNERS to off.

A run that sends jobs uploads an artifact named CLAIM, which is how later runs find it without asking for the jobs of
every queued run. Two plan jobs at the same moment can both see a free place: the extra jobs then wait their turn.

Prints local=["trainer-tests (1)", ...], [] on any doubt or error: the jobs then run on GitHub's runners.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

CLAIM = "local-runner-claim"
LABEL = "self-hosted"
# app id -> its test job in apps.yml, slowest first. clip-tests is left out: its tests play video through Qt, which
# CUDA_VISIBLE_DEVICES does not keep off a GPU. llm-suite-tests is left out: nothing in it hides the GPUs.
SHARDS = {"rulz-trainer": "trainer-tests", "music-trainer": "music-tests", "llm-trainer": "llm-tests"}
MAX_CLAIM_AGE = timedelta(hours=25)  # GitHub drops a job that has waited 24 hours for a runner


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def gh_json(path: str) -> dict:
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True, encoding="utf-8", timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"gh api {path} failed: {out.stderr.strip()[:300]}")
    return json.loads(out.stdout)


def refused(event: str, ref: str, head_repo: str, repo: str, attempt: int, switch: str) -> str:
    """Why this run may not use the owner's PC, or '' when it may."""
    if switch.strip().lower() in ("off", "false", "0", "no"):
        return "the repository variable LOCAL_RUNNERS is off"
    if attempt != 1:
        return "a re-run uses GitHub's runners"
    if event == "push" and ref == "refs/heads/main":
        return ""
    if event == "pull_request":
        return "" if head_repo and head_repo.lower() == repo.lower() else "the pull request comes from a fork"
    return "only main and pull requests may use them, not a release or a run started by hand"


def places_taken(get, repo: str, slots: int, now: datetime) -> int:
    """How many jobs are waiting for or running on the owner's PC, counted up to `slots`."""
    taken = 0
    seen = set()
    for art in get(f"repos/{repo}/actions/artifacts?name={CLAIM}&per_page=100")["artifacts"]:
        run = (art.get("workflow_run") or {}).get("id")
        made = datetime.fromisoformat(art["created_at"].replace("Z", "+00:00"))
        if not run or run in seen or now - made > MAX_CLAIM_AGE:
            continue
        seen.add(run)
        jobs = get(f"repos/{repo}/actions/runs/{run}/jobs?filter=all&per_page=100")["jobs"]
        local = [j for j in jobs if LABEL in (j.get("labels") or [])]
        if local:
            taken += sum(j["status"] != "completed" for j in local)
        elif any(j["status"] != "completed" for j in jobs):
            taken = slots  # it has claimed places, and its test jobs are not made yet
        if taken >= slots:
            return slots
    return taken


def pick(get, repo: str, apps: dict[str, int], slots: int, queue_limit: int, now: datetime) -> list[str]:
    names = [f"{job} ({n})" for app, job in SHARDS.items() for n in range(1, apps.get(app, 0) + 1)]
    if not names:
        log("No tests in this run that may use the owner's PC.")
        return []
    waiting = get(f"repos/{repo}/actions/runs?status=queued&per_page=1")["total_count"]
    if waiting <= queue_limit:
        log(f"{waiting} runs are waiting (limit {queue_limit}): everything runs on GitHub's runners.")
        return []
    free = slots - places_taken(get, repo, slots, now)
    log(f"{waiting} runs are waiting (limit {queue_limit}); {free} of the owner's {slots} runners are free.")
    return names[:max(free, 0)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="owner/name")
    ap.add_argument("--event", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--head-repo", default="", help="owner/name a pull request comes from")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--apps", required=True, help='JSON list of the app ids of this run')
    ap.add_argument("--shards", required=True, help='JSON object: app id -> how many shards its tests have')
    ap.add_argument("--switch", default="", help="the repository variable LOCAL_RUNNERS")
    ap.add_argument("--queue-limit", default="", help="the repository variable LOCAL_RUNNERS_QUEUE (default 5)")
    ap.add_argument("--slots", type=int, default=2, help="how many runners the owner has")
    ap.add_argument("--api-json", type=Path, help="test hook: a JSON object of API path -> answer, instead of GitHub")
    args = ap.parse_args(argv)
    local: list[str] = []
    try:
        why = refused(args.event, args.ref, args.head_repo, args.repo, args.attempt, args.switch)
        if why:
            log(f"The owner's runners are not used: {why}.")
        else:
            get = json.loads(args.api_json.read_text(encoding="utf-8")).__getitem__ if args.api_json else gh_json
            shards = json.loads(args.shards)
            apps = {app: int(shards[app]) for app in json.loads(args.apps) if app in SHARDS}
            local = pick(get, args.repo, apps, args.slots, int(args.queue_limit.strip() or 5), datetime.now(timezone.utc))
    except Exception as e:  # never fail the run: GitHub's runners do everything
        log(f"Lookup failed ({type(e).__name__}: {e}): everything runs on GitHub's runners.")
        local = []
    print(f"local={json.dumps(local)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
