"""Did this exact app code, ignoring only its version number, already pass its tests?

Renumbering a release (another pull request took the version first) changes nothing a test can see, and yet used to
run an app's whole suite again. A job that passed uploads a tiny artifact whose name holds a fingerprint of what it
tested; this computes the fingerprints of the picked apps and looks those names up. The answer goes to stdout as
workflow outputs:

    skip=["rulz-trainer", ...]                      keys that already passed
    markers={"rulz-trainer": "tested-..."}          the artifact name a passing job uploads, per key

A key is an app id (its test shards and the build job's tests) or one of the Linux/side jobs in SIDE_KEYS. Tests are
only turned off on proof: anything doubtful gives a new fingerprint or no skip, any error gives skip=[], and this
script always exits 0, so it never fails or blocks a run. Progress goes to stderr.

    python tested_before.py --repo owner/name --apps '["hf-manager"]'

--no-skip computes the markers only. --api-json FILE is the test hook: it answers the GitHub API from a
{path: response} file instead of `gh api` (a path that is not in it is a lookup error).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

WORKFLOW = ".github/workflows/apps.yml"
SHIP = ".claude/ship.json"
# What decides how tests run, for every app.
COMMON = [WORKFLOW, ".github/scripts/trainer_*.py", ".github/scripts/tested_before.py", ".gitattributes", ".gitignore"]
# The shared cases several apps' tests read from the repository root.
SHARED = "tests/fixtures"
# Apps whose tests (or build) read another app's folder. A change there must test them again.
# tests/testedBefore.test.ts looks for such paths that are missing here.
DEPENDS = {
    "RulzTrainer": ["apps/RulZ-AI-Trainer-Optimizer"],
    "RulZ-AI-Trainer-Optimizer": ["apps/RulzTrainer"],
    "RulZ-Image-Preparer": ["apps/RulzTrainer/rulztrainer/datacheck.py"],
    "rulz-llm-trainer": ["apps/rulz-llm-suite/src/shared/tools.ts"],
    "rulz-music-trainer": ["apps/RulzTrainer"],
    "rulz-llm-suite": ["apps/rulz-writer-android/src/shared"],
    "rulz-studio-android": ["apps/rulz-studio/src"],
}
SIDE_KEYS = {
    "rulz-trainer": ["trainer-unzip-linux"],
    "model-library": ["model-library-linux"],
    "workflow-to-bucket": ["workflow-to-bucket-ubuntu-latest", "workflow-to-bucket-windows-latest"],
    # One per shard: the build job does not wait for them, so its own marker says nothing about them.
    "coding-agent": ["coding-agent-app-tests-1", "coding-agent-app-tests-2", "coding-agent-app-tests-3"],
}
PLACEHOLDER = "\x00VERSION\x00"
VERSION_CODE = re.compile(r"(\bversionCode(?:\s*=\s*|\s+))\d+")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Repo:
    """The files of one commit, read from git."""

    def __init__(self, root: Path, ref: str = "HEAD") -> None:
        self.root, self.ref = root, ref
        self.all: dict[str, tuple[str, str]] | None = None

    def git(self, *args: str, data: bytes | None = None) -> bytes:
        out = subprocess.run(["git", *args], cwd=self.root, input=data, capture_output=True, timeout=120)
        if out.returncode != 0:
            raise RuntimeError(f"git {args[0]} failed: {out.stderr.decode(errors='replace').strip()[:300]}")
        return out.stdout

    def tree(self, *paths: str) -> dict[str, tuple[str, str]]:
        """path -> (mode, object id) for every file under the given paths."""
        if self.all is None:  # listed once: starting git is slow on Windows
            self.all = {}
            for entry in self.git("ls-tree", "-r", "-z", self.ref).split(b"\0"):
                if entry:
                    meta, path = entry.split(b"\t", 1)
                    mode, _, oid = meta.decode().split()
                    self.all[path.decode("utf-8", "surrogateescape")] = (mode, oid)
        folders = tuple(p.rstrip("/") + "/" for p in paths)
        return {path: value for path, value in self.all.items() if path in paths or path.startswith(folders)}

    def blobs(self, oids: list[str]) -> list[bytes]:
        """The contents of many blobs with one git process."""
        out = self.git("cat-file", "--batch", data="".join(f"{o}\n" for o in oids).encode())
        found, at = [], 0
        for oid in oids:
            end = out.index(b"\n", at)
            header = out[at:end].split()
            if len(header) != 3 or header[1] != b"blob":
                raise RuntimeError(f"git cat-file has no blob {oid}")
            size = int(header[2])
            found.append(out[end + 1:end + 1 + size])
            at = end + 1 + size + 1
        return found


def components(repo: Repo) -> dict[str, dict]:
    """App folder (the X of apps/X) -> its component in ship.json."""
    ship = json.loads(repo.blobs([repo.tree(SHIP)[SHIP][1]])[0])
    found = {}
    for comp in ship["components"]:
        for path in comp.get("paths", []):
            m = re.fullmatch(r"apps/([^/*]+)/\*\*", path)
            if m:
                found[m.group(1)] = comp
    return found


def is_test_file(path: str) -> bool:
    parts = path.split("/")
    return any(p in ("test", "tests") for p in parts[:-1]) or "test" in parts[-1].lower()


def without_version(text: str, specs: list[dict]) -> tuple[str, list[str]]:
    """One version file's text with its version replaced, and the versions found. Raises when a spec does not match."""
    versions: list[str] = []
    json_specs = [s for s in specs if "json" in s]
    if json_specs:
        if len(json_specs) != len(specs):
            raise ValueError("one file has both JSON and regex specs")
        value = json.loads(text)
        for spec in json_specs:
            keys = spec["json"] if isinstance(spec["json"], list) else [spec["json"]]
            node = value
            for key in keys[:-1]:
                node = node[key]
            if not isinstance(node[keys[-1]], str):
                raise ValueError("the version is not a string")
            versions.append(node[keys[-1]])
        # Replaced after all are read: two specs may name the same key.
        for spec in json_specs:
            keys = spec["json"] if isinstance(spec["json"], list) else [spec["json"]]
            node = value
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = PLACEHOLDER
        # Key order is kept: in package.json it can matter.
        return json.dumps(value, separators=(",", ":")), versions
    for spec in specs:
        matches = list(re.finditer(spec["regex"], text, re.MULTILINE))
        if not matches or ("count" in spec and len(matches) != spec["count"]):
            raise ValueError(f"{spec['regex']} matched {len(matches)} times")
        versions.extend(m.group(1) for m in matches)
        for m in reversed(matches):
            text = text[:m.start(1)] + PLACEHOLDER + text[m.end(1):]
    return text, versions


def normalized(repo: Repo, folder: str, comp: dict | None, tree: dict, test_folders: list[str]) -> dict[str, str]:
    """path -> hash of the content without the version, for one app's version files. Empty when in doubt: then the
    version counts like any other change."""
    try:
        files = comp["version"]["files"]
        specs: dict[str, list[dict]] = {}
        for f in files:
            specs.setdefault(f["path"], []).append(f)
        paths = list(specs)
        whole = repo.tree(*paths)
        texts = repo.blobs([whole[p][1] for p in paths])
        versions: set[str] = set()
        found: dict[str, str] = {}
        for path, data in zip(paths, texts):
            text, seen = without_version(data.decode("utf-8"), specs[path])
            versions.update(seen)
            if path.endswith((".gradle", ".gradle.kts")):
                text = VERSION_CODE.sub(lambda m: m.group(1) + PLACEHOLDER, text)
            found[path] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if len(versions) != 1 or not next(iter(versions)):
            log(f"{folder}: the version files disagree ({', '.join(sorted(versions))}), so the version counts.")
            return {}
        # A test that names the version can fail because of a new one.
        literal = re.compile(rb"(?<![\d.])" + re.escape(next(iter(versions)).encode()) + rb"(?!\d|\.\d)")
        tests = []
        for test_folder in test_folders:
            prefix = f"apps/{test_folder}/"
            listed = tree if test_folder == folder else repo.tree(prefix)
            tests += [(p, oid) for p, (_, oid) in listed.items()
                      if p.startswith(prefix) and p not in specs and is_test_file(p[len(prefix):])]
        for (path, _), data in zip(tests, repo.blobs([oid for _, oid in tests])):
            if literal.search(data):
                log(f"{folder}: {path} names the version {next(iter(versions))}, so the version counts.")
                return {}
        return found
    except (KeyError, TypeError, ValueError, IndexError, re.error) as e:
        log(f"{folder}: its version could not be read ({type(e).__name__}: {e}), so the version counts.")
        return {}


def fingerprint(repo: Repo, folder: str, comps: dict[str, dict]) -> str:
    own = repo.tree(f"apps/{folder}")
    if not own:
        raise RuntimeError(f"apps/{folder} has no files")
    if folder not in comps:
        raise RuntimeError(f"apps/{folder} is not a component in {SHIP}")
    depends = DEPENDS.get(folder, [])
    entries = dict(own)
    entries.update(repo.tree(SHARED, *depends))
    everything = repo.tree(".github", ".gitattributes", ".gitignore")
    for path, value in everything.items():
        if any(path == p or ("*" in p and re.fullmatch(re.escape(p).replace(r"\*", "[^/]*"), path)) for p in COMMON):
            entries[path] = value
    ignored = normalized(repo, folder, comps[folder], own, [folder])
    # A dependency's renumber counts no more than the app's own, if neither app's tests name its version.
    for dep in depends:
        other = dep.split("/")[1]
        if dep == f"apps/{other}":
            ignored.update(normalized(repo, other, comps.get(other), repo.tree(dep), [other, folder]))
    total = hashlib.sha256()
    # What ship.json says the version is decides what was left out.
    total.update(json.dumps(comps[folder].get("version"), sort_keys=True).encode())
    for path in sorted(entries):
        mode, oid = entries[path]
        what = f"without-version {ignored[path]}" if path in ignored else f"blob {oid}"
        total.update(f"\n{mode} {what} {path}".encode("utf-8", "surrogateescape"))
    return total.hexdigest()


class Api:
    def __init__(self, answers: Path | None) -> None:
        self.answers = None if answers is None else json.loads(answers.read_text(encoding="utf-8"))

    def get(self, path: str) -> dict:
        """GET one API path through the gh CLI (GH_TOKEN comes from the environment)."""
        if self.answers is not None:
            return self.answers[path]
        out = subprocess.run(["gh", "api", path], capture_output=True, text=True, encoding="utf-8", timeout=60)
        if out.returncode != 0:
            raise RuntimeError(f"gh api {path} failed: {out.stderr.strip()[:300]}")
        return json.loads(out.stdout)


def earlier_run(api: Api, repo: str, name: str) -> str | None:
    """The URL of a run that uploaded this marker and may be believed, or None."""
    data = api.get(f"repos/{repo}/actions/artifacts?name={name}&per_page=100")
    for artifact in data["artifacts"]:
        run = artifact.get("workflow_run") or {}
        # This repository is public: a fork's pull request can upload an artifact of any name.
        if (artifact.get("name") != name or artifact.get("expired") is not False or not run.get("id")
                or not run.get("repository_id") or run.get("head_repository_id") != run.get("repository_id")):
            continue
        found = api.get(f"repos/{repo}/actions/runs/{run['id']}")
        # Another workflow of this repository could upload the name without having run these tests.
        if str(found.get("path", "")).startswith(WORKFLOW):
            return found.get("html_url") or str(run["id"])
    return None


def decide(root: Path, ref: str, repo_name: str, apps: list[str], api: Api, look: bool) -> tuple[list[str], dict[str, str]]:
    repo = Repo(root, ref)
    comps = components(repo)
    folders = {comp["id"]: folder for folder, comp in comps.items()}
    markers: dict[str, str] = {}
    for app in apps:
        try:
            print_ = fingerprint(repo, folders[app], comps)[:32]
        except Exception as e:  # no marker and no skip for this app: its tests run
            log(f"{app}: no fingerprint ({type(e).__name__}: {e}), so its tests run.")
            continue
        for key in [app, *SIDE_KEYS.get(app, [])]:
            markers[key] = f"tested-{key}-{print_}"
    skip: list[str] = []
    if not look:
        log("Not looking for earlier runs: every test runs.")
        return skip, markers
    try:
        for key, name in markers.items():
            url = earlier_run(api, repo_name, name)
            if url:
                skip.append(key)
                line = f"Skipping {key}: the same code (version number aside) already passed in {url}"
                log(line)
                summary = os.environ.get("GITHUB_STEP_SUMMARY")
                if summary:
                    with open(summary, "a", encoding="utf-8") as f:
                        f.write(line + "\n\n")
    except Exception as e:  # never fail or block the run: everything is tested
        log(f"Lookup failed ({type(e).__name__}: {e}): every test runs.")
        skip = []
    return skip, markers


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="", help="owner/name")
    ap.add_argument("--apps", default="[]", help="JSON list of the app ids this run picked")
    ap.add_argument("--ref", default="HEAD", help="commit to fingerprint (default HEAD)")
    ap.add_argument("--root", type=Path, default=Path("."), help="the checkout (default: the current folder)")
    ap.add_argument("--no-skip", action="store_true", help="only compute the markers")
    ap.add_argument("--api-json", type=Path, help="test hook: answer the GitHub API from this file")
    ap.add_argument("--list-depends", action="store_true", help="print the apps that read other apps' folders")
    args = ap.parse_args(argv)
    if args.list_depends:
        print(json.dumps(DEPENDS))
        return 0
    skip: list[str] = []
    markers: dict[str, str] = {}
    try:
        skip, markers = decide(args.root, args.ref, args.repo, json.loads(args.apps), Api(args.api_json), not args.no_skip)
    except Exception as e:  # never fail or block the run: everything is tested
        log(f"Failed ({type(e).__name__}: {e}): every test runs.")
    print(f"skip={json.dumps(skip, separators=(',', ':'))}")
    print(f"markers={json.dumps(markers, separators=(',', ':'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
