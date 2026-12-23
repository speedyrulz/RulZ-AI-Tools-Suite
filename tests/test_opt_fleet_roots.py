"""The past-runs list asks "is this run's folder inside a downloads root?" for every row. The roots are looked up (and
resolved, a system call each on Windows) once per request, not once per row, and the check per run stays as strict:
the folder is resolved and must be strictly inside a resolved root. No vast.ai, no network, no GPU."""
import pathlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_fleet  # noqa: E402
from test_app_fleet_routes import downloaded_run, env, finished_run, get, post  # noqa: E402,F401  (env: a fixture)


def old_run_folder(f, rec):
    """What Fleet.run_folder answered before the roots could be handed in."""
    folder = rec.get("folder")
    if not folder:
        return None
    try:
        return Path(folder).resolve() if f.root_of(folder) is not None else None
    except (OSError, ValueError):
        return None


def resolves(monkeypatch) -> list:
    """The Path.resolve calls from now on (the path each was asked for)."""
    seen: list = []
    real = pathlib.Path.resolve

    def resolve(self, *a, **k):
        seen.append(str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "resolve", resolve)
    return seen


def many_runs(env, n: int) -> list[dict]:
    recs = []
    for i in range(n):
        recs.append(downloaded_run(env, f"run{i}") if i % 2 == 0 else finished_run(env, f"run{i}"))
    return [env.fleet.load_run(r["key"]) for r in recs]


def test_the_past_runs_list_resolves_the_roots_once_not_once_per_row(env, monkeypatch):
    many_runs(env, 10)
    seen = resolves(monkeypatch)
    rows = get(env, "/fleet/runs").json()["runs"]
    assert len(rows) == 10 and all(r["has_files"] for r in rows)
    roots = env.fleet.pull_roots()
    # one resolve per row (the folder) and one per root; before, every row resolved its folder twice and each root again
    assert len(seen) <= 10 + len(roots) + 20
    seen.clear()
    get(env, "/fleet/runs?limit=3")
    assert len(seen) <= 3 + len(roots) + 20


def test_the_remove_plan_resolves_the_roots_once(env, monkeypatch):
    recs = many_runs(env, 6)
    keys = [r["key"] for r in recs if r.get("folder")]
    seen = resolves(monkeypatch)
    plan = post(env, "/fleet/runs/remove-plan", {"keys": keys}, key=False).json()
    assert len(plan["runs"]) == len(keys)
    assert len(seen) <= len(keys) + len(env.fleet.pull_roots()) + 20


def test_the_rows_say_the_same_as_before(env):
    recs = many_runs(env, 4)
    rows = {r["key"]: r for r in get(env, "/fleet/runs").json()["runs"]}
    for rec in recs:
        folder = old_run_folder(env.fleet, rec)
        assert rows[rec["key"]]["has_files"] is bool(folder is not None and folder.is_dir())


def hostile(env, tmp) -> dict:
    """Records that point at places: inside the roots, outside them, at a root itself, at a sibling with the root's name
    as a prefix, and out of it by '..'."""
    roots = env.fleet.pull_roots()
    root = roots[0]
    inside = root / "9" / "job"
    inside.mkdir(parents=True, exist_ok=True)
    outside = tmp / "elsewhere" / "job"
    outside.mkdir(parents=True)
    sibling = root.parent / (root.name + "2") / "job"
    sibling.mkdir(parents=True)
    return {"inside": str(inside), "inside_with_dots": str(root / "9" / ".." / "9" / "job"), "root": str(root),
            "outside": str(outside), "sibling": str(sibling), "escape": str(root / "9" / ".." / ".." / "elsewhere"),
            "missing_inside": str(root / "9" / "gone"), "relative": "job", "empty": "", "none": None}


def test_the_check_per_record_is_as_strict_as_before(env, tmp_path):
    places = hostile(env, tmp_path)
    roots = env.fleet.resolved_roots()
    answers = {}
    for name, folder in places.items():
        rec = {"key": name, "folder": folder}
        old = old_run_folder(env.fleet, rec)
        assert env.fleet.run_folder(rec) == old, name
        assert env.fleet.run_folder(rec, roots) == old, name
        answers[name] = old
    assert answers["inside"] is not None and answers["inside_with_dots"] is not None
    assert answers["missing_inside"] is not None  # (inside a root: the folder need not be there)
    for name in ("root", "outside", "sibling", "escape", "relative", "empty", "none"):
        assert answers[name] is None, name
    assert env.fleet.run_folder({"key": "k"}, roots) is None


def test_a_root_that_cannot_be_resolved_is_skipped_and_the_others_still_count(env, tmp_path, monkeypatch):
    places = hostile(env, tmp_path)
    rec = {"key": "k", "folder": places["inside"]}
    offline = Path(str(tmp_path / "offline_share"))
    real = pathlib.Path.resolve

    def resolve(self, *a, **k):
        if self == offline:
            raise OSError("the share is offline")
        return real(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "resolve", resolve)
    monkeypatch.setattr(env.fleet, "pull_roots", lambda: [offline, *rulz_fleet.Fleet.pull_roots(env.fleet)])
    roots = env.fleet.resolved_roots()
    assert offline not in roots and len(roots) == len(rulz_fleet.Fleet.pull_roots(env.fleet))
    assert env.fleet.run_folder(rec, roots) == old_run_folder(env.fleet, rec) is not None
    assert env.fleet.run_folder(rec) == env.fleet.run_folder(rec, roots)


def test_without_roots_every_call_looks_the_roots_up_again(env, tmp_path, monkeypatch):
    """The delete path (and every other caller that hands no roots) never keeps what it looked up."""
    one, two = tmp_path / "one", tmp_path / "two"
    for p in (one, two):
        (p / "job").mkdir(parents=True)
    rec = {"key": "k", "folder": str(one / "job")}
    monkeypatch.setattr(env.fleet, "pull_roots", lambda: [one])
    assert env.fleet.run_folder(rec) == (one / "job").resolve()
    monkeypatch.setattr(env.fleet, "pull_roots", lambda: [two])
    assert env.fleet.run_folder(rec) is None
    monkeypatch.setattr(env.fleet, "pull_roots", lambda: [one])
    assert env.fleet.run_folder(rec) == (one / "job").resolve()


def test_delete_run_looks_the_roots_up_for_itself(env, monkeypatch):
    first = downloaded_run(env, "one")
    second = downloaded_run(env, "two")
    asked = []
    real = rulz_fleet.Fleet.resolved_roots

    def watching(self):
        asked.append(1)
        return real(self)

    monkeypatch.setattr(rulz_fleet.Fleet, "resolved_roots", watching)
    monkeypatch.setattr(rulz_fleet, "move_to_recycle_bin", lambda path: True)
    env.fleet.delete_run(first["key"])
    n = len(asked)
    assert n >= 1
    env.fleet.delete_run(second["key"])
    assert len(asked) >= 2 * n
