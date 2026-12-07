"""rulztrainer/app/jobs.py and fleet.py: the job state and the Fleet both UIs share, and webui's old global names
(_proc, _job_dir, JOB_FILE, _FLEET ...) still reading and writing them from outside webui."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer.app import fleet as app_fleet  # noqa: E402
from rulztrainer.app import jobs  # noqa: E402
from rulztrainer.app.jobs import JOB  # noqa: E402


def test_setting_a_webui_name_is_seen_by_JOB_and_by_webuis_own_functions(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "_job_dir", tmp_path)
    assert JOB.job_dir == tmp_path and webui._job_dir == tmp_path
    (tmp_path / "status.json").write_text('{"step": 7}', encoding="utf-8")
    assert webui.read_status() == {"step": 7}  # webui reads JOB too
    JOB.job_dir = None  # and the other way round
    assert webui._job_dir is None and webui.read_status() is None


def test_monkeypatch_undo_restores_JOB():
    before = JOB.job_dir
    mp = pytest.MonkeyPatch()
    mp.setattr(webui, "_job_dir", Path("somewhere"))
    assert JOB.job_dir == Path("somewhere")
    mp.undo()
    assert JOB.job_dir is before and webui._job_dir is before


def test_every_old_name_forwards_and_has_no_stale_global(monkeypatch):
    assert set(jobs.JOB_NAMES) == {"_proc", "_adopted", "_job_dir", "_watched", "_killed_pids", "_start_lock",
                                   "JOB_FILE"}
    for old, field in jobs.JOB_NAMES.items():
        sentinel = object()
        monkeypatch.setattr(webui, old, sentinel)
        assert getattr(JOB, field) is sentinel and getattr(webui, old) is sentinel
        assert old not in vars(webui)  # a bare use left in webui would be a NameError, not a stale value
    assert "_FLEET" not in vars(webui) and "_FLEET_LOCK" not in vars(webui)


def test_webui_code_never_names_an_old_job_global():
    """Since 4.72.0 the job state lives in rulztrainer/app/jobs.py (JOB) and the fleet in app/fleet.py. A change
    written against an older webui.py merges cleanly but breaks at run time: a bare `_proc` read is a NameError, and
    `global _job_dir; _job_dir = ...` writes a stale global nobody else reads. Inside webui.py use JOB.<field>
    (jobs.JOB_NAMES maps the old names) and fleet() / app_fleet.HOLDER."""
    old = set(jobs.JOB_NAMES) | {"_FLEET", "_FLEET_LOCK"}
    tree = ast.parse((ROOT / "webui.py").read_text(encoding="utf-8"))
    found = sorted({(n.lineno, n.id) for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in old}
                   | {(n.lineno, name) for n in ast.walk(tree) if isinstance(n, ast.Global)
                      for name in n.names if name in old}
                   | {(n.lineno, n.arg) for n in ast.walk(tree) if isinstance(n, ast.arg) and n.arg in old})
    assert not found, f"webui.py uses old job globals (line, name): {found}; use JOB.<field> instead"


def test_running_and_the_pid_follow_JOB(monkeypatch):
    class Live:
        pid = 4242

        def poll(self):
            return None

    monkeypatch.setattr(webui, "_proc", Live())
    monkeypatch.setattr(webui, "_adopted", None)
    assert webui._running() and jobs.running() and webui._job_pid() == jobs.job_pid() == 4242
    webui._proc = None
    assert not webui._running() and not jobs.running() and webui._job_pid() is None


def test_current_reads_again_when_a_start_swaps_the_job_meanwhile(tmp_path):
    """A start swaps the process before the folder (webui.start_job): a reader that sees the folder change during its
    read reads again. (This narrows the race, it does not close it: a whole read between the two stores still pairs
    the new process with the old folder, for one pill tick.)"""
    state = jobs.JobState(job_file=tmp_path / "j.json")
    old, new = tmp_path / "old", tmp_path / "new"

    class Ended:
        def poll(self):
            return 0

    class Starting:
        def poll(self):  # the start finishes while this reader looks at the process
            state.job_dir = new
            return None

    state.proc, state.job_dir = Ended(), old
    assert jobs.current(state) == (old, False)
    state.proc = Starting()  # (folder still the old one, as mid-start)
    assert jobs.current(state) == (new, True)
    state.proc, state.job_dir = None, None
    assert jobs.current(state) == (None, False)


def test_adopted_job_counts_while_its_process_runs(monkeypatch):
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(webui, "_proc", None)
    monkeypatch.setattr(webui, "_adopted", psutil.Process(os.getpid()))
    assert jobs.running() and webui._job_pid() == os.getpid()


def test_job_file_is_still_the_webuis_file():
    assert jobs.ROOT == webui.ROOT
    assert webui.JOB_FILE == JOB.job_file == webui.ROOT / ".webui_job.json"


def test_record_and_read_the_job_file(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "JOB_FILE", tmp_path / "job.json")
    webui._record_job(os.getpid(), tmp_path)
    data = jobs.read_job_file()
    assert data["pid"] == os.getpid() and data["job_dir"] == str(tmp_path.resolve())
    assert set(data) == {"pid", "create_time", "job_dir"}  # the same format as before
    (tmp_path / "job.json").write_text("[1, 2]", encoding="utf-8")
    assert jobs.read_job_file() is None


def test_read_status_of_a_folder(tmp_path):
    assert jobs.read_status(None) is None and jobs.read_status(tmp_path) is None
    (tmp_path / "status.json").write_text('{"step": ', encoding="utf-8")  # torn
    assert jobs.read_status(tmp_path) is None


def test_the_start_lock_is_one_lock():
    assert webui._start_lock is JOB.start_lock
    with webui._start_lock:
        assert JOB.start_lock._is_owned()


def test_the_fleet_singleton_lives_in_the_app_package(monkeypatch):
    assert webui.fleet is app_fleet.fleet
    marker = object()
    monkeypatch.setattr(webui, "_FLEET", marker)
    assert app_fleet.HOLDER.fleet is marker and webui.fleet() is marker
    if webui.vastui is not None:  # the send manager works with the same Fleet
        assert webui.vastui.SERVICES.fleet_getter is app_fleet.fleet


def test_no_module_of_the_app_package_imports_webui():
    for path in sorted((ROOT / "rulztrainer" / "app").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names if not node.module]
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                    "import_module", "__import__"):
                names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            else:
                continue
            assert not any(n == "webui" or n.startswith("webui.") for n in names), f"{path.name} imports webui"


def route_paths(routes) -> list[str]:
    """Every route's path, the routes of included routers too (FastAPI 0.143 keeps those in an _IncludedRouter whose
    own path is empty)."""
    out = []
    for r in routes:
        out.append(getattr(r, "path", "") or "")
        inner = getattr(r, "original_router", None) or getattr(r, "routes", None)
        if inner is not None:
            out += route_paths(getattr(inner, "routes", inner))
    return out


def new_ui_paths(routes) -> list[str]:
    return [p for p in route_paths(routes) if p == "/app" or p.startswith(("/app/", "/api/v1"))]


def test_route_paths_sees_into_included_routers(tmp_path):
    from fastapi import FastAPI

    from rulztrainer.app import api

    app = FastAPI()
    api.mount(app, api.Hooks(job=jobs.JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path),
              dist_dir=tmp_path, names=set())
    assert {"/app", "/api/v1/state", "/api/v1/runs/{run_id}", "/api/v1/live"} <= set(new_ui_paths(app.routes))


def test_importing_webui_mounts_nothing():
    from nicegui import app

    assert not new_ui_paths(app.routes)
    assert getattr(app.state, "rulz_new_ui", None) is None


def test_webui_imported_alone_mounts_nothing_and_forwards(tmp_path):
    """A fresh process (nothing else imported first): webui's import registers no new-UI route, and its names
    forward."""
    code = ("import sys; sys.path.insert(0, %r)\n"
            "import webui\n"
            "from nicegui import app\n"
            "from rulztrainer.app.jobs import JOB\n"
            "def walk(routes):\n"
            "    for r in routes:\n"
            "        yield getattr(r, 'path', '') or ''\n"
            "        inner = getattr(r, 'original_router', None) or getattr(r, 'routes', None)\n"
            "        if inner is not None:\n"
            "            yield from walk(getattr(inner, 'routes', inner))\n"
            "found = [p for p in walk(app.routes) if p == '/app' or p.startswith(('/app/', '/api/v1'))]\n"
            "assert not found, found\n"
            "assert getattr(app.state, 'rulz_new_ui', None) is None\n"
            "webui._job_dir = 'x'\n"
            "assert JOB.job_dir == 'x'\n"
            "print('ok')\n") % str(ROOT)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    out = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), capture_output=True, text=True,
                         timeout=300, env=env)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-2000:]
