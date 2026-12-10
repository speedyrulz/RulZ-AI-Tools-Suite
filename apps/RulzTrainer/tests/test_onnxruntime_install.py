"""One onnxruntime: insightface 1.0 and later pull the CPU build in beside onnxruntime-gpu, the two overwrite each
other's files and face scoring goes off. scripts/fix_onnxruntime.py keeps the GPU build alone after every install,
facesim says what is wrong, and a run that scores likeness against face_refs refuses to start without face scoring."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location("fix_onnxruntime", REPO / "scripts" / "fix_onnxruntime.py")
fix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fix)

PY = "/venv/main/bin/python3"


class Env:
    """A Python with onnxruntime builds installed: the fake installers change `dists`, the import check reads it.
    fail: command prefixes ("uv pip install", "pip install ... ==1.32.0") that exit 1."""

    def __init__(self, dists: dict[str, str], fail=(), broken_gpu: bool = False):
        self.dists = dict(dists)
        self.fail = tuple(fail)
        self.broken_gpu = broken_gpu  # a lone onnxruntime-gpu whose files are damaged (fixed by its reinstall)
        self.calls: list[str] = []

    def find(self, name: str) -> str | None:
        return self.dists.get(name)

    def run(self, cmd, **kwargs):
        line = " ".join(cmd)
        if cmd[1:3] == ["-c", fix.CHECK]:
            self.calls.append("check")
            ok = set(self.dists) == {fix.GPU} and not self.broken_gpu
            return SimpleNamespace(returncode=0 if ok else 1, stdout="CUDAExecutionProvider, CPUExecutionProvider\n",
                                   stderr="" if ok else "Traceback\nImportError: cannot import name "
                                                         "'set_default_logger_callback'\n")
        tool = "uv" if cmd[0].endswith("uv") else "pip"
        self.calls.append(f"{tool} {line.split(' pip ', 1)[1] if tool == 'uv' else line.split(' -m pip ', 1)[1]}")
        if any(self.calls[-1].startswith(f) for f in self.fail):
            return SimpleNamespace(returncode=1)
        if "--dry-run" in cmd:
            return SimpleNamespace(returncode=0)
        packages = [a for a in cmd if a.startswith("onnxruntime")]
        if "uninstall" in cmd:
            for p in packages:
                self.dists.pop(p, None)
        else:
            name, _, version = packages[0].partition("==")
            self.dists[name] = version or "1.33.0"
            self.broken_gpu = False
        return SimpleNamespace(returncode=0)

    def main(self, *args: str) -> int:
        return fix.main(list(args), run=self.run, find=self.find, python=PY)


def test_both_builds_are_replaced_by_the_gpu_build_alone_with_uv(capsys):
    env = Env({"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"})
    assert env.main("--uv", "/usr/local/bin/uv") == 0
    assert env.calls == ["check",
                         f"uv install --python {PY} --no-deps --reinstall --dry-run onnxruntime-gpu==1.32.0",
                         f"uv uninstall --python {PY} onnxruntime onnxruntime-gpu",
                         f"uv install --python {PY} --no-deps --reinstall onnxruntime-gpu==1.32.0",
                         "check"]
    assert env.dists == {"onnxruntime-gpu": "1.32.0"}
    out = capsys.readouterr().out
    assert "the CPU build onnxruntime 1.32.0 is installed beside onnxruntime-gpu 1.32.0" in out
    assert "onnxruntime-gpu 1.32.0 alone (providers: CUDAExecutionProvider, CPUExecutionProvider)" in out


def test_pip_does_it_without_uv_and_when_uv_fails():
    env = Env({"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"})
    assert env.main() == 0
    assert env.calls[1:4] == ["pip install --no-deps --force-reinstall --dry-run onnxruntime-gpu==1.32.0",
                              "pip uninstall -y onnxruntime onnxruntime-gpu",
                              "pip install --no-deps --force-reinstall onnxruntime-gpu==1.32.0"]
    env = Env({"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"}, fail=("uv",))
    assert env.main("--uv", "uv") == 0
    assert [c.split()[:2] for c in env.calls[1:7]] == [["uv", "install"], ["pip", "install"],  # the dry runs
                                                       ["uv", "uninstall"], ["pip", "uninstall"],
                                                       ["uv", "install"], ["pip", "install"]]
    assert env.dists == {"onnxruntime-gpu": "1.32.0"}


def test_any_gpu_build_is_taken_when_the_same_version_cannot_be_had():
    env = Env({"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"},
              fail=(f"uv install --python {PY} --no-deps --reinstall onnxruntime-gpu==",
                    "pip install --no-deps --force-reinstall onnxruntime-gpu=="))
    assert env.main("--uv", "uv") == 0  # (its dry run passed: the index went away after it)
    assert env.calls[-2:] == [f"uv install --python {PY} --no-deps --reinstall onnxruntime-gpu", "check"]
    assert env.dists == {"onnxruntime-gpu": "1.33.0"}
    gone = Env({"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"},  # 1.32.0 no longer on the index
               fail=(f"uv install --python {PY} --no-deps --reinstall --dry-run onnxruntime-gpu==",
                     "pip install --no-deps --force-reinstall --dry-run onnxruntime-gpu=="))
    assert gone.main("--uv", "uv") == 0
    assert gone.calls[3:] == [f"uv install --python {PY} --no-deps --reinstall --dry-run onnxruntime-gpu",
                              f"uv uninstall --python {PY} onnxruntime onnxruntime-gpu",
                              f"uv install --python {PY} --no-deps --reinstall onnxruntime-gpu", "check"]
    assert gone.dists == {"onnxruntime-gpu": "1.33.0"}


def test_a_good_install_and_one_without_the_gpu_build_are_left_alone(capsys):
    env = Env({"onnxruntime-gpu": "1.32.0"})
    assert env.main("--uv", "uv") == 0 and env.calls == ["check"]  # run again after a repair: nothing to do
    assert "onnxruntime-gpu 1.32.0 alone" in capsys.readouterr().out
    for dists in ({"onnxruntime": "1.31.1"}, {}):  # the CPU build alone (CI, a core install), or neither
        env = Env(dists)
        assert env.main("--uv", "uv") == 0 and env.calls == [] and env.dists == dists


def test_a_lone_gpu_build_that_does_not_import_is_installed_again(capsys):
    env = Env({"onnxruntime-gpu": "1.32.0"}, broken_gpu=True)
    assert env.main() == 0
    assert env.calls == ["check", "pip install --no-deps --force-reinstall --dry-run onnxruntime-gpu==1.32.0",
                         "pip uninstall -y onnxruntime-gpu",
                         "pip install --no-deps --force-reinstall onnxruntime-gpu==1.32.0", "check"]
    assert "onnxruntime-gpu 1.32.0 does not import (ImportError: cannot import name" in capsys.readouterr().out


def test_a_repair_that_cannot_be_done_says_so_and_fails(capsys):
    env = Env({"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"}, fail=("uv uninstall", "pip uninstall"))
    assert env.main("--uv", "uv") == 1
    assert env.dists == {"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"}  # nothing installed over it
    out = capsys.readouterr().out
    assert "could not be uninstalled" in out
    assert "still not right: installed onnxruntime, onnxruntime-gpu; import fails: ImportError" in out
    # offline (or no wheel for this Python): the dry runs fail, and a working import is never left with nothing
    env = Env({"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"}, fail=("uv install", "pip install"))
    assert env.main("--uv", "uv") == 1
    assert env.dists == {"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"}
    assert not any("uninstall" in c for c in env.calls)
    assert "cannot be installed now (no package index, or no wheel for this Python): nothing was uninstalled" \
        in capsys.readouterr().out
    # the dry run passed and the install itself failed after the uninstall: said so, and the installers warn
    env = Env({"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"},
              fail=(f"uv install --python {PY} --no-deps --reinstall onnxruntime",
                    "pip install --no-deps --force-reinstall onnxruntime"))
    assert env.main("--uv", "uv") == 1 and env.dists == {}
    out = capsys.readouterr().out
    assert "could not be installed again" in out and "still not right: installed none" in out


def test_an_installer_that_is_missing_counts_as_failed():
    def run(cmd, **kwargs):
        if cmd[1:3] == ["-c", fix.CHECK]:
            return SimpleNamespace(returncode=1, stdout="", stderr="ImportError: x")
        raise FileNotFoundError(cmd[0])

    def no_python(cmd, **kwargs):
        raise OSError("no python")

    assert fix.first_that_works([("uv", ["uv", "pip"]), ("pip", ["py", "-m", "pip"])], run) is False
    assert fix.import_check("py", run) == (False, "ImportError: x")
    assert fix.import_check("py", no_python) == (False, "no python")


def test_installed_reads_the_real_metadata_of_both_builds_apart(tmp_path):
    """The wheels' own folder names (onnxruntime_gpu-*.dist-info): one name never finds the other."""
    for folder, name, version in (("onnxruntime-1.32.0.dist-info", "onnxruntime", "1.32.0"),
                                  ("onnxruntime_gpu-1.31.1.dist-info", "onnxruntime-gpu", "1.31.1")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
                                                    encoding="utf-8")
    assert fix.installed("onnxruntime", [str(tmp_path)]) == "1.32.0"
    assert fix.installed("onnxruntime-gpu", [str(tmp_path)]) == "1.31.1"
    assert fix.installed("onnxruntime_gpu", [str(tmp_path)]) == "1.31.1"
    assert fix.installed("insightface", [str(tmp_path)]) is None


def test_the_script_runs_on_its_own_and_leaves_this_python_alone():
    """As the installers call it, in this test's Python, where it must only report: CI has the CPU build alone, and a
    Python it would change (both builds, or a GPU build that does not import) is skipped, never changed by a test."""
    if fix.installed(fix.GPU) and (fix.installed(fix.CPU) or not fix.import_check(sys.executable)[0]):
        pytest.skip("this Python's onnxruntime needs the repair: the script would change it")
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "fix_onnxruntime.py")], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("onnxruntime: ")


# ---------------------------------------------------------------- facesim: what the message says


def test_face_scoring_names_the_mixed_install_and_its_fix(monkeypatch):
    from rulztrainer import facesim

    monkeypatch.setitem(sys.modules, "insightface", None)  # the import fails, as with both builds installed
    monkeypatch.setattr(facesim, "onnxruntime_builds", lambda: {"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"})
    ok, msg = facesim.available()
    assert not ok and msg.startswith("face scoring needs 'insightface' and 'onnxruntime-gpu' (pip install): ")
    assert "both onnxruntime 1.32.0 (CPU, which insightface asks for) and onnxruntime-gpu 1.32.0 are installed" in msg
    assert "install.sh / install.bat" in msg and "scripts/fix_onnxruntime.py" in msg
    monkeypatch.setattr(facesim, "onnxruntime_builds", lambda: {"onnxruntime-gpu": "1.32.0"})
    ok, msg = facesim.available()
    assert not ok and "both" not in msg


def test_face_scoring_reports_an_import_that_breaks_other_than_importerror(monkeypatch):
    import builtins

    from rulztrainer import facesim

    real = builtins.__import__

    def broken(name, *args, **kwargs):
        if name == "insightface":
            raise OSError("libonnxruntime.so: cannot open shared object file")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken)
    monkeypatch.setattr(facesim, "onnxruntime_builds", lambda: {})
    ok, msg = facesim.available()
    assert not ok and "cannot open shared object file" in msg


def test_onnxruntime_builds_reads_this_python():
    from rulztrainer import facesim

    builds = facesim.onnxruntime_builds()
    assert set(builds) <= {"onnxruntime", "onnxruntime-gpu"} and all(isinstance(v, str) for v in builds.values())


# ---------------------------------------------------------------- the trainer: refuse before the model loads


def _trainer(**cfg):
    from rulztrainer import trainer as T
    from rulztrainer.config import TrainConfig

    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(**cfg)
    return tr


def test_a_run_scoring_face_refs_refuses_to_start_without_face_scoring(monkeypatch):
    from rulztrainer import facesim

    monkeypatch.setattr(facesim, "available", lambda: (False, "face scoring needs 'insightface': cannot import"))
    for scoring in ({"probe_every": 50}, {"sample_prompts": ["a photo of ohwx"]}, {"id_loss_weight": 0.1},
                    {"reward_steps": 10}, {"selftrain": True}):
        with pytest.raises(RuntimeError) as e:
            _trainer(face_refs=["a.png"], **scoring)._check_face_scoring()
        assert "face_refs is set, but face scoring cannot load: face scoring needs 'insightface'" in str(e.value)
        assert "run install.sh or install.bat again" in str(e.value) and "clear face_refs" in str(e.value)


def test_runs_that_do_not_score_faces_start_as_before(monkeypatch):
    from rulztrainer import facesim

    monkeypatch.setattr(facesim, "available", lambda: (False, "face scoring needs 'insightface'"))
    _trainer(face_refs=["a.png"])._check_face_scoring()  # nothing renders or scores: the references go unused
    _trainer(body_refs=["a.png"], probe_every=50)._check_face_scoring()  # body likeness alone
    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    _trainer(face_refs=["a.png"], probe_every=50)._check_face_scoring()


def test_the_check_runs_before_the_model_is_read():
    """In _run: after the settings are final (an edit run turns its probes off first), before _preflight_resume and
    any download."""
    import inspect

    from rulztrainer import runplan
    from rulztrainer import trainer as T

    src = inspect.getsource(T.Trainer._run)  # (edit_run_settings and validate: runplan.first_checks since stage 3b)
    first = inspect.getsource(runplan.first_checks)
    assert first.index("edit_run_settings(cfg)") < first.index("cfg.validate()")
    assert src.index("runplan.first_checks(cfg") < src.index("self._check_face_scoring()") \
        < src.index("self._preflight_resume(cfg)") < src.index("resolve_downloads(cfg")
