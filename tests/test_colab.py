"""Google Colab: the run package made on this PC (rulztrainer/colab.py), the notebook's side (scripts/colab/rulz_colab.py)
with a stand-in trainer, the results brought back, and the new UI's routes (rulztrainer/app/colabroutes.py). Nothing here
reaches Google: "Drive" is a folder."""
import errno
import importlib.util
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulztrainer import colab, hfzip  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

spec = importlib.util.spec_from_file_location("rulz_colab", ROOT / "scripts" / "colab" / "rulz_colab.py")
vm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vm)
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Colab runs Linux (/proc)")


@pytest.fixture(autouse=True)
def own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(colab, "PREFS", tmp_path / "prefs" / "colab.json")
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "prefs" / "zip_passwords.json")
    monkeypatch.setattr(colab, "drive_folders", lambda *a, **k: [])


@pytest.fixture
def pc(tmp_path):
    root = tmp_path / "pc"
    data = root / "datasets" / "anna"
    data.mkdir(parents=True)
    (data / "1.png").write_bytes(b"picture")
    (data / "1.txt").write_text("anna smiling", encoding="utf-8")
    (data / ".rulz_cache").mkdir()
    (data / ".rulz_cache" / "big.pt").write_bytes(b"c" * 1000)
    model = root / "models" / "my model.safetensors"
    model.parent.mkdir()
    model.write_bytes(b"m" * 500)
    drive = tmp_path / "mydrive" / "RulzTrainer"
    drive.mkdir(parents=True)
    return SimpleNamespace(root=root, data=data, model=model, folder=drive, drive=drive.parent)


def settings(pc, **more):
    return {**TrainConfig().to_dict(), "job_name": "anna v1", "datasets": [{"path": str(pc.data)}],
            "output_dir": "output", "steps": 40, "save_every": 10, **more}


def pack(pc, **more):
    return colab.pack(settings(pc, **more), pc.root, pc.folder, version="1.2.3")


# ---------------------------------------------------------------- the package


def test_a_package_holds_the_settings_the_dataset_and_the_own_model_file(pc):
    made = colab.pack(settings(pc, model_arch="krea2", transformer_file=str(pc.model), learning_rate=1e-5), pc.root,
                      pc.folder, {"f0": "include"})
    assert Path(made["path"]) == pc.folder / "runs" / "anna v1.rulzrun.zip"
    with zipfile.ZipFile(made["path"]) as z:
        names = z.namelist()
        (tmp := pc.root / "check.yaml").write_bytes(z.read("config.yaml"))
        assert z.read("datasets/anna/1.png") == b"picture"
    assert not any("rulz_cache" in n for n in names)
    cfg = TrainConfig.load(tmp)
    assert cfg.datasets[0]["path"] == "datasets/anna" and cfg.learning_rate == 1e-5
    assert cfg.transformer_file in names and cfg.transformer_file.startswith("models/sent/")
    assert str(pc.root) not in tmp.read_text(encoding="utf-8")
    assert [p.name for p in (pc.folder / "runs").iterdir()] == ["anna v1.rulzrun.zip"]


def test_a_taken_name_gets_the_next_free_one(pc):
    assert pack(pc)["job"] == "anna v1"
    assert pack(pc)["job"] == "anna v1_001"
    (pc.root / "output" / "anna v1_002").mkdir(parents=True)
    assert pack(pc)["job"] == "anna v1_003"


def test_a_cancelled_or_refused_package_leaves_nothing(pc):
    with pytest.raises(colab.Cancelled):
        colab.pack(settings(pc), pc.root, pc.folder, cancel=lambda: True)
    assert list((pc.folder / "runs").iterdir()) == []
    with pytest.raises(colab.ColabError, match="missing dataset folder"):
        colab.pack(settings(pc, datasets=[{"path": "datasets/gone"}]), pc.root, pc.folder)
    with pytest.raises(colab.ColabError, match="cannot be a folder name"):
        colab.pack(settings(pc, job_name="a/b"), pc.root, pc.folder)


def test_a_hugging_face_zip_is_named_not_packed_and_no_password_goes_along(pc):
    source = {"repo_type": "dataset", "repo_id": "me/d", "path": "anna.zip", "revision": "main", "link": "x",
              "size": 10, "sha256": "a" * 64, "commit": "b" * 40}
    hfzip._save_sources(pc.root / "datasets", {"private": source})
    hfzip._save_passwords({hfzip.password_key("dataset", "me/d", "anna.zip"): "hunter22"})
    folder = pc.root / "datasets" / "private"
    folder.mkdir()
    made = pack(pc, datasets=[{"path": str(folder)}])
    blob = Path(made["path"]).read_bytes()
    assert b"hunter22" not in blob
    with zipfile.ZipFile(made["path"]) as z:
        info = json.loads(z.read("run.json"))
        assert z.namelist() == ["run.json", "config.yaml"]
    assert info["zips"][0]["name"] == "private" and info["zips"][0]["commit"] == "b" * 40


def test_a_model_link_stays_a_link_without_its_token(pc):
    link = "https://civitai.com/api/download/models/123?token=SECRETSECRET"
    p = colab.plan(settings(pc, model_arch="krea2", model_source="files", transformer_link=link), pc.root)
    assert "SECRET" not in json.dumps(p.config, default=str)
    assert "civitai.com" in p.config["transformer_link"]


def test_what_cannot_go_on_after_a_cut_is_said(pc):
    for more, ok in (({}, True), ({"save_state": False}, False), ({"race": True}, False), ({"finetune": True}, False)):
        config = settings(pc, **more)
        assert colab.resumable(config) is ok
        assert bool([w for w in colab.warnings(config, SimpleNamespace(total_bytes=0)) if "starts again" in w]) is not ok


def test_folders_that_cannot_be_used(pc, tmp_path):
    for text in ("", "relative/x", "\\\\host\\share", str(pc.model), str(tmp_path / "no" / "such")):
        with pytest.raises(colab.ColabError):
            colab.check_folder(text)
    assert colab.check_folder(str(tmp_path / "new")) == tmp_path / "new"


# ---------------------------------------------------------------- on Colab


TRAINER = '''
import json, os, sys, time
from pathlib import Path
args = sys.argv
cfg = Path(args[args.index("--config") + 1]); job = cfg.parent
resume = json.loads(args[args.index("--set") + 1].split("=", 1)[1]) if "--set" in args else ""
step = int(Path(resume).name[6:]) if resume else 0
assert not resume or (Path(resume) / "train_state.pt").is_file()
def status(**k): (job / "status.json").write_text(json.dumps({"stage": "training", "step": step, "total": 40, **k}))
def save():
    d = job / f"state_{step:06d}"; d.mkdir(exist_ok=True)
    (d / "lora.safetensors").write_text(f"lora {step}"); (d / "train_state.pt").write_text(f"state {step}")
    (job / f"x_{step:06d}.safetensors").write_text(str(step))
    for old in job.glob("state_*"):
        if old != d:
            for f in old.iterdir(): f.unlink()
            old.rmdir()
with open(job / "ran.txt", "a") as f: f.write(f"from {step}\\n")
MODE = Path("mode").read_text() if Path("mode").exists() else ""
while step < 40:
    step += 10; status(); save(); time.sleep(0.05)
    if MODE == "die" and step == 20: os._exit(9)
    if MODE == "fail" and step == 20:
        status(stage="error", error="ValueError: out of luck", done=True); print("trace here"); sys.exit(1)
    if MODE == "slow": time.sleep(0.4)
    if (job / "STOP").exists():
        with open(job / "train.log", "a") as f: f.write(f"Stop requested at step {step}\\n")
        break
(job / "x.safetensors").write_text("final"); status(stage="finished", done=True)
'''


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """A Colab machine: the trainer's folder with a stand-in rulztrainer.train; new() is a fresh machine."""
    monkeypatch.setattr(vm, "LOOK_EVERY", 0.02)
    monkeypatch.setattr(vm, "SETTLED", 0.0)
    monkeypatch.setattr(vm, "OLD_STATE_KEPT", 0.0)
    cwd = os.getcwd()
    state = SimpleNamespace(n=0, root=None)

    def new(mode=""):
        state.n += 1
        state.root = tmp_path / f"vm{state.n}"
        (state.root / "rulztrainer").mkdir(parents=True)
        (state.root / "rulztrainer" / "__init__.py").write_text("")
        (state.root / "rulztrainer" / "train.py").write_text(TRAINER)
        (state.root / "mode").write_text(mode)
        return state.root

    state.new = new
    yield state
    os.chdir(cwd)


def saved(pc, job="anna v1"):
    return pc.folder / "output" / job


@linux
def test_a_run_trains_and_lands_on_drive_and_then_on_this_pc(pc, cloud):
    pack(pc)
    out = vm.train(pc.drive, root=cloud.new())
    assert out["state"] == "done" and out["saved"]
    assert (saved(pc) / "x.safetensors").read_text() == "final"
    assert (saved(pc) / "config.yaml").is_file()
    assert [p.name for p in saved(pc).glob("state_*")] == ["state_000040"]
    assert not list(saved(pc).rglob("*.part"))
    row, = colab.results(pc.folder, pc.root / "output")
    assert (row["job"], row["state"], row["step"], row["here"]) == ("anna v1", "done", 40, False)
    dest = colab.bring_back(pc.folder, "anna v1", pc.root / "output")
    assert (dest / "x.safetensors").read_text() == "final" and (dest / "state_000040" / "train_state.pt").is_file()
    assert colab.results(pc.folder, pc.root / "output")[0]["here"]
    # run again: it is done, nothing trains
    again = vm.train(pc.drive, root=cloud.new())
    assert again["state"] == "done" and not (cloud.root / "output").exists()


@linux
def test_a_session_that_died_goes_on_from_the_newest_state_on_a_new_machine(pc, cloud, capsys):
    pack(pc)
    first = vm.train(pc.drive, root=cloud.new("die"))
    assert first["state"] == "failed" and (saved(pc) / "state_000020").is_dir()
    second = vm.train(pc.drive, root=cloud.new())
    assert second["state"] == "done"
    assert (saved(pc) / "ran.txt").read_text() == "from 0\nfrom 20\n"
    assert "Going on from step 20" in capsys.readouterr().out
    assert [p.name for p in saved(pc).glob("state_*")] == ["state_000040"]
    assert (saved(pc) / "x_000010.safetensors").is_file()


@linux
def test_a_half_copied_state_is_not_resumed(pc, cloud):
    pack(pc)
    vm.train(pc.drive, root=cloud.new("die"))
    half = saved(pc) / "state_000030"
    half.mkdir()
    (half / "lora.safetensors").write_text("x")
    vm.train(pc.drive, root=cloud.new())
    assert (saved(pc) / "ran.txt").read_text() == "from 0\nfrom 20\n"


@linux
def test_a_failed_run_says_why(pc, cloud, capsys):
    pack(pc)
    assert vm.train(pc.drive, root=cloud.new("fail"))["state"] == "failed"
    said = capsys.readouterr().out
    assert "out of luck" in said and "trace here" in said
    assert colab.results(pc.folder, pc.root / "output")[0]["state"] == "error"


@linux
def test_stopping_the_cell_saves_and_a_second_run_goes_on(pc, cloud, monkeypatch):
    pack(pc)
    real, count = vm.status_line, [0]

    def once(st):
        count[0] += 1
        if count[0] == 1:
            raise KeyboardInterrupt
        return real(st)
    monkeypatch.setattr(vm, "status_line", once)
    root = cloud.new("slow")
    out = vm.train(pc.drive, root=root)
    assert out["state"] == "stopped" and out["saved"]
    (root / "mode").write_text("")
    assert vm.train(pc.drive, root=root)["state"] == "done"
    ran = (saved(pc) / "ran.txt").read_text().splitlines()
    assert len(ran) == 2 and ran[1] != "from 0"


@linux
def test_a_cell_run_again_follows_the_trainer_that_still_goes(pc, cloud, monkeypatch):
    pack(pc)

    def leave(*a):
        raise KeyboardInterrupt
    root = cloud.new("slow")
    with monkeypatch.context() as m:
        m.setattr(vm, "follow", leave)
        with pytest.raises(KeyboardInterrupt):
            vm.train(pc.drive, root=root)
    assert vm.running(root)["job"] == "anna v1"
    assert vm.train(pc.drive, root=root)["state"] == "done"
    assert (saved(pc) / "ran.txt").read_text() == "from 0\n"


@linux
def test_another_run_of_the_same_name_on_drive_is_kept(pc, cloud):
    pack(pc)
    other = saved(pc)
    other.mkdir(parents=True)
    (other / "mine.safetensors").write_text("keep me")
    assert vm.train(pc.drive, root=cloud.new())["state"] == "done"
    kept, = (pc.folder / "output").glob("anna v1_replaced_*")
    assert (kept / "mine.safetensors").read_text() == "keep me"


def test_a_full_drive_does_not_end_the_copying(tmp_path, monkeypatch):
    local, drive = tmp_path / "l", tmp_path / "d"
    (local / "state_000010").mkdir(parents=True)
    (local / "train.log").write_text("log")
    (local / "big.safetensors").write_text("x" * 100)
    m = vm.Mirror(local, drive, {"id": "a" * 32, "job": "j"})
    real, full = vm.copy_file, [True]

    def copy(src, dest):
        if full[0] and src.name == "big.safetensors":
            raise OSError(errno.ENOSPC, "No space left on device")
        real(src, dest)
    monkeypatch.setattr(vm, "copy_file", copy)
    assert m.sync(final=True) is False and m.problem == "Google Drive is full"
    assert (drive / "train.log").is_file() and not (drive / "state_000010").exists()
    full[0] = False
    assert m.sync(final=True) and (drive / "big.safetensors").is_file()
    (local / "big.safetensors").unlink()  # a rolling checkpoint the trainer deleted
    assert m.sync(final=True) and not (drive / "big.safetensors").exists()


def test_an_old_state_stays_until_a_newer_whole_one_is_on_drive(tmp_path, monkeypatch):
    monkeypatch.setattr(vm, "OLD_STATE_KEPT", 600.0)
    local, drive = tmp_path / "l", tmp_path / "d"

    def state(n, whole=True):
        (local / f"state_{n:06d}").mkdir(parents=True)
        (local / f"state_{n:06d}" / "lora.safetensors").write_text("l")
        if whole:
            (local / f"state_{n:06d}" / "train_state.pt").write_text("s")
    m = vm.Mirror(local, drive, {"id": "a" * 32, "job": "j"})
    state(10)
    m.sync(final=True)
    shutil.rmtree(local / "state_000010")
    state(20, whole=False)
    m.sync(final=True)
    assert [p.name for p in drive.glob("state_*")] == ["state_000010"]
    (local / "state_000020" / "train_state.pt").write_text("s")
    m.sync(final=True)  # (the mount may still be uploading the new one)
    assert sorted(p.name for p in drive.glob("state_*")) == ["state_000010", "state_000020"]
    m.whole["state_000020"] -= 601
    m.sync()
    assert [p.name for p in drive.glob("state_*")] == ["state_000020"]


def test_a_finished_status_reaches_drive_last_and_only_with_all_the_rest(tmp_path, monkeypatch):
    local, drive = tmp_path / "l", tmp_path / "d"
    local.mkdir()
    (local / "status.json").write_text(json.dumps({"done": True, "stage": "finished"}))
    (local / "x.safetensors").write_text("final")
    m = vm.Mirror(local, drive, {"id": "a" * 32, "job": "j"})
    monkeypatch.setattr(vm, "SETTLED", 0.0)
    m.sync()  # (a round while the trainer still runs)
    assert not (drive / "status.json").exists()
    real = vm.copy_file

    def full(*a):
        raise OSError(errno.ENOSPC, "full")
    monkeypatch.setattr(vm, "copy_file", full)
    (local / "y.safetensors").write_text("more")
    assert not m.sync(final=True) and not (drive / "status.json").exists()
    monkeypatch.setattr(vm, "copy_file", real)
    assert m.sync(final=True) and (drive / "status.json").is_file()


def test_the_status_and_the_logs_are_copied_while_they_are_written(tmp_path):
    local, drive = tmp_path / "l", tmp_path / "d"
    local.mkdir()
    for name in ("status.json", "train.log", "x.safetensors"):
        (local / name).write_text("{}")
    assert vm.Mirror(local, drive, {"id": "a" * 32, "job": "j"}).sync()
    assert (drive / "status.json").is_file() and (drive / "train.log").is_file()
    assert not (drive / "x.safetensors").exists()  # (written this moment: the next round)


@linux
def test_a_drive_that_was_full_at_the_end_gets_the_rest_when_the_cell_is_run_again(pc, cloud, monkeypatch):
    pack(pc)
    root, real, full = cloud.new(), vm.copy_file, [True]

    def copy(src, dest):
        if full[0] and src.name == "x.safetensors":
            raise OSError(errno.ENOSPC, "full")
        real(src, dest)
    monkeypatch.setattr(vm, "copy_file", copy)
    assert vm.train(pc.drive, root=root)["saved"] is False
    again = vm.train(pc.drive, root=root)
    assert again["saved"] is False and (root / "output" / "anna v1" / "x.safetensors").is_file()
    full[0] = False
    assert vm.train(pc.drive, root=root) == {**again, "state": "done", "saved": True}
    assert (saved(pc) / "x.safetensors").read_text() == "final"
    assert (saved(pc) / "ran.txt").read_text() == "from 0\n"  # nothing trained again


@linux
def test_a_newer_package_does_not_leave_the_last_run_behind_on_this_machine(pc, cloud, monkeypatch):
    pack(pc)
    root, real = cloud.new(), vm.copy_file

    def full(src, dest):
        if src.name == "x.safetensors":
            raise OSError(errno.ENOSPC, "full")
        real(src, dest)
    monkeypatch.setattr(vm, "copy_file", full)
    assert not vm.train(pc.drive, root=root)["saved"]
    colab.pack(settings(pc, job_name="berta"), pc.root, pc.folder)
    assert vm.train(pc.drive, root=root) == {"job": "anna v1", "state": "failed", "saved": False,
                                             "folder": str(saved(pc)), "running": False}
    monkeypatch.setattr(vm, "copy_file", real)
    out = vm.train(pc.drive, "berta", root=root)
    assert (out["job"], out["state"]) == ("berta", "done")
    assert (saved(pc) / "x.safetensors").read_text() == "final" and (saved(pc, "berta") / "x.safetensors").is_file()


def test_an_io_error_of_the_mount_does_not_end_the_copying(tmp_path, monkeypatch):
    local = tmp_path / "l"
    local.mkdir()
    (local / "train.log").write_text("x")
    m = vm.Mirror(local, tmp_path / "d", {"id": "a" * 32, "job": "j"})

    def broken(files):
        raise OSError(errno.EIO, "Input/output error")
    with monkeypatch.context() as mp:
        mp.setattr(m, "_tidy", broken)
        assert not m.sync() and "Input/output" in m.problem
    assert m.sync()


@linux
def test_a_cut_id_file_does_not_make_the_run_start_again(pc, cloud):
    pack(pc)
    vm.train(pc.drive, root=cloud.new("die"))
    (saved(pc) / colab.ID_FILE).write_text("")
    assert vm.train(pc.drive, root=cloud.new())["state"] == "done"
    assert (saved(pc) / "ran.txt").read_text() == "from 0\nfrom 20\n"
    assert not list((pc.folder / "output").glob("*_replaced_*"))


def test_a_races_files_on_this_machine_are_copied_whatever_step_drive_names(pc, tmp_path):
    package = Path(pack(pc, race=True)["path"])
    with zipfile.ZipFile(package) as z:
        info = json.loads(z.read("run.json"))
    here, there = tmp_path / "vm" / "anna v1", saved(pc)
    for folder, step in ((here, 50), (there, 200)):
        folder.mkdir(parents=True)
        (folder / "status.json").write_text(json.dumps({"step": step, "total": 400}))
        (folder / vm.ID_FILE).write_text(json.dumps({"id": info["id"]}))
    (here / "fast_best.safetensors").write_text("best")
    assert vm.prepare(package, here, there, vm.Mirror(here, there, info), info) is None
    kept, = (pc.folder / "output").glob("anna v1_replaced_*")
    assert (kept / "fast_best.safetensors").read_text() == "best"


def test_a_package_cut_off_while_unpacking_is_unpacked_again(pc, tmp_path, monkeypatch):
    a = Path(pack(pc)["path"])
    (pc.data / "1.txt").write_text("other words", encoding="utf-8")
    b = Path(pack(pc, job_name="b")["path"])
    root = tmp_path / "vm"
    root.mkdir()
    vm.unpack(a, root)

    def cut(*args):
        raise KeyboardInterrupt
    with monkeypatch.context() as mp, pytest.raises(KeyboardInterrupt):
        mp.setattr(vm.shutil, "copyfileobj", cut)
        vm.unpack(b, root)
    vm.unpack(a, root)
    assert (root / "datasets" / "anna" / "1.txt").read_text() == "anna smiling"


@linux
def test_a_trainer_that_just_started_is_alive_and_an_ended_one_is_not():
    import subprocess

    for _ in range(100):
        p = subprocess.Popen([sys.executable, "-S", "-c", "input()", "rulztrainer.train"], stdin=subprocess.PIPE)
        assert vm.alive(p.pid)
        p.kill()
        p.stdin.close()
        end = time.time() + 10
        while vm.alive(p.pid) and time.time() < end:
            time.sleep(0.002)
        assert not vm.alive(p.pid)


@linux
def test_a_stop_while_the_trainer_loads_is_not_lost(pc, cloud, monkeypatch):
    pack(pc)
    root = cloud.new("slow")
    py = root / "rulztrainer" / "train.py"
    py.write_text("import time; time.sleep(0.6)\n" + TRAINER.replace(
        "def status(**k)", "(job / 'STOP').unlink(missing_ok=True)\ndef status(**k)", 1))
    real, count = vm.status_line, [0]

    def once(st):
        count[0] += 1
        if count[0] == 1:
            raise KeyboardInterrupt
        return real(st)
    monkeypatch.setattr(vm, "status_line", once)
    out = vm.train(pc.drive, root=root)
    assert out["state"] == "stopped" and not out["running"]


def test_drive_that_is_not_connected_is_said(tmp_path):
    with pytest.raises(vm.Problem, match="Run cell 1 again"):
        vm.train(tmp_path / "gone", root=tmp_path)


@pytest.mark.parametrize("name", ["../evil", "/etc/x", "datasets/../../x", "webui.py", "models/x/y",
                                  pytest.param("datasets\\a\\b", marks=linux)])  # (Windows' zipfile turns \\ into /)
def test_a_package_cannot_write_outside_its_folders(tmp_path, name):
    package = tmp_path / "p.rulzrun.zip"
    with zipfile.ZipFile(package, "w") as z:
        z.writestr("run.json", json.dumps({"format": 1, "id": "a" * 32, "job": "j"}))
        z.writestr("config.yaml", "a: 1")
        z.writestr(name, "x")
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(vm.Problem, match="does not belong"):
        vm.unpack(package, root)
    assert list(root.iterdir()) == []


def test_wrong_packages_are_refused_in_words(tmp_path):
    with pytest.raises(vm.Problem, match="No run was found"):
        vm.pick_package(tmp_path)
    (tmp_path / "runs").mkdir()
    bad = tmp_path / "runs" / "a.rulzrun.zip"
    bad.write_bytes(b"half")
    with pytest.raises(vm.Problem, match="has not finished uploading"):
        vm.unpack(vm.pick_package(tmp_path, "a"), tmp_path)
    with pytest.raises(vm.Problem, match="no run called b"):
        vm.pick_package(tmp_path, "b")
    for info, words in (({"format": 2, "id": "a" * 32, "job": "j"}, "newer"),
                        ({"format": 1, "id": "a" * 32, "job": "../j"}, "not a run")):
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("run.json", json.dumps(info))
            z.writestr("config.yaml", "")
        with pytest.raises(vm.Problem, match=words):
            vm.unpack(bad, tmp_path)


def test_a_zip_dataset_is_fetched_at_its_commit_and_the_password_is_forgotten(tmp_path, monkeypatch):
    sha, links = "a" * 64, []

    def add(link, name, password, root=None, check=True):
        links.append((link, password))
        hfzip._save_passwords({"k": password})
        return {"sha256": sha}

    def fetch(name, root=None, progress=None):
        (root / name).mkdir(parents=True)
        (root / name / hfzip.UPLOAD_MARK).write_text(f"hfzip:{sha}")
    monkeypatch.setattr(hfzip, "add_source", add)
    monkeypatch.setattr(hfzip, "fetch_here", fetch)
    info = {"zips": [{"name": "z", "repo_type": "dataset", "repo_id": "me/d", "path": "z.zip", "commit": "c" * 40,
                      "sha256": sha, "size": 3}]}
    (tmp_path / "datasets").mkdir()
    vm.fetch_zips(info, tmp_path, "pw")
    vm.fetch_zips(info, tmp_path, "pw")  # there already
    assert len(links) == 1 and "c" * 40 in links[0][0] and links[0][1] == "pw"
    assert not hfzip.PASSWORDS.exists()
    info["zips"][0]["sha256"] = "d" * 64
    with pytest.raises(vm.Problem, match="not the one"):
        vm.fetch_zips(info, tmp_path, "pw")


def zip_row(name):
    return {"name": name, "repo_type": "dataset", "repo_id": "me/d", "path": "z.zip", "commit": "c" * 40,
            "sha256": "a" * 64, "size": 3}


BAD_NAMES = ["..", ".", "../..", "../outside", "a/b", "a/../../outside", "a\\b", "..\\outside", "/outside", "C:",
             "C:\\outside", "C:outside", "", "a\nb", None, 5, ["a"], {"a": 1}]


@pytest.fixture()
def deletions(tmp_path, monkeypatch):
    """A machine with a dataset, a folder beside the datasets, and nothing allowed to be deleted or downloaded."""
    root, calls = tmp_path / "vm", []
    for folder in (root / "datasets" / "good", root / "outside"):
        folder.mkdir(parents=True)
        (folder / "keep.txt").write_text("x")
    monkeypatch.setattr(vm.shutil, "rmtree", lambda *a, **k: calls.append(("rmtree", a)))
    for name in ("add_source", "remove_source", "fetch_here"):
        monkeypatch.setattr(hfzip, name, lambda *a, _n=name, **k: calls.append((_n, a)))
    return SimpleNamespace(root=root, calls=calls)


@pytest.mark.parametrize("name", BAD_NAMES, ids=repr)
def test_a_zip_datasets_name_cannot_lead_to_another_folder(deletions, name):
    absolute = str(deletions.root / "outside")
    for bad in (name, absolute):
        with pytest.raises(vm.Problem, match="not a plain folder name"):
            vm.fetch_zips({"zips": [zip_row("good"), zip_row(bad)]}, deletions.root)  # the good one is not begun either
    assert deletions.calls == []


@pytest.mark.parametrize("name", BAD_NAMES, ids=repr)
def test_a_package_with_a_bad_name_in_run_json_is_not_unpacked(deletions, tmp_path, name):
    good = {"format": 1, "id": "0" * 32, "job": "j"}
    for i, more in enumerate(({"zips": [zip_row(name)]}, {"job": name})):
        path = tmp_path / f"{i}{vm.SUFFIX}"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("run.json", json.dumps({**good, **more}))
            z.writestr("config.yaml", "")
            z.writestr("datasets/good/new.txt", "x")
        with pytest.raises(vm.Problem):
            vm.unpack(path, deletions.root)
    assert deletions.calls == [] and not (deletions.root / "datasets" / "good" / "new.txt").exists()


@pytest.mark.parametrize("zips", ["x", {"a": 1}, ["x"], [{"name": "good"}], [{**zip_row("good"), "path": 5}]], ids=repr)
def test_a_damaged_list_of_zip_datasets_is_refused_in_words(deletions, zips):
    with pytest.raises(vm.Problem):
        vm.fetch_zips({"zips": zips}, deletions.root)
    assert deletions.calls == []


def test_a_dataset_folder_that_links_elsewhere_is_refused(deletions):
    try:
        (deletions.root / "datasets" / "link").symlink_to(deletions.root / "outside", target_is_directory=True)
    except OSError:
        pytest.skip("this machine may not make links")
    with pytest.raises(vm.Problem, match="leads out of"):
        vm.fetch_zips({"zips": [zip_row("good"), zip_row("link")]}, deletions.root)
    assert deletions.calls == []


@pytest.mark.parametrize("name", ["good", "Anna v1", "my.set-2", "..dots", "caf\u00e9"])
def test_ordinary_dataset_names_are_accepted(name):
    assert vm.plain_name(name) and vm.zip_rows({"zips": [zip_row(name)]})


def test_the_two_sides_agree(tmp_path):
    for name in ("FORMAT", "SUFFIX", "FOLDER", "ID_FILE"):
        assert getattr(colab, name) == getattr(vm, name), name


def test_the_notebook_is_whole_and_where_the_link_says():
    path = ROOT / "scripts" / "colab" / "RulzTrainer_Colab.ipynb"
    assert colab.NOTEBOOK.endswith("/apps/RulzTrainer/" + path.relative_to(ROOT).as_posix())
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 4 and all(not c["outputs"] for c in nb["cells"] if c["cell_type"] == "code")
    for text in code:
        if not text.startswith("%%bash\n"):  # (a cell magic is only one on the first line)
            assert "%%" not in text
            compile(text, "cell", "exec")
    assert "rulz_colab.train(" in code[2]
    # an interrupted cell 3 must not leave an earlier try's answer for cell 4, which can end the session
    assert code[2].index('RESULT = {"state"') < code[2].index("try:")
    said = []
    drive = SimpleNamespace(flush_and_unmount=lambda: said.append("flush"))
    for result, flushed in ((None, 0), ({"state": "stopped", "saved": False, "running": False}, 0),
                            ({"state": "stopped", "saved": True, "running": True}, 0),
                            ({"state": "stopped", "saved": True, "running": False}, 1),
                            ({"state": "failed", "saved": True, "running": False}, 1)):
        said.clear()
        exec(compile(code[3], "cell", "exec"), {"RESULT": result, "drive": drive, "RELEASE_GPU_WHEN_DONE": False})
        assert len(said) == flushed, result


# ---------------------------------------------------------------- bringing back


def test_a_run_here_with_the_same_name_is_never_written_over(pc):
    src = saved(pc)
    src.mkdir(parents=True)
    (src / "a.safetensors").write_text("cloud")
    (src / colab.ID_FILE).write_text(json.dumps({"id": "1", "saved": 5}))
    mine = pc.root / "output" / "anna v1"
    mine.mkdir(parents=True)
    (mine / "a.safetensors").write_text("mine")
    assert colab.results(pc.folder, pc.root / "output")[0]["blocked"]
    with pytest.raises(colab.ColabError, match="already called"):
        colab.bring_back(pc.folder, "anna v1", pc.root / "output")
    assert (mine / "a.safetensors").read_text() == "mine"
    with pytest.raises(colab.ColabError, match="no run"):
        colab.bring_back(pc.folder, "../anna v1", pc.root / "output")


def test_a_run_trained_further_here_is_never_written_over(pc):
    src = saved(pc)
    src.mkdir(parents=True)
    for name, text in (("x.safetensors", "500"), ("status.json", "{}"), ("train.log", "a"),
                       (colab.ID_FILE, json.dumps({"id": "1", "saved": 5}))):
        (src / name).write_text(text)
        os.utime(src / name, (1000, 1000))
    dest = colab.bring_back(pc.folder, "anna v1", pc.root / "output")
    colab.bring_back(pc.folder, "anna v1", pc.root / "output")  # untouched: copied again without a word
    (dest / "status.json").unlink()  # a run that starts: its status is gone, its log is new
    (dest / "train.log").write_text("continued")
    (dest / "x.safetensors").write_text("1000")
    with pytest.raises(colab.ColabError, match="trained further"):
        colab.bring_back(pc.folder, "anna v1", pc.root / "output")
    assert (dest / "x.safetensors").read_text() == "1000"


def test_only_a_whole_copy_of_what_drive_has_now_counts_as_here(pc):
    src = saved(pc)
    src.mkdir(parents=True)
    (src / "x.safetensors").write_text("x")
    (src / colab.ID_FILE).write_text(json.dumps({"id": "1", "saved": 5}))
    calls = []
    with pytest.raises(colab.Cancelled):
        colab.bring_back(pc.folder, "anna v1", pc.root / "output", cancel=lambda: calls.append(1) or len(calls) > 1)
    row, = colab.results(pc.folder, pc.root / "output")
    assert not row["here"] and not row["blocked"]
    colab.bring_back(pc.folder, "anna v1", pc.root / "output")
    assert colab.results(pc.folder, pc.root / "output")[0]["here"]
    (src / colab.ID_FILE).write_text(json.dumps({"id": "1", "saved": 9}))  # the notebook went on
    assert not colab.results(pc.folder, pc.root / "output")[0]["here"]


def test_a_protected_dataset_that_changed_here_is_refused(pc, monkeypatch):
    monkeypatch.setattr(hfzip, "list_sources", lambda root=None, **k: [
        {"name": "anna", "has_password": True, "changed_here": True, "here": False}])
    p = colab.plan(settings(pc), pc.root)
    assert ["unencrypted" in b["reason"] for b in p.blockers] == [True]
    with pytest.raises(colab.ColabError):
        pack(pc)
    monkeypatch.setattr(hfzip, "list_sources", lambda root=None, **k: [
        {"name": "anna", "has_password": False, "changed_here": True, "here": False}])
    assert not colab.plan(settings(pc), pc.root).blockers


def test_the_body_shape_model_goes_along_or_is_missed_in_words(pc):
    p = colab.plan(settings(pc, body_score="smplx"), pc.root)
    assert any("without body scores" in n for n in p.notes)
    nlf = pc.root / "models" / "nlf" / "nlf_l_multi_0.3.2.torchscript"
    nlf.parent.mkdir()
    nlf.write_bytes(b"nlf")
    with zipfile.ZipFile(pack(pc, body_score="smplx")["path"]) as z:
        assert any(n.endswith("/" + nlf.name) for n in z.namelist())


def test_my_drive_itself_means_its_rulztrainer_folder(pc, monkeypatch):
    monkeypatch.setattr(colab, "drive_folders", lambda *a, **k: [pc.drive])
    assert colab.check_folder(str(pc.drive)) == pc.folder and colab.on_drive(pc.folder)


# ---------------------------------------------------------------- the routes


@pytest.fixture
def app(pc, monkeypatch):
    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    from rulztrainer.app import api, colabroutes, security
    from rulztrainer.app.state import Hooks

    monkeypatch.setattr(security, "LOCAL_ONLY_ROUTES", [])

    def config(ident, rev):
        if (ident, rev) != ("d1", 3):
            return 409, {}
        return 200, (TrainConfig.from_dict(settings(pc)), [], {"mode": pc.mode})
    pc.mode = "one"
    ui = SimpleNamespace(hooks=Hooks(app_root=pc.root), draft=lambda: SimpleNamespace(run_set_config_checked=config))
    web, router = FastAPI(), APIRouter(prefix="/api/v1")
    web.add_exception_handler(security.ApiError, api.api_error_handler)
    task = colab.Task()
    colabroutes.register(router, ui, json_body=api.json_body, no_store=api.NO_STORE, task=task)
    web.include_router(router)
    base = "http://127.0.0.1:7870"
    return SimpleNamespace(here=TestClient(web, base_url=base, client=("127.0.0.1", 5000)),
                           far=TestClient(web, base_url=base, client=("192.168.1.9", 5000)),
                           local=list(security.LOCAL_ONLY_ROUTES), task=task)


def wait(app):
    for _ in range(500):
        view = app.here.get("/api/v1/colab/task").json()
        if view["state"] != "going":
            return view
        time.sleep(0.01)
    raise AssertionError("still going")


def test_preview_pack_results_and_bring_back_over_the_api(app, pc):
    first = app.here.get("/api/v1/colab").json()
    assert first["notebook"] == colab.NOTEBOOK and first["folder"] == str(pc.root / "colab_runs")
    seen = app.here.post("/api/v1/colab/preview", json={"id": "d1", "rev": 3}).json()
    assert seen["can_pack"] and seen["job"] == "anna v1" and seen["datasets"][0]["name"] == "anna"
    assert not (pc.folder / "runs").exists()
    r = app.here.post("/api/v1/colab/pack", json={"id": "d1", "rev": 3, "folder": str(pc.folder)})
    assert r.status_code == 202
    done = wait(app)
    assert done["state"] == "done" and Path(done["path"]).is_file()
    assert app.here.get("/api/v1/colab").json()["folder"] == str(pc.folder)  # remembered
    saved(pc).mkdir(parents=True)
    (saved(pc) / colab.ID_FILE).write_text(json.dumps({"id": "1"}))
    rows = app.here.post("/api/v1/colab/results", json={"folder": str(pc.folder)}).json()["results"]
    assert [x["job"] for x in rows] == ["anna v1"]
    assert app.here.post("/api/v1/colab/bring", json={"folder": str(pc.folder), "job": "../x"}).status_code == 404
    assert app.here.post("/api/v1/colab/bring", json={"folder": str(pc.folder), "job": "anna v1"}).status_code == 202
    assert wait(app)["state"] == "done" and (pc.root / "output" / "anna v1" / colab.ID_FILE).is_file()


def test_what_the_routes_refuse(app, pc):
    post = app.here.post
    assert post("/api/v1/colab/preview", json={"id": "d1", "rev": 2}).status_code == 409
    assert post("/api/v1/colab/pack", json={"id": "d1", "rev": 3, "folder": "x"}).status_code == 409
    assert post("/api/v1/colab/pack", json={"id": "d1", "rev": 3, "folder": str(pc.folder),
                                            "choices": {"f0": "bucket"}}).status_code == 400
    pc.mode = "seeds"
    assert post("/api/v1/colab/preview", json={"id": "d1", "rev": 3}).json()["error"] == "seeds"
    assert len(app.local) == 7
    for method, path in app.local:
        assert app.far.request(method, path, json={}).status_code == 403, path


def test_one_task_at_a_time(pc):
    import threading

    task, gate = colab.Task(), threading.Event()
    assert task.start("pack", "a", lambda p, c: gate.wait(5) and {} or {})
    assert not task.start("bring", "b", lambda p, c: {})
    gate.set()
    for _ in range(500):
        if task.view()["state"] == "done":
            break
        time.sleep(0.01)
    assert task.view()["state"] == "done"


def test_the_classic_page_offers_it_on_this_pc_only():
    page = (ROOT / "webui.py").read_text(encoding="utf-8")
    assert 'if local:  # it reads and writes folders of this PC\n                        ui.button("Google Colab"' in page
    from rulztrainer import colabui

    row = {"job": "a", "state": "unfinished", "step": 5, "total": 40, "here": True}
    assert colabui.result_line(row) == "a: not finished, step 5 of 40, already on this PC"
    assert colabui.blocker_line({"key": "datasets", "path": "x", "reason": "missing dataset folder"}) \
        == "datasets: missing dataset folder (x)"
