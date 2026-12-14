"""Copy to ComfyUI through the trainer's own comfycopy module (helper commands + bridge wrappers), with a fake trainer."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from rulz_optimizer import _proc, bridge

REAL_COMFYCOPY = Path(__file__).resolve().parents[2] / "RulzTrainer" / "rulztrainer" / "comfycopy.py"
WINDOWS = sys.platform.startswith("win")


def make_trainer(tmp_path: Path, with_comfycopy: bool = True) -> bridge.TrainerInstall:
    root = tmp_path / "t"
    (root / "rulztrainer").mkdir(parents=True)
    (root / "rulztrainer" / "__init__.py").write_text('__version__ = "4.14.0"\n', encoding="utf-8")
    (root / "rulztrainer" / "config.py").write_text("", encoding="utf-8")
    if with_comfycopy:
        shutil.copyfile(REAL_COMFYCOPY, root / "rulztrainer" / "comfycopy.py")
    return bridge.TrainerInstall(root, Path(sys.executable), "4.14.0")


def set_folder(inst, folder, subfolders=True):
    (inst.root / ".rulz_settings.json").write_text(
        json.dumps({"comfy_loras": str(folder), "comfy_subfolders": subfolders}), encoding="utf-8")


@pytest.fixture
def src(tmp_path):
    p = tmp_path / "ckpt" / "run_000100.safetensors"
    p.parent.mkdir()
    p.write_bytes(b"lora-bytes-one")
    return p


@pytest.fixture(autouse=True)
def no_launcher(tmp_path, monkeypatch):
    """An empty APPDATA so the real launcher config is never read."""
    appdata = tmp_path / "appdata"
    appdata.mkdir()
    monkeypatch.setenv("APPDATA", str(appdata))
    return appdata


# ---- comfy_target

def test_target_from_trainer_settings(tmp_path, src):
    inst = make_trainer(tmp_path)
    loras = tmp_path / "loras"
    set_folder(inst, loras)
    res = bridge.comfy_target(inst, src, "krea2", "job_best.safetensors")
    assert res["ok"] is True and res["state"] == "new" and res["found_by"] == "trainer"
    assert Path(res["target"]) == loras / "krea2" / "job_best.safetensors"
    assert Path(res["folder"]) == loras and res["note"] == ""


def test_target_subfolders_off(tmp_path, src):
    inst = make_trainer(tmp_path)
    loras = tmp_path / "loras"
    set_folder(inst, loras, subfolders=False)
    res = bridge.comfy_target(inst, src, "krea2", "a.safetensors")
    assert Path(res["target"]) == loras / "a.safetensors"


def test_target_subfolders_on_without_family(tmp_path, src):
    inst = make_trainer(tmp_path)
    loras = tmp_path / "loras"
    set_folder(inst, loras)
    res = bridge.comfy_target(inst, src, "", "a.safetensors")
    assert Path(res["target"]) == loras / "a.safetensors"


@pytest.mark.skipif(not WINDOWS, reason="the launcher profile uses a Windows absolute path")
def test_target_from_launcher_config(tmp_path, src, no_launcher):
    inst = make_trainer(tmp_path)
    comfy = tmp_path / "ComfyUI"
    (comfy / "models" / "loras").mkdir(parents=True)
    cfg = no_launcher / "RulZ ComfyUI Launcher"
    cfg.mkdir()
    (cfg / "config.json").write_text(json.dumps({"profiles": [{"comfy_dir": str(comfy)}]}), encoding="utf-8")
    res = bridge.comfy_target(inst, src, "krea2", "a.safetensors")
    assert res["ok"] is True and res["found_by"] == "launcher" and res["state"] == "new"
    assert Path(res["folder"]) == comfy / "models" / "loras"
    assert Path(res["target"]) == comfy / "models" / "loras" / "krea2" / "a.safetensors"
    assert not (inst.root / ".rulz_settings.json").exists()  # not saved anywhere


@pytest.mark.skipif(not WINDOWS, reason="the launcher profile uses a Windows absolute path")
def test_trainer_settings_win_over_launcher(tmp_path, src, no_launcher):
    inst = make_trainer(tmp_path)
    comfy = tmp_path / "ComfyUI"
    (comfy / "models" / "loras").mkdir(parents=True)
    cfg = no_launcher / "RulZ ComfyUI Launcher"
    cfg.mkdir()
    (cfg / "config.json").write_text(json.dumps({"profiles": [{"comfy_dir": str(comfy)}]}), encoding="utf-8")
    set_folder(inst, tmp_path / "mine")
    res = bridge.comfy_target(inst, src, "krea2", "a.safetensors")
    assert res["found_by"] == "trainer" and Path(res["folder"]) == tmp_path / "mine"


def test_target_no_folder_found(tmp_path, src):
    inst = make_trainer(tmp_path)
    res = bridge.comfy_target(inst, src, "krea2", "a.safetensors")
    assert res["ok"] is False
    assert res["message"].startswith("No ComfyUI folder set. Set it once with Copy to ComfyUI in RulZ AI Trainer")


def test_target_states_new_same_differs(tmp_path, src):
    inst = make_trainer(tmp_path)
    loras = tmp_path / "loras"
    set_folder(inst, loras)
    first = bridge.comfy_target(inst, src, "krea2", "x.safetensors")
    assert first["state"] == "new"
    target = Path(first["target"])
    target.parent.mkdir(parents=True)
    target.write_bytes(b"lora-bytes-one")
    assert bridge.comfy_target(inst, src, "krea2", "x.safetensors")["state"] == "same"
    target.write_bytes(b"other bytes entirely")
    assert bridge.comfy_target(inst, src, "krea2", "x.safetensors")["state"] == "differs"


def test_target_family_note(tmp_path, src):
    inst = make_trainer(tmp_path)
    set_folder(inst, tmp_path / "loras")
    assert "PAN 2" in bridge.comfy_target(inst, src, "pan2", "a.safetensors")["note"]


def test_target_bad_source(tmp_path):
    inst = make_trainer(tmp_path)
    set_folder(inst, tmp_path / "loras")
    missing = tmp_path / "nope.safetensors"
    assert bridge.comfy_target(inst, missing, "krea2", "a.safetensors")["ok"] is False
    wrong = tmp_path / "x.ckpt"
    wrong.write_bytes(b"1")
    assert bridge.comfy_target(inst, wrong, "krea2", "a.safetensors")["ok"] is False
    assert bridge.comfy_copy(inst, missing, str(tmp_path / "t.safetensors"), "new")["ok"] is False


def test_missing_comfycopy_module(tmp_path, src):
    inst = make_trainer(tmp_path, with_comfycopy=False)
    msg = "Copy to ComfyUI needs RulZ AI Trainer 4.14.0 or newer."
    assert bridge.comfy_target(inst, src, "krea2", "a.safetensors") == {"ok": False, "message": msg}
    assert bridge.comfy_copy(inst, src, str(tmp_path / "a.safetensors"), "new") == {"ok": False, "message": msg}


# ---- comfy_copy

def test_copy_new_then_same_then_conflict(tmp_path, src):
    inst = make_trainer(tmp_path)
    target = tmp_path / "loras" / "krea2" / "a.safetensors"
    res = bridge.comfy_copy(inst, src, str(target), "new")
    assert res == {"ok": True, "result": "copied", "target": str(target)}
    assert target.read_bytes() == b"lora-bytes-one"
    assert bridge.comfy_copy(inst, src, str(target), "new")["result"] == "same"
    target.write_bytes(b"different")
    res = bridge.comfy_copy(inst, src, str(target), "new")
    assert res == {"ok": False, "message": "A different file already has that name."}
    assert target.read_bytes() == b"different"


def test_copy_replace(tmp_path, src):
    inst = make_trainer(tmp_path)
    target = tmp_path / "loras" / "a.safetensors"
    target.parent.mkdir()
    target.write_bytes(b"different")
    res = bridge.comfy_copy(inst, src, str(target), "replace")
    assert res["ok"] and res["result"] == "copied"
    assert target.read_bytes() == b"lora-bytes-one"


def test_copy_keep_both_names_underscore_2(tmp_path, src):
    inst = make_trainer(tmp_path)
    target = tmp_path / "loras" / "a.safetensors"
    target.parent.mkdir()
    target.write_bytes(b"different")
    res = bridge.comfy_copy(inst, src, str(target), "keep_both")
    assert res["ok"] and Path(res["target"]) == tmp_path / "loras" / "a_2.safetensors"
    assert target.read_bytes() == b"different"
    assert (tmp_path / "loras" / "a_2.safetensors").read_bytes() == b"lora-bytes-one"
    res = bridge.comfy_copy(inst, src, str(target), "keep_both")
    assert Path(res["target"]).name == "a_3.safetensors"


def test_copy_unknown_mode(tmp_path, src):
    inst = make_trainer(tmp_path)
    assert bridge.comfy_copy(inst, src, str(tmp_path / "a.safetensors"), "bogus")["ok"] is False


def test_copy_oserror_is_a_message(tmp_path, src):
    inst = make_trainer(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    res = bridge.comfy_copy(inst, src, str(blocker / "sub" / "a.safetensors"), "new")
    assert res["ok"] is False and res["message"]


# ---- failures of the helper run itself

def test_helper_timeout_and_garbage(tmp_path, src, monkeypatch):
    inst = make_trainer(tmp_path)
    monkeypatch.setattr(bridge, "_run", lambda args, cwd, timeout: (-1, "Timed out after 900 s."))
    res = bridge.comfy_target(inst, src, "krea2", "a.safetensors")
    assert res["ok"] is False and "too long" in res["message"]
    monkeypatch.setattr(bridge, "_run", lambda args, cwd, timeout: (0, "not json at all"))
    res = bridge.comfy_copy(inst, src, "t", "new")
    assert res["ok"] is False and "no usable answer" in res["message"]
    monkeypatch.setattr(bridge, "_run", lambda args, cwd, timeout: (1, ""))
    assert bridge.comfy_copy(inst, src, "t", "new")["ok"] is False
    monkeypatch.setattr(bridge, "_run", lambda args, cwd, timeout: (-2, "Could not start x: boom"))
    assert "boom" in bridge.comfy_target(inst, src, "k", "a")["message"]


def test_json_line_after_noise_is_found(tmp_path, src, monkeypatch):
    inst = make_trainer(tmp_path)
    out = 'warning: something\n{"ok": true, "result": "same", "target": "x"}'
    monkeypatch.setattr(bridge, "_run", lambda args, cwd, timeout: (0, out))
    assert bridge.comfy_copy(inst, src, "x", "new")["result"] == "same"


def test_uses_list_args_and_long_timeout(tmp_path, src, monkeypatch):
    inst = make_trainer(tmp_path)
    seen = {}

    def fake_run(args, cwd, timeout):
        seen.update(args=args, timeout=timeout)
        return 0, '{"ok": true, "result": "copied", "target": "t"}'

    monkeypatch.setattr(bridge, "_run", fake_run)
    bridge.comfy_copy(inst, src, "t", "keep_both")
    assert isinstance(seen["args"], list) and seen["args"][2] == "comfy-copy" and seen["args"][-1] == "keep_both"
    assert seen["timeout"] == bridge.COMFY_TIMEOUT == 900


@pytest.mark.parametrize("arch, sent", [("krea2", "krea2"), ("../evil", ""), ("a/b", ""), ("", ""), (None, "")])
def test_target_arch_cannot_leave_the_loras_folder(tmp_path, src, monkeypatch, arch, sent):
    inst = make_trainer(tmp_path)
    seen = {}

    def fake_run(args, cwd, timeout):
        seen["args"] = args
        return 0, '{"ok": true, "state": "new", "target": "t", "folder": "f", "found_by": "trainer", "note": ""}'

    monkeypatch.setattr(bridge, "_run", fake_run)
    bridge.comfy_target(inst, src, arch, "x.safetensors")
    assert seen["args"][-2] == sent


def test_real_timeout_gives_ok_false(tmp_path, src, monkeypatch):
    inst = make_trainer(tmp_path)

    def timed_out(args, **kw):
        return _proc.RunResult(returncode=None, stdout="", stderr="", timed_out=True)

    monkeypatch.setattr(bridge._proc, "run_capture", timed_out)
    res = bridge.comfy_target(inst, src, "k", "a.safetensors")
    assert res["ok"] is False and res["message"]


# ---- comfy_name

def test_comfy_name_forms():
    assert bridge.comfy_name("elena_v3", 1200, "face") == "elena_v3_step1200_face.safetensors"
    assert bridge.comfy_name("elena_v3", None, "best") == "elena_v3_best.safetensors"
    assert bridge.comfy_name("my job/x:y é", 5, "body") == "my_job_x_y___step5_body.safetensors"
    long = bridge.comfy_name("a" * 200, 1, "combined")
    assert long == "a" * 80 + "_step1_combined.safetensors"
    assert bridge.comfy_name("", 1, "face") == "lora_step1_face.safetensors"


# ---- fleet_instances dph

def test_fleet_instances_dph(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_VAST_HOME", str(tmp_path))
    (tmp_path / "fleet").mkdir()
    (tmp_path / "fleet" / "state.json").write_text(
        '{"instances": {"1": {"id": 1, "dph": 0.42}, "2": {"id": 2, "dph": "0.5"}, "3": {"id": 3},'
        ' "4": {"id": 4, "dph": -1}, "5": {"id": 5, "dph": NaN}, "6": {"id": 6, "dph": 0},'
        ' "7": {"id": 7, "dph": 2}, "8": {"id": 8, "dph": Infinity}, "9": {"id": 9, "dph": true}}}',
        encoding="utf-8")
    got = {i["id"]: i["dph"] for i in bridge.fleet_instances()}
    assert got == {1: 0.42, 2: None, 3: None, 4: None, 5: None, 6: None, 7: 2.0, 8: None, 9: None}
    assert isinstance(got[7], float)


def _real_comfycopy():
    import importlib.util
    spec = importlib.util.spec_from_file_location("real_comfycopy_for_test", REAL_COMFYCOPY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_place_no_clobber_refuses_an_existing_name(tmp_path):
    from rulz_optimizer import _trainer_helper as helper
    tmp, final = tmp_path / "x.copying", tmp_path / "x.safetensors"
    tmp.write_bytes(b"new")
    final.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        helper._place_no_clobber(tmp, final)
    assert final.read_bytes() == b"old" and tmp.read_bytes() == b"new"
    final.unlink()
    helper._place_no_clobber(tmp, final)
    assert final.read_bytes() == b"new" and not tmp.exists()


@pytest.mark.parametrize("how", ["new", "keep_both"])
def test_copy_never_replaces_a_file_that_appears_meanwhile(tmp_path, src, monkeypatch, capsys, how):
    """A different file created at the target after the name was checked (another tab, the trainer's own copy) is kept:
    new reports the clash, keep_both picks the next free name."""
    from rulz_optimizer import _trainer_helper as helper
    real = _real_comfycopy()
    target = tmp_path / "loras" / "a.safetensors"
    target.parent.mkdir()

    class Racing:
        def __getattr__(self, name):
            return getattr(real, name)

        @staticmethod
        def copy_lora(a, b, overwrite=False):
            result = real.copy_lora(a, b, overwrite)
            if not target.exists():
                target.write_bytes(b"someone else")  # appears between the check and the placing
            return result

    monkeypatch.setattr(helper, "_comfy_module", lambda root: Racing())
    code = helper.comfy_copy(["x", "comfy-copy", str(tmp_path), str(src), str(target), how])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert target.read_bytes() == b"someone else"
    assert not list(target.parent.glob("*.copying"))
    if how == "new":
        assert code == 1 and out == {"ok": False, "message": "A different file already has that name."}
    else:
        assert code == 0 and out["result"] == "copied" and out["target"].endswith("a_2.safetensors")
        assert Path(out["target"]).read_bytes() == src.read_bytes()
