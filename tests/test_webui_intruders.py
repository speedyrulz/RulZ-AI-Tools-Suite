"""The WebUI's intruder-reduction section, without a browser: the command line, the lambdas, the status texts, the
latest-run lookup, the start checks, the hand-off to the LoRA tester. rulztrainer.intruders is replaced by a fake."""
import json
import os
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402

CONFIG = "job_name: {name}\nmodel_arch: flux\nmodel_path: m\nnetwork_type: lora\nlora_rank: 16\n"


class FakeError(ValueError):
    pass


def _fake(monkeypatch, fmt="comfy", refuse=None, run_config="cfg.yaml"):
    mod = types.SimpleNamespace(IntruderError=FakeError)

    def check_file(p):
        if refuse:
            raise FakeError(refuse)
        return {"format": fmt, "layers": 3, "ranks": [16], "run_config": run_config}

    def output_path(p, lam, top_k=10, threshold=0.5):
        p = Path(p)
        return p.with_name(f"{p.stem}_intruders-l{lam:g}.safetensors")

    mod.check_file, mod.output_path = check_file, output_path
    monkeypatch.setattr(webui, "_it_mod", lambda: mod)
    return mod


def _job(root: Path, name="job1") -> Path:
    d = root / "output" / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(CONFIG.format(name=name), encoding="utf-8")
    (d / f"{name}.safetensors").write_bytes(b"w")
    return d


def _run(root: Path, name: str, state=None, pid=None, **meta) -> Path:
    d = root / name
    d.mkdir(parents=True)
    if state is not None:
        (d / "status.json").write_text(json.dumps({"state": state}), encoding="utf-8")
    (d / "run.json").write_text(json.dumps({"pid": pid, **meta}), encoding="utf-8")
    return d


# ---- command line
def test_command_for_cpu_and_gpu():
    cmd = webui.it_command("a.safetensors", [0.75, 0.5], 10, 0.5, True, "cpu", "s.json")
    assert cmd[:4] == [sys.executable, "-m", "rulztrainer.intruders", "a.safetensors"]
    assert cmd[4:] == ["--lambda", "0.75", "0.5", "--top-k", "10", "--threshold", "0.5", "--device", "cpu",
                       "--status", "s.json"]
    gpu = webui.it_command("a.safetensors", [0.5], 4, 0.3, False, "cuda:1", "s.json")
    assert "--no-lowrank" in gpu and gpu[gpu.index("--device") + 1] == "cuda:1"
    assert gpu[gpu.index("--top-k") + 1] == "4" and gpu[gpu.index("--threshold") + 1] == "0.3"
    assert "--no-lowrank" not in cmd


# ---- parsing
def test_lambdas():
    assert webui.it_parse_lambdas("0.75, 0.5") == [0.75, 0.5]
    assert webui.it_parse_lambdas("0 0.25;0.9") == [0.0, 0.25, 0.9]
    assert webui.it_parse_lambdas("0.5, 0.50, 0.75") == [0.5, 0.75]  # a repeat is dropped
    for bad in ("", "  ", "1.0", "1", "1.5", "-0.1", "abc", "0.5, x", "nan", "inf"):
        with pytest.raises(ValueError):
            webui.it_parse_lambdas(bad)
    with pytest.raises(ValueError, match="original"):
        webui.it_parse_lambdas("0.5, 1.0")


def test_top_k_and_threshold():
    assert webui.it_parse_top_k(" 10 ") == 10
    for bad in ("0", "-1", "2.5", "x", ""):
        with pytest.raises(ValueError):
            webui.it_parse_top_k(bad)
    assert webui.it_parse_threshold("0.5") == 0.5 and webui.it_parse_threshold("1") == 1.0
    for bad in ("0", "-0.2", "1.5", "x", "nan"):
        with pytest.raises(ValueError):
            webui.it_parse_threshold(bad)


# ---- status texts
def test_status_text_for_each_state():
    t = webui.it_status_text("checking", {"state": "checking"})
    assert t["word"] == "Checking the file" and t["progress"] == 0.0
    assert webui.it_status_text("loading", {})["word"] == "Loading the base model"
    run = webui.it_status_text("running", {"layer": 5, "layers": 20, "current": "blocks.4.attn.to_q", "directions": 1,
                                           "eta_s": 125})
    assert run["progress"] == 0.25
    assert run["line"] == "Layer 5 of 20: blocks.4.attn.to_q · 1 direction found so far"
    assert run["eta"] == "2:05 left"
    assert "3 directions found so far" in webui.it_status_text("running", {"layer": 1, "layers": 2, "directions": 3})["line"]
    assert webui.it_status_text("saving", {"layer": 20, "layers": 20})["progress"] == 1.0
    assert webui.it_status_text("done", {})["progress"] == 1.0 and webui.it_status_text("done", {})["word"] == "Done"
    assert webui.it_status_text("failed", {})["word"] == "Failed"
    assert webui.it_status_text("stopped", None)["word"] == "Stopped"
    assert webui.it_status_text("running", {"layer": 0, "layers": 0})["line"] == ""  # no layer count yet


def test_fail_text_and_done_lines(tmp_path):
    (tmp_path / "log.txt").write_text("a\n\nb\nTraceback\nValueError: boom\n", encoding="utf-8")
    tail = webui.it_log_tail(tmp_path, 2)
    assert tail == "Traceback\nValueError: boom"
    text = webui.it_fail_text({"error": "out of memory"}, tail)
    assert text.startswith("out of memory") and "ValueError: boom" in text
    assert "ended before it finished" in webui.it_fail_text({}, "")
    report = {"layers": 400, "layers_with": 12, "directions": 31, "seconds": 3725, "outs": ["/x/a_intruders-l0.5.safetensors"],
              "per_layer": {"a": 1, "b": 6, "c": 3, "d": 3, "e": 2, "f": 5, "g": 4, "h": 0}}
    lines = webui.it_done_lines(report)
    assert lines[0] == "Layers with intruders: 12 of 400" and lines[1] == "Directions turned down: 31"
    assert lines[2] == "Most in: b (6), f (5), g (4), c (3), d (3)"  # the five largest, ties by name, zeros left out
    assert "Time taken: 1 h 02 min" in lines and lines[-1] == "New files: a_intruders-l0.5.safetensors"
    assert webui.it_duration(75) == "1 min 15 s" and webui.it_duration(9) == "9 s" and webui.it_duration(None) == ""


# ---- run folders
def test_state_and_latest_run_ignore_finished_and_dead_runs(tmp_path):
    root = tmp_path / "_intruders"
    root.mkdir()
    assert webui.it_latest_run(root) is None
    _run(root, "20260101-000001-a", "done", os.getpid())
    _run(root, "20260101-000002-b", "failed", os.getpid())
    _run(root, "20260101-000003-c", "running", 2_000_000_000)  # a pid nobody has: died
    assert webui.it_state(root / "20260101-000003-c") == "failed"
    _run(root, "20260101-000004-d", "running", 2_000_000_000, stopped=True)
    assert webui.it_state(root / "20260101-000004-d") == "stopped"
    assert webui.it_latest_run(root) is None
    live = _run(root, "20260101-000005-e", "running", os.getpid())
    _run(root, "20260101-000000-older", "loading", os.getpid())
    assert webui.it_latest_run(root) == live  # the newest live one
    assert webui.it_state(live) == "running"
    no_status = _run(root, "20260101-000006-f", None, os.getpid())
    assert webui.it_state(no_status) == "checking"
    # no pid yet: checking while young, failed when old
    young = _run(root, "20260101-000007-g", None, None)
    assert webui.it_state(young) == "checking"
    assert webui.it_state(young, now=time.time() + 1000) == "failed"
    assert webui.it_latest_run(tmp_path / "missing") is None


def test_new_folder_is_stamped_and_unique(tmp_path):
    a = webui.it_new_folder("C:/x/my lora (1).safetensors", tmp_path, now=1_700_000_000)
    b = webui.it_new_folder("C:/x/my lora (1).safetensors", tmp_path, now=1_700_000_000)
    assert a != b and a.is_dir() and b.is_dir() and a.parent == tmp_path
    assert a.name.endswith("-my_lora_1") and b.name.endswith("-my_lora_1-2")


def test_stop_only_kills_a_live_pid(tmp_path):
    d = _run(tmp_path, "r1", "running", 2_000_000_000)
    assert webui.it_stop(d) is False


# ---- starting
def test_start_runs_the_checks_and_launches(tmp_path, monkeypatch):
    _fake(monkeypatch)
    root = tmp_path / "_intruders"
    src = tmp_path / "a.safetensors"
    src.write_bytes(b"w")
    seen = {}
    folder, msg = webui.it_start(src, [0.75, 0.5], 10, 0.5, True, "cpu", {}, root=root,
                                 launch=lambda f, cmd: seen.update(folder=f, cmd=cmd))
    assert msg == "Started." and folder is not None and seen["folder"] == folder
    assert seen["cmd"][seen["cmd"].index("--status") + 1] == str(folder / "status.json")
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert meta["file"] == str(src) and meta["format"] == "comfy"


def test_start_refusals(tmp_path, monkeypatch):
    root = tmp_path / "_intruders"
    src = tmp_path / "a.safetensors"
    src.write_bytes(b"w")
    launched = []
    launch = lambda f, cmd: launched.append(f)  # noqa: E731

    _fake(monkeypatch, refuse="a.safetensors: DoRA files are not supported")
    folder, msg = webui.it_start(src, [0.5], 10, 0.5, True, "cpu", {}, root=root, launch=launch)
    assert folder is None and "DoRA files are not supported" in msg

    _fake(monkeypatch)
    (tmp_path / "a_intruders-l0.5.safetensors").write_bytes(b"x")  # an output already exists
    folder, msg = webui.it_start(src, [0.75, 0.5], 10, 0.5, True, "cpu", {}, root=root, launch=launch)
    assert folder is None and "a_intruders-l0.5.safetensors already exists" in msg

    folder, msg = webui.it_start(src, [0.75], 10, 0.5, True, "cuda:1", {"cuda:1": "the training job uses it"},
                                 root=root, launch=launch)
    assert folder is None and "cuda:1 is busy (the training job uses it)" in msg

    _run(root, "20260101-000001-live", "running", os.getpid())  # one run at a time
    folder, msg = webui.it_start(src, [0.75], 10, 0.5, True, "cpu", {}, root=root, launch=launch)
    assert folder is None and "still going" in msg
    assert launched == [] and len(list(root.iterdir())) == 1


def test_device_options_mark_busy_gpus():
    opts = webui.it_device_options([("cuda:0", "GPU 0: A"), ("cuda:1", "GPU 1: B")], {"cuda:1": "a LoRA test uses it"})
    # {value: label}, as ui.select takes it (a list of dicts made every page fail to build: "Invalid value: cpu")
    assert opts == {"cpu": "CPU (slow)", "cuda:0": "GPU 0: A", "cuda:1": "GPU 1: B (busy: a LoRA test uses it)"}
    assert list(opts)[0] == "cpu" and webui.it_device_options([], {}) == {"cpu": "CPU (slow)"}


def test_held_gpus_include_a_live_lora_test(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "lt_current_job_gpus", lambda gpus: {"cuda:0": "the training job uses it"})
    tests = tmp_path / "_tests"
    d = tests / "t1"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": "rendering", "pid": os.getpid()}), encoding="utf-8")
    (d / "spec.json").write_text(json.dumps({"devices": ["cuda:1"]}), encoding="utf-8")
    held = webui.it_held_gpus(["cuda:0", "cuda:1", "cuda:2"], tests)
    assert held == {"cuda:0": "the training job uses it", "cuda:1": "a LoRA test uses it"}


# ---- hand-off to the tester
def _option(tmp_path, with_outs=True, problem=None):
    d = _job(tmp_path)
    if with_outs:
        for n in ("job1_intruders-l0.75", "job1_intruders-l0.5"):
            (d / f"{n}.safetensors").write_bytes(b"w")
    files = webui.lt_lora_files(d)
    opt = {"key": "run:1", "label": "Run one", "run_id": None, "job_dir": d, "config": d / "config.yaml",
           "files": files, "problem": problem}
    return opt, next(f for f in files if f["name"] == "job1.safetensors"), d


def test_kohya_and_a14b_hand_off_refused(tmp_path):
    assert webui.it_handoff_refusal("kohya") == webui.IT_KOHYA_REFUSAL
    assert "ComfyUI" in webui.IT_KOHYA_REFUSAL and "kohya" in webui.IT_KOHYA_REFUSAL
    for fmt in ("comfy", "peft", "folded", "comfy_ab", None):
        assert webui.it_handoff_refusal(fmt) is None
    opt, src, d = _option(tmp_path)
    outs = [str(d / "job1_intruders-l0.5.safetensors")]
    assert webui.it_prefill(opt, src, outs, "kohya")["error"] == webui.IT_KOHYA_REFUSAL
    a14b = {**opt, "problem": webui.WAN22_14B_TOOLS_REASON}
    assert webui.it_prefill(a14b, src, outs, "comfy")["error"] == webui.WAN22_14B_TOOLS_REASON


def test_prefill_is_original_plus_outputs_at_strength_one_and_passes_the_testers_validation(tmp_path, monkeypatch):
    opt, src, d = _option(tmp_path)
    outs = [str(d / "job1_intruders-l0.75.safetensors"), str(d / "job1_intruders-l0.5.safetensors")]
    monkeypatch.setattr(webui, "probe_preset_options", lambda kind: {f"{kind}-key": kind})
    monkeypatch.setattr(webui, "lt_preset_prompt", lambda key, trig, subj, mine=None: (f"prompt {key} {trig}", key.split("-")[0]))
    pre = webui.it_prefill(opt, src, outs, "comfy", config_reader=lambda p: {"trigger_word": "zxq", "probe_subject": "a woman"})
    assert pre["error"] is None and pre["strengths"] == "1.0"
    labels = [p["label"] for p in pre["picks"].values()]
    assert labels[0] == "Run one · final · original"
    assert [x.split(" · ")[-1] for x in labels] == ["original", "lambda 0.75", "lambda 0.5"]
    assert list(pre["picks"])[0] == str(src["path"])
    assert [p["kind"] for p in pre["prompts"]] == ["face", "body"] and "zxq" in pre["prompts"][0]["text"]
    picks = list(pre["picks"].values())
    spec = webui.lt_build_spec("t", picks, pre["prompts"], [1], [1.0], [], ["cuda:0"], base=tmp_path)
    assert [c["lora"] for c in spec["contestants"]][0].endswith("job1.safetensors")
    assert webui.lt_validate(spec, base=tmp_path, config_reader=lambda p: {"model_arch": "flux", "model_path": "m",
                                                                         "network_type": "lora", "lora_rank": 16}) is None


def test_prefill_needs_the_outputs_in_the_run(tmp_path):
    opt, src, d = _option(tmp_path, with_outs=False)
    pre = webui.it_prefill(opt, src, [str(d / "job1_intruders-l0.5.safetensors")], "comfy")
    assert pre["error"] and not pre["picks"]


def test_option_for_finds_the_file_and_apply_fills_the_form(tmp_path):
    opt, src, d = _option(tmp_path)
    assert webui.it_option_for([opt], src["path"])[1] is src
    assert webui.it_option_for([opt], tmp_path / "other.safetensors") is None
    assert webui.it_option_for([], src["path"]) is None
    st = {"picks": {"old": {}}, "soups": [1], "prompts": [{"text": "old", "kind": "both"}], "target": "pc"}
    box = types.SimpleNamespace(value="0.8, 1.0")
    drawn = []
    pre = {"error": None, "picks": {"a": {}, "b": {}}, "strengths": "1.0", "prompts": [{"text": "p", "kind": "face"}]}
    assert webui.it_apply_prefill(st, pre, box, lambda: drawn.append(1)) is None
    assert list(st["picks"]) == ["a", "b"] and st["soups"] == [] and st["prompts"] == pre["prompts"]
    assert box.value == "1.0" and drawn == [1]
    st["target"] = "123"
    assert "This PC" in webui.it_apply_prefill(st, pre, box, lambda: None)
    assert webui.it_apply_prefill(st, {"error": "no"}, box, lambda: None) == "no"


# ---- review fixes
def test_start_refuses_a_file_without_its_config(tmp_path, monkeypatch):
    _fake(monkeypatch, run_config=None)
    src = tmp_path / "a.safetensors"
    src.write_bytes(b"w")
    folder, msg = webui.it_start(src, [0.5], 10, 0.5, True, "cpu", {}, root=tmp_path / "r", launch=lambda f, c: None)
    assert folder is None and "no config.yaml next to this file" in msg


def test_start_takes_the_busy_gpus_from_held_fn_inside_the_lock(tmp_path, monkeypatch):
    _fake(monkeypatch)
    src = tmp_path / "a.safetensors"
    src.write_bytes(b"w")
    calls = []

    def held_fn():
        calls.append(webui._start_lock._is_owned())  # RLock: owned by this thread while the checks run
        return {"cuda:0": "the training job uses it"}

    folder, msg = webui.it_start(src, [0.5], 10, 0.5, True, "cuda:0", {}, root=tmp_path / "r",
                                 launch=lambda f, c: None, held_fn=held_fn)
    assert folder is None and "busy" in msg and calls == [True]


def test_local_options_only_for_this_pc():
    opts = [{"key": "a"}]
    assert webui.it_local_options("pc", opts) == opts
    assert webui.it_local_options("123456", opts) == [] and webui.it_local_options("pc", None) == []


def test_stopped_text_lists_saved_outputs(tmp_path, monkeypatch):
    mod = _fake(monkeypatch)
    src = tmp_path / "a.safetensors"
    src.write_bytes(b"w")
    d = _run(tmp_path / "_i", "r1", "running", 2_000_000_000, file=str(src), lambdas=[0.75, 0.5], top_k=10,
             threshold=0.5, stopped=True)
    assert webui.it_stopped_text(d) == "Stopped. Nothing was saved."
    (tmp_path / "a_intruders-l0.75.safetensors").write_bytes(b"x")
    assert webui.it_stopped_text(d) == "Stopped. Already saved: a_intruders-l0.75.safetensors"
    (d / "status.json").write_text(json.dumps({"state": "saving", "outs": [str(tmp_path / "a_intruders-l0.75.safetensors")]}),
                                   encoding="utf-8")
    assert webui.it_stopped_text(d).endswith("a_intruders-l0.75.safetensors")


def test_busy_gpus_of_a_live_intruder_run(tmp_path):
    root = tmp_path / "_i"
    assert webui.it_busy_gpus(["cuda:0"], root) == {}
    _run(root, "20260101-000001-a", "running", os.getpid(), device="cpu")
    assert webui.it_busy_gpus(["cuda:0", "cuda:1"], root) == {}  # a CPU run holds no GPU
    _run(root, "20260101-000002-b", "running", os.getpid(), device="cuda:1")
    assert webui.it_busy_gpus(["cuda:0", "cuda:1"], root) == {"cuda:1": "an intruder reduction run uses it"}
    assert webui.it_busy_gpus(["cuda:0"], root) == {}
