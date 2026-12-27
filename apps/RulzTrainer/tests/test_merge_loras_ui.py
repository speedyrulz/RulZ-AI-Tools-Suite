"""The "Merge LoRAs into the model" setting in the WebUI and on the way to vast.ai: the Form round trip, the family
reset of the expert choice, the pre-start checks (review, Start, Queue) and the send plan. The merge itself
(rulztrainer.lora_merge) is not run here: its preflight is replaced."""
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import webui  # noqa: E402
from rulz_plan import PATH_KEYS, apply, plan_send  # noqa: E402
from rulztrainer import lora_merge, vastui  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

T2V_REPO = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
ROWS = [{"path": "/loras/style.safetensors", "strength": 0.8, "expert": "high"},
        {"path": "/loras/body.safetensors", "strength": 1.25, "expert": "low"}]


class Box:
    def __init__(self, value=None):
        self.value = value


class DatasetBox(Box):
    selected: list = []


def _form(loaded: TrainConfig) -> webui.Form:
    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.apply_family_support = lambda *a, **kw: []
    return f


def test_form_round_trip_keeps_the_list_in_order():
    loaded = TrainConfig(model_path=T2V_REPO, datasets=[{"path": "a"}], merge_loras=[dict(r) for r in ROWS])
    f = _form(loaded)
    f.from_config(loaded)
    assert f.w["merge_loras"].value == ROWS
    f.w["datasets"].value = loaded.datasets
    assert f.to_config().merge_loras == ROWS
    f.w["merge_loras"].value = [ROWS[1], ROWS[0]]  # reordered
    assert [r["path"] for r in f.to_config().merge_loras] == [ROWS[1]["path"], ROWS[0]["path"]]


def test_to_config_drops_empty_paths_and_defaults_the_strength():
    loaded = TrainConfig(model_path=T2V_REPO, datasets=[{"path": "a"}])
    f = _form(loaded)
    f.from_config(loaded)
    f.w["datasets"].value = loaded.datasets
    f.w["merge_loras"].value = [{"path": "  "}, {"path": " a.safetensors ", "strength": None}]
    assert f.to_config().merge_loras == [{"path": "a.safetensors", "strength": 1.0, "expert": "both"}]


def test_another_family_resets_the_expert_but_keeps_the_list():
    loaded = TrainConfig(model_path=T2V_REPO, datasets=[{"path": "a"}], merge_loras=[dict(r) for r in ROWS])
    f = _form(loaded)
    f.from_config(loaded)
    f.w["datasets"].value = loaded.datasets
    assert [r["expert"] for r in f.to_config().merge_loras] == ["high", "low"]
    f.w["model_preset"].value = "MOSS-Image-Base"  # not a two-expert family
    out = f.to_config().merge_loras
    assert [r["path"] for r in out] == [r["path"] for r in ROWS]
    assert [r["strength"] for r in out] == [0.8, 1.25]
    assert [r["expert"] for r in out] == ["both", "both"]


def test_the_editor_hides_and_resets_the_expert_when_the_family_changes():
    rows = [{"path": Box("a"), "strength": Box(1.0), "expert": types.SimpleNamespace(value="high", visible=True)}]
    editor = webui.MergeLoraRows.__new__(webui.MergeLoraRows)
    editor.rows, editor.a14b, editor.on_change = rows, True, None
    editor.set_family("moss_image")
    assert rows[0]["expert"].value == "both" and rows[0]["expert"].visible is False
    assert editor.value[0]["path"] == "a"  # the row stays
    editor.set_family("wan22_14b_i2v")
    assert rows[0]["expert"].visible is True


@pytest.fixture
def quiet(monkeypatch, tmp_path):
    """review_issues / start_training / queue_run with everything but the merge check out of the way."""
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui, "reattach_job", lambda: None)
    monkeypatch.setattr(webui, "lt_live_test", lambda: None)
    monkeypatch.setattr(webui, "hf_run_block", lambda cfg, verb="Not started": None)
    monkeypatch.setattr(webui, "hf_missing_sources", lambda paths: {})
    monkeypatch.setattr(webui, "hf_fetching_block", lambda *a, **kw: None)
    monkeypatch.setattr(webui, "job_name_refusal", lambda *a, **kw: None)
    monkeypatch.setattr(webui, "_waiting_job_names", lambda: set())
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _preflight(monkeypatch, result):
    calls = []

    def fake(cfg, arch=None, check_files=True):
        calls.append(check_files)
        return list(result)

    monkeypatch.setattr(lora_merge, "preflight", fake)
    return calls


def test_review_shows_an_error_and_a_warning(quiet, monkeypatch):
    calls = _preflight(monkeypatch, [("error", "style.safetensors fits no layer of the model"),
                                     ("warning", "body.safetensors fits 40% of the layers")])
    cfg = TrainConfig(merge_loras=[dict(ROWS[0])])
    for remote in (False, True):
        review = webui.review_issues(cfg, None, None, 1, remote=remote)
        assert ("error", "style.safetensors fits no layer of the model") in review
        assert ("warning", "body.safetensors fits 40% of the layers") in review
    assert calls == [True, True]  # the files are on this PC for a send too


def test_no_merge_list_asks_nothing(quiet, monkeypatch):
    calls = _preflight(monkeypatch, [("error", "never")])
    review = webui.review_issues(TrainConfig(), None, None, 1)
    assert not any(text == "never" for _, text in review) and calls == []


def test_start_and_queue_refuse_an_error_but_not_a_warning(quiet, monkeypatch):
    cfg = TrainConfig(merge_loras=[dict(ROWS[0])])
    _preflight(monkeypatch, [("error", "style.safetensors fits no layer of the model")])
    assert webui.start_training(cfg) == "Not started: style.safetensors fits no layer of the model"
    ok, text = webui.queue_run(cfg)
    assert not ok and text == "Not queued: style.safetensors fits no layer of the model"
    assert webui.merge_loras_block(cfg) == "Not started: style.safetensors fits no layer of the model"
    _preflight(monkeypatch, [("warning", "partial fit")])
    assert webui.merge_loras_block(cfg) is None
    monkeypatch.setattr(lora_merge, "preflight", lambda *a, **kw: (_ for _ in ()).throw(ValueError("row 2: bad")))
    assert webui.merge_loras_block(cfg) == "Not started: row 2: bad"


def test_the_three_path_key_lists_agree_and_hold_merge_loras():
    assert "merge_loras" in PATH_KEYS
    assert set(webui.HF_RUN_PATH_KEYS) == PATH_KEYS
    assert set(vastui._PATH_SETTINGS) == PATH_KEYS - {"output_dir", "models_dir", "cache_dir"}
    assert webui._hf_path_values(ROWS) == [r["path"] for r in ROWS]
    assert vastui._path_texts(ROWS) == [r["path"] for r in ROWS]


def test_send_plan_uploads_both_files_and_rewrites_the_paths(tmp_path):
    a, b = tmp_path / "style.safetensors", tmp_path / "body.safetensors"
    a.write_bytes(b"aaaa")
    b.write_bytes(b"bb")
    config = {"model_path": "Org/Name", "merge_loras": [
        {"path": str(a), "strength": 0.8, "expert": "high"}, {"path": str(b), "strength": 1.25, "expert": "low"}]}
    plan = plan_send(config, tmp_path)
    assert not plan.blockers
    assert sorted(f["path"] for f in plan.files) == sorted([str(a), str(b)])
    assert all(f["keys"] == ["merge_loras"] and f["standard"] is None for f in plan.files)
    assert plan.total_bytes == 6
    ra, rb = "models/sent/0123456789ab/style.safetensors", "models/sent/ba9876543210/body.safetensors"
    out = apply(plan, {str(a): {"how": "upload", "remote": ra}, str(b): {"how": "upload", "remote": rb}})
    assert out["merge_loras"] == [{"path": ra, "strength": 0.8, "expert": "high"},
                                  {"path": rb, "strength": 1.25, "expert": "low"}]
    with pytest.raises(ValueError):  # a file with no way chosen is not applied
        apply(plan, {str(a): {"how": "upload", "remote": ra}})


def test_send_plan_blocks_a_missing_merge_file(tmp_path):
    plan = plan_send({"model_path": "Org/Name", "merge_loras": [{"path": str(tmp_path / "gone.safetensors")}]},
                     tmp_path)
    assert [b["reason"] for b in plan.blockers] == ["missing merge LoRA file"]
    with pytest.raises(ValueError):
        apply(plan, {})


def test_the_same_file_in_two_rows_is_sent_once(tmp_path):
    a = tmp_path / "style.safetensors"
    a.write_bytes(b"aaaa")
    plan = plan_send({"model_path": "Org/Name", "merge_loras": [{"path": str(a), "strength": 1.0},
                                                               {"path": str(a), "strength": -0.5}]}, tmp_path)
    assert len(plan.files) == 1 and plan.total_bytes == 4
    remote = "models/sent/0123456789ab/style.safetensors"
    out = apply(plan, {str(a): {"how": "upload", "remote": remote}})
    assert [(r["path"], r["strength"]) for r in out["merge_loras"]] == [(remote, 1.0), (remote, -0.5)]
