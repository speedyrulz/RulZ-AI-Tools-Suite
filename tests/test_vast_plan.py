import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "vast"))
sys.path.insert(0, str(ROOT))
from rulz_plan import NOT_PATHS, PATH_KEYS, apply, plan_send
from rulztrainer.config import TrainConfig


def test_path_field_classification():
    suffixes = ("_file", "_path", "_dir", "_files", "_lora", "_model", "_state")
    fields = {f.name for f in dataclasses.fields(TrainConfig) if f.name.endswith(suffixes)}
    assert fields <= PATH_KEYS | NOT_PATHS
    assert not PATH_KEYS & NOT_PATHS
    # (a name ending in _2 slips past the suffixes: Wan 2.2 A14B's low-noise Lightning file is uploaded too)
    assert "turbo_lora_2" in PATH_KEYS


def test_nested_race_refs_and_changes(tmp_path):
    dataset = tmp_path / "données with spaces"
    inner = dataset / "inner"
    inner.mkdir(parents=True)
    (inner / "photo.jpg").write_bytes(b"abc")
    (dataset / ".hidden").write_bytes(b"hidden")
    outside = tmp_path / "other" / "face.jpg"
    outside.parent.mkdir()
    outside.write_bytes(b"face")
    state = tmp_path / "state_1"
    state.mkdir()
    (state / "state.bin").write_bytes(b"state")
    config = {"job_name": "élan", "dataset_dir": str(dataset), "face_refs": [str(inner / "photo.jpg"), str(outside)],
              "resume_state": str(state), "output_dir": "D:/out", "models_dir": "D:/models", "cache_dir": "D:/cache",
              "devices": "cuda:0,cuda:3", "multi_gpu": "data_parallel",
              "race_configs": [{"name": "one", "dataset_dir": str(inner), "body_refs": [str(outside)]}]}
    plan = plan_send(config, tmp_path)
    assert not plan.blockers
    assert len(plan.datasets) == 2
    assert plan.datasets[0]["files"] == 1
    assert plan.datasets[1]["kind"] == "files"
    assert len(plan.datasets[1]["files"]) == 1
    assert plan.total_bytes == 12
    remote = "models/sent/0123456789ab/state_1"
    result = apply(plan, {str(state): {"how": "upload", "remote": remote}})
    assert result["race_configs"][0]["dataset_dir"] == result["dataset_dir"] + "/inner"
    assert result["face_refs"][0] == result["dataset_dir"] + "/inner/photo.jpg"
    assert result["face_refs"][1] == result["race_configs"][0]["body_refs"][0]
    assert result["resume_state"] == remote
    assert result["devices"] == "cuda:0,cuda:0"
    assert result["multi_gpu"] == "off" and result["cache_dir"] == ""
    assert config["resume_state"] == str(state)


def test_relative_paths_names_and_case(tmp_path):
    for parent, name in [("A", "Data"), ("B", "data")]:
        folder = tmp_path / parent / name
        folder.mkdir(parents=True)
        (folder / "x").write_text("x", encoding="utf-8")
    cfg = {"datasets": [{"path": "A/Data"}, {"path": "B/data"}, {"path": "a/data"}], "model_path": "Org/Name"}
    # Differently cased aliases exist on Windows; on other systems use the real case.
    if sys.platform != "win32":
        cfg["datasets"][2]["path"] = "A/Data"
    plan = plan_send(cfg, tmp_path)
    assert not plan.blockers
    assert len(plan.datasets) == 2
    assert len({d["name"].casefold() for d in plan.datasets}) == 2
    out = apply(plan, {})
    assert out["datasets"][0]["path"] == out["datasets"][2]["path"]
    assert out["model_path"] == "Org/Name"


def test_missing_and_invalid_choice(tmp_path):
    plan = plan_send({"dataset_dir": "missing folder"}, tmp_path)
    assert plan.blockers
    with pytest.raises(ValueError):
        apply(plan, {})
    file = tmp_path / "custom.safetensors"
    file.write_bytes(b"x")
    plan = plan_send({"transformer_file": str(file)}, tmp_path)
    assert plan.files[0]["standard"] is None
    with pytest.raises(ValueError):
        apply(plan, {})
    with pytest.raises(ValueError):
        apply(plan, {str(file): {"how": "bucket", "remote": "models/sent/../../escape"}})


def test_standard_download(tmp_path):
    from rulztrainer.config import COMFY_DIFFUSION_FILES, COMFY_DEFAULT_QUANT, COMFY_QUANT_NAMES
    model = TrainConfig().model_path
    pattern = COMFY_DIFFUSION_FILES[model]
    quant = COMFY_DEFAULT_QUANT.get("moss_image", "int8_convrot")
    quant = COMFY_QUANT_NAMES.get("moss_image", {}).get(quant, quant)
    filename = pattern.format(quant=quant)
    path = tmp_path / Path(filename).name
    path.write_bytes(b"model")
    plan = plan_send({"model_path": model, "model_arch": "moss_image", "transformer_file": str(path)}, tmp_path)
    assert plan.files[0]["standard"]["file"] == filename
    assert apply(plan, {})["transformer_file"] == ""


# ---------------------------------------------------------------- Hugging Face zip datasets (kind hf_zip)

import json  # noqa: E402

from rulztrainer import hfzip  # noqa: E402

ZSHA = "ab" * 32


@pytest.fixture
def zipset(tmp_path, monkeypatch):
    """A WebUI folder (tmp_path) whose datasets folder has the source "anna" (checked: size, sha256, commit)."""
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / "zip_passwords.json")
    root = tmp_path / "datasets"
    root.mkdir()
    hfzip.add_source("hf://datasets/me/sets/anna.zip", "anna", "pw", root=root, check=False)
    hfzip._update(root, "anna", size=5000, sha256=ZSHA, commit="c" * 40)
    return tmp_path


def unpacked(base, files=None):
    """As fetch_here leaves it: the folder and its record (sha256, digest)."""
    folder = base / "datasets" / "anna"
    (folder / "sub").mkdir(parents=True)
    for name, data in (files or {"1.png": b"one", "sub/2.png": b"two"}).items():
        (folder / name).write_bytes(data)
    hfzip._update(base / "datasets", "anna", unzipped={"sha256": ZSHA, "digest": hfzip.folder_digest(folder)})
    return folder


def test_a_zip_dataset_not_on_this_pc_is_planned_as_hf_zip(zipset):
    face = "datasets/anna/sub/face.png"
    plan = plan_send({"dataset_dir": "datasets/anna", "reg_dir": "datasets/anna/sub", "face_refs": [face]}, zipset)
    assert not plan.blockers, plan.blockers
    assert plan.datasets == [{"path": "", "name": "anna", "kind": "hf_zip", "files": 0, "bytes": 5000,
                              "source": {"repo_type": "dataset", "repo_id": "me/sets", "path": "anna.zip",
                                         "commit": "c" * 40, "sha256": ZSHA, "size": 5000}}]
    assert plan.total_bytes == 0  # nothing uploads
    out = apply(plan, {})
    assert out["dataset_dir"] == "datasets/anna" and out["reg_dir"] == "datasets/anna/sub"
    assert out["face_refs"] == ["datasets/anna/sub/face.png"]
    assert "pw" not in json.dumps(plan.datasets)


def test_a_zip_dataset_here_and_unchanged_is_still_hf_zip_and_other_datasets_stay_apart(zipset):
    folder = unpacked(zipset)
    other = zipset / "datasets" / "bob"
    other.mkdir()
    (other / "x.png").write_bytes(b"x")
    plan = plan_send({"datasets": [{"path": str(folder)}, {"path": str(other)}]}, zipset)
    assert not plan.blockers
    kinds = {d["name"]: (d["kind"], d["path"]) for d in plan.datasets}
    assert kinds == {"anna": ("hf_zip", str(folder.resolve())), "bob": ("folder", str(other.resolve()))}
    assert plan.total_bytes == 1 and not plan.notes


def test_a_zip_dataset_changed_here_is_uploaded_as_a_folder_with_a_note(zipset):
    folder = unpacked(zipset)
    (folder / "1.txt").write_text("a caption written here")
    plan = plan_send({"dataset_dir": str(folder)}, zipset)
    assert [(d["name"], d["kind"]) for d in plan.datasets] == [("anna", "folder")]
    assert plan.notes and "changed" in plan.notes[0] and plan.total_bytes > 0


def test_an_unchecked_zip_dataset_is_a_blocker(zipset):
    hfzip._update(zipset / "datasets", "anna", sha256="", commit="")
    plan = plan_send({"dataset_dir": "datasets/anna"}, zipset)
    assert plan.blockers and "not checked" in plan.blockers[0]["reason"]


def test_a_reference_in_a_zip_that_is_not_a_run_dataset_schedules_that_zip(zipset):
    bob = zipset / "datasets" / "bob"
    bob.mkdir()
    (bob / "x.png").write_bytes(b"x")
    plan = plan_send({"dataset_dir": str(bob), "face_refs": ["datasets/anna/face.png"]}, zipset)
    assert not plan.blockers, plan.blockers
    assert {d["name"]: d["kind"] for d in plan.datasets} == {"anna": "hf_zip", "bob": "folder"}
    assert plan.notes and "anna" in plan.notes[0] and "face_refs" in plan.notes[0]
    assert plan.total_bytes == 1
    out = apply(plan, {})
    assert out["face_refs"] == ["datasets/anna/face.png"] and out["dataset_dir"] == "datasets/bob"


def test_a_zip_scheduled_for_a_reference_keeps_its_name_before_other_datasets(zipset):
    other = zipset / "elsewhere" / "anna"
    other.mkdir(parents=True)
    (other / "x.png").write_bytes(b"x")
    plan = plan_send({"dataset_dir": str(other), "body_refs": ["datasets/anna/sub/body.png"]}, zipset)
    assert not plan.blockers, plan.blockers
    names = {d["kind"]: d["name"] for d in plan.datasets}
    assert names["hf_zip"] == "anna" and names["folder"] != "anna"
    out = apply(plan, {})
    assert out["body_refs"] == ["datasets/anna/sub/body.png"] and out["dataset_dir"] == f"datasets/{names['folder']}"


def test_a_reference_in_an_unchecked_zip_is_one_clear_blocker(zipset):
    hfzip._update(zipset / "datasets", "anna", sha256="", commit="")
    plan = plan_send({"face_refs": ["datasets/anna/face.png"]}, zipset)
    assert len(plan.blockers) == 1 and "not checked" in plan.blockers[0]["reason"]
    assert plan.blockers[0]["key"] == "face_refs"


def test_the_planner_and_source_containing_agree_on_what_a_zip_dataset_holds(zipset):
    hfzip.add_source("hf://datasets/me/sets/anna2.zip", "anna2", "pw", root=zipset / "datasets", check=False)
    hfzip._update(zipset / "datasets", "anna2", size=7000, sha256="cd" * 32, commit="c" * 40)
    paths = ["datasets/anna/sub", "datasets/anna2/x", str(zipset / "datasets" / "anna" / "face.png")]
    for path in paths:
        plan = plan_send({"dataset_dir": path}, zipset)
        want = hfzip.source_containing(path, zipset / "datasets")["name"]
        assert [(d["name"], d["kind"]) for d in plan.datasets] == [(want, "hf_zip")], path
    other = zipset / "datasets" / "annabel"
    other.mkdir()
    (other / "x.png").write_bytes(b"x")
    assert hfzip.source_containing(str(other), zipset / "datasets") is None
    plan = plan_send({"dataset_dir": str(other)}, zipset)
    assert [(d["name"], d["kind"]) for d in plan.datasets] == [("annabel", "folder")]


def test_local_files_walks_the_settings_and_the_race_rows_the_way_a_send_does(tmp_path):
    from rulz_plan import local_files
    config = {"model_source": "files", "model_path": "skipped", "transformer_file": "t.safetensors",
              "sample_lora": "auto", "turbo_lora": "", "soup_files": ["a", "b"], "dataset_dir": "not a model",
              "race_configs": [{"name": "r1", "sample_lora": "x"}, {"name": "r2", "model_source": "folder",
                                                                  "model_path": "m", "transformer_file": "u"},
                               {"name": "r3"}]}
    found = local_files(config)
    assert [(loc, key, value) for loc, key, value, _ in found] == [
        (("model_path",), "model_path", "skipped"),  # (row r2 reads the files of the folder source: it is not unused)
        (("soup_files", 0), "soup_files", "a"), (("soup_files", 1), "soup_files", "b"),
        (("transformer_file",), "transformer_file", "t.safetensors"),
        (("race_configs", 0, "sample_lora"), "sample_lora", "x"),
        (("race_configs", 1, "model_path"), "model_path", "m")]
    assert found[-1][3]["model_source"] == "folder" and found[-1][3]["transformer_file"] == "u"  # the merged row


def test_a_race_row_that_switches_model_source_reads_the_base_models_a_send_uploads(tmp_path):
    models = tmp_path / "models_here"
    models.mkdir()
    (models / "m.safetensors").write_bytes(b"m")
    dataset = tmp_path / "ds"
    dataset.mkdir()
    (dataset / "a.jpg").write_bytes(b"a")
    config = {"dataset_dir": str(dataset), "model_source": "files", "model_path": str(models), "race": True,
              "race_configs": [{"name": "a", "model_source": "folder"}, {"name": "b"}]}
    plan = plan_send(config, tmp_path)
    assert [f["keys"] for f in plan.files] == [["model_path"]]
    from rulz_plan import local_files
    assert [k for _, k, _, _ in local_files(config)] == ["model_path"]
    assert local_files({**config, "race_configs": [{"name": "b"}]}) == []
    assert [k for _, k, _, _ in local_files({**config, "race_configs": [{"name": "b"}]},
                                            {"model_source": "folder"})] == ["model_path"]
    assert local_files(config, {"model_path": "elsewhere"}) == []
