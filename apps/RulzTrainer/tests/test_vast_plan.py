import dataclasses
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "vast"))
sys.path.insert(0, str(ROOT))
from rulz_plan import NOT_PATHS, PATH_KEYS, apply, plan_send
from rulztrainer.config import TrainConfig


def test_path_field_classification():
    # (a name ending in _2 counts too: Wan 2.2 A14B's low-noise expert and Lightning file; and the sample pictures)
    names = re.compile(r"_(file|path|dir|files|lora|model|state|images)(_\d+)?$")
    fields = {f.name for f in dataclasses.fields(TrainConfig) if names.search(f.name)}
    assert fields <= PATH_KEYS | NOT_PATHS
    assert not PATH_KEYS & NOT_PATHS
    assert {"turbo_lora_2", "transformer_file_2", "sample_start_images", "sample_end_images",
            "sample_reference_images"} <= PATH_KEYS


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
              "devices": "cuda:0,cuda:3", "multi_gpu": "data_parallel", "race": True,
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
              "race": True, "race_configs": [{"name": "r1", "sample_lora": "x"}, {"name": "r2", "model_source": "folder",
                                                                  "model_path": "m", "transformer_file": "u"},
                               {"name": "r3"}]}
    found = local_files(config)
    # (the base's model_path is read by no run: row r2 switches to the folder source but names its own model_path)
    assert [(loc, key, value) for loc, key, value, _ in found] == [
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


# ---------------------------------------------------------------- the settings that name files (round 2)


def test_both_wan_experts_are_planned_and_standard_only_as_a_pair(tmp_path):
    """Wan 2.2 A14B's low-noise expert (transformer_file_2) is sent like the high-noise one; the two are the standard
    download only together (the trainer refuses a pair with one of them empty), so one file of the person's own
    keeps both."""
    from rulztrainer.comfy_files import planned_downloads
    base = {"model_path": "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "model_arch": "wan22_14b", "model_source": "files"}
    planned = {fn: f for fn, _, f in planned_downloads(TrainConfig(**base))}
    high = tmp_path / Path(planned["transformer_file"]).name
    low = tmp_path / Path(planned["transformer_file_2"]).name
    mine = tmp_path / "my_low.safetensors"
    for p in (high, low, mine):
        p.write_bytes(b"x")
    plan = plan_send(dict(base, transformer_file=str(high), transformer_file_2=str(low)), tmp_path)
    assert [f["keys"] for f in plan.files] == [["transformer_file"], ["transformer_file_2"]]
    assert [f["standard"]["file"] for f in plan.files] == [planned["transformer_file"], planned["transformer_file_2"]]
    out = apply(plan, {})
    assert out["transformer_file"] == "" and out["transformer_file_2"] == ""
    plan = plan_send(dict(base, transformer_file=str(high), transformer_file_2=str(mine)), tmp_path)
    assert [f["standard"] for f in plan.files] == [None, None]
    with pytest.raises(ValueError):
        apply(plan, {})
    sent = {f["path"]: {"how": "upload", "remote": f"models/sent/0123456789ab/{Path(f['path']).name}"}
            for f in plan.files}
    out = apply(plan, sent)
    assert out["transformer_file"] == f"models/sent/0123456789ab/{high.name}"
    assert out["transformer_file_2"] == "models/sent/0123456789ab/my_low.safetensors"
    hf = plan_send(dict(base, model_source="hf", transformer_file=str(high), transformer_file_2=str(mine)), tmp_path)
    assert hf.files == []  # (a run from the model folder reads neither expert)


def test_the_sample_pictures_go_as_references_and_a_joined_item_is_rewritten_path_by_path(tmp_path):
    """sample_start_images / sample_end_images / sample_reference_images are pictures of this computer the instance
    reads: they go with the reference files. An item of sample_reference_images holds up to two paths separated by
    ";": each is sent and rewritten in its place, and an empty item stays empty (the items line up with the
    prompts)."""
    pics = tmp_path / "pics"
    pics.mkdir()
    first, last, ref1, ref2 = (pics / f"{n}.png" for n in ("first", "last", "ref1", "ref2"))
    for p in (first, last, ref1, ref2):
        p.write_bytes(b"png")
    config = {"job_name": "j", "sample_start_images": [str(first)], "sample_end_images": [str(last), ""],
              "sample_reference_images": [f"{ref1}; {ref2}", "", str(ref2)]}
    plan = plan_send(config, tmp_path)
    assert not plan.blockers and plan.files == []
    [refs] = plan.datasets
    assert refs["kind"] == "files"
    assert sorted(e["name"] for e in refs["files"]) == ["first.png", "last.png", "ref1.png", "ref2.png"]
    out = apply(plan, {})
    at = f"datasets/{refs['name']}/"
    assert out["sample_start_images"] == [at + "first.png"] and out["sample_end_images"] == [at + "last.png", ""]
    assert out["sample_reference_images"] == [f"{at}ref1.png;{at}ref2.png", "", at + "ref2.png"]
    missing = plan_send(dict(config, sample_reference_images=[f"{ref1};{pics / 'gone.png'}"]), tmp_path)
    assert [(b["key"], Path(b["path"]).name) for b in missing.blockers] == [("sample_reference_images", "gone.png")]


def test_race_rows_are_read_only_in_a_race(tmp_path):
    """The trainer reads race_configs only when race is on (rows = cfg.race_configs if cfg.race else []): rows of a
    run that is not a race send nothing, and race turned on by a change counts."""
    from rulz_plan import local_files, race_rows
    face = tmp_path / "face.png"
    face.write_bytes(b"f")
    rows = [{"name": "a", "face_refs": [str(face)]}, {"name": "b"}]
    plain = {"job_name": "j", "race_configs": rows}
    plan = plan_send(plain, tmp_path)
    assert plan.datasets == [] and not plan.blockers and apply(plan, {})["race_configs"] == rows
    assert local_files(plain) == [] and race_rows(plain) == [] and race_rows(dict(plain, race="off")) == []
    assert [loc for loc, *_ in local_files(plain, {"race": True})] == [("race_configs", 0, "face_refs", 0)]
    assert [i for i, _ in race_rows(plain, {"race": "true"})] == [0, 1]
    raced = plan_send(dict(plain, race=True), tmp_path)
    assert apply(raced, {})["race_configs"][0]["face_refs"][0].startswith("datasets/")


def test_a_base_model_only_a_race_row_reads_is_told_standard_by_that_rows_settings(tmp_path):
    """The base reads the model folder (model_source hf) and a race row switches to files, so only that row reads the
    base's transformer_file: whether it is the standard download is asked with the row's settings (it is, so it is
    left to the instance instead of uploaded)."""
    from rulztrainer.config import COMFY_DEFAULT_QUANT, COMFY_DIFFUSION_FILES, COMFY_QUANT_NAMES
    model = TrainConfig().model_path
    quant = COMFY_DEFAULT_QUANT.get("moss_image", "int8_convrot")
    quant = COMFY_QUANT_NAMES.get("moss_image", {}).get(quant, quant)
    standard = tmp_path / Path(COMFY_DIFFUSION_FILES[model].format(quant=quant)).name
    standard.write_bytes(b"model")
    config = {"model_path": model, "model_arch": "moss_image", "model_source": "hf",
              "transformer_file": str(standard), "race": True,
              "race_configs": [{"name": "a", "model_source": "files"}, {"name": "b"}]}
    plan = plan_send(config, tmp_path)
    assert [f["keys"] for f in plan.files] == [["transformer_file"]] and plan.files[0]["standard"]
    assert apply(plan, {})["transformer_file"] == ""
    assert plan_send(dict(config, race=False), tmp_path).files == []  # (no race: nothing reads it)


# ---------------------------------------------------------------- round 5: the standard check looks nothing up


def test_the_standard_check_hands_the_planner_no_network_path_and_reads_no_file_by_lexical(monkeypatch, tmp_path):
    """_standard never gives the trainer's planner a network path (it stats transformer_file to tell the family, and
    Anima's sample_model_path), in any mode; lexical (a record from an instance) also sets model_arch by the names
    whatever falsy or odd value JSON gave it, so no file is opened."""
    import rulz_plan
    from rulztrainer import archs

    read = []
    monkeypatch.setattr(archs, "arch_from_transformer_file", lambda path: read.append(path))
    share = "\\\\host\\share\\qwen_image_2.1_bf16.safetensors"  # (a name that tells the family: the planner is asked)
    lora = tmp_path / "x.safetensors"
    for lexical in (False, True):
        rulz_plan._standard({"model_source": "files", "transformer_file": f" {share}", "model_arch": "auto"},
                            "text_encoder_file", lora, lexical)
    assert read == []  # (the network path was taken out before the planner saw it)
    for arch in (False, 0, [], {}, None, "", "auto"):
        rulz_plan._standard({"model_source": "files", "transformer_file": "C:/models/t.safetensors",
                             "model_arch": arch}, "sample_lora", lora, lexical=True)
    assert read == []
    rulz_plan._standard({"model_source": "files", "transformer_file": "C:/models/t.safetensors"}, "sample_lora", lora)
    assert read and set(read) == {"C:/models/t.safetensors"}  # (the person's own: the family may come from the file)


def test_network_paths_are_taken_out_of_a_config_by_their_text():
    import rulz_plan

    share = "\\\\host\\share\\x"
    assert rulz_plan._without_network({"a": share, "b": [" //host/y", "C:/z", {"path": share, "strength": 1}],
                                       "c": 5, "d": "auto"}) == {"a": "", "b": ["", "C:/z", {"path": "",
                                                                                           "strength": 1}],
                                                                 "c": 5, "d": "auto"}
    # an item of several paths (_JOINED): each piece on its own, the local ones and the separators kept
    assert rulz_plan._without_network(["C:/a.png; " + share, share + ";C:/b.png"], True) == ["C:/a.png;", ";C:/b.png"]
    assert rulz_plan._without_network({"sample_reference_images": ["C:/a.png; " + share],
                                       "face_refs": ["C:/a.png; " + share]}) == {
        "sample_reference_images": ["C:/a.png;"], "face_refs": ["C:/a.png; " + share]}  # (not joined: one path)
    assert rulz_plan.network_text(" \\\\host\\x") and not rulz_plan.network_text("\\x")
    assert not rulz_plan.network_text(None) and not rulz_plan.network_text("C:/x")


def test_a_cpu_training_device_trains_on_the_instances_gpu(tmp_path):
    """A send from a PC whose GPUs were hidden carried device: cpu, and a rented GPU trained on its CPU. The plan now
    moves the training device to cuda:0 (any case and spacing), in race rows too (their own path), and the sent config
    gets it; the helper devices (text encoder, body scoring, probes) keep the CPU, and a GPU device is left alone."""
    config = {"job_name": "cpu_send", "device": " CPU ", "text_encoder_device": "cpu", "body_device": "cpu",
              "probe_device": "cpu", "race": True,
              "race_configs": [{"name": "a", "device": "cpu"}, {"name": "b"}, {"name": "c", "device": "cuda:0"}]}
    plan = plan_send(config, tmp_path)
    assert not plan.blockers
    moved = [c for c in plan.changes if c["key"] == "device"]
    assert [(c["path"], c["old"], c["new"], c["reason"]) for c in moved] == [
        (["device"], " CPU ", "cuda:0", "the instance trains on its GPU"),
        (["race_configs", 0, "device"], "cpu", "cuda:0", "the instance trains on its GPU")]
    out = apply(plan, {})
    assert out["device"] == "cuda:0" and out["race_configs"][0]["device"] == "cuda:0"
    assert "device" not in out["race_configs"][1] and out["race_configs"][2]["device"] == "cuda:0"
    assert (out["text_encoder_device"], out["body_device"], out["probe_device"]) == ("cpu", "cpu", "cpu")
    assert config["device"] == " CPU "  # (the person's own settings are not changed)


@pytest.mark.parametrize("device", [None, "", "  "])
def test_an_empty_training_device_trains_on_the_instances_gpu(tmp_path, device):
    """Settings that name a GPU, loaded on a PC without one, leave the Training GPU empty: the run ended on the
    instance as it started (torch.device(None))."""
    plan = plan_send({"job_name": "no_gpu_here", "device": device, "race": True,
                      "race_configs": [{"name": "a", "device": device}, {"name": "b"}]}, tmp_path)
    out = apply(plan, {})
    assert out["device"] == "cuda:0" and out["race_configs"][0]["device"] == "cuda:0"
    assert "device" not in out["race_configs"][1]
    assert not [c for c in plan_send({"job_name": "x"}, tmp_path).changes if c["key"] == "device"]


@pytest.mark.parametrize("device", ["cuda:0", "cuda", "auto", "cpu_offload", 0])
def test_a_gpu_or_other_training_device_is_not_moved_to_the_gpu(tmp_path, device):
    plan = plan_send({"job_name": "gpu_send", "device": device}, tmp_path)
    assert not [c for c in plan.changes if c["key"] == "device" and c["reason"] == "the instance trains on its GPU"]
